#include "epoll_client.h"
#include "util/debug.h"
#include <poll.h>

namespace {
using Clock = std::chrono::steady_clock;

// Each poll waits only for the time left, so a signal does not restart the
// wait.
bool connect_with_deadline(int sock, sockaddr_in const& srv,
                           Clock::time_point deadline) {
  if (::connect(sock, (sockaddr const*)&srv, sizeof(srv)) == 0) return true;
  if (errno != EINPROGRESS) return false;
  pollfd pfd{sock, POLLOUT, 0};
  for (;;) {
    int timeout_ms = -1;
    if (deadline != Clock::time_point::max()) {
      auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                      deadline - Clock::now())
                      .count();
      if (left <= 0) {
        errno = ETIMEDOUT;
        return false;
      }
      timeout_ms = static_cast<int>(
          std::min<int64_t>(left, std::numeric_limits<int>::max()));
    }
    int n = ::poll(&pfd, 1, timeout_ms);
    if (n > 0) break;
    if (n < 0 && errno != EINTR) return false;
  }
  int err = 0;
  socklen_t len = sizeof(err);
  if (getsockopt(sock, SOL_SOCKET, SO_ERROR, &err, &len) < 0) return false;
  errno = err;
  return err == 0;
}
}  // namespace

EpollClient::EpollClient(int max_events)
    : max_events_(max_events), running_(false) {}

EpollClient::~EpollClient() { stop(); }

bool EpollClient::start() {
  if (running_) return false;

  epoll_fd_ = epoll_create1(0);
  if (epoll_fd_ < 0) {
    perror("epoll_create1");
    return false;
  }

  running_ = true;
  worker_thread_ = std::thread([this] { this->event_loop(); });
  return true;
}

void EpollClient::stop() {
  if (!running_) return;
  running_ = false;

  // Close all connections to wake up epoll_wait
  {
    std::lock_guard<std::mutex> lk(conns_mtx_);
    for (auto& kv : conns_) {
      if (kv.second.fd >= 0) {
        ::shutdown(kv.second.fd, SHUT_RDWR);
      }
    }
  }

  if (worker_thread_.joinable()) worker_thread_.join();
  ::close(epoll_fd_);

  // Close all client fds
  std::lock_guard<std::mutex> lk(conns_mtx_);
  for (auto& kv : conns_) {
    if (kv.second.fd >= 0) ::close(kv.second.fd);
  }
  events_.clear();
  conns_.clear();
}

std::string EpollClient::connect_to_server(std::string const& server_ip,
                                           int server_port,
                                           Clock::time_point deadline) {
  return open_connection(server_ip, server_port, deadline, true);
}

std::string EpollClient::connect_unshared(std::string const& server_ip,
                                          int server_port,
                                          Clock::time_point deadline) {
  return open_connection(server_ip, server_port, deadline, false);
}

void EpollClient::disconnect(std::string const& conn_key) {
  // The callbacks are destroyed after the lock drops: they can own QPs.
  decltype(ClientConnection::response_callbacks) dropped;
  std::lock_guard<std::mutex> lk(conns_mtx_);
  auto it = conns_.find(conn_key);
  if (it == conns_.end()) return;
  dropped.swap(it->second.response_callbacks);
  if (it->second.out_buf.empty()) {
    close_connection(conn_key);
    return;
  }
  // send_meta() accepted these bytes, so handle_write() closes the connection
  // once they are sent. Until then it has a key no caller knows.
  it->second.connected = false;
  uint64_t const event_id = it->second.event_id;
  auto node = conns_.extract(it);
  node.key() = "closing#" + std::to_string(event_id);
  events_[event_id] = conns_.insert(std::move(node)).position;
}

std::string EpollClient::open_connection(std::string const& server_ip,
                                         int server_port,
                                         Clock::time_point deadline,
                                         bool reuse) {
  std::string conn_key = server_ip + ":" + std::to_string(server_port);

  // The lock is held only to look up and add the connection, never while
  // connecting. A call that gets the lock after its deadline fails, so no
  // connection is returned after the deadline.
  {
    std::lock_guard<std::mutex> lk(conns_mtx_);
    if (Clock::now() >= deadline) return "";
    auto it = reuse ? conns_.find(conn_key) : conns_.end();
    if (it != conns_.end() && it->second.connected) {
      // Connection already exists and is connected
      it->second.last_activity = std::chrono::steady_clock::now();
      return conn_key;
    }
  }

  // Create new connection
  int sock = socket(AF_INET, SOCK_STREAM, 0);
  if (sock < 0) {
    perror("socket");
    return "";
  }

  sockaddr_in srv{};
  srv.sin_family = AF_INET;
  srv.sin_port = htons(server_port);
  inet_pton(AF_INET, server_ip.c_str(), &srv.sin_addr);

  if (make_socket_non_blocking(sock) < 0) {
    perror("make_socket_non_blocking");
    ::close(sock);
    return "";
  }

  if (!connect_with_deadline(sock, srv, deadline)) {
    perror("connect");
    ::close(sock);
    return "";
  }

  std::lock_guard<std::mutex> lk(conns_mtx_);
  // stop() may have closed the epoll instance while this call was connecting.
  if (!running_ || Clock::now() >= deadline) {
    ::close(sock);
    return "";
  }
  auto it = reuse ? conns_.find(conn_key) : conns_.end();
  if (it != conns_.end() && it->second.connected) {
    // Another call connected to this server first.
    ::close(sock);
    it->second.last_activity = std::chrono::steady_clock::now();
    return conn_key;
  }

  // Add to epoll
  epoll_event ev{};
  ev.data.u64 = next_event_id_++;
  if (!reuse) conn_key += "#" + std::to_string(ev.data.u64);
  ev.events = EPOLLIN | EPOLLET | EPOLLOUT;
  if (epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, sock, &ev) < 0) {
    perror("epoll_ctl add");
    ::close(sock);
    return "";
  }

  // Create connection state
  ClientConnection conn;
  conn.fd = sock;
  conn.event_id = ev.data.u64;
  conn.server_ip = server_ip;
  conn.server_port = server_port;
  conn.connected = true;
  conn.expected_len = 0;
  conn.last_activity = std::chrono::steady_clock::now();

  auto entry = conns_.emplace(conn_key, std::move(conn)).first;
  events_.emplace(entry->second.event_id, entry);

  std::cout << "Connected to " << server_ip << ":" << server_port
            << " (fd=" << sock << ")\n";
  return conn_key;
}

bool EpollClient::send_meta(std::string const& conn_key,
                            std::string const& payload,
                            ResponseCallback callback) {
  uint32_t len = htonl((uint32_t)payload.size());
  std::string pkt;
  pkt.reserve(sizeof(len) + payload.size());
  pkt.append(reinterpret_cast<char const*>(&len), sizeof(len));
  pkt.append(payload);

  std::lock_guard<std::mutex> lk(conns_mtx_);
  auto it = conns_.find(conn_key);
  if (it == conns_.end() || !it->second.connected) {
    std::cerr << "Connection not found or not connected: " << conn_key << "\n";
    return false;
  }

  ClientConnection& conn = it->second;
  conn.last_activity = std::chrono::steady_clock::now();

  // Try to send immediately
  ssize_t sent = 0;
  if (conn.out_buf.empty()) {
    sent = try_send(conn.fd, pkt.data(), pkt.size());
    if (sent < 0) {
      std::cerr << "Error sending to " << conn_key << "\n";
      close_connection(conn_key);
      return false;
    }
  }

  // Buffer any remaining data
  if (sent < (ssize_t)pkt.size()) {
    conn.out_buf.insert(conn.out_buf.end(), pkt.data() + sent,
                        pkt.data() + pkt.size());
  }

  // Register callback for response
  if (callback) {
    conn.response_callbacks.push(callback);
  }

  return true;
}

size_t EpollClient::get_connection_count() const {
  std::lock_guard<std::mutex> lk(conns_mtx_);
  return conns_.size();
}

void EpollClient::event_loop() {
  std::vector<epoll_event> events(max_events_);
  while (running_) {
    int n = epoll_wait(epoll_fd_, events.data(), max_events_, 1000);
    if (n < 0) {
      if (errno == EINTR) continue;
      perror("epoll_wait");
      break;
    }
    for (int i = 0; i < n; ++i) {
      epoll_event& ev = events[i];
      std::lock_guard<std::mutex> lk(conns_mtx_);
      // epoll_wait can return events for a socket that has since been replaced.
      auto event = events_.find(ev.data.u64);
      if (event == events_.end()) continue;
      auto const& conn_key = event->second->first;

      if (ev.events & (EPOLLERR | EPOLLHUP)) {
        UCCL_LOG(WARN) << "Error/HUP on connection: " << conn_key;
        close_connection(conn_key);
        continue;
      }
      if (ev.events & EPOLLIN) handle_read(conn_key);
      if ((ev.events & EPOLLOUT) && events_.count(ev.data.u64))
        handle_write(conn_key);
    }
  }
}

void EpollClient::handle_read(std::string const& conn_key) {
  char buf[4096];

  auto it = conns_.find(conn_key);
  if (it == conns_.end()) return;
  ClientConnection& conn = it->second;
  // std::cout << "received" << std::endl;
  while (true) {
    ssize_t count = ::recv(conn.fd, buf, sizeof(buf), 0);
    // std::cout << "received count: " << count << std::endl;
    if (count == -1) {
      if (errno == EAGAIN || errno == EWOULDBLOCK) break;
      std::cerr << "recv error on " << conn_key << "\n";
      close_connection(conn_key);
      return;
    } else if (count == 0) {
      std::cout << "Server closed connection: " << conn_key << "\n";
      close_connection(conn_key);
      return;
    } else {
      conn.in_buf.insert(conn.in_buf.end(), buf, buf + count);
      conn.last_activity = std::chrono::steady_clock::now();
      // std::cout << "message received count: " << count << std::endl;
      parse_responses(conn);
    }
  }
}

void EpollClient::parse_responses(ClientConnection& conn) {
  // Parse responses with length framing: [uint32_t len][payload bytes]
  while (true) {
    if (conn.expected_len == 0) {
      // Need to read header (length)
      if (conn.in_buf.size() >= sizeof(uint32_t)) {
        uint32_t net_len;
        std::memcpy(&net_len, conn.in_buf.data(), sizeof(uint32_t));
        uint32_t len = ntohl(net_len);
        conn.expected_len = len;
        // Erase header
        conn.in_buf.erase(conn.in_buf.begin(),
                          conn.in_buf.begin() + sizeof(uint32_t));
      } else {
        break;  // Wait for more data
      }
    }

    if (conn.expected_len > 0) {
      if (conn.in_buf.size() >= conn.expected_len) {
        // Got full payload
        std::string response(conn.in_buf.begin(),
                             conn.in_buf.begin() + conn.expected_len);
        conn.in_buf.erase(conn.in_buf.begin(),
                          conn.in_buf.begin() + conn.expected_len);
        uint32_t got_len = conn.expected_len;
        (void)got_len;
        conn.expected_len = 0;

        // Call the next callback if available
        if (!conn.response_callbacks.empty()) {
          auto callback = conn.response_callbacks.front();
          conn.response_callbacks.pop();
          try {
            callback(response);
          } catch (std::exception const& e) {
            std::cerr << "Callback exception: " << e.what() << "\n";
          }
        } else {
          // No callback registered
          UCCL_LOG(INFO, UCCL_RDMA)
              << "Received response (no callback): len=" << response.size()
              << "\n";
        }
        // Loop to see if more messages in buffer
      } else {
        break;  // Wait for more payload bytes
      }
    }
  }
}

void EpollClient::handle_write(std::string const& conn_key) {
  auto it = conns_.find(conn_key);
  if (it == conns_.end()) return;
  ClientConnection& conn = it->second;

  while (!conn.out_buf.empty()) {
    ssize_t n = try_send(conn.fd, conn.out_buf.data(), conn.out_buf.size());
    if (n < 0) {
      std::cerr << "send error on " << conn_key << "\n";
      close_connection(conn_key);
      return;
    } else if (n == 0) {
      break;  // would block
    } else {
      conn.out_buf.erase(conn.out_buf.begin(), conn.out_buf.begin() + n);
      conn.last_activity = std::chrono::steady_clock::now();
    }
  }
  if (conn.out_buf.empty() && !conn.connected) close_connection(conn_key);
}

void EpollClient::close_connection(std::string const& conn_key) {
  // Caller must hold conns_mtx_.
  auto it = conns_.find(conn_key);
  if (it == conns_.end()) return;

  if (it->second.fd >= 0) {
    // Remove from epoll first
    epoll_event ev{};
    if (epoll_ctl(epoll_fd_, EPOLL_CTL_DEL, it->second.fd, &ev) < 0) {
      // ignore error
    }
    ::close(it->second.fd);
  }
  events_.erase(it->second.event_id);
  conns_.erase(it);
}
