// Exercise connection teardown while peer resets generate EPOLLHUP/EPOLLERR.
// This test uses loopback sockets only and needs no accelerator or RDMA device.
#include "util/epoll_client.h"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <poll.h>
#include <pthread.h>
#include <sys/socket.h>
#include <unistd.h>

// The normal definitions are in common.cc, which links the verbs stack.
int make_socket_non_blocking(int fd) {
  int flags = fcntl(fd, F_GETFL, 0);
  return flags == -1 ? -1 : fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

ssize_t try_send(int fd, char const* buf, size_t len) {
  ssize_t n = ::send(fd, buf, len, MSG_NOSIGNAL);
  if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return 0;
  return n;
}

std::atomic<bool> hold_stale_event{false}, stale_event_ready{false},
    release_stale_event{false};
extern "C" int __real_epoll_wait(int, epoll_event*, int, int);
extern "C" int __wrap_epoll_wait(int fd, epoll_event* ev, int cap, int ms) {
  int n = __real_epoll_wait(fd, ev, cap, ms);
  for (int i = 0; i < n; ++i)
    if (hold_stale_event && (ev[i].events & (EPOLLERR | EPOLLHUP))) {
      stale_event_ready = true;
      while (!release_stale_event) std::this_thread::yield();
      break;
    }
  return n;
}

// Runs once, right after the next connect() returns and before its caller
// polls the socket.
std::function<void()> after_connect;
extern "C" int __real_connect(int, sockaddr const*, socklen_t);
extern "C" int __wrap_connect(int fd, sockaddr const* addr, socklen_t len) {
  int ret = __real_connect(fd, addr, len);
  if (auto hook = std::exchange(after_connect, nullptr)) {
    int saved = errno;
    hook();
    errno = saved;
  }
  return ret;
}

using Clock = std::chrono::steady_clock;
using std::chrono::milliseconds;

// The deadline connect_to_server takes, `ms` from now.
static Clock::time_point budget(int ms) {
  return Clock::now() + milliseconds(ms);
}

static bool preserves_reconnected_peer() {
  int listener = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t address_len = sizeof(address);
  if (listener < 0) return false;
  if (bind(listener, (sockaddr*)&address, address_len) || listen(listener, 2) ||
      getsockname(listener, (sockaddr*)&address, &address_len))
    return false;
  std::atomic<bool> reset{false}, connected{false}, finish{false};
  std::thread server([&] {
    int original = accept(listener, nullptr, nullptr);
    if (original < 0) std::abort();
    while (!reset) std::this_thread::yield();
    linger rst{1, 0};
    setsockopt(original, SOL_SOCKET, SO_LINGER, &rst, sizeof rst);
    close(original);
    int replacement = accept(listener, nullptr, nullptr);
    if (replacement < 0) std::abort();
    connected = true;
    char frame[8];
    int n = recv(replacement, frame, 8, MSG_WAITALL);
    if (n == 8) send(replacement, frame, 8, MSG_NOSIGNAL);
    while (!finish) std::this_thread::yield();
    close(replacement);
  });
  EpollClient client;
  if (!client.start()) std::abort();
  auto old_key = client.connect_to_server("127.0.0.1", ntohs(address.sin_port));
  if (old_key.empty()) std::abort();
  hold_stale_event = true;
  reset = true;
  while (!stale_event_ready) std::this_thread::yield();
  bool retired = !client.send_meta(old_key, "original");
  auto new_key = client.connect_to_server("127.0.0.1", ntohs(address.sin_port));
  if (new_key.empty()) std::abort();
  while (!connected) std::this_thread::yield();
  std::atomic<bool> reply{false};
  bool sent = client.send_meta(
      new_key, "live", [&](std::string const& x) { reply = x == "live"; });
  release_stale_event = true;
  auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
  while (!reply && client.get_connection_count() != 0 &&
         std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  size_t count = client.get_connection_count();
  finish = true;
  client.stop();
  server.join();
  close(listener);
  printf(
      "pending_real_hup=%d retired=%d new_send_accepted=%d live_response=%d "
      "active_connections=%zu\n",
      int(stale_event_ready.load()), retired, sent, int(reply.load()), count);
  hold_stale_event = false;
  return retired && sent && reply && count == 1;
}

// A listener on all addresses, so 127.0.0.x give distinct connection keys.
// stall() fills its accept queue without accepting: the kernel then drops new
// SYNs, so a connect to it can only end by its deadline.
struct Listener {
  int fd = -1;
  int port = -1;
  std::vector<int> queued;
  explicit Listener(int backlog) {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_ANY);
    socklen_t len = sizeof(address);
    fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0 || bind(fd, (sockaddr*)&address, len) || listen(fd, backlog) ||
        getsockname(fd, (sockaddr*)&address, &len))
      std::abort();
    port = ntohs(address.sin_port);
  }
  void stall() {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    for (;;) {
      int q = socket(AF_INET, SOCK_STREAM, 0);
      make_socket_non_blocking(q);
      connect(q, (sockaddr*)&address, sizeof(address));
      pollfd ready{q, POLLOUT, 0};
      if (poll(&ready, 1, 200) == 0) {
        close(q);
        return;
      }
      queued.push_back(q);
    }
  }
  ~Listener() {
    for (int q : queued) close(q);
    close(fd);
  }
};

static long long ms_since(Clock::time_point start) {
  return std::chrono::duration_cast<milliseconds>(Clock::now() - start).count();
}

static bool connect_stops_at_deadline() {
  Listener stalled(0);
  stalled.stall();
  EpollClient client;
  if (!client.start()) return false;
  auto start = Clock::now();
  auto key = client.connect_to_server("127.0.0.1", stalled.port, budget(100));
  long long elapsed = ms_since(start);
  client.stop();
  return key.empty() && elapsed < 1000;
}

// A signal ends poll() early with EINTR. Six signals 30 ms apart arrive during
// a 100 ms budget; if each poll got the whole budget again, the call would end
// 100 ms after the last signal, at 280 ms.
static bool deadline_holds_across_signals() {
  Listener stalled(0);
  stalled.stall();
  std::signal(SIGUSR1, [](int) {});
  EpollClient client;
  if (!client.start()) return false;
  pthread_t caller = pthread_self();
  std::atomic<bool> done{false};
  std::thread signals([&] {
    for (int i = 0; i < 6 && !done; ++i) {
      std::this_thread::sleep_for(milliseconds(30));
      if (!done) pthread_kill(caller, SIGUSR1);
    }
  });
  auto start = Clock::now();
  auto key = client.connect_to_server("127.0.0.1", stalled.port, budget(100));
  long long elapsed = ms_since(start);
  done = true;
  signals.join();
  client.stop();
  printf("signals: connected=%d elapsed_ms=%lld\n", !key.empty(), elapsed);
  return key.empty() && elapsed < 150;
}

// While one call waits up to 400 ms for a peer that does not answer, a call
// to a server that answers gets its connection within its own 20 ms budget.
// If the first call held conns_mtx_ while connecting, the second would wait
// for it and succeed only after about 400 ms.
static bool stalled_connect_does_not_delay_others() {
  Listener stalled(0), healthy(8);
  stalled.stall();
  EpollClient client;
  if (!client.start()) return false;
  std::atomic<bool> connecting{false};
  after_connect = [&] { connecting = true; };
  std::string stalled_key = "unset";
  std::thread slow([&] {
    stalled_key =
        client.connect_to_server("127.0.0.1", stalled.port, budget(400));
  });
  while (!connecting) std::this_thread::yield();
  auto start = Clock::now();
  auto key = client.connect_to_server("127.0.0.1", healthy.port, budget(20));
  long long elapsed = ms_since(start);
  slow.join();
  client.stop();
  printf(
      "stalled peer: other_connected=%d other_ms=%lld stalled_connected=%d\n",
      !key.empty(), elapsed, !stalled_key.empty());
  return !key.empty() && elapsed < 20 && stalled_key.empty();
}

// The event loop runs response callbacks with conns_mtx_ held. A call that
// gets the lock only after its 20 ms deadline fails, both when the
// connection is already open and when the call has just connected.
static bool late_lock_fails_the_call() {
  Listener server(8);
  std::atomic<int> replies{0};
  std::atomic<bool> finish{false};
  std::thread peer([&] {
    int fd = accept(server.fd, nullptr, nullptr);
    char frame[8];
    for (int i = 1; i <= 2 && recv(fd, frame, 8, MSG_WAITALL) == 8; ++i) {
      while (replies < i && !finish) std::this_thread::yield();
      send(fd, frame, 8, MSG_NOSIGNAL);
    }
    while (!finish) std::this_thread::yield();
    close(fd);
  });
  EpollClient client;
  if (!client.start()) std::abort();
  auto open = client.connect_to_server("127.0.0.1", server.port);
  std::atomic<bool> in_callback{false};
  auto slow_reply = [&](std::string const&) {
    in_callback = true;
    std::this_thread::sleep_for(milliseconds(200));
  };
  auto reply_and_wait = [&](int n) {
    in_callback = false;
    replies = n;
    auto until = Clock::now() + milliseconds(1000);
    while (!in_callback && Clock::now() < until) std::this_thread::yield();
  };

  // The callback holds the lock before the call starts.
  client.send_meta(open, "slow", slow_reply);
  reply_and_wait(1);
  bool open_failed =
      client.connect_to_server("127.0.0.1", server.port, budget(20)).empty();

  // The callback takes the lock while the call is connecting.
  client.send_meta(open, "slow", slow_reply);
  after_connect = [&] { reply_and_wait(2); };
  bool new_failed =
      client.connect_to_server("127.0.0.2", server.port, budget(20)).empty();

  finish = true;
  client.stop();
  peer.join();
  printf("late lock: open_connection_failed=%d new_connection_failed=%d\n",
         open_failed, new_failed);
  return !open.empty() && open_failed && new_failed;
}

// stop() can run while a call is connecting. The call must not add its socket
// to the closed epoll instance, even when a new instance took its fd number.
// stop() can take up to the event loop's 1 s epoll_wait timeout, so the call
// gets a budget that outlasts it.
static bool stop_during_connect_adds_nothing() {
  Listener server(8);
  EpollClient client;
  if (!client.start()) return false;
  int reused = -1;
  after_connect = [&] {
    client.stop();
    reused = epoll_create1(0);
  };
  auto key = client.connect_to_server("127.0.0.1", server.port, budget(5000));
  size_t count = client.get_connection_count();
  close(reused);
  printf("stop during connect: connected=%d connections=%zu\n", !key.empty(),
         count);
  return key.empty() && count == 0;
}

// Two calls that connect to the same server at once keep one connection: the
// call that adds its connection second closes its own socket and returns the
// same key.
static bool concurrent_connects_keep_one() {
  Listener server(8);
  EpollClient client;
  if (!client.start()) return false;
  std::string second;
  after_connect = [&] {
    std::thread([&] {
      second = client.connect_to_server("127.0.0.1", server.port, budget(1000));
    }).join();
  };
  auto first = client.connect_to_server("127.0.0.1", server.port, budget(1000));
  int a = accept(server.fd, nullptr, nullptr);
  int b = accept(server.fd, nullptr, nullptr);
  pollfd peers[2] = {{a, POLLIN, 0}, {b, POLLIN, 0}};
  poll(peers, 2, 500);
  int closed = 0;
  for (auto& p : peers) {
    char c;
    if ((p.revents & POLLIN) && recv(p.fd, &c, 1, MSG_DONTWAIT) == 0) ++closed;
  }
  size_t count = client.get_connection_count();
  client.stop();
  close(a);
  close(b);
  printf("same server twice: same_key=%d connections=%zu closed_by_client=%d\n",
         !first.empty() && first == second, count, closed);
  return !first.empty() && first == second && count == 1 && closed == 1;
}

// A peer keeps a connection open and leaves its request unanswered.
// disconnect() destroys the request's callback without running it and leaves
// the shared connection to the same server open. The peer's response to the
// next unshared connection reaches that connection's callback; on one
// connection it would go to the unanswered request's callback, the oldest.
static bool disconnect_isolates_the_next_connection() {
  Listener server(8);
  std::atomic<bool> finish{false};
  std::thread peer([&] {
    char frame[8];
    int shared = accept(server.fd, nullptr, nullptr);
    int silent = accept(server.fd, nullptr, nullptr);
    if (recv(silent, frame, 8, MSG_WAITALL) != 8) std::abort();
    int answered = accept(server.fd, nullptr, nullptr);
    if (recv(answered, frame, 8, MSG_WAITALL) != 8) std::abort();
    send(silent, frame, 8, MSG_NOSIGNAL);  // late: the client has closed it
    send(answered, frame, 8, MSG_NOSIGNAL);
    while (!finish) std::this_thread::yield();
    for (int fd : {shared, silent, answered}) close(fd);
  });
  EpollClient client;
  if (!client.start()) std::abort();
  auto shared = client.connect_to_server("127.0.0.1", server.port);
  auto first = client.connect_unshared("127.0.0.1", server.port, budget(1000));
  auto owned = std::make_shared<int>(0);
  std::atomic<int> first_calls{0}, second_calls{0};
  bool sent = client.send_meta(
      first, "ping",
      [owned, &first_calls](std::string const&) { first_calls++; });
  client.disconnect(first);
  bool released = owned.use_count() == 1 && !client.send_meta(first, "ping");
  auto second = client.connect_unshared("127.0.0.1", server.port, budget(1000));
  sent = sent && client.send_meta(second, "ping",
                                  [&](std::string const&) { second_calls++; });
  auto start = Clock::now();
  while (second_calls == 0 && ms_since(start) < 2000) std::this_thread::yield();
  bool ok = sent && released && first_calls == 0 && second_calls == 1 &&
            !shared.empty() && !first.empty() && !second.empty() &&
            shared != first && first != second && shared != second &&
            client.connect_to_server("127.0.0.1", server.port) == shared &&
            client.get_connection_count() == 2;
  finish = true;
  peer.join();
  client.stop();
  return ok;
}

// send_meta() accepts 8 MiB while the peer is not reading, so most of it
// waits in the client. disconnect() frees the key at once, and the peer still
// reads every byte before the connection closes.
static bool disconnect_sends_accepted_bytes() {
  Listener server(8);
  std::string const payload(8 << 20, 'x');
  std::atomic<bool> read_now{false};
  size_t received = 0;
  std::thread peer([&] {
    int fd = accept(server.fd, nullptr, nullptr);
    while (!read_now) std::this_thread::yield();
    std::vector<char> buf(1 << 16);
    for (ssize_t n; (n = recv(fd, buf.data(), buf.size(), 0)) > 0;)
      received += n;
    close(fd);
  });
  EpollClient client;
  if (!client.start()) std::abort();
  auto key = client.connect_unshared("127.0.0.1", server.port, budget(1000));
  bool sent = client.send_meta(key, payload);
  client.disconnect(key);
  bool key_gone = !client.send_meta(key, "ping");
  read_now = true;
  peer.join();
  size_t open = client.get_connection_count();
  client.stop();
  return sent && key_gone && received == sizeof(uint32_t) + payload.size() &&
         open == 0;
}

static void on_timeout(int) {
  static char const message[] = "FAIL: epoll client teardown timed out\n";
  (void)!write(STDERR_FILENO, message, sizeof(message) - 1);
  _exit(1);
}

int main() {
  std::signal(SIGALRM, on_timeout);
  alarm(60);
  if (!preserves_reconnected_peer()) return 1;
  if (!connect_stops_at_deadline()) return 1;
  if (!deadline_holds_across_signals()) return 1;
  if (!stalled_connect_does_not_delay_others()) return 1;
  if (!late_lock_fails_the_call()) return 1;
  if (!stop_during_connect_adds_nothing()) return 1;
  if (!concurrent_connects_keep_one()) return 1;
  if (!disconnect_isolates_the_next_connection()) return 1;
  if (!disconnect_sends_accepted_bytes()) return 1;
  constexpr int kRounds = 40;
  constexpr int kConnections = 32;
  EpollClient client;
  for (int round = 0; round < kRounds; ++round) {
    int listener = socket(AF_INET, SOCK_STREAM, 0);
    if (listener < 0) return 1;
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_ANY);
    if (bind(listener, reinterpret_cast<sockaddr*>(&address), sizeof(address)) <
            0 ||
        listen(listener, kConnections) < 0)
      return 1;
    socklen_t len = sizeof(address);
    if (getsockname(listener, reinterpret_cast<sockaddr*>(&address), &len) < 0)
      return 1;
    int port = ntohs(address.sin_port);
    std::atomic<int> accepted{0};
    std::atomic<bool> release{false};
    std::thread server([&] {
      std::vector<int> peers;
      for (int i = 0; i < kConnections; ++i) {
        int fd = accept(listener, nullptr, nullptr);
        if (fd < 0) std::abort();
        peers.push_back(fd);
        accepted.fetch_add(1);
      }
      while (!release.load()) std::this_thread::yield();
      // Reset each peer to create HUP/ERR while the client is stopping.
      linger reset{1, 0};
      for (int fd : peers) {
        setsockopt(fd, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset));
        close(fd);
      }
    });

    if (!client.start()) std::abort();
    for (int i = 1; i <= kConnections; ++i) {
      // 127/8 addresses share the same loopback listener but produce distinct
      // connection keys in EpollClient.
      std::string ip = "127.0.0." + std::to_string(i);
      if (client.connect_to_server(ip, port).empty()) std::abort();
    }
    while (accepted.load() != kConnections) std::this_thread::yield();
    if (client.get_connection_count() != kConnections) std::abort();
    release.store(true);
    client.stop();
    server.join();
    close(listener);
    if (client.get_connection_count() != 0) std::abort();
  }
  alarm(0);
  std::printf("PASS: %d peer-reset/stop rounds with %d connections\n", kRounds,
              kConnections);
  return 0;
}
