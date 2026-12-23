// Header file containing epoll-based client implementation with connection
// reuse

#pragma once

#include "common.h"  // reuse serialization, MetaInfo, helper functions

// ---------------------------
// Client connection state
// ---------------------------
struct ClientConnection {
  int fd = -1;
  uint64_t event_id = 0;
  std::string server_ip;
  int server_port = 0;
  bool connected = false;
  std::vector<char> in_buf;   // accumulate incoming bytes
  std::vector<char> out_buf;  // pending bytes to send
  uint32_t expected_len = 0;  // 0 means expecting header (len)
  std::queue<std::function<void(std::string const&)>> response_callbacks;
  std::chrono::steady_clock::time_point last_activity;
};

// ---------------------------
// Epoll-based client class with connection reuse
// ---------------------------
class EpollClient {
 public:
  using ResponseCallback = std::function<void(std::string const&)>;

  EpollClient(int max_events = 1024);

  ~EpollClient();

  bool start();

  void stop();

  // Get or create a connection to server
  // Returns connection key (server_ip:port), or "" if the call cannot return
  // one before deadline (the default waits as long as a blocking connect).
  // conns_mtx_ is not held while connecting.
  std::string connect_to_server(
      std::string const& server_ip, int server_port,
      std::chrono::steady_clock::time_point deadline =
          std::chrono::steady_clock::time_point::max());

  // Opens a connection of the caller's own: no other call gets its key, and it
  // stays open until disconnect(). Fails as connect_to_server does.
  std::string connect_unshared(
      std::string const& server_ip, int server_port,
      std::chrono::steady_clock::time_point deadline =
          std::chrono::steady_clock::time_point::max());

  // Destroys the callbacks whose response has not arrived; none of them runs
  // after this returns. conn_key is gone at once, and the connection closes
  // when the bytes send_meta() accepted are sent.
  void disconnect(std::string const& conn_key);

  // Send serialized payload to server with callback for response
  bool send_meta(std::string const& conn_key, std::string const& payload,
                 ResponseCallback callback = nullptr);

  // Get number of active connections
  size_t get_connection_count() const;

 private:
  void event_loop();

  // Called with conns_mtx_ held.
  void handle_read(std::string const& conn_key);

  void parse_responses(ClientConnection& conn);

  void handle_write(std::string const& conn_key);

  void close_connection(std::string const& conn_key);

  std::string open_connection(std::string const& server_ip, int server_port,
                              std::chrono::steady_clock::time_point deadline,
                              bool reuse);

 private:
  int max_events_;
  int epoll_fd_ = -1;
  std::thread worker_thread_;
  std::atomic<bool> running_;
  mutable std::mutex conns_mtx_;
  std::map<std::string, ClientConnection> conns_;
  uint64_t next_event_id_ = 0;
  std::unordered_map<uint64_t, decltype(conns_)::iterator> events_;
};
