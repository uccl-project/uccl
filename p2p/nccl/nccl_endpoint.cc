#include "nccl_endpoint.h"
#include "common.h"
#include "util/gpu_rt.h"
#include "util/net.h"
#include <arpa/inet.h>
#include <linux/tcp.h>
#include <netinet/in.h>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <thread>
#include <sys/socket.h>
#include <unistd.h>

namespace {
inline void serialize_nccl_fifo_item(NcclFifoItem const& item, char* buf) {
  static_assert(sizeof(NcclFifoItem) == 64, "NcclFifoItem must be 64 bytes");
  std::memcpy(buf + 0, &item.addr, sizeof(uint64_t));
  std::memcpy(buf + 8, &item.size, sizeof(uint32_t));
  std::memcpy(buf + 12, &item.rkey, sizeof(uint32_t));
  std::memcpy(buf + 16, &item.nmsgs, sizeof(uint32_t));
  std::memcpy(buf + 20, &item.rid, sizeof(uint32_t));
  std::memcpy(buf + 24, &item.idx, sizeof(uint64_t));
  std::memcpy(buf + 32, &item.engine_offset, sizeof(uint32_t));
  std::memcpy(buf + 36, &item.padding, sizeof(item.padding));
}
// Control-plane handshake constants.
constexpr uint32_t kMagic = 0x4e43434c;  // "NCCL"
// Version 2 acknowledges remote write completion; reject peers without it.
constexpr uint32_t kVersion = 2;

struct ClientHello {
  uint32_t magic;
  uint32_t version;
  int gpu_idx;
};

struct ServerHello {
  uint32_t magic;
  uint32_t version;
  int gpu_idx;
  ncclUniqueId uid_rank0;
  ncclUniqueId uid_rank1;
};

enum CtrlMsgType : uint8_t {
  kWriteReq = 1,
  kReadReq = 2,
  kNotification = 3,
  kWriteDone = 4
};

struct CtrlMsg {
  // type: kWriteReq => peer should recv into addr; kReadReq => peer should send
  // from addr. addr is the peer-local pointer from the FIFO descriptor.
  // type: kNotification => notification message follows
  // type: kWriteDone => addr is the cumulative completed write sequence.
  uint8_t type;
  uint8_t reserved[3];
  uint32_t size;
  uint64_t addr;
};
static_assert(sizeof(CtrlMsg) == 16, "CtrlMsg must be 16 bytes");

int get_env_int(char const* key, int def) {
  char const* v = std::getenv(key);
  if (!v || !*v) return def;
  char* end = nullptr;
  long parsed = std::strtol(v, &end, 10);
  if (end == v || parsed <= 0 || parsed > 65535) return def;
  return static_cast<int>(parsed);
}

// Record an event on record_stream and make wait_stream wait on it.
bool record_and_wait(gpuStream_t record_stream, gpuStream_t wait_stream) {
  gpuEvent_t evt = nullptr;
  if (gpuEventCreateWithFlags(&evt, gpuEventDisableTiming) != gpuSuccess) {
    return false;
  }
  if (gpuEventRecord(evt, record_stream) != gpuSuccess) {
    gpuEventDestroy(evt);
    return false;
  }
  if (gpuStreamWaitEvent(wait_stream, evt, 0) != gpuSuccess) {
    gpuEventDestroy(evt);
    return false;
  }
  gpuEventDestroy(evt);
  return true;
}

bool fence_default_stream(int device, gpuStream_t stream) {
#if defined(UCCL_P2P_USE_RCCL)
  // HIP does not guarantee legacy/PTDS semantics identical to CUDA.
  // Keep the RCCL path simple to avoid stream/event edge cases.
  if (!stream) return false;
  if (gpuSetDevice(device) != gpuSuccess) return false;
  return true;
#else
  if (!stream) return false;
  if (gpuSetDevice(device) != gpuSuccess) return false;

  // Fence both legacy and per-thread default streams.
  if (!record_and_wait(gpuStreamLegacy, stream)) return false;
  if (gpuStreamPerThread != gpuStreamLegacy) {
    if (!record_and_wait(gpuStreamPerThread, stream)) return false;
  }
  return true;
#endif
}

NcclConnID make_invalid_conn() {
  // Helper to return a consistent "invalid" connection.
  NcclConnID invalid{};
  invalid.context = nullptr;
  invalid.sock_fd = -1;
  invalid.peer_id = UINT64_MAX;
  invalid.dev = -1;
  return invalid;
}
}  // namespace

int get_numa_node_from_iface() {
  char if_names[MAX_IF_NAME_SIZE] = {};
  uccl::socketAddress if_addrs[1];
  int n = uccl::find_interfaces(if_names, if_addrs, MAX_IF_NAME_SIZE, 1);
  if (n <= 0) {
    return 0;
  }
  std::string ifname(if_names);
  std::string path = "/sys/class/net/" + ifname + "/device/numa_node";
  std::ifstream file(path);
  int numa_node = -1;
  if (!(file >> numa_node)) {
    return 0;
  }
  return numa_node < 0 ? 0 : numa_node;
}

struct NCCLEndpoint::Conn {
  // One NCCL control socket + two NCCL communicators (one per direction).
  int sock_fd = -1;
  int peer = -1;
  int remote_peer = -1;
  int local_gpu_idx = 0;
  ncclComm_t comm[2] = {nullptr, nullptr};
  gpuStream_t stream[2] = {nullptr, nullptr};
  std::atomic<bool> stop{false};
  // Serialize control messages (read/write requests).
  std::mutex ctrl_send_mu;
  uint64_t writes_submitted = 0;  // Protected by ctrl_send_mu.
  std::atomic<uint64_t> writes_completed{0};
  std::atomic<bool> control_closed{false};
  // Dedicated control-plane thread for this connection.
  std::thread ctrl_thread;
};

struct NCCLEndpoint::AsyncHandle {
  // Completion event for a single NCCL op.
  gpuEvent_t event = nullptr;
  // Writes also wait for the peer's receive event before reporting completion.
  Conn* conn = nullptr;
  uint64_t write_seq = 0;
};

NCCLEndpoint::NCCLEndpoint(int gpu_index, uint16_t port)
    : gpu_index_(gpu_index), listen_port_(0), listen_fd_(-1) {
  // Port selection priority: explicit port arg, then env overrides.
  uint16_t chosen_port = port;
  if (chosen_port == 0) {
    int env_port = get_env_int("UCCL_TCP_OOB_PORT", 0);
    if (env_port == 0) {
      env_port = get_env_int("UCCL_TCPX_OOB_PORT", 0);
    }
    chosen_port = static_cast<uint16_t>(env_port);
  }
  if (!setup_listener_(chosen_port)) {
    std::cerr << "[nccl] failed to set up listen socket" << std::endl;
  }
}

NCCLEndpoint::~NCCLEndpoint() {
  {
    std::lock_guard<std::mutex> lock(conn_mu_);
    // Stop control threads and release NCCL/CUDA resources.
    for (auto& kv : conn_map_) {
      cleanup_conn_(*kv.second);
    }
    conn_map_.clear();
  }
  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
}

bool NCCLEndpoint::setup_listener_(uint16_t port) {
  // Create the NCCL control-plane listen socket.
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return false;

  int opt = 1;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
  setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &opt, sizeof(opt));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = INADDR_ANY;
  addr.sin_port = htons(port);

  if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::cerr << "[nccl] bind failed: " << strerror(errno) << " port=" << port
              << std::endl;
    ::close(fd);
    return false;
  }
  if (listen(fd, 64) < 0) {
    std::cerr << "[nccl] listen failed: " << strerror(errno) << std::endl;
    ::close(fd);
    return false;
  }

  if (port == 0) {
    // Resolve ephemeral port chosen by the OS.
    sockaddr_in bound{};
    socklen_t len = sizeof(bound);
    if (getsockname(fd, reinterpret_cast<sockaddr*>(&bound), &len) == 0) {
      listen_port_ = ntohs(bound.sin_port);
    }
  } else {
    listen_port_ = port;
  }
  listen_fd_ = fd;
  return true;
}

bool NCCLEndpoint::send_all_(int fd, void const* buf, size_t len) const {
  // Blocking send helper used by the control-plane.
  char const* p = static_cast<char const*>(buf);
  size_t sent = 0;
  while (sent < len) {
    ssize_t rc = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
    if (rc <= 0) return false;
    sent += static_cast<size_t>(rc);
  }
  return true;
}

bool NCCLEndpoint::recv_all_(int fd, void* buf, size_t len) const {
  // Blocking recv helper used by the control-plane.
  char* p = static_cast<char*>(buf);
  size_t recvd = 0;
  while (recvd < len) {
    ssize_t rc = ::recv(fd, p + recvd, len - recvd, 0);
    if (rc < 0) {
      if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
        continue;
      }
      return false;
    }
    if (rc == 0) {
      return false;
    }
    recvd += static_cast<size_t>(rc);
  }
  return true;
}

bool NCCLEndpoint::init_comm_(Conn& conn, ncclUniqueId const& uid,
                              int comm_index) {
  // comm_index selects which NCCL communicator (0 or 1) to init.
  if (comm_index < 0 || comm_index > 1) return false;
  if (gpuSetDevice(conn.local_gpu_idx) != gpuSuccess) return false;
  ncclResult_t rc = ncclCommInitRank(&conn.comm[comm_index], 2, uid, conn.peer);
  if (rc != ncclSuccess) {
    std::cerr << "[nccl] ncclCommInitPeer failed: " << ncclGetErrorString(rc)
              << std::endl;
    return false;
  }
  if (gpuStreamCreateWithFlags(&conn.stream[comm_index],
                               gpuStreamNonBlocking) != gpuSuccess) {
    ncclCommDestroy(conn.comm[comm_index]);
    conn.comm[comm_index] = nullptr;
    return false;
  }
  return true;
}

bool NCCLEndpoint::init_comms_(Conn& conn, ncclUniqueId const& uid_rank0,
                               ncclUniqueId const& uid_rank1) {
  // NCCL works reliably with the single-communicator send/recv pattern used by
  // nccl-tests' sendrecv_perf. Reusing one communicator/stream for both
  // directions avoids the extra proxy connect path that fails during NCCL
  // initialization when we create a second communicator for the same peer.
  (void)uid_rank1;
  if (!init_comm_(conn, uid_rank0, 0)) return false;
  return true;
}

void NCCLEndpoint::control_loop_(Conn* conn) {
  if (!conn) return;
  uint64_t writes_received = 0;
  // Control thread: handle one-sided read/write requests and notifications from
  // the peer.
  while (!conn->stop.load(std::memory_order_acquire)) {
    CtrlMsg msg{};
    if (!recv_all_(conn->sock_fd, &msg, sizeof(msg))) {
      break;
    }
    if (conn->stop.load(std::memory_order_acquire)) break;

    if (msg.type == kWriteDone) {
      conn->writes_completed.store(msg.addr, std::memory_order_release);
      continue;
    }

    // Handle notification messages
    if (msg.type == kNotification) {
      if (msg.size > NOTIFY_MSG_MAX_FRAME_BYTES) {
        std::cerr << "[nccl] notification frame too large (" << msg.size
                  << " bytes), closing control connection" << std::endl;
        break;
      }
      std::string payload(msg.size, '\0');
      if (!recv_all_(conn->sock_fd, payload.data(), payload.size())) {
        std::cerr << "[nccl] failed to receive notification payload"
                  << std::endl;
        break;
      }
      ::NotifyMsg notification;
      if (!deserialize_notify_msg(payload, notification)) {
        std::cerr << "[nccl] malformed notification payload (" << msg.size
                  << " bytes)" << std::endl;
        break;
      }
      {
        std::lock_guard<std::mutex> lock(::notify_mutex);
        ::notify_list.push_back(std::move(notification));
      }
      continue;
    }

    size_t size = static_cast<size_t>(msg.size);
    if (size == 0) continue;

    NcclRequest ureq{};
    int comm_index = comm_index_for_recv_(*conn);
    bool ok = false;
    switch (msg.type) {
      case kWriteReq:
        ok = recv_internal_(*conn, reinterpret_cast<void*>(msg.addr), size,
                            comm_index, &ureq);
        break;
      case kReadReq:
        ok = send_internal_(*conn, reinterpret_cast<void*>(msg.addr), size,
                            comm_index, &ureq);
        break;
      default:
        break;
    }
    if (!ok) {
      std::cerr << "[nccl] failed to handle ctrl msg type: "
                << static_cast<int>(msg.type) << std::endl;
      break;
    }

    // Block until the NCCL op completes before processing the next request.
    while (!uccl_poll_ureq_once(&ureq)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (ureq.failed) break;
    if (msg.type == kWriteReq) {
      CtrlMsg done{};
      done.type = kWriteDone;
      done.addr = ++writes_received;
      std::lock_guard<std::mutex> lock(conn->ctrl_send_mu);
      if (!send_all_(conn->sock_fd, &done, sizeof(done))) break;
    }
  }
  // No more write acknowledgments can arrive after the receive loop exits.
  conn->control_closed.store(true, std::memory_order_release);
  // Let the peer retire writes whose receive event failed without an ACK.
  ::shutdown(conn->sock_fd, SHUT_WR);
}

int NCCLEndpoint::comm_index_for_send_(Conn const& conn) const {
  // Use a single communicator for both directions.
  (void)conn;
  return 0;
}

int NCCLEndpoint::comm_index_for_recv_(Conn const& conn) const {
  // Use a single communicator for both directions.
  (void)conn;
  return 0;
}

bool NCCLEndpoint::send_internal_(Conn& conn, void const* data, size_t size,
                                  int comm_index, NcclRequest* ureq) {
  return transfer_internal_(conn, const_cast<void*>(data), size, comm_index,
                            ureq, true);
}

bool NCCLEndpoint::recv_internal_(Conn& conn, void* data, size_t size,
                                  int comm_index, NcclRequest* ureq) {
  return transfer_internal_(conn, data, size, comm_index, ureq, false);
}

bool NCCLEndpoint::transfer_internal_(Conn& conn, void* data, size_t size,
                                      int comm_index, NcclRequest* ureq,
                                      bool send) {
  if (!ureq) return false;
  if (size == 0) {
    ureq->context = nullptr;
    ureq->engine_idx = 0;
    return true;
  }
  if (!data || comm_index < 0 || comm_index > 1) return false;
  auto stream = conn.stream[comm_index];
  if (!conn.comm[comm_index] || !stream) return false;
  if (!fence_default_stream(conn.local_gpu_idx, stream)) return false;

  gpuPointerAttribute_t attributes{};
  auto error = gpuPointerGetAttributes(&attributes, data);
  bool device =
      error == gpuSuccess && (gpuMemTypeOf(attributes) == gpuMemoryTypeDevice ||
                              gpuMemTypeOf(attributes) == gpuMemoryTypeManaged);
  if (error != gpuSuccess) {
    if (error != gpuErrorInvalidValue) return false;
    // Some runtimes return invalid-value for ordinary malloc memory.
    (void)gpuGetLastError();
  }

  // NCCL kernels cannot access arbitrary host allocations on discrete GPUs.
  // Stream-ordered allocation avoids a device-wide synchronization while a
  // different NCCL operation may still be waiting for its peer.
  void* buffer = data;
  if (!device && gpuMallocAsync(&buffer, size, stream) != gpuSuccess)
    return false;
  auto release = [stream, device](void* ptr) {
    if (!device) gpuFreeAsync(ptr, stream);
  };
  std::unique_ptr<void, decltype(release)> staging(buffer, release);
  if (!device && send &&
      gpuMemcpyAsync(buffer, data, size, gpuMemcpyHostToDevice, stream) !=
          gpuSuccess)
    return false;

  ncclResult_t rc = send ? ncclSend(buffer, size, ncclChar, conn.remote_peer,
                                    conn.comm[comm_index], stream)
                         : ncclRecv(buffer, size, ncclChar, conn.remote_peer,
                                    conn.comm[comm_index], stream);
  if (rc != ncclSuccess) {
    std::cerr << "[nccl] " << (send ? "ncclSend" : "ncclRecv")
              << " failed: " << ncclGetErrorString(rc) << std::endl;
    return false;
  }
  if (!device && !send &&
      gpuMemcpyAsync(data, buffer, size, gpuMemcpyDeviceToHost, stream) !=
          gpuSuccess)
    return false;
  staging.reset();

  gpuEvent_t evt = nullptr;
  if (gpuEventCreateWithFlags(&evt, gpuEventDisableTiming) != gpuSuccess)
    return false;
  if (gpuEventRecord(evt, stream) != gpuSuccess) {
    gpuEventDestroy(evt);
    return false;
  }
  // Receive completion and remote write ACKs include the copy back to host.
  auto* handle = new AsyncHandle();
  handle->event = evt;
  ureq->context = handle;
  ureq->engine_idx = comm_index;
  return true;
}

void NCCLEndpoint::cleanup_conn_(Conn& conn) {
  // Stop control thread, then destroy streams/comms and close the socket.
  conn.stop.store(true, std::memory_order_release);
  if (conn.sock_fd >= 0) {
    ::shutdown(conn.sock_fd, SHUT_RDWR);
  }
  if (conn.ctrl_thread.joinable()) {
    conn.ctrl_thread.join();
  }
  if (conn.local_gpu_idx >= 0) gpuSetDevice(conn.local_gpu_idx);
  for (int i = 0; i < 2; ++i) {
    if (conn.stream[i]) {
      gpuStreamDestroy(conn.stream[i]);
      conn.stream[i] = nullptr;
    }
  }
  for (int i = 0; i < 2; ++i) {
    if (conn.comm[i]) {
      ncclCommDestroy(conn.comm[i]);
      conn.comm[i] = nullptr;
    }
  }
  if (conn.sock_fd >= 0) {
    ::close(conn.sock_fd);
    conn.sock_fd = -1;
  }
}

NcclConnID NCCLEndpoint::uccl_connect(int dev, int local_gpuidx, int remote_dev,
                                      int remote_gpuidx, std::string remote_ip,
                                      uint16_t remote_port) {
  // remote_dev/gpuidx are unused for NCCL but part of the common API.
  (void)remote_dev;
  (void)remote_gpuidx;
  int local_idx = local_gpuidx >= 0 ? local_gpuidx : gpu_index_;
  if (local_gpuidx >= 0) gpu_index_ = local_gpuidx;

  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return make_invalid_conn();

  // Control requests and completion ACKs must not wait for Nagle's buffering.
  int nodelay = 1;
  if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay)) < 0) {
    ::close(fd);
    return make_invalid_conn();
  }

  struct timeval tv;
  tv.tv_sec = 1;
  tv.tv_usec = 0;
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(remote_port);
  if (inet_pton(AF_INET, remote_ip.c_str(), &addr.sin_addr) <= 0) {
    ::close(fd);
    return make_invalid_conn();
  }
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(fd);
    return make_invalid_conn();
  }

  // Handshake: send client hello and receive two NCCL unique IDs.
  ClientHello ch{.magic = kMagic, .version = kVersion, .gpu_idx = local_idx};
  if (!send_all_(fd, &ch, sizeof(ch))) {
    ::close(fd);
    return make_invalid_conn();
  }

  ServerHello sh{};
  if (!recv_all_(fd, &sh, sizeof(sh))) {
    ::close(fd);
    return make_invalid_conn();
  }
  if (sh.magic != kMagic || sh.version != kVersion) {
    std::cerr << "[nccl] incompatible control protocol version " << sh.version
              << " (expected " << kVersion << ")" << std::endl;
    ::close(fd);
    return make_invalid_conn();
  }

  // Build connection state and initialize NCCL communicators.
  auto conn = std::make_unique<Conn>();
  conn->sock_fd = fd;
  conn->peer = 1;
  conn->remote_peer = 0;
  conn->local_gpu_idx = local_idx;

  if (!init_comms_(*conn, sh.uid_rank0, sh.uid_rank1)) {
    cleanup_conn_(*conn);
    return make_invalid_conn();
  }

  uint64_t peer_id = next_peer_id_.fetch_add(1);
  Conn* conn_ptr = conn.get();
  {
    std::lock_guard<std::mutex> lock(conn_mu_);
    conn_map_.emplace(peer_id, std::move(conn));
  }
  conn_ptr->ctrl_thread =
      std::thread(&NCCLEndpoint::control_loop_, this, conn_ptr);

  NcclConnID conn_id{};
  conn_id.context = conn_ptr;
  conn_id.sock_fd = conn_ptr->sock_fd;
  conn_id.peer_id = peer_id;
  conn_id.dev = dev;
  return conn_id;
}

NcclConnID NCCLEndpoint::uccl_accept(int dev, int listen_fd, int local_gpuidx,
                                     std::string& remote_ip, int* remote_dev,
                                     int* remote_gpuidx) {
  int local_idx = local_gpuidx >= 0 ? local_gpuidx : gpu_index_;
  if (local_gpuidx >= 0) gpu_index_ = local_gpuidx;
  int fd = listen_fd >= 0 ? listen_fd : listen_fd_;
  if (fd < 0) return make_invalid_conn();

  int flags = fcntl(fd, F_GETFL, 0);
  fcntl(fd, F_SETFL, flags | O_NONBLOCK);

  sockaddr_in cli_addr{};
  socklen_t len = sizeof(cli_addr);
  int conn_fd = -1;

  while (conn_fd < 0 && !stop_accept_.load(std::memory_order_acquire)) {
    conn_fd = ::accept(fd, reinterpret_cast<sockaddr*>(&cli_addr), &len);
    if (conn_fd < 0) {
      if (errno == EAGAIN || errno == EWOULDBLOCK) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        continue;
      }
      return make_invalid_conn();
    }
  }

  fcntl(fd, F_SETFL, flags);

  if (stop_accept_.load(std::memory_order_acquire)) {
    if (conn_fd >= 0) ::close(conn_fd);
    return make_invalid_conn();
  }

  int nodelay = 1;
  if (setsockopt(conn_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay)) <
      0) {
    ::close(conn_fd);
    return make_invalid_conn();
  }

  struct timeval tv;
  tv.tv_sec = 1;
  tv.tv_usec = 0;
  setsockopt(conn_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

  char ip_buf[INET_ADDRSTRLEN] = {};
  if (!inet_ntop(AF_INET, &cli_addr.sin_addr, ip_buf, sizeof(ip_buf))) {
    ::close(conn_fd);
    return make_invalid_conn();
  }
  remote_ip = std::string(ip_buf);

  // Receive client hello.
  ClientHello ch{};
  if (!recv_all_(conn_fd, &ch, sizeof(ch))) {
    ::close(conn_fd);
    return make_invalid_conn();
  }
  if (ch.magic != kMagic || ch.version != kVersion) {
    std::cerr << "[nccl] incompatible control protocol version " << ch.version
              << " (expected " << kVersion << ")" << std::endl;
    ::close(conn_fd);
    return make_invalid_conn();
  }
  if (remote_dev) *remote_dev = 0;
  if (remote_gpuidx) *remote_gpuidx = ch.gpu_idx;

  // Generate two NCCL unique IDs, one per direction.
  ncclUniqueId uid_rank0;
  ncclUniqueId uid_rank1;
  if (ncclGetUniqueId(&uid_rank0) != ncclSuccess) {
    ::close(conn_fd);
    return make_invalid_conn();
  }
  if (ncclGetUniqueId(&uid_rank1) != ncclSuccess) {
    ::close(conn_fd);
    return make_invalid_conn();
  }

  ServerHello sh{};
  sh.magic = kMagic;
  sh.version = kVersion;
  sh.gpu_idx = local_idx;
  sh.uid_rank0 = uid_rank0;
  sh.uid_rank1 = uid_rank1;
  if (!send_all_(conn_fd, &sh, sizeof(sh))) {
    ::close(conn_fd);
    return make_invalid_conn();
  }

  // Build connection state and initialize NCCL communicators.
  auto conn = std::make_unique<Conn>();
  conn->sock_fd = conn_fd;
  conn->peer = 0;
  conn->remote_peer = 1;
  conn->local_gpu_idx = local_idx;

  if (!init_comms_(*conn, uid_rank0, uid_rank1)) {
    cleanup_conn_(*conn);
    return make_invalid_conn();
  }

  uint64_t peer_id = next_peer_id_.fetch_add(1);
  Conn* conn_ptr = conn.get();
  {
    std::lock_guard<std::mutex> lock(conn_mu_);
    conn_map_.emplace(peer_id, std::move(conn));
  }
  conn_ptr->ctrl_thread =
      std::thread(&NCCLEndpoint::control_loop_, this, conn_ptr);

  NcclConnID conn_id{};
  conn_id.context = conn_ptr;
  conn_id.sock_fd = conn_ptr->sock_fd;
  conn_id.peer_id = peer_id;
  conn_id.dev = dev;
  return conn_id;
}

int NCCLEndpoint::uccl_regmr(NcclFlow* flow, void* data, size_t len, int type,
                             NcclMhandle** mhandle) {
  // NCCL path does not register memory; keep for API compatibility.
  (void)flow;
  (void)data;
  (void)len;
  (void)type;
  if (mhandle) *mhandle = nullptr;
  return 0;
}

int NCCLEndpoint::uccl_regmr(void* data, size_t len, NcclMRArray& mr_array) {
  // No-op for NCCL.
  (void)data;
  (void)len;
  (void)mr_array;
  return 0;
}

int NCCLEndpoint::uccl_regmr(int dev, void* data, size_t len, int type,
                             NcclMhandle** mhandle) {
  // No-op for NCCL.
  (void)dev;
  (void)data;
  (void)len;
  (void)type;
  if (mhandle) *mhandle = nullptr;
  return 0;
}

void NCCLEndpoint::uccl_deregmr(NcclMhandle* mhandle) {
  // No-op for NCCL.
  (void)mhandle;
}

void NCCLEndpoint::uccl_deregmr(NcclMRArray const& mr_array) { (void)mr_array; }

int NCCLEndpoint::uccl_read_async(NcclFlow* flow, NcclMhandle* mh, void* dst,
                                  size_t size, NcclFifoItem const& slot_item,
                                  NcclRequest* ureq) {
  // One-sided read: tell the peer to send, then post a local recv.
  (void)mh;
  if (!flow || !ureq) return -1;
  if (size == 0) {
    ureq->context = nullptr;
    ureq->engine_idx = 0;
    return 0;
  }
  Conn* conn = reinterpret_cast<Conn*>(flow);
  size_t xfer_size = size;
  if (slot_item.size > 0 && slot_item.size < xfer_size) {
    xfer_size = slot_item.size;
  }

  CtrlMsg msg{};
  msg.type = kReadReq;
  msg.size = static_cast<uint32_t>(xfer_size);
  msg.addr = slot_item.addr;
  // Keep control-message order consistent with the NCCL operations.
  std::lock_guard<std::mutex> lock(conn->ctrl_send_mu);
  if (conn->control_closed.load(std::memory_order_acquire) ||
      !send_all_(conn->sock_fd, &msg, sizeof(msg))) {
    uccl_saw_cqe_error = true;
    return -ENOTCONN;
  }

  int comm_index = comm_index_for_send_(*conn);
  return recv_internal_(*conn, dst, xfer_size, comm_index, ureq) ? 0 : -1;
}

int NCCLEndpoint::uccl_write_async(NcclFlow* flow, NcclMhandle* mh, void* src,
                                   size_t size, NcclFifoItem const& slot_item,
                                   NcclRequest* ureq) {
  // One-sided write: tell the peer to recv, then post a local send.
  (void)mh;
  if (!flow || !ureq) return -1;
  if (size == 0) {
    ureq->context = nullptr;
    ureq->engine_idx = 0;
    return 0;
  }
  Conn* conn = reinterpret_cast<Conn*>(flow);
  size_t xfer_size = size;
  if (slot_item.size > 0 && slot_item.size < xfer_size) {
    xfer_size = slot_item.size;
  }

  CtrlMsg msg{};
  msg.type = kWriteReq;
  msg.size = static_cast<uint32_t>(xfer_size);
  msg.addr = slot_item.addr;
  std::lock_guard<std::mutex> lock(conn->ctrl_send_mu);
  if (conn->control_closed.load(std::memory_order_acquire) ||
      !send_all_(conn->sock_fd, &msg, sizeof(msg))) {
    uccl_saw_cqe_error = true;
    return -ENOTCONN;
  }

  int comm_index = comm_index_for_send_(*conn);
  if (!send_internal_(*conn, src, xfer_size, comm_index, ureq)) return -1;
  auto* handle = static_cast<AsyncHandle*>(ureq->context);
  handle->conn = conn;
  handle->write_seq = ++conn->writes_submitted;
  return 0;
}

bool NCCLEndpoint::uccl_poll_ureq_once(NcclRequest* ureq) {
  if (!ureq) return true;
  auto* handle = reinterpret_cast<AsyncHandle*>(ureq->context);
  if (!handle) return true;
  // Poll CUDA event for completion.
  gpuError_t rc = gpuEventQuery(handle->event);
  if (rc == gpuErrorNotReady) return false;
  if (rc != gpuSuccess) {
    std::cerr << "[nccl] gpuEventQuery failed: " << gpuGetErrorString(rc)
              << std::endl;
    ureq->failed = true;
  } else if (auto* conn = handle->conn) {
    // Read closure first so the final ACK is visible even if it arrived
    // just before EOF. The local event still guards the source buffer.
    bool closed = conn->control_closed.load(std::memory_order_acquire);
    if (conn->writes_completed.load(std::memory_order_acquire) <
        handle->write_seq) {
      if (!closed) return false;
      ureq->failed = true;
    }
  }
  gpuEventDestroy(handle->event);
  delete handle;
  ureq->context = nullptr;
  return true;
}

int NCCLEndpoint::prepare_fifo_metadata(NcclFlow* flow, NcclMhandle** mhandle,
                                        void const* data, size_t size,
                                        char* out_buf) {
  // Encode addr/size into NcclFifoItem and serialize.
  (void)flow;
  (void)mhandle;
  NcclFifoItem item{};
  item.addr = reinterpret_cast<uint64_t>(data);
  item.size = static_cast<uint32_t>(size);
  std::memset(item.padding, 0, sizeof(item.padding));
  serialize_nccl_fifo_item(item, out_buf);
  return 0;
}

int NCCLEndpoint::get_sock_fd(uint64_t peer_id) {
  std::lock_guard<std::mutex> lock(conn_mu_);
  auto it = conn_map_.find(peer_id);
  if (it == conn_map_.end()) {
    return -1;
  }
  return it->second->sock_fd;
}

int NCCLEndpoint::send_notification(uint64_t peer_id,
                                    ::NotifyMsg const& notification) {
  std::lock_guard<std::mutex> lock(conn_mu_);
  auto it = conn_map_.find(peer_id);
  if (it == conn_map_.end()) {
    return -1;
  }
  Conn* conn = it->second.get();

  // Send notification header followed by the serialized payload; the header
  // carries the payload size so the receiver can size its read exactly. The
  // frame cap is enforced upstream in uccl_engine_send_notif, the sole caller
  // path, so the u32 narrowing below cannot truncate.
  std::string payload = serialize_notify_msg(notification);
  CtrlMsg msg{};
  msg.type = kNotification;
  msg.size = static_cast<uint32_t>(payload.size());
  msg.addr = 0;

  {
    std::lock_guard<std::mutex> send_lock(conn->ctrl_send_mu);
    if (conn->control_closed.load(std::memory_order_acquire) ||
        !send_all_(conn->sock_fd, &msg, sizeof(msg))) {
      return -1;
    }
    if (!send_all_(conn->sock_fd, payload.data(), payload.size())) {
      return -1;
    }
  }
  return 0;
}
