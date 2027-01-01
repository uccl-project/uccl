#include "uccl_engine.h"
#include "endpoint_wrapper.h"
#include "engine.h"
#include "epoll_client.h"
#include "transport_type.h"
#include "util/debug.h"
#include "util/gpu_rt.h"
#include "util/util.h"
#include <arpa/inet.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdbool>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>

using Endpoint = ::Endpoint;

static_assert(sizeof(gpuIpcMemHandle_t) + sizeof(uintptr_t) + sizeof(size_t) +
                      sizeof(int) <=
                  IPC_INFO_SIZE,
              "Device IPC handle does not fit the existing C API wire format");

struct uccl_engine {
  std::unique_ptr<Endpoint> endpoint;
  std::mutex registration_mu;
  std::thread local_accept_thread;
  std::atomic<bool> local_accept_started{false};
  // Standalone OOB client for cross-process local notifications when the
  // transport endpoint does not provide one (e.g. NCCL build).
  std::shared_ptr<EpollClient> local_oob_client;
};

struct uccl_conn {
  uint64_t conn_id;
  uccl_engine* engine;
  int sock_fd;               // Keep for backward compatibility
  std::string oob_conn_key;  // For epoll-based notifications
  std::thread* listener_thread;
  bool listener_running;
  std::mutex listener_mutex;
  bool is_local = false;  // True for intra-node (IPC) connections
  NotificationInbox::Receiver local_receiver;
  bool same_process = false;  // True for same-process local transfers
};

typedef struct {
  FifoItem fifo_item;
  bool is_valid;
} fifo_item_t;

typedef struct {
  uccl_engine_t* owner;
  uint64_t mr_id;
  size_t size;
  IpcTransferInfo ipc_info = {};  // Pre-computed IPC handle for GPU buffers
  bool has_ipc = false;           // True if IPC handle is valid (GPU memory)
} mem_reg_entry_t;

// Scalar same-process transfers can target a peer engine's registration.
// Keep one entry per live (engine, mr_id), even for identical base addresses.
static std::mutex mem_reg_mu;
static std::unordered_multimap<uintptr_t, mem_reg_entry_t> mem_reg_info;

static bool get_ipc_info_for_addr(uccl_conn_t const* conn, uintptr_t addr,
                                  size_t size, IpcTransferInfo& out_info) {
  std::lock_guard<std::mutex> lock(mem_reg_mu);
  for (auto const& [base, entry] : mem_reg_info) {
    if (!conn->same_process && entry.owner != conn->engine) continue;
    if (!entry.has_ipc || addr < base || addr - base >= entry.size ||
        size > entry.size - (addr - base))
      continue;
    out_info = entry.ipc_info;
    out_info.offset += addr - base;
    out_info.size = size;
    return true;
  }
  return false;
}

// Deserialize IpcTransferInfo from an opaque buffer.
static void deserialize_ipc_info(char const* buf, IpcTransferInfo& info,
                                 FifoItem const* direct = nullptr) {
  memset(&info, 0, sizeof(info));
  size_t off = 0;
  memcpy(&info.handle, buf + off, sizeof(info.handle));
  off += sizeof(info.handle);
  memcpy(&info.offset, buf + off, sizeof(info.offset));
  off += sizeof(info.offset);
  memcpy(&info.size, buf + off, sizeof(info.size));
  off += sizeof(info.size);
  memcpy(&info.gpu_idx, buf + off, sizeof(info.gpu_idx));
  if (direct) {
    info.direct_addr = direct->addr;
    // NIXL sends a zeroed descriptor for DRAM and for unexported GPU memory.
    if (info.size == 0 || info.gpu_idx < 0) {
      info.gpu_idx = uccl::get_dev_idx(reinterpret_cast<void*>(direct->addr));
    }
    info.size = direct->size;
  }
}

// Check UCCL_P2P_DISABLE_IPC=1 to force all transfers through the network
// transport (RDMA or NCCL) even for intra-node peers.  Useful for CI testing.
static bool ipc_disabled() {
  static bool disabled = [] {
    char const* val = std::getenv("UCCL_P2P_DISABLE_IPC");
    bool dis = val && std::string(val) == "1";
    if (dis)
      std::cerr << "UCCL P2P: IPC disabled, all transfers will use "
                   "network transport"
                << std::endl;
    return dis;
  }();
  return disabled;
}

uccl_engine_t* uccl_engine_create(int num_cpus, bool in_python) {
  try {
    (void)get_transport_type();
  } catch (std::invalid_argument const& error) {
    std::cerr << error.what() << std::endl;
    return nullptr;
  }
  (void)num_cpus;
  inside_python = in_python;
  uccl_engine_t* eng = new uccl_engine;
  eng->endpoint = std::unique_ptr<Endpoint>(new Endpoint());
  return eng;
}

void uccl_engine_destroy(uccl_engine_t* engine) {
  if (engine) {
    {
      std::lock_guard<std::mutex> lock(mem_reg_mu);
      for (auto it = mem_reg_info.begin(); it != mem_reg_info.end();) {
        if (it->second.owner == engine)
          it = mem_reg_info.erase(it);
        else
          ++it;
      }
    }
    engine->endpoint.reset();
    delete engine;
  }
}

uccl_conn_t* uccl_engine_connect(uccl_engine_t* engine, char const* ip_addr,
                                 char const* remote_gpu, int remote_port,
                                 bool same_process) {
  if (!engine || !ip_addr) return nullptr;
  uccl_conn_t* conn = new uccl_conn;
  uint64_t conn_id;

  // Detect intra-node connection: if the target IP matches our own IP.
  // When UCCL_P2P_DISABLE_IPC=1, treat cross-process connections as remote.
  // Same-process self-connections always use the local path (connect_local)
  // regardless of DISABLE_IPC, since NCCL can't self-connect via network.
  std::string local_ip = uccl::get_oob_ip();
  bool is_local =
      (same_process || !ipc_disabled()) && (std::string(ip_addr) == local_ip);

  // Resolve remote_gpu: accept either a PCI BDF string (e.g. "0000:4a:00.0")
  // or a CUDA device index string (e.g. "0").
  std::string remote_bdf;
  if (remote_gpu && std::strchr(remote_gpu, ':')) {
    remote_bdf = uccl::normalize_pci_bus_id(remote_gpu);
  } else {
    int gpu_idx = remote_gpu ? std::atoi(remote_gpu) : 0;
    char bdf_buf[64];
    GPU_RT_CHECK(gpuDeviceGetPCIBusId(bdf_buf, sizeof(bdf_buf), gpu_idx));
    remote_bdf = uccl::normalize_pci_bus_id(bdf_buf);
  }

  // Decide whether to use IPC (connect_local) or network (connect).
  //
  // RDMA build:
  //   - Same-process: IPC (direct ring access)
  //   - Cross-process diff-GPU same-node: IPC
  //   - Cross-process same-GPU same-node: network (shm ring self-skip issue)
  //   - Remote inter-node: network (RDMA)
  //
  // NCCL build:
  //   - Same-process: IPC (direct ring access)
  //   - Cross-process same-node: network (NCCL). Data still uses IPC via
  //     NIXL ipc_bufs since conn->is_local is set true.
  //     NOTE: same-GPU cross-process is unsupported with NCCL because
  //     ncclCommInitPeer rejects two ranks on the same physical GPU.
  //   - Remote inter-node: network (NCCL)
  bool use_ipc;
  if (!is_nccl_transport()) {
    use_ipc = is_local && (same_process ||
                           remote_bdf != engine->endpoint->get_gpu_bus_id());
  } else {
    use_ipc = is_local && same_process;
  }

  bool ok;
  if (use_ipc) {
    ok = engine->endpoint->connect_local(remote_bdf, conn_id, same_process);
    conn->sock_fd = -1;
    // Cross-process local: connect_local doesn't establish OOB, so create a
    // standalone OOB client for notification delivery.
    if (ok && !same_process) {
      auto oob_client = engine->endpoint->get_oob_client();
      if (!oob_client) {
        if (!engine->local_oob_client) {
          engine->local_oob_client = std::make_shared<EpollClient>();
          engine->local_oob_client->start();
        }
        oob_client = engine->local_oob_client;
      }
      if (oob_client) {
        conn->oob_conn_key =
            oob_client->connect_to_server(std::string(ip_addr), remote_port);
      }
    }
  } else {
    // Remote inter-node: use RDMA/NCCL network connection.
    ok = engine->endpoint->connect(std::string(ip_addr), 0, remote_port,
                                   conn_id);
    if (ok) {
      conn->sock_fd = engine->endpoint->get_sock_fd(conn_id);
      if (!is_nccl_transport()) {
        conn->oob_conn_key = engine->endpoint->get_oob_conn_key(conn_id);
      }
    }
  }

  if (!ok) {
    delete conn;
    return nullptr;
  }
  conn->conn_id = conn_id;
  conn->engine = engine;
  conn->is_local = is_local;
  conn->same_process = same_process;
  if (same_process) {
    conn->local_receiver = NotificationInbox::lookup(remote_port);
  }
  conn->listener_thread = nullptr;
  conn->listener_running = false;
  return conn;
}

uccl_conn_t* uccl_engine_accept(uccl_engine_t* engine, char* ip_addr_buf,
                                size_t ip_addr_buf_len, int* remote_gpu_idx) {
  if (!engine || !ip_addr_buf || !remote_gpu_idx) return nullptr;
  if (!is_nccl_transport()) {
    engine->endpoint->start_passive_accept();
  }
  uccl_conn_t* conn = new uccl_conn;
  std::string ip_addr;
  uint64_t conn_id;
  int gpu_idx;
  bool ok = engine->endpoint->accept(ip_addr, gpu_idx, conn_id);
  if (!ok) {
    delete conn;
    return nullptr;
  }
  std::strncpy(ip_addr_buf, ip_addr.c_str(), ip_addr_buf_len);
  *remote_gpu_idx = gpu_idx;
  conn->conn_id = conn_id;
  conn->sock_fd = engine->endpoint->get_sock_fd(conn_id);
  if (!is_nccl_transport()) {
    conn->oob_conn_key = engine->endpoint->get_oob_conn_key(conn_id);
  }
  conn->engine = engine;
  conn->listener_thread = nullptr;
  conn->listener_running = false;
  return conn;
}

int uccl_engine_reg(uccl_engine_t* engine, uintptr_t data, size_t size,
                    uccl_mr_t& mr_id) {
  if (!engine || !data) return -1;
  // The first registration initializes this endpoint lazily.
  std::lock_guard<std::mutex> registration(engine->registration_mu);
  bool ok = engine->endpoint->reg((void*)data, size, mr_id);
  if (!ok) {
    return -1;
  }
  mem_reg_entry_t entry;
  entry.owner = engine;
  entry.mr_id = mr_id;
  entry.size = size;

  // Pre-compute IPC handle for GPU buffers so the local (IPC) transfer path
  // can look it up without a per-transfer IPC export.
  int dev_idx = uccl::get_dev_idx((void*)data);
  if (dev_idx >= 0) {
    gpuSetDevice(dev_idx);
    GpuIpcExport exported;
    gpuError_t err = engine->endpoint->export_ipc_range(
        reinterpret_cast<void*>(data), size, &exported);
    if (err == gpuSuccess) {
      entry.ipc_info.handle = exported.handle;
      entry.ipc_info.offset = exported.offset;
      entry.ipc_info.size = size;
      entry.ipc_info.gpu_idx =
          exported.owner_device >= 0 ? exported.owner_device : dev_idx;
      entry.has_ipc = true;
    }
  }

  std::lock_guard<std::mutex> lock(mem_reg_mu);
  mem_reg_info.emplace(data, entry);
  return 0;
}

int uccl_engine_read(uccl_conn_t* conn, uccl_mr_t mr, void const* data,
                     size_t size, FifoItem fifo_item, uint64_t* transfer_id) {
  if (!conn || !data) return -1;

  if (conn->is_local) {
    IpcTransferInfo info;
    if (!get_ipc_info_for_addr(conn, fifo_item.addr, fifo_item.size, info)) {
      if (transfer_id) *transfer_id = 0;
      UCCL_LOG(ERROR) << "Failed to get IPC info";
      return -1;
    }
    if (conn->same_process) info.direct_addr = fifo_item.addr;
    return conn->engine->endpoint->read_ipc_async(
               conn->conn_id, const_cast<void*>(data), size, info, transfer_id)
               ? 0
               : -1;
  }

  return conn->engine->endpoint->read_async(conn->conn_id, mr,
                                            const_cast<void*>(data), size,
                                            fifo_item, transfer_id)
             ? 0
             : -1;
}

int uccl_engine_read_vector(uccl_conn_t* conn, std::vector<uccl_mr_t> mr_ids,
                            std::vector<void*> dst_v,
                            std::vector<size_t> size_v,
                            std::vector<FifoItem> fifo_items, int num_iovs,
                            uint64_t* transfer_id,
                            std::vector<char*> ipc_bufs) {
  if (!conn || num_iovs <= 0) return -1;

  if (is_nccl_transport()) {
    // The NIXL UCCL backend always uses the vector API, even for a single iov.
    // For the NCCL path, bypass the generic readv proxy-thread machinery in
    // that case and issue the scalar read directly.
    if (num_iovs == 1 && mr_ids.size() == 1 && dst_v.size() == 1 &&
        size_v.size() == 1 && fifo_items.size() == 1 && ipc_bufs.empty()) {
      return conn->engine->endpoint->read_async(conn->conn_id, mr_ids[0],
                                                dst_v[0], size_v[0],
                                                fifo_items[0], transfer_id)
                 ? 0
                 : -1;
    }
  }

  // Local IPC path (both same-process and cross-process)
  if ((conn->is_local || conn->same_process) && !ipc_bufs.empty()) {
    std::vector<IpcTransferInfo> info_v(num_iovs);
    for (int i = 0; i < num_iovs; i++) {
      deserialize_ipc_info(ipc_bufs[i], info_v[i],
                           conn->same_process ? &fifo_items[i] : nullptr);
    }
    return conn->engine->endpoint->readv_ipc_async(
               conn->conn_id, dst_v, size_v, info_v, num_iovs, transfer_id)
               ? 0
               : -1;
  }

  // Remote RDMA
  return conn->engine->endpoint->readv_async(conn->conn_id, mr_ids, dst_v,
                                             size_v, fifo_items, num_iovs,
                                             transfer_id)
             ? 0
             : -1;
}

int uccl_engine_send(uccl_conn_t* conn, uccl_mr_t mr, void const* data,
                     size_t size, uint64_t* transfer_id) {
  (void)conn;
  (void)mr;
  (void)data;
  (void)size;
  (void)transfer_id;
  UCCL_LOG(ERROR)
      << "uccl_engine_send is unsupported: two-sided send/recv path was "
         "removed; use uccl_engine_write/read instead";
  return -1;
}

int uccl_engine_send_vector(uccl_conn_t* conn, std::vector<uccl_mr_t> mr_ids,
                            std::vector<void const*> src_v,
                            std::vector<size_t> size_v, int num_iovs,
                            uint64_t* transfer_id) {
  (void)conn;
  (void)mr_ids;
  (void)src_v;
  (void)size_v;
  (void)num_iovs;
  (void)transfer_id;
  UCCL_LOG(ERROR)
      << "uccl_engine_send_vector is unsupported: two-sided send/recv path "
         "was removed; use uccl_engine_write_vector/read_vector instead";
  return -1;
}

int uccl_engine_write(uccl_conn_t* conn, uccl_mr_t mr, void const* data,
                      size_t size, FifoItem fifo_item, uint64_t* transfer_id) {
  if (!conn || !data) return -1;

  if (conn->is_local) {
    // Same-process local path: both buffers are in our address space.
    // Set direct_addr so write_ipc_async skips gpuIpcOpenMemHandle and
    // uses the virtual address directly, while keeping its stream/event
    // optimizations.
    IpcTransferInfo info;
    if (!get_ipc_info_for_addr(conn, fifo_item.addr, fifo_item.size, info)) {
      if (transfer_id) *transfer_id = 0;
      UCCL_LOG(ERROR) << "Failed to get IPC info";
      return -1;
    }
    if (conn->same_process) info.direct_addr = fifo_item.addr;
    return conn->engine->endpoint->write_ipc_async(conn->conn_id, data, size,
                                                   info, transfer_id)
               ? 0
               : -1;
  }

  return conn->engine->endpoint->write_async(conn->conn_id, mr,
                                             const_cast<void*>(data), size,
                                             fifo_item, transfer_id)
             ? 0
             : -1;
}

int uccl_engine_write_vector(uccl_conn_t* conn, std::vector<uccl_mr_t> mr_ids,
                             std::vector<void*> dst_v,
                             std::vector<size_t> size_v,
                             std::vector<FifoItem> fifo_items, int num_iovs,
                             uint64_t* transfer_id,
                             std::vector<char*> ipc_bufs) {
  if (!conn || num_iovs <= 0) return -1;

  if (is_nccl_transport()) {
    // Mirror the single-iov fast path for writes so the merged NCCL endpoint
    // does not force 1-buffer transfers through the vector proxy path.
    if (num_iovs == 1 && mr_ids.size() == 1 && dst_v.size() == 1 &&
        size_v.size() == 1 && fifo_items.size() == 1 && ipc_bufs.empty()) {
      return conn->engine->endpoint->write_async(conn->conn_id, mr_ids[0],
                                                 dst_v[0], size_v[0],
                                                 fifo_items[0], transfer_id)
                 ? 0
                 : -1;
    }
  }

  // Local IPC path (both same-process and cross-process)
  if ((conn->is_local || conn->same_process) && !ipc_bufs.empty()) {
    std::vector<void const*> src_v(dst_v.begin(), dst_v.end());
    std::vector<IpcTransferInfo> info_v(num_iovs);
    for (int i = 0; i < num_iovs; i++) {
      deserialize_ipc_info(ipc_bufs[i], info_v[i],
                           conn->same_process ? &fifo_items[i] : nullptr);
    }
    return conn->engine->endpoint->writev_ipc_async(
               conn->conn_id, src_v, size_v, info_v, num_iovs, transfer_id)
               ? 0
               : -1;
  }

  // Remote RDMA
  return conn->engine->endpoint->writev_async(conn->conn_id, mr_ids, dst_v,
                                              size_v, fifo_items, num_iovs,
                                              transfer_id)
             ? 0
             : -1;
}

int uccl_engine_recv(uccl_conn_t* conn, uccl_mr_t mr, void* data,
                     size_t data_size) {
  (void)conn;
  (void)mr;
  (void)data;
  (void)data_size;
  UCCL_LOG(ERROR)
      << "uccl_engine_recv is unsupported: two-sided send/recv path was "
         "removed; use uccl_engine_write/read instead";
  return -1;
}

bool uccl_engine_xfer_status(uccl_conn_t* conn, uint64_t transfer_id) {
  // Callers stop waiting on true, so a failure reports done here too. A
  // completion queue error is the exception: such a transfer never used to
  // finish, so callers would take done for success.
  bool is_done;
  if (!conn->engine->endpoint->poll_async(transfer_id, &is_done,
                                          /*keep_cqe_error=*/true) &&
      is_done) {
    UCCL_LOG(ERROR) << "Transfer failed: " << transfer_id;
  }
  return is_done;
}

uccl_xfer_state_t uccl_engine_xfer_poll(uccl_conn_t* conn,
                                        uint64_t transfer_id) {
  bool is_done;
  if (!conn->engine->endpoint->poll_async(transfer_id, &is_done)) {
    UCCL_LOG(ERROR) << "Transfer failed: " << transfer_id;
    return UCCL_XFER_FAILED;
  }
  return is_done ? UCCL_XFER_DONE : UCCL_XFER_PENDING;
}

int uccl_engine_start_listener(uccl_conn_t* conn) {
  if (!conn) return -1;

  if (conn->listener_running) {
    return -1;
  }

  conn->listener_running = true;
  // Notifications are handled by backend control channels; no separate
  // listener thread is needed.
  conn->listener_thread = nullptr;

  return 0;
}

int uccl_engine_stop_listener(uccl_conn_t* conn) {
  if (!conn) return -1;

  std::lock_guard<std::mutex> lock(conn->listener_mutex);

  if (!conn->listener_running) {
    return 0;
  }

  conn->listener_running = false;

  if (conn->sock_fd >= 0) {
    close(conn->sock_fd);
    conn->sock_fd = -1;
  }

  if (conn->listener_thread && conn->listener_thread->joinable()) {
    auto future = std::async(std::launch::async,
                             [conn]() { conn->listener_thread->join(); });

    if (future.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
      std::cout << "Warning: Listener thread not responding, detaching..."
                << std::endl;
      conn->listener_thread->detach();
    }
  }

  delete conn->listener_thread;
  conn->listener_thread = nullptr;

  return 0;
}

bool uccl_engine_conn_is_local(uccl_conn_t* conn) {
  return conn && conn->is_local;
}

void uccl_engine_stop_accept(uccl_engine_t* engine) {
  if (engine && engine->endpoint) {
    engine->endpoint->stop_accept();
  }
}

void uccl_engine_conn_destroy(uccl_conn_t* conn) {
  if (conn) {
    uccl_engine_stop_listener(conn);
    conn->engine->endpoint->remove_remote_endpoint(conn->conn_id);
    delete conn;
  }
}

void uccl_engine_mr_destroy(uccl_engine_t* engine, uccl_mr_t mr) {
  if (!engine) return;
  std::lock_guard<std::mutex> registration(engine->registration_mu);
  void const* registered_addr = nullptr;
  {
    auto pinned_mr = engine->endpoint->pin_mr(mr);
    if (!pinned_mr || !pinned_mr->mhandle_) return;
    registered_addr = pinned_mr->mhandle_->registered_addr;
  }
  {
    std::lock_guard<std::mutex> lock(mem_reg_mu);
    auto [it, end] =
        mem_reg_info.equal_range(reinterpret_cast<uintptr_t>(registered_addr));
    for (; it != end; ++it) {
      if (it->second.owner == engine && it->second.mr_id == mr) {
        mem_reg_info.erase(it);
        break;
      }
    }
  }
  engine->endpoint->dereg(mr);
}

int uccl_engine_prepare_fifo(uccl_engine_t* engine, uccl_mr_t mr,
                             void const* data, size_t size, char* fifo_buf) {
  if (!engine || !data || !fifo_buf) return -1;

  std::lock_guard<std::mutex> registration(engine->registration_mu);
  return engine->endpoint->advertise(mr, const_cast<void*>(data), size,
                                     fifo_buf)
             ? 0
             : -1;
}

int uccl_engine_update_fifo(FifoItem& fifo_item, uint64_t remote_addr,
                            uint32_t size) {
  fifo_item.addr = remote_addr;
  fifo_item.size = size;

  return 0;
}

std::vector<notify_msg_t> uccl_engine_get_notifs() {
  return NotificationInbox::drain<notify_msg_t>([](NotifyMsg const& oob_msg) {
    notify_msg_t msg{};
    std::strncpy(msg.name, oob_msg.name.c_str(), sizeof(msg.name) - 1);
    size_t const n = std::min(oob_msg.msg.size(), sizeof(msg.msg));
    std::memcpy(msg.msg, oob_msg.msg.data(), n);
    return msg;
  });
}

std::vector<notify_msg_v_t> uccl_engine_get_notifs_v() {
  return NotificationInbox::drain<notify_msg_v_t>([](NotifyMsg& oob_msg) {
    return notify_msg_v_t{std::move(oob_msg.name), std::move(oob_msg.msg)};
  });
}

static int send_notif_impl(uccl_conn_t* conn, NotifyMsg oob_msg) {
  // Single choke point for the frame cap: every transport (OOB TCP, NCCL
  // control socket, CXI) sends through this function, and both the wire
  // header and the OOB framing prefix carry u32 lengths, so an unchecked
  // frame >4 GiB would silently wrap and desync the stream.
  size_t const frame_size =
      NOTIFY_MSG_HDR_SIZE + oob_msg.name.size() + oob_msg.msg.size();
  if (frame_size > NOTIFY_MSG_MAX_FRAME_BYTES) {
    std::cerr << "Notification frame too large (" << frame_size
              << " bytes, max " << NOTIFY_MSG_MAX_FRAME_BYTES << ")"
              << std::endl;
    return -1;
  }

  // Same-process local connection: push notification directly to the local
  // list — no network path needed regardless of transport.
  if (conn->same_process) {
    return NotificationInbox::deliver(conn->local_receiver, std::move(oob_msg))
               ? 0
               : -1;
  }

  // Cross-process local connection: send via OOB client (works for both
  // RDMA and NCCL builds).  The oob_conn_key was set up in uccl_engine_connect.
  if (conn->is_local && !conn->oob_conn_key.empty()) {
    auto oob_client = conn->engine->endpoint->get_oob_client();
    if (!oob_client) {
      oob_client = conn->engine->local_oob_client;
    }
    if (!oob_client) {
      std::cerr << "No OOB client available for local notification"
                << std::endl;
      return -1;
    }
    std::string payload = serialize_notify_msg(oob_msg);
    return oob_client->send_meta(conn->oob_conn_key, payload) ? 0 : -1;
  }

  if (is_nccl_transport()) {
    return conn->engine->endpoint->send_notification(conn->conn_id, oob_msg);
  }

  if (conn->oob_conn_key.empty()) {
    std::cerr << "No OOB connection key available for notification"
              << std::endl;
    return -1;
  }

  auto oob_client = conn->engine->endpoint->get_oob_client();
  if (!oob_client) {
    std::cerr << "No OOB client available for notification" << std::endl;
    return -1;
  }

  std::string payload = serialize_notify_msg(oob_msg);
  return oob_client->send_meta(conn->oob_conn_key, payload) ? 0 : -1;
}

int uccl_engine_send_notif(uccl_conn_t* conn, notify_msg_t* notify_msg) {
  if (!conn || !notify_msg) return -1;

  NotifyMsg oob_msg;
  oob_msg.name = notify_msg->name;
  // NIXL memcpy's a binary blob into msg and reads it back with
  // sizeof(notify_msg_t::msg), so copy the full fixed buffer.
  oob_msg.msg.assign(notify_msg->msg, sizeof(notify_msg->msg));
  return send_notif_impl(conn, std::move(oob_msg));
}

int uccl_engine_send_notif_v(uccl_conn_t* conn,
                             notify_msg_v_t const* notify_msg) {
  if (!conn || !notify_msg) return -1;

  NotifyMsg oob_msg;
  oob_msg.name = notify_msg->name;
  oob_msg.msg = notify_msg->msg;
  return send_notif_impl(conn, std::move(oob_msg));
}

// Serialize IpcTransferInfo to an opaque buffer (IPC_INFO_SIZE bytes).
// Layout: handle(64) + offset(8) + size(8) + gpu_idx(4) = 84 bytes.
static void serialize_ipc_info(IpcTransferInfo const& info, char* buf) {
  memset(buf, 0, IPC_INFO_SIZE);
  size_t off = 0;
  memcpy(buf + off, &info.handle, sizeof(info.handle));
  off += sizeof(info.handle);  // 64
  memcpy(buf + off, &info.offset, sizeof(info.offset));
  off += sizeof(info.offset);  // 8
  memcpy(buf + off, &info.size, sizeof(info.size));
  off += sizeof(info.size);  // 8
  memcpy(buf + off, &info.gpu_idx, sizeof(info.gpu_idx));
  off += sizeof(info.gpu_idx);  // 4
}

int uccl_engine_get_ipc_info(uccl_engine_t* engine, uintptr_t addr,
                             char* ipc_buf, bool* has_ipc) {
  if (!engine || !ipc_buf || !has_ipc) return -1;
  *has_ipc = false;
  if (ipc_disabled()) return 0;
  std::lock_guard<std::mutex> lock(mem_reg_mu);
  auto [it, end] = mem_reg_info.equal_range(addr);
  mem_reg_entry_t const* latest = nullptr;
  for (; it != end; ++it) {
    auto const& entry = it->second;
    if (entry.owner == engine && (!latest || entry.mr_id > latest->mr_id))
      latest = &entry;
  }
  if (!latest) return -1;
  if (!latest->has_ipc) return 0;
  serialize_ipc_info(latest->ipc_info, ipc_buf);
  *has_ipc = true;
  return 0;
}

int uccl_engine_update_ipc_info(char* ipc_buf, uintptr_t addr,
                                uintptr_t base_addr, size_t size) {
  if (!ipc_buf) return -1;
  IpcTransferInfo info;
  deserialize_ipc_info(ipc_buf, info);
  info.offset += (addr - base_addr);
  info.size = size;
  serialize_ipc_info(info, ipc_buf);
  return 0;
}

int uccl_engine_get_metadata(uccl_engine_t* engine, char** metadata) {
  if (!engine || !metadata) return -1;

  try {
    std::vector<uint8_t> metadata_vec = engine->endpoint->get_metadata();

    std::string result;
    // New metadata format: [IP (4/16)] [port (2)] [bdf_len (1)] [bdf_str (N)]
    if (metadata_vec.size() >= 7 && metadata_vec.size() <= 30) {
      // Try to detect IPv4 vs IPv6 by parsing the BDF length field
      // IPv4: offset 6 has bdf_len; IPv6: offset 18 has bdf_len
      size_t ip_len;
      std::string ip_addr;
      if (metadata_vec.size() >= 7) {
        uint8_t candidate_bdf_len = metadata_vec[6];
        if (7 + candidate_bdf_len == metadata_vec.size()) {
          // IPv4 format
          ip_len = 4;
          ip_addr = std::to_string(metadata_vec[0]) + "." +
                    std::to_string(metadata_vec[1]) + "." +
                    std::to_string(metadata_vec[2]) + "." +
                    std::to_string(metadata_vec[3]);
        } else if (metadata_vec.size() >= 19) {
          uint8_t candidate_bdf_len6 = metadata_vec[18];
          if (19 + candidate_bdf_len6 == metadata_vec.size()) {
            ip_len = 16;
            char ip6_str[INET6_ADDRSTRLEN];
            struct in6_addr ip6_a;
            std::memcpy(&ip6_a, metadata_vec.data(), 16);
            inet_ntop(AF_INET6, &ip6_a, ip6_str, sizeof(ip6_str));
            ip_addr = "[" + std::string(ip6_str) + "]";
          } else {
            ip_len = 0;
          }
        } else {
          ip_len = 0;
        }
      } else {
        ip_len = 0;
      }
      if (ip_len > 0) {
        uint16_t port = (metadata_vec[ip_len] << 8) | metadata_vec[ip_len + 1];
        uint8_t bdf_len = metadata_vec[ip_len + 2];
        std::string bdf(metadata_vec.begin() + ip_len + 3,
                        metadata_vec.begin() + ip_len + 3 + bdf_len);
        result = ip_addr + ":" + std::to_string(port) + "?" + bdf;
        std::visit([port](auto const& ep) { ep->notifications.publish(port); },
                   engine->endpoint->get_endpoint());
      } else {
        // Fallback: hex
        for (size_t i = 0; i < metadata_vec.size(); ++i) {
          char hex[3];
          snprintf(hex, sizeof(hex), "%02x", metadata_vec[i]);
          result += hex;
        }
      }
    } else {
      result = "";
      for (size_t i = 0; i < metadata_vec.size(); ++i) {
        char hex[3];
        snprintf(hex, sizeof(hex), "%02x", metadata_vec[i]);
        result += hex;
      }
    }

    *metadata = new char[result.length() + 1];
    std::strcpy(*metadata, result.c_str());

    return 0;
  } catch (...) {
    return -1;
  }
}
