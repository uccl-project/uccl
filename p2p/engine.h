#pragma once

#include "adaptive_sleeper.h"
#include "common.h"
#include "device/staging.h"
#include "transport/endpoint.h"
#include "transport_type.h"
#include "util/debug.h"
#include "util/gpu_rt.h"
#include "util/jring.h"
#include "util/net.h"
#include "util/shared_pool.h"
#include "util/util.h"
#include <infiniband/verbs.h>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

extern thread_local bool inside_python;

// Use the RDMA-native request types as the common currency.
// The transport adapters convert native request layouts as needed.
enum ReqType { ReqRead, ReqWrite };

struct UcclRequest {
  enum ReqType type;
  uint32_t peer_id;
  uint32_t engine_idx;
  // Transport-owned completion state, released when polling completes.
  void* context = nullptr;
  // Set by the transport when polling completes a request that failed.
  bool failed = false;
};

struct Mhandle {
  struct ibv_mr* mr;
};

struct P2PMhandle {
  MRArray mr_array;
  CompressCtx compress_ctx;
  std::vector<MrCacheHandleRef> cache_refs;
  std::shared_ptr<CxiMemoryRegion> cxi_region;
  // True when only the compression context was prepared and no user-buffer MR
  // was registered (mr_array/cache_refs are empty).
  bool compress_only = false;
  // The prepared compression context describes exactly this registered range.
  void const* registered_addr = nullptr;
  size_t registered_len = 0;
};

struct MR {
  uint64_t mr_id_;
  P2PMhandle* mhandle_;
};

struct ShmRingHandle {
  jring_t* ring = nullptr;
  int shm_fd = -1;
  size_t shm_size = 0;
  std::string shm_name;
};

struct Conn {
  uint64_t conn_id_;
  ConnID uccl_conn_id_;
  std::string ip_addr_;
  uint16_t remote_port_ = 0;
  std::string remote_gpu_bdf_;  // PCI Bus ID of the remote GPU
  // Ordinal of that GPU in this process, or -1 when it is not visible here.
  int remote_gpu_ordinal_ = -1;
  bool is_local_ = false;
  // The transfer fast path reads the ID without taking conn_mu_.
  std::atomic<uint64_t> rdma_loopback_conn_id_{UINT64_MAX};
  std::thread::id loopback_dialer_{};  // Guarded by Endpoint::conn_mu_.

  ShmRingHandle remote_inbox_;
  bool shm_attached_ = false;

  // Accepted by a passive accept thread and not yet returned by accept() or
  // accept_local(). Guarded by Endpoint::conn_mu_.
  bool accept_pending_ = false;
  // GPU index the peer reported, kept for accept() to return.
  int accepted_gpu_idx_ = -1;
};

// Custom hash function for std::vector<uint8_t>
struct VectorUint8Hash {
  std::size_t operator()(std::vector<uint8_t> const& vec) const;
};

// Prepare transfer info structure for receiving IPC handle
struct IpcTransferInfo {
  gpuIpcMemHandle_t handle;
  uintptr_t offset;
  size_t size;
  uint32_t operation;         // 0 = write_ipc, 1 = read_ipc
  bool is_host;               // true if this side's buffer is CPU memory
  int gpu_idx = -1;           // target GPU local index for direct_addr path
  uintptr_t direct_addr = 0;  // same-process: skip IPC, use this virtual addr
};

// For ShmChannel
enum class ShmMsgType : uint32_t {
  CONNECT = 0,
  IPC_HANDLE = 1,
  COMPLETION = 2,
};

struct ShmMsg {
  char src_bdf[16];  // PCI Bus ID of the sender (e.g. "0000:4A:00.0")
  ShmMsgType type;
  union {
    IpcTransferInfo info;
    uint32_t completion;
  };
  ShmMsg();
};

enum class TaskType {
  WRITE_NET,
  READ_NET,
  WRITE_IPC,
  READ_IPC,
  WRITEV,
  READV,
};

struct TaskBatch {
  size_t num_iovs;                               // Number of IO vectors
  std::shared_ptr<std::vector<void*>> data_ptr;  // for READV/WRITEV
  std::shared_ptr<std::vector<size_t>> size_ptr;
  std::shared_ptr<std::vector<uint64_t>> mr_id_ptr;
  std::shared_ptr<std::vector<FifoItem>> slot_item_ptr;  // for READV/WRITEV

  TaskBatch();
  TaskBatch(TaskBatch&& other) noexcept;
  TaskBatch& operator=(TaskBatch&& other) noexcept;

  TaskBatch(TaskBatch const&) = delete;
  TaskBatch& operator=(TaskBatch const&) = delete;

  void** data_v() const;
  size_t* size_v() const;
  uint64_t* mr_id_v() const;
  FifoItem* slot_item_v() const;
};

struct alignas(64) Task {
  TaskType type;
  void* data;
  size_t size;
  uint64_t conn_id;
  uint64_t mr_id;
};

struct alignas(64) NetRwTask {
  TaskType type;
  void* data;
  size_t size;
  uint64_t conn_id;
  uint64_t mr_id;
  FifoItem slot_item;
};

struct alignas(64) IpcRwTask {
  TaskType type;
  void* data;
  size_t size;
  uint64_t conn_id;
  uint64_t mr_id;
  IpcTransferInfo ipc_info;
};

static constexpr size_t kEndpointMaxReserveSize =
    uccl::max_sizeof<FifoItem, IpcTransferInfo, TaskBatch>();

struct UnifiedTask;

struct TransferStatus {
  std::atomic<bool> done{false};
  bool success{true};          // Published by the release store to done.
  bool cqe_error{false};       // Likewise: a work request completed in error,
                               // or the QP rejected its post.
  bool failure_logged{false};  // Used by the polling thread only.
  std::shared_ptr<UnifiedTask> task_ptr;
  bool poll_net_ureq{false};
  UcclRequest ureq{};
  std::shared_ptr<Conn> conn;  // Set with poll_net_ureq: keeps ureq's QPs open.
};

struct alignas(64) UnifiedTask {
  TaskType type;
  void* data;
  size_t size;
  uint64_t conn_id;
  uint64_t mr_id;
  TransferStatus* status_ptr{nullptr};

  union SpecificData {
    struct {
      uint8_t reserved[kEndpointMaxReserveSize];
    } base;

    struct {
      FifoItem slot_item;
      uint8_t reserved[kEndpointMaxReserveSize - sizeof(FifoItem)];
    } net;

    struct {
      IpcTransferInfo ipc_info;
      uint8_t reserved[kEndpointMaxReserveSize - sizeof(IpcTransferInfo)];
    } ipc;

    struct {
      TaskBatch task_batch;
      uint8_t reserved[kEndpointMaxReserveSize - sizeof(TaskBatch)];
    } batch;

    SpecificData();
    ~SpecificData();
  } specific;

  UnifiedTask();
  ~UnifiedTask();

  FifoItem& slot_item();
  FifoItem const& slot_item() const;

  IpcTransferInfo& ipc_info();
  IpcTransferInfo const& ipc_info() const;

  TaskBatch& task_batch();
  TaskBatch const& task_batch() const;

  bool is_batch_task() const;
};

// Tracks an in-flight IPC async copy (used by Endpoint).
struct IpcInflightOp {
  std::vector<gpuEvent_t> events;  // completion after the last copy per stream
  void* raw_ptr;                   // non-null for scalar ops
  TransferStatus* status;
  int gpu_idx;  // used for scalar ops
  // Vectorized only (populated when raw_ptr == nullptr):
  std::vector<void*> raw_ptrs_v;
  std::vector<int> gpu_idxs_v;
};

// -----------------------------------------------------------------------------
// The main P2P Endpoint class declaration
// -----------------------------------------------------------------------------

class Endpoint {
  static constexpr int kMaxNumGPUs = 8;
  static constexpr size_t kIpcSizePerEngine = 1ul << 20;
  static constexpr int kMaxInflightOps =
      256;  // Max 256 concurrent Ops across all channels
  static constexpr size_t ShmRingDefaultElemCnt = 16;
  static constexpr size_t kTaskRingSize = 1024;
  static constexpr size_t kDirectAsyncNetThreshold = 256 * 1024;

  static uccl::UCCLLogLevel parse_log_level_from_env();
  static size_t max_one_sided_inflight_ops();

 public:
  /* Create engine threads running in background for a single interface. It also
   * opens a TCP listening thread waiting for incoming connections. */
  explicit Endpoint(uint32_t const local_gpu_idx);

  /* Create endpoint without intializing the engine. Lazy creation of engine is
   * done during memory registration. Additionally, open a unified P2P socket
   * for metadata exchanges.
   */
  Endpoint();

  /* Add a remote endpoint with metadata - connect only once per remote
   * endpoint. */
  bool add_remote_endpoint(std::vector<uint8_t> const& metadata,
                           uint64_t& conn_id);

  /* Remove a remote endpoint previously added via add_remote_endpoint. New
   * transfers on it fail. Its resources are released once the transfers already
   * in flight have finished; small read_async() and write_async() transfers
   * finish in poll_async(). */
  bool remove_remote_endpoint(uint64_t conn_id);

  // Call without the GIL. First transfers share one dial per IPC peer.
  bool connect_loopback(Conn& parent);

  /* Accept network and local IPC peers on background threads. accept() and
   * accept_local() may still be called afterwards: they return the peers those
   * threads accepted, oldest first within each path and each exactly once.
   * Do not call this while accept() or accept_local() is blocked in another
   * thread. */
  bool start_passive_accept();

  ~Endpoint();

  /* Stop accepting incoming connections, used in ~Endpoint() by setting
   * passive_accept_stop_=true to stop background accepting threads */
  void stop_accept();

  /* Connect to a remote server via TCP, then build RDMA QP connections. */
  bool connect(std::string ip_addr, int remote_gpu_idx, int remote_port,
               uint64_t& conn_id);

  std::vector<uint8_t> get_metadata();

  /* Parse endpoint metadata to extract IP address, port, and GPU index.
   * Returns a tuple of (ip_address, port, gpu_index). */
  static std::tuple<std::string, uint16_t, std::string> parse_metadata(
      std::vector<uint8_t> const& metadata);

  /* Accept an incoming connection via TCP, then build RDMA QP connections. */
  bool accept(std::string& ip_addr, int& remote_gpu_idx, uint64_t& conn_id);

  /* Register the data with a specific interface. */
  bool reg(void const* data, size_t size, uint64_t& mr_id,
           FloatType float_type = FloatType::kFloat32);

  /* Prepare only the compression context for `data` (RDMA only); no user MR is
   * registered. The returned mr_id refers to a compress_only P2PMhandle. */
  bool reg_compress_only(void const* data, size_t size, uint64_t& mr_id,
                         FloatType float_type = FloatType::kFloat32);

  bool regv(std::vector<void const*> const& data_v,
            std::vector<size_t> const& size_v, std::vector<uint64_t>& mr_id_v);
  bool dereg(uint64_t mr_id);

  /* Read data from the remote server. Blocking. */
  bool read(uint64_t conn_id, uint64_t mr_id, void* dst, size_t size,
            FifoItem const& slot_item);

  /* Read data from the remote server asynchronously. */
  bool read_async(uint64_t conn_id, uint64_t mr_id, void* dst, size_t size,
                  FifoItem const& slot_item, uint64_t* transfer_id);

  /* Read a vector of data chunks. */
  bool readv(uint64_t conn_id, std::vector<uint64_t> const& mr_id_v,
             std::vector<void*> const& dst_v, std::vector<size_t> const& size_v,
             std::vector<FifoItem> const& slot_item_v, size_t num_iovs);

  /* Read a vector of data chunks asynchronously. */
  bool readv_async(uint64_t conn_id, std::vector<uint64_t> mr_id_v,
                   std::vector<void*> dst_v, std::vector<size_t> size_v,
                   std::vector<FifoItem> slot_item_v, size_t num_iovs,
                   uint64_t* transfer_id);

  /* Write data to the remote server. Blocking. */
  bool write(uint64_t conn_id, uint64_t mr_id, void* src, size_t size,
             FifoItem const& slot_item);

  /* Write data to the remote server asynchronously. */
  bool write_async(uint64_t conn_id, uint64_t mr_id, void* src, size_t size,
                   FifoItem const& slot_item, uint64_t* transfer_id);

  /* Write a vector of data chunks. */
  bool writev(uint64_t conn_id, std::vector<uint64_t> const& mr_id_v,
              std::vector<void*> const& src_v,
              std::vector<size_t> const& size_v,
              std::vector<FifoItem> const& slot_item_v, size_t num_iovs);

  /* Write a vector of data chunks asynchronously. */
  bool writev_async(uint64_t conn_id, std::vector<uint64_t> mr_id_v,
                    std::vector<void*> src_v, std::vector<size_t> size_v,
                    std::vector<FifoItem> slot_item_v, size_t num_iovs,
                    uint64_t* transfer_id);

  /* Advertise a data chunk for remote side to write/read */
  bool advertise(uint64_t mr_id, void* addr, size_t len, char* out_buf);

  /* Advertise a vector of data chunks. */
  bool advertisev(std::vector<uint64_t> mr_id_v, std::vector<void*> addr_v,
                  std::vector<size_t> len_v, std::vector<char*> out_buf_v,
                  size_t num_iovs);

  /* Connect to a local process via shared memory. Same-GPU cross-process
   * connections provide IPC metadata only; do not pair them with accept_local.
   */
  bool connect_local(std::string const& remote_gpu_bdf, uint64_t& conn_id,
                     bool same_process = false);

  /*Accept an incoming local connection via shared memory.
   * timeout_ms >= 0 bounds the wait in milliseconds; timeout_ms < 0 waits
   * forever. Returns false on timeout or when the endpoint is stopping;
   * conn_id is set to UINT64_MAX when the call returns false. */
  bool accept_local(std::string& remote_gpu_bdf, uint64_t& conn_id,
                    int64_t timeout_ms = -1);

  /* One-sided write and read via IPC. */
  bool write_ipc(uint64_t conn_id, void const* data, size_t size,
                 IpcTransferInfo const& info);
  bool read_ipc(uint64_t conn_id, void* data, size_t size,
                IpcTransferInfo const& info);
  bool write_ipc_async(uint64_t conn_id, void const* data, size_t size,
                       IpcTransferInfo const& info, uint64_t* transfer_id);
  bool read_ipc_async(uint64_t conn_id, void* data, size_t size,
                      IpcTransferInfo const& info, uint64_t* transfer_id);
  bool writev_ipc(uint64_t conn_id, std::vector<void const*> data_v,
                  std::vector<size_t> size_v,
                  std::vector<IpcTransferInfo> info_v, size_t num_iovs);
  bool readv_ipc(uint64_t conn_id, std::vector<void*> data_v,
                 std::vector<size_t> size_v,
                 std::vector<IpcTransferInfo> info_v, size_t num_iovs);
  bool writev_ipc_async(uint64_t conn_id, std::vector<void const*> data_v,
                        std::vector<size_t> size_v,
                        std::vector<IpcTransferInfo> info_v, size_t num_iovs,
                        uint64_t* transfer_id);
  bool readv_ipc_async(uint64_t conn_id, std::vector<void*> data_v,
                       std::vector<size_t> size_v,
                       std::vector<IpcTransferInfo> info_v, size_t num_iovs,
                       uint64_t* transfer_id);
  bool advertise_ipc(uint64_t conn_id, void* addr, size_t len, char* out_buf);
  bool advertisev_ipc(uint64_t conn_id, std::vector<void*> addr_v,
                      std::vector<size_t> len_v, std::vector<char*> out_buf_v,
                      size_t num_iovs);

  /***************************************************/
  /* API for Ray */
  /***************************************************/

  /* Poll the status of the asynchronous receive. */
  // A finished transfer is released. With keep_cqe_error, one that hit a
  // completion queue error is kept and reported as not done.
  bool poll_async(uint64_t transfer_id, bool* is_done,
                  bool keep_cqe_error = false);

  int get_sock_fd(uint64_t conn_id) const;

  /** Returns conn_id for @rank, or UINT64_MAX if unknown. */
  uint64_t conn_id_of_rank(int rank) const;

  std::shared_ptr<EpollClient> get_oob_client() const;

  std::string get_oob_conn_key(uint64_t conn_id) const;

  MR* get_mr(uint64_t mr_id) const;

  P2PMhandle* get_mhandle(uint64_t mr_id) const;
  // Keeps the registration alive across dereg() for as long as it is held.
  std::shared_ptr<MR> pin_mr(uint64_t mr_id) const;

  // The connection stays open for as long as the result is held.
  std::shared_ptr<Conn> get_conn(uint64_t conn_id) const;

  // get_conn() for network transfers: connections made by connect_local() or
  // accept_local() are refused.
  std::shared_ptr<Conn> get_net_conn(uint64_t conn_id, char const* op) const;

  GenericEndpoint get_endpoint() const;

  gpuError_t export_ipc_range(void* ptr, size_t size, GpuIpcExport* result);

  int send_notification(uint64_t conn_id, NotifyMsg const& notification) const;

  std::string const& get_gpu_bus_id() const { return gpu_bus_id_; }

 private:
  int local_gpu_idx_;       // CUDA device ordinal (within visible set)
  std::string gpu_bus_id_;  // PCI Bus ID string (cross-process identity)
  int numa_node_;
  GenericEndpoint ep_;
  bool engine_initialized_ = false;
  std::atomic<uint64_t> next_conn_id_ = 0;
  std::atomic<uint64_t> next_mr_id_ = 0;
  std::atomic<uint64_t> next_transfer_id_ = 0;
  /* Accessed by both app thread and proxy thread. */
  mutable std::shared_mutex conn_mu_;
  std::condition_variable_any loopback_cv_;
  std::unordered_map<uint64_t, std::shared_ptr<Conn>> conn_id_to_conn_;
  std::shared_ptr<Conn> make_conn(Conn* conn);
  std::unordered_map<uint64_t, uint64_t> conn_id_to_conn_efa_;
  mutable std::shared_mutex mr_mu_;
  std::unordered_map<uint64_t, std::shared_ptr<MR>> mr_id_to_mr_;
  std::shared_ptr<MR> make_mr(uint64_t id, P2PMhandle* handle);
  std::unordered_map<std::vector<uint8_t>, uint64_t, VectorUint8Hash>
      remote_endpoint_to_conn_id_;
  /* Single-threaded access only. */
  std::unordered_map<int, uint64_t> rank2conn_;
  /* JRing for local — keyed by sender's PCI Bus ID */
  std::unordered_map<std::string, ShmRingHandle> inbox_rings_;
  std::unordered_map<std::string, bool> inbox_creators_;
  std::vector<std::vector<gpuStream_t>> ipc_streams_;
  std::mutex ipc_streams_mu_;
  GpuIpcExportContext ipc_export_context_;
  std::vector<gpuStream_t>& get_ipc_streams(int dev);
  /* For net read/write and IPC tasks. */
  jring_t* send_unified_task_ring_ = nullptr;
  jring_t* recv_unified_task_ring_ = nullptr;
  jring_t* ipc_inflight_ring_ = nullptr;
  std::atomic<bool> stop_{false};
  std::thread send_proxy_thread_;
  std::thread recv_proxy_thread_;
  /* MPSC ring: caller threads push IpcInflightOp*, poller thread drains it. */
  std::thread ipc_poller_thread_;
  /* For background passive accept thread. */
  std::atomic<bool> passive_accept_;
  std::atomic<bool> passive_accept_stop_{false};
  std::thread passive_accept_thread_;
  std::thread passive_accept_local_thread_;
  /* Notified when a passive accept thread marks a Conn accept_pending_. */
  std::condition_variable_any passive_accept_cv_;

  /* adaptive sleeping tracker for the thread funcs */
  P2PAdaptiveSleeper send_proxy_adaptive_sleeper_;
  P2PAdaptiveSleeper recv_proxy_adaptive_sleeper_;
  P2PAdaptiveSleeper ipc_proxy_adaptive_sleeper_;

  friend class uccl::device::NetworkStaging;
  uccl::device::NetworkStaging staging_{*this};

  /* Initialize the engine Internal helper function for lazy initialization. */
  void initialize_engine();

  /* Background threads for read/write, IPC, and passive accept. */
  void send_proxy_thread_func();
  void recv_proxy_thread_func();
  struct ProxyTaskState;
  struct CooperativeProxyBackend;
  void cooperative_proxy_thread_func(bool sending);
  void passive_accept_thread_func();
  void passive_accept_local_thread_func();
  /* Consume one incoming connection. With passive accept running, only its
   * threads call these; accept()/accept_local() take what they publish. */
  bool do_accept(std::string& ip_addr, int& remote_gpu_idx, uint64_t& conn_id);
  bool do_accept_local(std::string& remote_gpu_bdf, uint64_t& conn_id,
                       int64_t timeout_ms = -1);
  void publish_passive_accept(uint64_t conn_id, int remote_gpu_idx);
  bool take_passive_accept(bool local, std::string& peer, int& remote_gpu_idx,
                           uint64_t& conn_id, int64_t timeout_ms = -1);
  void ipc_poller_thread_func();

  std::shared_ptr<UnifiedTask> create_task(uint64_t conn_id, uint64_t mr_id,
                                           TaskType type, void* data,
                                           size_t size);
  std::shared_ptr<UnifiedTask> create_batch_task(uint64_t conn_id,
                                                 TaskType type,
                                                 TaskBatch&& batch);
  std::shared_ptr<UnifiedTask> create_writev_task(
      uint64_t conn_id, std::vector<void*>&& data_v,
      std::vector<size_t>&& size_v, std::vector<uint64_t>&& mr_id_v,
      std::vector<FifoItem>&& slot_item_v, size_t num_iovs);
  std::shared_ptr<UnifiedTask> create_readv_task(
      uint64_t conn_id, std::vector<void*>&& data_v,
      std::vector<size_t>&& size_v, std::vector<uint64_t>&& mr_id_v,
      std::vector<FifoItem>&& slot_item_v, size_t num_iovs);
  bool run_raw_one_sided_pipeline(SendConnection* send_group,
                                  SendType send_type,
                                  std::vector<P2PMhandle*> const& mhandle_v,
                                  std::vector<void*> const& local_addr_v,
                                  std::vector<size_t> const& size_v,
                                  std::vector<FifoItem> const& slot_item_v,
                                  size_t num_iovs);
  std::shared_ptr<UnifiedTask> create_net_task(uint64_t conn_id, uint64_t mr_id,
                                               TaskType type, void* data,
                                               size_t size,
                                               FifoItem const& slot_item);
  std::shared_ptr<UnifiedTask> create_ipc_task(uint64_t conn_id, uint64_t mr_id,
                                               TaskType type, void* data,
                                               size_t size,
                                               IpcTransferInfo const& ipc_info);
};
