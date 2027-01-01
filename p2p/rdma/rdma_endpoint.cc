#include "rdma_endpoint.h"
#include "util/debug.h"
#include "util/gpu_rt.h"
#include "util/util.h"
#include <algorithm>

// ── Lifecycle ────────────────────────────────────────────────────────────────
RDMAEndpoint::RDMAEndpoint(int gpu_index, uint64_t port,
                           std::vector<size_t> const& device_ids)
    : gpu_index_(gpu_index), next_peer_id_(0) {
  if (gpu_index != INVALID_GPU) {
    initialize_rdma_ctx_for_gpu(gpu_index, device_ids);
  }

  oob_server_ = std::make_shared<EpollServer>(
      port,
      [this](std::string const& input, std::string& output,
             std::string const& ip, int port,
             int fd) { process_meta(input, output, ip, port, fd); },
      [this](int fd) { discard_incomplete_peers(fd); });
  oob_client_ = std::make_shared<EpollClient>();

  allocator_ = std::make_shared<MemoryAllocator>();
  // A control handshake may open a reverse connection from the server thread.
  if (unlikely(!oob_client_->start())) {
    UCCL_LOG(ERROR) << "Failed to start OOB client";
    throw std::runtime_error("Failed to start OOB client");
  }
  if (unlikely(!oob_server_->start())) {
    UCCL_LOG(ERROR) << "Failed to start OOB server";
    throw std::runtime_error("Failed to start OOB server");
  }
}

RDMAEndpoint::~RDMAEndpoint() {
  if (oob_server_) {
    oob_server_->stop();
  }
  if (oob_client_) {
    oob_client_->stop();
  }
}

// ── Initialization ───────────────────────────────────────────────────────────
bool RDMAEndpoint::initialize_rdma_ctx_for_gpu(
    int gpu_index, std::vector<size_t> const& device_ids) {
  gpu_index_ = gpu_index;

  // Find all devices used by the GPU
  std::vector<size_t> actual_device_ids;
  if (device_ids.size() == 0) {
    actual_device_ids =
        RdmaDeviceManager::instance().get_best_dev_idx(gpu_index);
  } else {
    actual_device_ids = device_ids;
  }

  // Without an RDMA NIC there is nothing to build contexts on. Fail with an
  // error the caller can see instead of tripping the assert in
  // initialize_contexts (or dividing by zero there when asserts are off).
  if (actual_device_ids.empty()) {
    std::string msg = "No RDMA device found for GPU " +
                      std::to_string(gpu_index) +
                      "; select one with UCCL_P2P_RDMA_DEV";
    if (UCCL_P2P_ENABLE_NCCL)
      msg += ", or set UCCL_P2P_TRANSPORT=nccl on hosts without RDMA NICs";
    UCCL_LOG(ERROR) << msg;
    throw std::runtime_error(msg);
  }

  // There are kNICContextNumber context slots. Several NICs can tie for the
  // nearest (e.g. dual-port cards on CPU root ports) and UCCL_P2P_RDMA_DEV can
  // list more; use the first slots' worth instead of tripping the assert in
  // initialize_contexts.
  if (actual_device_ids.size() > kNICContextNumber) {
    std::string names;
    for (size_t i = kNICContextNumber; i < actual_device_ids.size(); ++i) {
      auto dev = RdmaDeviceManager::instance().get_device(actual_device_ids[i]);
      if (!names.empty()) names += ", ";
      names += dev ? dev->name() : std::to_string(actual_device_ids[i]);
    }
    UCCL_LOG(WARN) << "GPU " << gpu_index << " has " << actual_device_ids.size()
                   << " candidate RDMA devices but only " << kNICContextNumber
                   << " context slots; not using " << names;
    actual_device_ids.resize(kNICContextNumber);
  }

  initialize_contexts(actual_device_ids);
  init_compressor();
  UCCL_LOG(INFO, UCCL_RDMA)
      << "RDMAEndpoint initialized with " << contexts_.size()
      << " context(s) for GPU " << gpu_index;

  for (auto dev : actual_device_ids) {
    auto device = RdmaDeviceManager::instance().get_device(dev);
    std::cout << "GPU " << gpu_index << " uses device " << dev << " ("
              << device->name() << ")" << std::endl;
  }
  return true;
}

void RDMAEndpoint::initialize_contexts(std::vector<size_t> const& device_ids) {
  auto& device_manager = RdmaDeviceManager::instance();
  assert(!device_ids.empty() && device_ids.size() <= kNICContextNumber);

  // Share RdmaContext objects across context slots that map to the same
  // physical NIC device.  Each unique ibv_context + ibv_pd triggers a
  // separate memory registration (ibv_reg_mr or ibv_reg_dmabuf_mr).
  // With DMA-BUF, each registration creates a GPU DMA mapping VA entry;
  // with nvidia_peermem, each registration pins GPU pages under a separate
  // PD.  Sharing avoids exhausting these resources when multiple
  // subsystems (DeepEP, NCCL, NIXL) co-exist on the same GPU+NIC.
  std::unordered_map<size_t, std::shared_ptr<RdmaContext>> device_ctx_map;
  int unique_count = 0;

  for (int i = 0; i < kNICContextNumber; ++i) {
    size_t device_id = device_ids[i % device_ids.size()];

    auto it = device_ctx_map.find(device_id);
    if (it != device_ctx_map.end()) {
      // Same device as an earlier context - share it.
      contexts_.push_back(it->second);
      UCCL_LOG(INFO, UCCL_RDMA)
          << "RDMAEndpoint: Context " << i << " shares device " << device_id
          << " (" << device_manager.get_device(device_id)->name() << ")";
      continue;
    }

    auto device = device_manager.get_device(device_id);
    if (!device) {
      UCCL_LOG(ERROR) << "Error: Device " << device_id << " not found";
      throw std::runtime_error("Device " + std::to_string(device_id) +
                               " not found");
    }
    auto context = std::make_shared<RdmaContext>(device, contexts_.size());
    contexts_.push_back(context);
    device_ctx_map[device_id] = context;
    unique_count++;
    UCCL_LOG(INFO, UCCL_RDMA)
        << "RDMAEndpoint: Created context " << i << " for device " << device_id
        << " (" << device->name() << ")";
  }

  assert(contexts_.size() == kNICContextNumber);
  UCCL_LOG(INFO, UCCL_RDMA)
      << "RDMAEndpoint: " << kNICContextNumber << " context slots, "
      << unique_count << " unique device(s)";
}

std::shared_ptr<RdmaContext> RDMAEndpoint::get_context_by_channel_id(
    uint32_t channel_id) const {
  return contexts_[channel_id_to_context_id(channel_id)];
}

// Subranges borrow their parent's registrations. Only their owner uses
// this deleter, including when a later NIC fails to register.
static std::shared_ptr<RegMemBlock> own_peer_mrs(
    std::shared_ptr<RegMemBlock> block) {
  return {block.get(), [block](RegMemBlock*) mutable {
            RDMAEndpoint::dereg_mem(std::move(block));
          }};
}

void RDMAEndpoint::init_compressor() {
  auto storage = Compressor::get_instance().get_compress_buffer();
  if (!storage) return;
  if (uccl::get_dev_idx(storage->addr) != gpu_index_) {
    UCCL_LOG(WARN) << "GPU " << gpu_index_
                   << " has no compression buffers: its writes go uncompressed "
                      "and compress_only writes fail";
    return;
  }
  // The codec storage is process-wide, but each endpoint has its own PDs.
  auto block = own_peer_mrs(std::make_shared<RegMemBlock>(
      storage->addr, storage->size, MemoryType::GPU));
  if (reg_mem(block)) {
    compress_buffer_ = std::move(block);
  } else {
    UCCL_LOG(ERROR) << "Failed to register compression buffer";
  }
}

std::shared_ptr<RegMemBlock> RDMAEndpoint::new_decompress_buffer() {
  Compressor& compressor = Compressor::get_instance();
  auto preallocated = compressor.get_decompress_buffer();
  if (!preallocated || uccl::get_dev_idx(preallocated->addr) != gpu_index_)
    return nullptr;

  // The codec and its preallocation are shared by all endpoints in the
  // process. An extra buffer can outlive the peer that borrowed the first.
  static std::mutex pool_mu;
  static bool first_busy = false;
  static size_t extras = 0;
  struct Lease {
    bool first;
    std::shared_ptr<RegMemBlock> block;
    ~Lease() {
      block.reset();
      std::lock_guard lock(pool_mu);
      if (first)
        first_busy = false;
      else
        --extras;
    }
  };

  std::unique_lock lock(pool_mu);
  if (first_busy && extras + 1 >= kDecompressMaxBytes / preallocated->size) {
    UCCL_LOG(WARN) << "No decompression buffer left: writes go uncompressed "
                      "and compress_only writes fail; raise "
                      "UCCL_P2P_DECOMPRESS_MAX_BYTES to change that";
    return nullptr;
  }
  auto lease = std::make_shared<Lease>();
  lease->first = !first_busy;
  if (lease->first)
    first_busy = true;
  else
    ++extras;
  lock.unlock();

  // Borrow the storage only. Each endpoint registers its own descriptor
  // against its own protection domains on the OOB server thread.
  GPU_RT_CHECK(gpuSetDevice(gpu_index_));
  // Without a buffer the peer sends uncompressed, so do not let a failure here
  // end the handshake.
  try {
    lease->block = own_peer_mrs(
        lease->first
            ? std::make_shared<RegMemBlock>(preallocated->addr,
                                            preallocated->size, MemoryType::GPU)
            : allocator_->allocate(preallocated->size, MemoryType::GPU));
  } catch (std::runtime_error const& e) {
    UCCL_LOG(ERROR) << "No decompression buffer for this peer: " << e.what();
    return nullptr;
  }
  if (!reg_mem(lease->block)) {
    UCCL_LOG(ERROR) << "Failed to register decompression buffer";
    return nullptr;
  }
  return {lease, lease->block.get()};
}

// ── Accessors ────────────────────────────────────────────────────────────────
int RDMAEndpoint::gpu_index() const { return gpu_index_; }

size_t RDMAEndpoint::context_count() const { return contexts_.size(); }

// ── Memory registration ──────────────────────────────────────────────────────
bool RDMAEndpoint::reg_mem(std::shared_ptr<RegMemBlock> reg_block) {
  if (unlikely(!reg_block)) {
    UCCL_LOG(ERROR) << "Error: reg_mem called with null reg_block";
    return false;
  }

  // Register once per unique RdmaContext (contexts sharing the same NIC
  // device are the same shared_ptr - see initialize_contexts).  This avoids
  // redundant MR registrations that waste resources: with DMA-BUF, each
  // duplicate consumes a GPU DMA mapping VA slot; with nvidia_peermem,
  // each duplicate pins the same pages again under a separate PD.
  std::unordered_map<RdmaContext*, struct ibv_mr*> registered;
  for (size_t context_id = 0; context_id < contexts_.size(); ++context_id) {
    auto context = contexts_[context_id];
    if (unlikely(!context)) {
      UCCL_LOG(ERROR) << "Error: context at context_id " << context_id
                      << " is null";
      return false;
    }

    auto it = registered.find(context.get());
    if (it != registered.end()) {
      // Same NIC device - reuse the already-registered MR.
      reg_block->set_mr_by_context_id(context_id, it->second);
      continue;
    }

    struct ibv_mr* mr = context->reg_mem(reg_block->addr, reg_block->size);

    if (unlikely(!mr)) {
      UCCL_LOG(ERROR) << "Error: ibv_reg_mr failed for block at "
                      << reg_block->addr << " size " << reg_block->size
                      << " context_id " << context_id;
      return false;
    }
    reg_block->set_mr_by_context_id(context_id, mr);
    registered[context.get()] = mr;
  }

  return true;
}

bool RDMAEndpoint::dereg_mem(std::shared_ptr<RegMemBlock> reg_block) {
  if (unlikely(!reg_block)) {
    UCCL_LOG(ERROR) << "Error: dereg_mem called with null reg_block";
    return false;
  }
  // Deduplicate MR pointers - shared contexts have the same MR in
  // multiple slots, so we must not double-free.
  for (uint32_t ctx = 0; ctx < kNICContextNumber; ++ctx) {
    auto* mr = reg_block->get_mr_by_context_id(ctx);
    if (!mr) continue;
    for (uint32_t i = ctx; i < kNICContextNumber; ++i) {
      if (reg_block->get_mr_by_context_id(i) == mr)
        reg_block->set_mr_by_context_id(i, nullptr);
    }
    RdmaContext::dereg_mem(mr);
  }
  return true;
}

void RDMAEndpoint::prepare_compress_ctx(void* const data, size_t const len,
                                        CompressCtx compress_ctx) {
  if (compress_buffer_)
    Compressor::get_instance().prepare_split_context(data, len, compress_ctx);
}

int RDMAEndpoint::uccl_regmr(void* const data, size_t const len,
                             MRArray& mr_array,
                             std::vector<MrCacheHandleRef>& cache_refs,
                             CompressCtx compress_ctx) {
  if (unlikely(!data)) {
    UCCL_LOG(ERROR) << "Error: uccl_regmr called with null data";
    return -1;
  }
  prepare_compress_ctx(data, len, compress_ctx);
  // Register once per unique RdmaContext to avoid redundant MR
  // registrations: with DMA-BUF each duplicate consumes a GPU DMA mapping
  // VA slot; with nvidia_peermem each duplicate re-pins pages under a
  // separate PD.  On single-NIC systems all 4 context slots share one
  // RdmaContext, reducing registrations from 4 to 1.
  cache_refs.clear();
  std::unordered_map<RdmaContext*, struct ibv_mr*> registered;
  for (size_t context_id = 0; context_id < contexts_.size(); ++context_id) {
    auto context = contexts_[context_id];
    if (unlikely(!context)) {
      UCCL_LOG(ERROR) << "Error: context at context_id " << context_id
                      << " is null";
      for (auto const& ref : cache_refs) {
        ref.context->release_cached_mr(ref.entry);
      }
      cache_refs.clear();
      return -1;
    }

    auto it = registered.find(context.get());
    if (it != registered.end()) {
      // Same NIC device - reuse the already-registered MR.
      mr_array.set_key_by_context_id(context_id, it->second);
      continue;
    }

    MrCacheEntry* entry = context->acquire_cached_mr(data, len);
    struct ibv_mr* mr = entry ? entry->mr : nullptr;

    if (unlikely(!mr)) {
      UCCL_LOG(ERROR) << "Error " << errno << " " << strerror(errno)
                      << ": ibv_reg_mr_iova2 failed for data at " << data
                      << " size " << len << " context_id " << context_id;
      for (auto const& ref : cache_refs) {
        ref.context->release_cached_mr(ref.entry);
      }
      cache_refs.clear();
      return -1;
    }

    // Store the MR in the mr_map using context_id as key
    mr_array.set_key_by_context_id(context_id, mr);
    registered[context.get()] = mr;
    cache_refs.push_back({context, entry});
  }

  return 0;
}

void RDMAEndpoint::uccl_deregmr(
    std::vector<MrCacheHandleRef> const& cache_refs) {
  for (auto const& ref : cache_refs) {
    if (likely(ref.context != nullptr)) {
      ref.context->release_cached_mr(ref.entry);
    }
  }
}

// ── Connection setup ─────────────────────────────────────────────────────────
void RDMAEndpoint::add_peer_oob_meta(
    std::unordered_map<uint64_t, std::shared_ptr<OOBMetaData>> const&
        new_meta) {
  for (auto const& [peer_id, meta_ptr] : new_meta) {
    peer_oob_meta_[peer_id] = meta_ptr;
  }
}

uint16_t RDMAEndpoint::get_p2p_listen_port() { return oob_server_->get_port(); }

int RDMAEndpoint::get_p2p_listen_fd() { return oob_server_->get_listen_fd(); }

std::shared_ptr<EpollClient> RDMAEndpoint::get_oob_client() {
  return oob_client_;
}

std::string RDMAEndpoint::get_oob_conn_key(uint64_t peer_id) {
  std::shared_lock<std::shared_mutex> lock(peer_oob_conn_keys_mutex_);
  auto it = peer_oob_conn_keys_.find(peer_id);
  return (it != peer_oob_conn_keys_.end()) ? it->second : "";
}

ConnID RDMAEndpoint::uccl_connect(int remote_gpuidx, std::string remote_ip,
                                  uint16_t remote_port) {
  int32_t current_send_peer_id =
      next_peer_id_.fetch_add(1, std::memory_order_relaxed);

  assert(gpu_index_ != INVALID_GPU);

  add_peer_oob_meta({{current_send_peer_id,
                      std::make_shared<OOBMetaData>(remote_ip, remote_port)}});
  UCCL_LOG(INFO, UCCL_RDMA)
      << "remote_gpuidx: " << remote_gpuidx << ", remote_ip: " << remote_ip
      << ", remote_port: " << remote_port;
  ConnID conn_id;
  if (build_connect(current_send_peer_id) < 0) {  // sync mode (default)
    // Same sentinel as an aborted uccl_accept(): callers reject UINT64_MAX.
    conn_id.context = nullptr;
    conn_id.peer_id = UINT64_MAX;
    conn_id.sock_fd = -1;
    conn_id.dev = 0;
    return conn_id;
  }
  conn_id.context =
      reinterpret_cast<void*>(static_cast<intptr_t>(current_send_peer_id));
  conn_id.peer_id = current_send_peer_id;
  return conn_id;
}

int RDMAEndpoint::build_connect(uint64_t peer_id, bool sync, int timeout_ms) {
  // Each attempt has an OOB connection of its own: the client matches a
  // response to a request by their order on the connection, and the server
  // matches data channels to a control channel by its source port.
  std::string const oob_con = build_oob_connect(peer_id, timeout_ms);
  if (oob_con.empty()) return -1;
  // The group is registered only on success, so a failed attempt leaves
  // nothing for send_routine to poll.
  auto group = new_send_group();
  if (!build_control_channel(oob_con, peer_id, group, sync, timeout_ms) ||
      !build_data_channels(oob_con, peer_id, group, sync, timeout_ms)) {
    // The callbacks still waiting on the connection own the group and its
    // channels; closing it releases them and drops any later response.
    oob_client_->disconnect(oob_con);
    return -1;
  }
  {
    std::unique_lock<std::shared_mutex> lock(send_channel_mutex_);
    send_channel_groups_.emplace(peer_id, std::move(group));
  }
  // Store conn_key for later use (e.g., notifications)
  std::unique_lock<std::shared_mutex> lock(peer_oob_conn_keys_mutex_);
  peer_oob_conn_keys_[peer_id] = oob_con;
  return static_cast<int>(peer_id);
}

std::string const RDMAEndpoint::build_oob_connect(uint64_t peer_id,
                                                  int timeout_ms) {
  auto const& item = peer_oob_meta_.find(peer_id);
  std::shared_ptr<OOBMetaData> ip_port_ptr = item->second;
  auto const deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  // A failed connect is retried once a second. Every attempt and every wait
  // shares this deadline, and connect_unshared fails rather than return a
  // connection after it.
  for (;;) {
    if (std::chrono::steady_clock::now() >= deadline) {
      UCCL_LOG(ERROR) << "Timeout connecting to the OOB server "
                      << ip_port_ptr->server_ip << ":"
                      << ip_port_ptr->server_port << " for peer " << peer_id;
      return "";
    }
    std::string oob_con = oob_client_->connect_unshared(
        ip_port_ptr->server_ip, ip_port_ptr->server_port, deadline);
    if (!oob_con.empty()) return oob_con;
    std::this_thread::sleep_for(std::min<std::chrono::steady_clock::duration>(
        std::chrono::seconds(1), deadline - std::chrono::steady_clock::now()));
  }
}

bool RDMAEndpoint::build_control_channel(
    std::string const& oob_con, uint64_t peer_id,
    std::shared_ptr<SendConnection> const& group, bool sync, int timeout_ms) {
  auto ctrl_mem = own_peer_mrs(allocator_->allocate(
      kWriteMetaRingBytes, MemoryType::HOST, contexts_[0]));
  auto control_channel = std::make_shared<SendControlChannel>(
      contexts_[0], ctrl_mem, kControlChannelID);
  auto ctrl_info = std::make_shared<RemoteMemInfo>(ctrl_mem);

  // Include OOB server port for back-connection (notifications)
  MetaInfoToExchange ctrl_meta(
      INVALID_PEER_ID, kControlChannelID, control_channel->get_local_meta(),
      ctrl_info, ChannelType::Control, gpu_index_, oob_server_->get_port());
  std::shared_ptr<RegMemBlock> ack_ring;
  Compressor& compressor = Compressor::get_instance();
  // The ACK ring asks the peer for a decompression buffer, so only a sender
  // that is going to compress has one.
  if (compress_buffer_ &&
      compressor.get_compress_strategy() == CompressStrategy::kSplitOnly) {
    ack_ring = own_peer_mrs(
        allocator_->allocate(kAckRingBytes, MemoryType::HOST, contexts_[0]));
    ctrl_meta.ack_ring_meta = RemoteMemInfo(*ack_ring);
  }

  UCCL_LOG(INFO, UCCL_RDMA)
      << "Control Meta: " << ctrl_meta
      << " Local Channel Meta: " << control_channel->get_local_meta()
      << std::endl;

  std::string ctrl_serialized_meta = serialize(ctrl_meta);

  auto promise = std::make_shared<std::promise<void>>();
  std::future<void> future = promise->get_future();

  bool sent = oob_client_->send_meta(
      oob_con, ctrl_serialized_meta,
      [this, control_channel, ctrl_mem, ack_ring, promise,
       group](std::string const& response) mutable {
        MetaInfoToExchange response_meta =
            deserialize<MetaInfoToExchange>(response);
        control_channel->establish_channel(response_meta.channel_meta);
        // Bind WriteReqMeta ring: local mirror (this connection's own) +
        // remote slot table on the peer receiver.
        if (ack_ring) {
          control_channel->bind_write_meta_ring(
              ctrl_mem, response_meta.write_meta_ring_meta);
        }
        group->set_control_channel(std::move(control_channel));
        if (ack_ring) {
          group->set_local_compression_buffers(std::move(ack_ring),
                                               compress_buffer_);
          group->set_remote_decompress_buf(response_meta.decompress_buf_meta);
        }
        promise->set_value();  // no try/catch; fail-fast
      });

  if (!sent) {
    UCCL_LOG(ERROR) << "Failed to send control channel metadata for peer "
                    << peer_id;
    return false;
  }

  if (!sync) {
    return true;
  }

  if (future.wait_for(std::chrono::milliseconds(timeout_ms)) ==
      std::future_status::timeout) {
    UCCL_LOG(ERROR) << "Timeout waiting for control channel handshake for peer "
                    << peer_id;
    return false;
  }

  UCCL_LOG(INFO, UCCL_RDMA)
      << "Control channel handshake completed successfully for peer "
      << peer_id;

  return true;
}

bool RDMAEndpoint::build_data_channels(
    std::string const& oob_con, uint64_t peer_id,
    std::shared_ptr<SendConnection> const& group, bool sync, int timeout_ms) {
  std::vector<std::future<void>> futures;
  futures.reserve(kQpNumPerChannel);

  for (int i = 0; i < kQpNumPerChannel; i++) {
    uint32_t channel_id = i + 1;

    auto channel = std::make_shared<RDMADataChannel>(
        get_context_by_channel_id(channel_id), channel_id);

    MetaInfoToExchange meta(INVALID_PEER_ID, channel_id,
                            channel->get_local_meta(), nullptr,
                            ChannelType::Data, gpu_index_);

    UCCL_LOG(INFO, UCCL_RDMA) << meta << std::endl;
    std::string serialized_meta = serialize(meta);

    auto promise = std::make_shared<std::promise<void>>();
    futures.emplace_back(promise->get_future());

    bool sent = oob_client_->send_meta(
        oob_con, serialized_meta,
        [this, channel, channel_id, promise,
         group](std::string const& response) {
          uint64_t peer_rank =
              this->handle_send_meta_response(channel, response);
          group->add_channel(channel_id, channel);
          promise->set_value();  // no try/catch; fail-fast
        });

    if (!sent) {
      UCCL_LOG(ERROR) << "Failed to send metadata for channel " << channel_id;
      return false;
    }
  }

  if (!sync) {
    UCCL_LOG(INFO, UCCL_RDMA)
        << "Data channels async build initiated for peer " << peer_id;
    return true;
  }

  auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

  for (size_t i = 0; i < futures.size(); i++) {
    auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
        deadline - std::chrono::steady_clock::now());

    if (remaining.count() <= 0 ||
        futures[i].wait_for(remaining) == std::future_status::timeout) {
      UCCL_LOG(ERROR) << "Timeout waiting for channel " << (i + 1)
                      << " to complete";
      return false;
    }

    try {
      futures[i].get();
    } catch (std::future_error const&) {
      // The response callback owns the promise and was dropped without running
      // to completion, as happens when the OOB connection closes.
      UCCL_LOG(ERROR) << "Handshake dropped before channel " << (i + 1)
                      << " completed";
      return false;
    }
  }

  UCCL_LOG(INFO, UCCL_RDMA)
      << "All " << kQpNumPerChannel
      << " data channels built successfully for peer " << peer_id;

  return true;
}

uint64_t RDMAEndpoint::handle_send_meta_response(
    std::shared_ptr<RDMADataChannel> channel, std::string const& response) {
  // Deserialize response as MetaInfoToExchange
  MetaInfoToExchange response_meta = deserialize<MetaInfoToExchange>(response);
  UCCL_LOG(INFO, UCCL_RDMA) << response_meta;
  channel->establish_channel(response_meta.channel_meta);
  return response_meta.peer_id;
}

ConnID RDMAEndpoint::uccl_accept(std::string& remote_ip, int* remote_gpuidx) {
  AcceptedMeta accepted;
  // Sentinel: callers reject a ConnID carrying UINT64_MAX, so an accept
  // aborted by stop_accept() is reported as invalid instead of looking like a
  // real connection to peer 0 (which then waits forever for channel metadata).
  uint64_t peer_id = UINT64_MAX;

  // Block until there's an accepted connection
  while (!stop_accept_.load(std::memory_order_acquire)) {
    {
      {
        std::unique_lock<std::shared_mutex> lock(accepted_meta_mutex_);
        // Look past peers that are still connecting. One that died meanwhile
        // never becomes ready.
        auto it = std::find_if(
            accepted_meta_.begin(), accepted_meta_.end(),
            [this](auto const& entry) {
              return get_or_create_recv_group(entry.first)->channel_count() ==
                     kQpNumPerChannel + 1;
            });
        if (it != accepted_meta_.end()) {
          peer_id = it->first;
          accepted = it->second;
          accepted_meta_.erase(it);
          UCCL_LOG(INFO, UCCL_RDMA)
              << "Accepted connection: peer_id=" << peer_id
              << ", ip=" << accepted.ip << ", port=" << accepted.port
              << ", gpu_id=" << accepted.gpu_id;
          break;
        }
      }
    }
    // Wait before checking again
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  if (peer_id == UINT64_MAX) {
    ConnID conn_id;
    conn_id.context = nullptr;
    conn_id.peer_id = UINT64_MAX;
    conn_id.sock_fd = -1;
    conn_id.dev = 0;
    return conn_id;
  }
  UCCL_LOG(INFO, UCCL_RDMA)
      << "Done Accepted connection: peer_id=" << peer_id
      << ", ip=" << accepted.ip << ", port=" << accepted.port
      << ", gpu_id=" << accepted.gpu_id;
  // Assign output parameters
  remote_ip = accepted.ip;
  if (remote_gpuidx != nullptr) {
    *remote_gpuidx = accepted.gpu_id;
  }

  // Create and return ConnID
  ConnID conn_id;
  conn_id.context = reinterpret_cast<void*>(static_cast<intptr_t>(peer_id));
  conn_id.peer_id = peer_id;
  conn_id.sock_fd = 0;
  return conn_id;
}

void RDMAEndpoint::process_meta(std::string const& input, std::string& output,
                                std::string const& client_ip, int client_port,
                                int fd) {
  {
    NotifyMsg notify_msg;
    if (deserialize_notify_msg(input, notify_msg)) {
      UCCL_LOG(INFO, UCCL_RDMA)
          << "process_meta: Received notification from " << notify_msg.name
          << " (" << notify_msg.msg.size() << " bytes)";
      notifications.push(std::move(notify_msg));
      output = "";
      return;
    }
  }

  MetaInfoToExchange meta = deserialize<MetaInfoToExchange>(input);
  UCCL_LOG(INFO, UCCL_RDMA)
      << "Received from " << client_ip << ":" << client_port << " - " << meta;

  auto context_id = channel_id_to_context_id(meta.channel_id);
  std::shared_ptr<RdmaContext> ctx_ptr = contexts_[context_id];

  if (meta.flag == ChannelType::Control) {
    uint64_t actual_peer_id =
        next_peer_id_.fetch_add(1, std::memory_order_relaxed);

    auto ctrl_mem = own_peer_mrs(
        allocator_->allocate(kWriteMetaRingBytes, MemoryType::HOST, ctx_ptr));
    UCCL_LOG(INFO, UCCL_RDMA)
        << "process_meta: Allocated " << ctrl_mem->size
        << " bytes for recv control channel ring buffer at " << ctrl_mem->addr;

    auto recv_ctrl_channel = std::make_shared<RecvControlChannel>(
        ctx_ptr, meta, ctrl_mem, meta.channel_id);
    // Receiver owns the authoritative WriteReqMeta ring. Slots are numbered
    // per connection, so the ring is too.
    std::shared_ptr<RegMemBlock> decompress_buf;
    if (meta.ack_ring_meta.length != 0)
      decompress_buf = new_decompress_buffer();
    if (decompress_buf) recv_ctrl_channel->bind_write_meta_ring(ctrl_mem);

    // Create response (include our OOB port for potential future use)
    RemoteMemInfo ctrl_info(ctrl_mem);
    MetaInfoToExchange response(
        INVALID_PEER_ID, meta.channel_id, recv_ctrl_channel->get_local_meta(),
        nullptr, ChannelType::Control, gpu_index_, oob_server_->get_port());
    response.mem_meta = ctrl_info;
    if (decompress_buf) {
      response.decompress_buf_meta = RemoteMemInfo(*decompress_buf);
      response.write_meta_ring_meta = ctrl_info;
    }
    UCCL_LOG(INFO, UCCL_RDMA)
        << "response (control channel):::::::" << response;
    output = serialize(response);

    auto group = get_or_create_recv_group(actual_peer_id);
    {
      std::unique_lock lock(recv_channel_mutex_);
      group->set_control_channel(std::move(recv_ctrl_channel));
      group->set_remote_ack_ring(meta.ack_ring_meta);
      group->set_decompress_buffer(std::move(decompress_buf));
    }

    // Store accepted connection metadata
    {
      std::unique_lock<std::shared_mutex> lock(accepted_meta_mutex_);
      PendingPeer accepted;
      accepted.setup_fd = fd;
      accepted.ip = client_ip;
      accepted.port = static_cast<uint16_t>(client_port);
      accepted.gpu_id = meta.gpu_id;
      accepted.peer_id = actual_peer_id;
      accepted_meta_[actual_peer_id] = accepted;
      UCCL_LOG(INFO, UCCL_RDMA)
          << "Stored accepted connection: peer_id=" << actual_peer_id
          << ", ip=" << client_ip << ", port=" << client_port
          << ", gpu_id=" << meta.gpu_id;
    }

    if (meta.oob_port > 0) {
      std::string rev_conn_key =
          oob_client_->connect_to_server(client_ip, meta.oob_port);
      if (!rev_conn_key.empty()) {
        std::unique_lock<std::shared_mutex> lock(peer_oob_conn_keys_mutex_);
        peer_oob_conn_keys_[actual_peer_id] = rev_conn_key;
        UCCL_LOG(INFO, UCCL_RDMA)
            << "Established reverse connection to " << client_ip << ":"
            << meta.oob_port << " for peer_id=" << actual_peer_id
            << ", conn_key=" << rev_conn_key;
      } else {
        UCCL_LOG(WARN) << "Failed to establish reverse connection to "
                       << client_ip << ":" << meta.oob_port;
      }
    }
  } else {
    // Data channel
    std::shared_ptr<RDMADataChannel> new_channel =
        std::make_shared<RDMADataChannel>(ctx_ptr, meta.channel_meta,
                                          meta.channel_id);
    // Create response (echo back the same data)
    MetaInfoToExchange response(INVALID_PEER_ID, meta.channel_id,
                                new_channel->get_local_meta(), nullptr,
                                ChannelType::Data, gpu_index_);
    UCCL_LOG(INFO, UCCL_RDMA) << "response:::::::" << response;
    output = serialize(response);
    std::unique_lock lock(accepted_meta_mutex_);
    for (auto& [peer_id, peer] : accepted_meta_) {
      if (peer.setup_fd != fd || peer.gpu_id != meta.gpu_id) continue;
      auto group = get_or_create_recv_group(peer_id);
      group->add_channel(meta.channel_id, std::move(new_channel));
      // A ready peer can wait for accept after the OOB socket closes.
      if (group->channel_count() == kQpNumPerChannel + 1) peer.setup_fd = -1;
      return;
    }
    throw std::runtime_error("Data channel has no pending control handshake");
  }
}

void RDMAEndpoint::stop_accept() {
  stop_accept_.store(true, std::memory_order_release);
}

// ── SendConnection group registry ────────────────────────────────────────────
std::shared_ptr<SendConnection> RDMAEndpoint::new_send_group() const {
  auto* ctx =
      (!contexts_.empty() && contexts_[0]) ? contexts_[0]->get_ctx() : nullptr;
  double link_bw =
      uccl::cc::get_link_bandwidth_bps(ctx, "UCCL_P2P_RDMA_LINK_GBPS");
  return std::make_shared<SendConnection>(link_bw);
}

std::shared_ptr<SendConnection> RDMAEndpoint::get_send_group(
    uint64_t peer_id) const {
  std::shared_lock<std::shared_mutex> lock(send_channel_mutex_);
  auto it = send_channel_groups_.find(peer_id);
  if (unlikely(it == send_channel_groups_.end())) {
    throw std::runtime_error("Send channel group not found for peer_id: " +
                             std::to_string(peer_id));
  }
  return it->second;
}

// ── RecvConnection group registry ────────────────────────────────────────────
std::shared_ptr<RecvConnection> RDMAEndpoint::get_or_create_recv_group(
    uint64_t peer_id) {
  {
    std::shared_lock read_lock(recv_channel_mutex_);
    auto it = recv_channel_groups_.find(peer_id);
    if (it != recv_channel_groups_.end()) {
      return it->second;
    }
  }
  {
    std::unique_lock write_lock(recv_channel_mutex_);
    auto [it, inserted] = recv_channel_groups_.try_emplace(
        peer_id,
        std::make_shared<RecvConnection>());  // try_emplace constructs only
                                              // if inserting
    return it->second;
  }
}

void RDMAEndpoint::discard_incomplete_peers(int fd) {
  // One OOB socket can carry multiple peer handshakes.
  std::vector<uint64_t> abandoned;
  {
    std::unique_lock lock(accepted_meta_mutex_);
    for (auto it = accepted_meta_.begin(); it != accepted_meta_.end();) {
      if (it->second.setup_fd == fd) {
        abandoned.push_back(it->first);
        it = accepted_meta_.erase(it);
      } else {
        ++it;
      }
    }
  }
  for (auto peer_id : abandoned) remove_peer(peer_id);
}

// ── One-sided transfer and completion ────────────────────────────────────────
int64_t RDMAEndpoint::write_or_read(std::shared_ptr<RDMASendRequest> req) {
  auto send_group = get_send_group(req->to_peer_id);
  int64_t wr_id = -1;

  // Blocking call until send succeeds
  while (wr_id < 0) {
    // UCCL_LOG(INFO, UCCL_RDMA) << "RDMAEndpoint::write - Attempting to send
    // to peer_id:
    // "
    //           << peer_id;
    wr_id = send_group->post_write_or_read(req);
    if (wr_id == SendConnection::kPostError) return wr_id;

    if (wr_id < 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(10));
    }
  }

  return wr_id;
}

void RDMAEndpoint::check_send_complete(uint64_t peer_id, int64_t wr_id) {
  UCCL_LOG(INFO, UCCL_RDMA)
      << "check_send_complete - peer_id: " << peer_id << ", wr_id: " << wr_id;

  auto send_group = get_send_group(peer_id);
  while (!send_group->check_completion(wr_id)) {
    std::this_thread::sleep_for(std::chrono::microseconds(1));
  }
  UCCL_LOG(INFO, UCCL_RDMA)
      << "check_send_complete - Completed for peer_id: " << peer_id
      << ", wr_id: " << wr_id;
}

bool RDMAEndpoint::check_send_complete_once(uint64_t peer_id, int64_t wr_id) {
  // UCCL_LOG(INFO, UCCL_RDMA) << "check_send_complete - peer_id: " << peer_id
  //           << ", wr_id: " << wr_id;
  return get_send_group(peer_id)->check_completion(wr_id);
}

bool RDMAEndpoint::send_request_failed(uint64_t peer_id, int64_t wr_id) {
  std::shared_lock<std::shared_mutex> lock(send_channel_mutex_);
  auto it = send_channel_groups_.find(peer_id);
  if (unlikely(it == send_channel_groups_.end())) return true;
  return it->second->request_failed(wr_id);
}

SendConnection* RDMAEndpoint::get_send_group_raw(uint64_t peer_id) {
  std::shared_lock<std::shared_mutex> lock(send_channel_mutex_);
  auto it = send_channel_groups_.find(peer_id);
  if (it == send_channel_groups_.end()) return nullptr;
  return it->second.get();
}

void RDMAEndpoint::remove_peer(uint64_t peer_id) {
  // Destroying a group closes its QPs and CQs, so do it after the locks drop.
  std::shared_ptr<SendConnection> send_group;
  std::shared_ptr<RecvConnection> recv_group;
  {
    std::unique_lock<std::shared_mutex> lock(send_channel_mutex_);
    if (auto node = send_channel_groups_.extract(peer_id)) {
      send_group = std::move(node.mapped());
    }
  }
  {
    std::unique_lock<std::shared_mutex> lock(recv_channel_mutex_);
    if (auto node = recv_channel_groups_.extract(peer_id)) {
      recv_group = std::move(node.mapped());
    }
  }
  std::string oob_con;
  {
    std::unique_lock<std::shared_mutex> lock(peer_oob_conn_keys_mutex_);
    if (auto node = peer_oob_conn_keys_.extract(peer_id)) {
      oob_con = std::move(node.mapped());
    }
  }
  // A peer this endpoint connected to has an OOB connection of its own. An
  // accepted peer uses the one shared by every peer from its host.
  if (send_group) oob_client_->disconnect(oob_con);
}

// ── Polling and batching ─────────────────────────────────────────────────────
void RDMAEndpoint::recv_routine() {
  std::shared_lock<std::shared_mutex> lock(recv_channel_mutex_);
  for (auto& [peer_id, recv_group] : recv_channel_groups_) {
    if (recv_group) recv_group->recv_routine();
  }
}

void RDMAEndpoint::send_routine() {
  std::shared_lock<std::shared_mutex> lock(send_channel_mutex_);
  for (auto& [peer_id, send_group] : send_channel_groups_) {
    if (send_group) send_group->send_routine();
  }
}

void RDMAEndpoint::flush_all_sends() {
  std::shared_lock<std::shared_mutex> lock(send_channel_mutex_);
  for (auto& [peer_id, send_group] : send_channel_groups_) {
    if (send_group) send_group->flush_batches();
  }
}

void RDMAEndpoint::create_unified_p2p_socket() {}
