#include "rdma_connection.h"
#include "util/debug.h"
#include "util/util.h"
#include "wr_id.h"
#include <cerrno>

static constexpr uint32_t compressed_write_slot(int64_t wr_id) {
  return static_cast<uint64_t>(wr_id) % kAckRingDepth;
}

// ── RDMAConnection: Lifecycle ────────────────────────────────────────────────

RDMAConnection::RDMAConnection() : last_channel_id_(0) {}

RDMAConnection::~RDMAConnection() = default;

// ── RDMAConnection: Channel registry ─────────────────────────────────────────

void RDMAConnection::add_channel(uint32_t channel_id,
                                 std::shared_ptr<RDMADataChannel> channel) {
  if (!channel) {
    throw std::invalid_argument("add_channel called with null channel");
  }
  std::unique_lock<std::shared_mutex> lock(mutex_);

  channels_[channel_id] = std::move(channel);
}

std::shared_ptr<RDMADataChannel> RDMAConnection::get_channel(
    uint32_t channel_id) const {
  std::shared_lock<std::shared_mutex> lock(mutex_);
  auto it = channels_.find(channel_id);
  if (it == channels_.end()) return nullptr;
  return it->second;
}

size_t RDMAConnection::channel_count() const {
  std::shared_lock<std::shared_mutex> lock(mutex_);
  return channels_.size();
}

std::unordered_map<uint32_t, std::shared_ptr<RDMADataChannel>> const&
RDMAConnection::channels() const {
  mutex_.lock_shared();
  mutex_.unlock_shared();  // just to annotate read lock expected
  return channels_;
}

// ── RDMAConnection: Channel selection ────────────────────────────────────────

std::pair<uint32_t, uint64_t>
RDMAConnection::select_next_channel_round_robin() {
  // Get the total number of channels
  size_t num_channels = RDMAConnection::channel_count();
  if (unlikely(num_channels == 0)) {
    UCCL_LOG(WARN)
        << "RDMAConnection: No channels available for round-robin selection";
    return {0, 0};
  }

  // Round-robin: get next channel_id
  uint32_t current_id = last_channel_id_.load(std::memory_order_relaxed);
  uint32_t next_id = (current_id) % num_channels + 1;
  last_channel_id_.store(next_id, std::memory_order_relaxed);

  // Get the channel by channel_id
  auto channel = get_channel(next_id);
  if (unlikely(!channel)) {
    UCCL_LOG(WARN) << "RDMAConnection: Channel not found for channel_id "
                   << next_id << " num_channels " << num_channels;
    return {0, 0};
  }

  uint64_t context_id = channel->get_context_id();
  return {next_id, context_id};
}

std::pair<uint32_t, uint64_t> RDMAConnection::select_next_channel_random() {
  // Get the total number of channels
  size_t num_channels = RDMAConnection::channel_count();
  if (unlikely(num_channels == 0)) {
    UCCL_LOG(WARN)
        << "RDMAConnection: No channels available for random selection";
    return {0, 0};
  }

  // Random selection: generate random channel_id in range [1, num_channels]
  static thread_local std::mt19937 rng(std::random_device{}());
  std::uniform_int_distribution<uint32_t> dist(1, num_channels);
  uint32_t random_id = dist(rng);

  // Get the channel by channel_id
  auto channel = get_channel(random_id);
  if (unlikely(!channel)) {
    UCCL_LOG(WARN) << "RDMAConnection: Channel not found for channel_id "
                   << random_id << " num_channels " << num_channels;
    return {0, 0};
  }

  uint64_t context_id = channel->get_context_id();
  return {random_id, context_id};
}

// ── RDMAConnection: Fast channel cache ───────────────────────────────────────

RDMADataChannel* RDMAConnection::get_channel_fast(uint32_t channel_id) const {
  if (likely(fast_channels_ready_.load(std::memory_order_acquire))) {
    if (likely(channel_id >= 1 &&
               channel_id <=
                   fast_channel_count_.load(std::memory_order_relaxed))) {
      return fast_channels_[channel_id - 1];
    }
  }
  auto sp = get_channel(channel_id);
  return sp.get();
}

std::pair<uint32_t, RDMADataChannel*>
RDMAConnection::select_next_channel_round_robin_fast() {
  if (unlikely(!fast_channels_ready_.load(std::memory_order_acquire))) {
    build_fast_channel_cache();
  }
  size_t n = fast_channel_count_.load(std::memory_order_relaxed);
  if (unlikely(n == 0)) return {0, nullptr};
  uint32_t prev = last_channel_id_.load(std::memory_order_relaxed);
  uint32_t next = (prev % n) + 1;
  last_channel_id_.store(next, std::memory_order_relaxed);
  return {next, fast_channels_[next - 1]};
}

void RDMAConnection::build_fast_channel_cache() {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  // Another thread may have built it, and readers do not lock.
  if (fast_channels_ready_.load(std::memory_order_relaxed)) return;
  size_t n = channels_.size();
  fast_channels_.assign(n, nullptr);
  for (auto const& [cid, ch] : channels_) {
    if (cid >= 1 && cid <= n) fast_channels_[cid - 1] = ch.get();
  }
  fast_channel_count_.store(n, std::memory_order_release);
  fast_channels_ready_.store(true, std::memory_order_release);
}

// ── SendConnection: Lifecycle ────────────────────────────────────────────────

SendConnection::SendConnection(double link_bandwidth_bps)
    : cc_(uccl::cc::CongestionControlState::parseMode("UCCL_P2P_RDMA_CC"),
          uccl::freq_ghz, link_bandwidth_bps),
      cc_window_bytes_(cc_.getWindowBytes()) {
  tracker_ = std::make_shared<AtomicBitmapPacketTrackerMultiAck>();
}

SendConnection::~SendConnection() = default;

// ── SendConnection: Channel registry ─────────────────────────────────────────

void SendConnection::add_channel(uint32_t channel_id,
                                 std::shared_ptr<RDMADataChannel> channel) {
  RDMAConnection::add_channel(channel_id, channel);
}

std::shared_ptr<RDMADataChannel> SendConnection::get_channel(
    uint32_t channel_id) const {
  auto result = RDMAConnection::get_channel(channel_id);
  return result;
}

size_t SendConnection::channel_count() const {
  auto result = RDMAConnection::channel_count();
  std::shared_lock<std::shared_mutex> lock(ctrl_channel_mutex_);
  if (ctrl_channel_) {
    result += 1;
  }
  return result;
}

size_t SendConnection::data_channel_count() const {
  return RDMAConnection::channel_count();
}

std::unordered_map<uint32_t, std::shared_ptr<RDMADataChannel>> const&
SendConnection::channels() const {
  return RDMAConnection::channels();
}

// ── SendConnection: One-sided transfer ───────────────────────────────────────

bool SendConnection::will_compress_write(
    SendType send_type, size_t msg_size,
    CompressCtx const& compress_ctx) const {
  // Size gate first: small messages must not touch compression state or call
  // Compressor helpers even when compression is configured for the connection.
  if (msg_size < kMinCompressBytes || send_type != SendType::Write)
    return false;
  bool const c_ack = static_cast<bool>(ack_ring_);
  bool const c_rdb = remote_decompress_buf_.length > 0;
  bool const c_ctx = static_cast<bool>(compress_ctx);
  bool const c_ft = c_ctx &&
                    (compress_ctx->get_float_type() != FloatType::kUndefined) &&
                    Compressor::get_instance().supports_float_type(
                        compress_ctx->get_float_type());
  bool const c_fit =
      static_cast<uint64_t>(msg_size) <= remote_decompress_buf_.length;
  return c_ack && c_rdb && c_ctx && c_ft && c_fit &&
         Compressor::get_instance().should_compress_and_split_first(msg_size);
}

bool SendConnection::will_compress_write(
    std::shared_ptr<RDMASendRequest> const& req) const {
  return will_compress_write(req->send_type, req->local_mem->size,
                             req->compress_ctx);
}

int64_t SendConnection::post_write_or_read(
    std::shared_ptr<RDMASendRequest> req) {
  if (unlikely(req->send_type != SendType::Write &&
               req->send_type != SendType::Read)) {
    UCCL_LOG(ERROR) << "SendConnection::write - Invalid send_type, expected "
                       "SendType::Write";
    return kPostError;
  }

  // A compress_only request has no user MR, so it must never reach the
  // uncompressed path below.
  if (unlikely(req->compress_only && !will_compress_write(req))) {
    UCCL_LOG(ERROR) << "SendConnection::post_write_or_read - compress_only "
                       "request would not be compressed";
    return kPostError;
  }

  // Enforce CC window before posting
  if (cc_.enabled()) {
    size_t inflight_limit_bytes = current_inflight_limit_bytes();
    while (current_inflight_bytes() > inflight_limit_bytes) {
      send_routine();
      std::this_thread::yield();
      inflight_limit_bytes = current_inflight_limit_bytes();
    }
  }

  int64_t wr_id = reserve_wr_ids(1);
  tracker_->init_packet(static_cast<uint32_t>(wr_id), req->get_local_len());
  req->wr_id = wr_id;

  if (will_compress_write(req)) {
    return compress_write_request_split_first(req);
  }

  // Lock-free channel selection + direct pointer.
  auto [channel_id, ch_ptr] = select_next_channel_round_robin_fast();
  if (unlikely(channel_id == 0 || ch_ptr == nullptr)) {
    UCCL_LOG(ERROR) << "SendConnection::write - Failed to select channel";
    drain_failed_request(wr_id, 0);
    return kPostError;
  }

  req->channel_id = channel_id;

  // Fast single-chunk path: skip post_chunked_request/post_single_chunk and
  // submit directly to the resolved channel pointer.
  if (likely(ChunkSplitStrategy::get_message_chunk_count(
                 req->local_mem->size) == 1)) {
    req->imm_data.set_chunk_count(1);

    if (submit_request(ch_ptr, req) != 0) {
      drain_failed_request(wr_id, 0);
      return kPostError;
    }
    return wr_id;
  }

  if (!post_chunked_request(req)) return kPostError;

  // Since post_chunked_request() is non-blocking — if the CC
  // window is exhausted mid-message it saves the remaining chunks
  // and returns immediately.
  // Draining them here.
  int drain_status;
  while ((drain_status = drain_pending_chunks()) == 0) {
    send_routine();
    std::this_thread::yield();
  }
  if (drain_status == kPostError) return kPostError;

  return wr_id;
}

// ── SendConnection: One-sided batch transfer ─────────────────────────────────

bool SendConnection::can_use_raw_one_sided_batch(SendType send_type,
                                                 size_t max_iov_bytes) {
  if (cc_.enabled()) return false;
  if (send_type != SendType::Write) return true;
  if (max_iov_bytes < kMinCompressBytes) return true;
  if (Compressor::get_instance().get_compress_strategy() !=
      CompressStrategy::kNone) {
    return false;
  }
  return true;
}

bool SendConnection::post_write_or_read_batch(SendType send_type,
                                              OneSidedBatchOp const* ops,
                                              size_t num_ops, int64_t* wr_ids,
                                              RawBatchWait* waits,
                                              size_t* num_waits,
                                              bool* window_full) {
  if (num_waits != nullptr) *num_waits = 0;
  if (window_full != nullptr) *window_full = false;
  if (unlikely(send_type != SendType::Write && send_type != SendType::Read)) {
    UCCL_LOG(ERROR) << "SendConnection::post_write_or_read_batch - invalid "
                       "send_type";
    return false;
  }
  if (unlikely((num_ops > 0 && ops == nullptr) || wr_ids == nullptr ||
               (waits != nullptr && num_waits == nullptr))) {
    UCCL_LOG(ERROR) << "SendConnection::post_write_or_read_batch - null input";
    return false;
  }

  size_t const num_channels = data_channel_count();
  if (unlikely(num_channels == 0 || num_channels > kQpNumPerChannel)) {
    UCCL_LOG(ERROR) << "SendConnection::post_write_or_read_batch - invalid "
                       "channel count: "
                    << num_channels;
    return false;
  }

  for (size_t i = 0; i < num_ops; ++i) {
    auto const& op = ops[i];
    if (unlikely(op.local_addr == nullptr || op.size == 0 ||
                 op.size > std::numeric_limits<uint32_t>::max() ||
                 op.local_mr_array == nullptr || op.slot_item == nullptr)) {
      UCCL_LOG(ERROR)
          << "SendConnection::post_write_or_read_batch - invalid op " << i;
      return false;
    }
    if (unlikely(ChunkSplitStrategy::get_message_chunk_count(op.size) != 1)) {
      UCCL_LOG(ERROR) << "SendConnection::post_write_or_read_batch - op " << i
                      << " requires chunking";
      return false;
    }
  }
  struct PreparedBatchOp {
    size_t op_index = 0;
    uint32_t channel_id = 0;
    RDMADataChannel* channel = nullptr;
    uint32_t local_key = 0;
    uint32_t remote_key = 0;
  };

  std::vector<PreparedBatchOp> prepared_ops;
  prepared_ops.reserve(num_ops);
  for (size_t i = 0; i < num_ops; ++i) {
    auto const& op = ops[i];
    auto [channel_id, ch_ptr] = select_next_channel_round_robin_fast();
    if (unlikely(channel_id == 0 || ch_ptr == nullptr ||
                 channel_id > num_channels || channel_id > kQpNumPerChannel)) {
      UCCL_LOG(ERROR) << "SendConnection::post_write_or_read_batch - failed to "
                         "select channel";
      return false;
    }

    auto* local_mr = op.local_mr_array->get_key_by_channel_id(channel_id);
    if (unlikely(local_mr == nullptr)) {
      UCCL_LOG(ERROR) << "SendConnection::post_write_or_read_batch - missing "
                         "local MR for op "
                      << i << " channel " << channel_id;
      return false;
    }

    RKeyArray remote_rkeys;
    remote_rkeys.copy_from(static_cast<char const*>(op.slot_item->padding));

    PreparedBatchOp prepared{};
    prepared.op_index = i;
    prepared.channel_id = channel_id;
    prepared.channel = ch_ptr;
    prepared.local_key = local_mr->lkey;
    prepared.remote_key = remote_rkeys.get_key_by_channel_id(channel_id);
    prepared_ops.push_back(prepared);
  }

  for (size_t i = 0; i < num_ops; ++i) wr_ids[i] = -1;
  std::array<std::vector<RDMADataChannel::RawSendRequest>, kQpNumPerChannel>
      channel_batches;
  std::array<RDMADataChannel*, kQpNumPerChannel> channel_ptrs{};
  size_t const reserve_per_channel =
      (num_ops + num_channels - 1) / num_channels;
  for (size_t i = 0; i < num_channels; ++i) {
    channel_batches[i].reserve(reserve_per_channel);
  }

  // All at once: waiting for room with part of the batch numbered but not yet
  // posted would wait for itself.
  uint32_t next_wr_id;
  if (window_full == nullptr) {
    next_wr_id = reserve_wr_ids(static_cast<uint32_t>(num_ops));
  } else {
    int64_t first = try_reserve_wr_ids(static_cast<uint32_t>(num_ops));
    if (first < 0) {
      *window_full = true;
      return false;
    }
    next_wr_id = static_cast<uint32_t>(first);
  }
  for (auto const& prepared : prepared_ops) {
    auto const& op = ops[prepared.op_index];

    uint32_t wr_id = next_wr_id++;
    tracker_->init_packet(wr_id, op.size);
    wr_ids[prepared.op_index] = wr_id;

    RDMADataChannel::RawSendRequest raw{};
    raw.send_type = send_type;
    raw.wr_id = wr_id;
    raw.local_addr = reinterpret_cast<uint64_t>(op.local_addr);
    raw.local_len = static_cast<uint32_t>(op.size);
    raw.local_key = prepared.local_key;
    raw.remote_addr = op.slot_item->addr;
    raw.remote_key = prepared.remote_key;

    size_t const channel_idx = prepared.channel_id - 1;
    channel_ptrs[channel_idx] = prepared.channel;
    channel_batches[channel_idx].push_back(raw);
  }

  bool const wait_all_wr_ids = is_efa_transport();
  for (size_t i = 0; i < num_channels; ++i) {
    if (channel_batches[i].empty()) continue;
    RDMADataChannel* const channel = channel_ptrs[i];
    size_t posted = 0;
    int ret = 0;
    if (likely(channel != nullptr)) {
      // The send queue is full of WRs whose completions have not been polled
      // yet (e.g. earlier write_async() calls), or the post was interrupted.
      // Reap completions and post the rest again.
      while (is_retryable_post_error(
          ret = channel->post_raw_batch(channel_batches[i], posted))) {
        send_routine();
        std::this_thread::yield();
      }
    }
    if (unlikely(channel == nullptr)) {
      UCCL_LOG(FATAL) << "SendConnection::post_write_or_read_batch - failed to "
                         "post channel batch "
                      << (i + 1)
                      << "; raw one-sided batch post failure is "
                         "unrecoverable after tracker wr_ids are allocated";
      return false;
    }
    if (waits != nullptr) {
      // Any other error means the QP is broken: some providers reject posts to
      // a QP in the error state. The rejected WRs fail at the next poll; wait
      // for each WR, since those taken before them are still in flight.
      if (wait_all_wr_ids || unlikely(ret != 0)) {
        for (auto const& raw : channel_batches[i]) {
          size_t const wait_idx = (*num_waits)++;
          waits[wait_idx].wr_id = static_cast<int64_t>(raw.wr_id);
          waits[wait_idx].iov_count = 1;
        }
      } else {
        size_t const wait_idx = (*num_waits)++;
        waits[wait_idx].wr_id =
            static_cast<int64_t>(channel_batches[i].back().wr_id);
        waits[wait_idx].iov_count = channel_batches[i].size();
      }
    }
  }
  return true;
}

// ── SendConnection: Compression setup ────────────────────────────────────────

void SendConnection::set_remote_decompress_buf(RemoteMemInfo const& m) {
  if (m.length == 0) return;
  remote_decompress_buf_ = m;
  decompress_arena_.size = m.length;
}

void SendConnection::set_local_compression_buffers(
    std::shared_ptr<RegMemBlock> ring, std::shared_ptr<RegMemBlock> buffer) {
  ack_ring_ = std::move(ring);
  compress_buffer_ = std::move(buffer);
}

// ── SendConnection: Completion ───────────────────────────────────────────────

bool SendConnection::check_completion(int64_t wr_id) {
  return tracker_->is_acknowledged(wr_id);
}

bool SendConnection::request_failed(int64_t wr_id) const {
  return tracker_->is_failed(wr_id);
}

// ── SendConnection: Polling ──────────────────────────────────────────────────

void SendConnection::send_routine() {
  std::lock_guard<std::mutex> guard(send_routine_mu_);
  poll_control_channel();
  poll_data_channels();
  UCCL_LOG_EVERY_N(INFO, UCCL_RDMA, 100000000)
      << "SendConnection::send_routine - Still running";
}

void SendConnection::flush_batches() {
  std::shared_lock<std::shared_mutex> lock(mutex_);
  for (auto& [cid, channel] : channels_) {
    if (channel) channel->flush_batch();
  }
}

// ── SendConnection: Congestion control ───────────────────────────────────────

size_t SendConnection::current_inflight_limit_bytes() {
  return cc_.enabled() ? cc_window_bytes_.load(std::memory_order_relaxed)
                       : kInFlightMaxSizeKB * 1024;
}

size_t SendConnection::current_inflight_bytes() {
  return cc_.enabled() ? cc_inflight_bytes_.load(std::memory_order_relaxed)
                       : tracker_->get_total_inflight_bytes();
}

// ── SendConnection: Internal posting ─────────────────────────────────────────

uint32_t SendConnection::reserve_wr_ids(uint32_t count) {
  int64_t first;
  while (unlikely((first = tracker_->reserve(count)) < 0)) {
    // One stalled QP can hold back the oldest request while the others go on.
    // Reap first, so that the flush finds room in the send queues; the requests
    // that must complete may still sit in an unposted batch.
    send_routine();
    flush_batches();
    std::this_thread::yield();
  }
  return static_cast<uint32_t>(first);
}

int64_t SendConnection::try_reserve_wr_ids(uint32_t count) {
  int64_t first = tracker_->reserve(count);
  if (first >= 0) return first;
  send_routine();
  flush_batches();
  return tracker_->reserve(count);
}

int64_t SendConnection::submit_request(
    RDMADataChannel* channel, std::shared_ptr<RDMASendRequest> const& req,
    bool immediate) {
  if (!cc_.enabled() && !immediate && g_uccl_batch_post)
    return channel->submit_request(req);
  uint32_t tsc_id = 0;
  size_t bytes = req->get_local_len();
  if (cc_.enabled()) {
    std::lock_guard<std::mutex> guard(cc_send_mu_);
    do {
      tsc_id = chunk_tsc_counter_.fetch_add(1, std::memory_order_relaxed) &
               kTscIdMask;
    } while (cc_send_bytes_.count(tsc_id));
    cc_send_bytes_.emplace(tsc_id, bytes);
    cc_inflight_bytes_.fetch_add(bytes, std::memory_order_relaxed);
  }
  int64_t saved_wr_id = req->wr_id;
  if (cc_.enabled()) {
    req->wr_id = static_cast<int64_t>(
        pack_send_wr_id(tsc_id, static_cast<uint32_t>(saved_wr_id)));
  }

  // Post immediately: a deferred batch would observe the restored wr_id.
  // Each CC WR also needs its own completion and send timestamp.
  int ret;
  for (;;) {
    if (cc_.enabled()) cc_.recordSendTsc(tsc_id);
    // Preserve QP order with smaller WRs queued before this chunk.
    ret = channel->flush_batch();
    if (ret == 0) ret = channel->post_request(req);
    if (!is_retryable_post_error(ret)) break;
    // The rejected WR has no CQE. Retry it without advancing chunk state or
    // reserving another CC credit, and make room by progressing earlier WRs.
    flush_batches();
    send_routine();
    std::this_thread::yield();
  }
  req->wr_id = saved_wr_id;
  if (ret != 0) {
    UCCL_LOG(ERROR) << "SendConnection: Failed to post WR: rc=" << ret;
    uccl_saw_cqe_error = true;
    if (cc_.enabled()) {
      std::lock_guard<std::mutex> guard(cc_send_mu_);
      cc_send_bytes_.erase(tsc_id);
      cc_inflight_bytes_.fetch_sub(bytes, std::memory_order_relaxed);
    }
  }
  return ret;
}

void SendConnection::drain_failed_request(int64_t wr_id, size_t posted_chunks) {
  std::optional<uint64_t> arena_offset;
  {
    std::lock_guard<std::mutex> guard(pending_compressed_mu_);
    auto it = pending_compressed_.find(compressed_write_slot(wr_id));
    if (it != pending_compressed_.end() && it->second.meta.wr_id == wr_id) {
      arena_offset = it->second.arena_offset;
      pending_compressed_.erase(it);
      pending_compressed_count_.fetch_sub(1, std::memory_order_relaxed);
    }
  }
  // Retire only the WRs that actually reached the NIC. The failed message's
  // ID is never returned to callers as a successful transfer. Suppress any
  // compression metadata before retiring it, and keep buffers live until DMA
  // completes, including the remote compression arena reservation.
  tracker_->update_expected_ack_count(wr_id, posted_chunks);
  while (!check_completion(wr_id)) {
    flush_batches();
    send_routine();
    std::this_thread::yield();
  }
  if (arena_offset) decompress_arena_.release(*arena_offset);
}

bool SendConnection::post_request_on_channel(
    std::shared_ptr<RDMASendRequest> req) {
  auto channel = get_channel(req->channel_id);
  if (unlikely(!channel)) {
    UCCL_LOG(WARN) << "SendConnection: Channel not found for channel_id "
                   << req->channel_id;
    return false;
  }

  // Chunk posts must report rejection synchronously, even with CC disabled.
  int64_t send_ret = submit_request(channel.get(), req, true);
  if (send_ret != 0) {
    UCCL_LOG(WARN) << "SendConnection: Failed to send on channel_id "
                   << req->channel_id;
    return false;
  }

  return true;
}

// ── SendConnection: Polling internals ────────────────────────────────────────

void SendConnection::poll_control_channel() {
  std::shared_lock<std::shared_mutex> lock(ctrl_channel_mutex_);
  if (ctrl_channel_) {
    if (ctrl_channel_->noblocking_poll()) {
      UCCL_LOG(INFO, UCCL_RDMA)
          << "SendConnection::polling_loop - Control channel polled "
             "successfully";
    }
  }
}

// ── SendConnection: Chunked posting ──────────────────────────────────────────

bool SendConnection::post_single_chunk(
    std::shared_ptr<RDMASendRequest> const& req, MessageChunk const& chunk,
    size_t chunk_index, size_t total_chunks, size_t num_channels,
    int& expected_chunk_count) {
  if (num_channels == 0) return false;
  uint32_t chunk_channel_id =
      ((req->channel_id - 1 + chunk_index) % num_channels) + 1;

  auto chunk_local_mem = std::make_shared<RegMemBlock>(
      static_cast<char*>(req->local_mem->addr) + chunk.offset, chunk.size,
      req->local_mem->mr_array, req->local_mem->type);

  auto chunk_remote_mem = std::make_shared<RemoteMemInfo>(
      req->remote_mem->addr + chunk.offset, chunk.size,
      req->remote_mem->rkey_array, req->remote_mem->type);

  bool is_last_chunk = (chunk_index == total_chunks - 1);
  auto chunk_req = std::make_shared<RDMASendRequest>(
      chunk_local_mem, chunk_remote_mem, req->imm_data, is_last_chunk);

  // Due to compression, the chunk count may differ from the original
  // split, so set the expected chunk count for each chunk request.
  if (expected_chunk_count > 0) {
    if (is_last_chunk && expected_chunk_count > 1) {
      chunk_req->imm_data.set_chunk_count(expected_chunk_count);
    } else {
      chunk_req->imm_data.set_chunk_count(1);
    }
  }

  chunk_req->channel_id = chunk_channel_id;
  chunk_req->from_peer_id = req->from_peer_id;
  chunk_req->to_peer_id = req->to_peer_id;
  chunk_req->wr_id = req->wr_id;
  chunk_req->send_type = req->send_type;

  if (!post_request_on_channel(chunk_req)) return false;
  if (expected_chunk_count > 0) --expected_chunk_count;
  return true;
}

int SendConnection::drain_pending_chunks() {
  if (!pending_chunked_) return 1;

  auto& ps = *pending_chunked_;
  size_t num_channels = data_channel_count();

  while (ps.next_chunk_idx < ps.chunks.size()) {
    // Per-chunk CC: check window before each chunk.
    if (cc_.enabled()) {
      size_t inflight_limit_bytes = current_inflight_limit_bytes();
      if (current_inflight_bytes() > inflight_limit_bytes) {
        return 0;  // Yield back to polling loop.
      }
    }

    if (!post_single_chunk(ps.req, ps.chunks[ps.next_chunk_idx],
                           ps.next_chunk_idx, ps.chunks.size(), num_channels,
                           ps.remaining_expected_count)) {
      UCCL_LOG(WARN) << "SendConnection: Failed to send pending chunk "
                     << ps.next_chunk_idx;
      drain_failed_request(ps.req->wr_id, ps.next_chunk_idx);
      pending_chunked_.reset();
      return kPostError;
    }
    ps.next_chunk_idx++;
  }

  pending_chunked_.reset();
  return 1;
}

bool SendConnection::post_chunked_request(
    std::shared_ptr<RDMASendRequest> req) {
  // Fast path: single-chunk message. Post `req` directly and skip the
  // chunk-wrapper allocations done by post_single_chunk().
  if (ChunkSplitStrategy::get_message_chunk_count(req->local_mem->size) == 1) {
    req->imm_data.set_chunk_count(1);
    if (!post_request_on_channel(req)) {
      UCCL_LOG(WARN) << "SendConnection: Failed to send request on channel_id "
                     << req->channel_id;
      drain_failed_request(req->wr_id, 0);
      return false;
    }
    return true;
  }
  // Split message into chunks
  size_t message_size = req->local_mem->size;
  std::vector<MessageChunk> chunks =
      ChunkSplitStrategy::split_message_to_chunks(message_size);
  int expected_chunk_count = static_cast<int>(chunks.size());
  tracker_->update_expected_ack_count(req->wr_id, expected_chunk_count);
  UCCL_LOG(INFO, UCCL_RDMA)
      << "SendConnection: Splitting message into " << chunks.size()
      << " chunks (message_size: " << message_size << ")";
  size_t num_channels = data_channel_count();

  for (size_t i = 0; i < chunks.size(); ++i) {
    // Per-chunk CC: if over budget, save remaining chunks and return.
    if (cc_.enabled()) {
      size_t inflight_limit_bytes = current_inflight_limit_bytes();
      if (current_inflight_bytes() > inflight_limit_bytes) {
        pending_chunked_ = PendingChunkedState{req, std::move(chunks), i,
                                               expected_chunk_count};
        return true;
      }
    }

    if (!post_single_chunk(req, chunks[i], i, chunks.size(), num_channels,
                           expected_chunk_count)) {
      UCCL_LOG(WARN) << "SendConnection: Failed to send chunk " << i;
      drain_failed_request(req->wr_id, i);
      return false;
    }
  }
  return true;
}

// ── SendConnection: Compressed write path ────────────────────────────────────

bool SendConnection::post_compressed_segment(
    std::shared_ptr<RDMASendRequest> const& req, size_t seg_size,
    size_t num_chunks, size_t num_channels, size_t posted_before) {
  if (num_chunks == 0 || seg_size == 0) return true;
  // Split and encode return slices of the shared codec buffer. Use this
  // endpoint's keys when building the work requests for either segment.
  req->local_mem->mr_array.copy_from(compress_buffer_->mr_array);
  size_t chunk_size = (seg_size + num_chunks - 1) / num_chunks;
  int dummy_expected = static_cast<int>(num_chunks);
  for (size_t i = 0; i < num_chunks; ++i) {
    uint64_t offset = static_cast<uint64_t>(i) * chunk_size;
    if (offset >= seg_size) break;
    size_t this_size = std::min(chunk_size, seg_size - offset);
    MessageChunk chunk(offset, this_size);
    if (!post_single_chunk(req, chunk, i, num_chunks, num_channels,
                           dummy_expected)) {
      UCCL_LOG(WARN) << "post_compressed_segment: chunk " << i
                     << " post failed";
      drain_failed_request(req->wr_id, posted_before + i);
      return false;
    }
  }
  return true;
}

void SendConnection::complete_peer_probe(uint64_t wr_id, bool failed) {
  std::lock_guard<std::mutex> lk(peer_probe_mu_);
  auto it = peer_probes_.find(wr_id);
  if (it != peer_probes_.end()) {
    it->second = failed ? PeerProbeState::kFailed : PeerProbeState::kDone;
  }
}

void SendConnection::cancel_peer_probe(uint64_t wr_id) {
  std::lock_guard<std::mutex> lk(peer_probe_mu_);
  peer_probes_.erase(wr_id);
}

bool SendConnection::wait_for_peer(PeerProbe& probe) {
  send_routine();
  std::this_thread::yield();
  auto const now = std::chrono::steady_clock::now();
  if (probe.wr_id != 0) {
    PeerProbeState state = PeerProbeState::kPending;
    {
      std::lock_guard<std::mutex> lk(peer_probe_mu_);
      auto it = peer_probes_.find(probe.wr_id);
      if (it != peer_probes_.end()) {
        state = it->second;
        if (state != PeerProbeState::kPending) peer_probes_.erase(it);
      } else {
        state = PeerProbeState::kDone;
      }
    }
    if (state == PeerProbeState::kPending) return true;
    probe.wr_id = 0;
    if (state == PeerProbeState::kFailed) {
      UCCL_LOG(ERROR) << "SendConnection: peer is gone, giving up on its "
                         "decompression ACKs";
      uccl_saw_cqe_error = true;
      return false;
    }
    probe.last = now;
  }
  if (now - probe.last < kPeerProbeInterval) return true;

  auto [channel_id, channel] = select_next_channel_round_robin_fast();
  if (unlikely(channel_id == 0 || channel == nullptr)) {
    uccl_saw_cqe_error = true;
    return false;
  }
  // Probe uses a dedicated non-message WR ID outside the tracker window so a
  // dead peer is still detected when the window is full.
  uint64_t const wr_id = make_peer_probe_wr_id(
      next_probe_id_.fetch_add(1, std::memory_order_relaxed));
  {
    std::lock_guard<std::mutex> lk(peer_probe_mu_);
    peer_probes_.emplace(wr_id, PeerProbeState::kPending);
  }
  // Both keys are valid, though a zero-byte write touches neither buffer.
  auto local = std::make_shared<RegMemBlock>(*compress_buffer_);
  local->size = 0;
  auto req = std::make_shared<RDMASendRequest>(
      local, std::make_shared<RemoteMemInfo>(remote_decompress_buf_));
  req->send_type = SendType::Write;
  req->channel_id = channel_id;
  req->wr_id = static_cast<int64_t>(wr_id);
  int ret;
  for (;;) {
    ret = channel->flush_batch();
    if (ret == 0) ret = channel->post_request(req);
    if (!is_retryable_post_error(ret)) break;
    flush_batches();
    send_routine();
    std::this_thread::yield();
  }
  if (ret != 0) {
    cancel_peer_probe(wr_id);
    UCCL_LOG(ERROR) << "SendConnection: Failed to post peer probe WR: rc="
                    << ret;
    uccl_saw_cqe_error = true;
    return false;
  }
  probe.wr_id = wr_id;
  return true;
}

int64_t SendConnection::compress_write_request_split_first(
    std::shared_ptr<RDMASendRequest> req) {
  int64_t wr_id = req->wr_id;
  uint32_t total_uncomp = req->local_mem->size;
  uint64_t user_remote_addr = req->remote_mem->addr;
  uint32_t user_remote_rkey =
      req->remote_mem->get_rkey_by_context_id(0);  // diagnostic / logging only

  // Reserve space in the peer's decompress_buffer; released on ack receipt.
  uint64_t arena_bytes = static_cast<uint64_t>(total_uncomp);
  if (unlikely(arena_bytes > decompress_arena_.size)) {
    UCCL_LOG(ERROR) << "compress_write_request_split_first: request size "
                    << arena_bytes << " exceeds decompress arena size "
                    << decompress_arena_.size;
    drain_failed_request(wr_id, 0);
    return kPostError;
  }
  uint64_t arena_offset = 0;
  PeerProbe probe(this);
  while (!decompress_arena_.try_reserve(arena_bytes, &arena_offset)) {
    if (!wait_for_peer(probe)) {
      drain_failed_request(wr_id, 0);
      return kPostError;
    }
  }
  uint32_t ack_slot = compressed_write_slot(wr_id);
  PendingCompressed entry{};
  entry.arena_offset = arena_offset;
  entry.arena_bytes = arena_bytes;
  entry.meta.user_remote_addr = user_remote_addr;
  entry.meta.user_rkey = user_remote_rkey;
  entry.meta.total_uncomp_size = total_uncomp;
  entry.meta.decompress_offset = arena_offset;
  entry.meta.float_type = static_cast<uint32_t>(
      req->compress_ctx ? req->compress_ctx->get_float_type()
                        : FloatType::kUndefined);
  entry.meta.ack_slot = ack_slot;
  entry.meta.wr_id = wr_id;
  // Retain the ACK and metadata slot until this request's decompression ACK.
  for (;;) {
    {
      std::lock_guard<std::mutex> lk(pending_compressed_mu_);
      if (pending_compressed_.try_emplace(ack_slot, entry).second) {
        static_cast<AckSlot*>(ack_ring_->addr)[ack_slot].value.store(
            0, std::memory_order_relaxed);
        pending_compressed_count_.fetch_add(1, std::memory_order_relaxed);
        break;
      }
    }
    if (!wait_for_peer(probe)) {
      decompress_arena_.release(arena_offset);
      drain_failed_request(wr_id, 0);
      return kPostError;
    }
  }
  tracker_->update_expected_ack_count(wr_id,
                                      std::numeric_limits<uint32_t>::max());

  uint64_t slot_base = remote_decompress_buf_.addr + arena_offset;
  // Held until this function returns, by which time the NIC is done with the
  // buffer. Taken after the arena and ACK slot waits above, which depend on
  // the peer.
  auto buffer_lock = Compressor::get_instance().lock_compress_buffer();
  // Phase 1: split into compress_buffer, post to slot_base.
  Compressor::get_instance().compress_split_one_batch(req);
  uint32_t first_seg = req->local_mem->size;
  req->remote_mem = std::make_shared<RemoteMemInfo>(
      slot_base, arena_bytes, remote_decompress_buf_.rkey_array,
      remote_decompress_buf_.type);

  auto [channel_id, _ch_ptr] = select_next_channel_round_robin_fast();
  req->channel_id = channel_id ? channel_id : 1;
  size_t num_channels = data_channel_count();
  if (num_channels == 0) num_channels = 1;
  // 2 chunks per channel keeps WR density similar to non-compressed writes.
  size_t first_chunks = std::min<size_t>(
      num_channels * 2, static_cast<size_t>(ChunkSplitStrategy::kMaxSplitNum));
  if (first_chunks > first_seg) first_chunks = first_seg > 0 ? 1 : 0;

  // Per-chunk auto-flush gives the round-robin interleaving required on
  // Broadcom bnxt_re (batching causes LOC_QP_OP_ERR vendor=0x3).
  if (!post_compressed_segment(req, first_seg, first_chunks, num_channels, 0))
    return kPostError;
  flush_batches();

  // Phase 2: encode tail, post as a single chunk on one channel.
  // Mixing phase-2 chunks across QPs with phase 1 halves throughput;
  // one chunk lets the NIC's per-QP bandwidth arbitration rebalance.
  uint32_t compressed_size =
      Compressor::get_instance().compress_encode_one_batch(req);
  uint32_t second_seg = req->local_mem->size;
  size_t second_chunks = second_seg > 0 ? 1 : 0;

  {
    std::lock_guard<std::mutex> lk(pending_compressed_mu_);
    pending_compressed_.at(ack_slot).meta.compressed_size = compressed_size;
  }

  // Advance past phase-1 channels so phase-2 lands on the next one.
  req->channel_id = ((req->channel_id - 1 + first_chunks) % num_channels) + 1;
  if (!post_compressed_segment(req, second_seg, second_chunks, num_channels,
                               first_chunks))
    return kPostError;
  tracker_->update_expected_ack_count(wr_id, first_chunks + second_chunks);
  // The next message overwrites the bytes these WRs are still reading, so the
  // buffer stays locked until all of them have completed. A failed WR completes
  // with an error CQE, and so does every WR its QP flushes after it, so this
  // ends for a failed write too; the caller sees the failure in
  // request_failed().
  flush_batches();
  while (!check_completion(wr_id)) {
    send_routine();
    std::this_thread::yield();
  }
  // A poller may have drained every CQE while the count was still UINT32_MAX.
  // No CQE is left to push the metadata (or drop a failed write), so do it now.
  maybe_push_compressed_meta(wr_id);
  return wr_id;
}

void SendConnection::poll_data_channels() {
  std::shared_lock<std::shared_mutex> lock(mutex_);
  for (auto& [channel_id, channel] : channels_) {
    std::vector<CQMeta> cq_datas;
    std::vector<uint64_t> rejected;
    if (channel && channel->take_rejected(rejected)) {
      // Batched only without congestion control: the wr_id is the message seq.
      for (uint64_t const wid : rejected) {
        tracker_->acknowledge(static_cast<uint32_t>(wid), /*failed=*/true);
        maybe_push_compressed_meta(static_cast<int64_t>(wid));
      }
    }
    if (channel) channel->retry_drain();
    if (channel && channel->poll_once(cq_datas)) {
      std::vector<uint64_t> acks;
      std::vector<uint32_t> succeeded;
      for (auto const& cq_data : cq_datas) {
        // An error CQE retires its WR like a success, but fails its message.
        // After the first error the QP flushes every later WR with an error
        // CQE, so each outstanding message completes (as failed) and no DMA
        // is left in flight when the caller sees the failure.
        bool cqe_failed = cq_data.status != IBV_WC_SUCCESS;
        // A signaled CQE produced by batched flush represents completion
        // of itself + all preceding unsignaled WRs on this QP. Expand
        // the wr_id list accordingly.
        acks.clear();
        if (cqe_failed) {
          channel->expand_failed_completion(cq_data.wr_id, acks);
          acks.push_back(cq_data.wr_id);
        } else {
          channel->expand_completion(cq_data.wr_id, acks);
        }
        if (unlikely(cq_data.wr_id & kNoMessageWrIdMask)) {
          if (is_peer_probe_wr_id(cq_data.wr_id)) {
            complete_peer_probe(cq_data.wr_id, cqe_failed);
          }
          // Nothing to retire but the WRs before it, which succeeded.
          acks.pop_back();
          cqe_failed = false;
        }
        for (size_t i = 0; i < acks.size(); ++i) {
          uint64_t const wid = acks[i];
          // Only the CQE's own WR (always last) failed.
          bool const failed = cqe_failed && i + 1 == acks.size();
          uint32_t msg_seq;
          if (cc_.enabled()) {
            // Decode: low 32 bits = message seq (tracker), high 32 = TSC ID
            msg_seq = wr_id_msg_seq(wid);
            uint32_t tsc_id = wr_id_tsc_id(wid);
            size_t bytes;
            {
              std::lock_guard<std::mutex> guard(cc_send_mu_);
              auto it = cc_send_bytes_.find(tsc_id);
              if (it == cc_send_bytes_.end()) {
                UCCL_LOG(WARN)
                    << "SendConnection: Unknown CC completion id " << tsc_id;
                continue;
              }
              bytes = it->second;
              cc_send_bytes_.erase(it);
            }
            if (!failed) {
              cc_.onAck(tsc_id, bytes);
              cc_window_bytes_.store(cc_.getWindowBytes(),
                                     std::memory_order_relaxed);
            }
            cc_inflight_bytes_.fetch_sub(bytes, std::memory_order_relaxed);
          } else {
            msg_seq = static_cast<uint32_t>(wid);
          }
          if (failed) {
            tracker_->acknowledge(msg_seq, /*failed=*/true);
            maybe_push_compressed_meta(static_cast<int64_t>(msg_seq));
          } else {
            succeeded.push_back(msg_seq);
          }
        }
      }
      // Together, so that the window is locked once per poll, not once per WR.
      tracker_->acknowledge_all(succeeded);
      for (uint32_t const msg_seq : succeeded)
        maybe_push_compressed_meta(static_cast<int64_t>(msg_seq));
    }
  }
  poll_ack_ring();
}

void SendConnection::poll_ack_ring() {
  if (!ack_ring_) return;
  if (pending_compressed_count_.load(std::memory_order_relaxed) == 0) return;
  auto* slots = static_cast<AckSlot*>(ack_ring_->addr);
  std::vector<uint64_t> released_offsets;
  {
    std::lock_guard<std::mutex> lk(pending_compressed_mu_);
    for (auto it = pending_compressed_.begin();
         it != pending_compressed_.end();) {
      uint32_t ack_slot = it->first;
      uint64_t v = slots[ack_slot].value.load(std::memory_order_acquire);
      if (!it->second.meta_pushed ||
          v != static_cast<uint64_t>(it->second.meta.wr_id) + 1) {
        ++it;
        continue;
      }
      slots[ack_slot].value.store(0, std::memory_order_relaxed);
      if (it->second.arena_bytes > 0)
        released_offsets.push_back(it->second.arena_offset);
      it = pending_compressed_.erase(it);
      pending_compressed_count_.fetch_sub(1, std::memory_order_relaxed);
    }
  }
  for (auto off : released_offsets) decompress_arena_.release(off);
}

void SendConnection::maybe_push_compressed_meta(int64_t wr_id) {
  WriteReqMeta meta_to_push{};
  uint32_t push_slot = 0;
  bool dropped = false;
  std::optional<uint64_t> dropped_arena_offset;
  {
    std::lock_guard<std::mutex> lk(pending_compressed_mu_);
    auto it = pending_compressed_.find(compressed_write_slot(wr_id));
    if (it == pending_compressed_.end() || it->second.meta.wr_id != wr_id ||
        it->second.meta_pushed)
      return;
    if (!tracker_->is_acknowledged(wr_id)) return;
    if (tracker_->is_failed(wr_id)) {
      // The payload did not arrive, so the peer must not decompress it.
      dropped = true;
      if (it->second.arena_bytes > 0)
        dropped_arena_offset = it->second.arena_offset;
      pending_compressed_.erase(it);
      pending_compressed_count_.fetch_sub(1, std::memory_order_relaxed);
    } else {
      it->second.meta_pushed = true;
      meta_to_push = it->second.meta;
      push_slot = it->first;
    }
  }
  if (dropped) {
    if (dropped_arena_offset) decompress_arena_.release(*dropped_arena_offset);
    return;
  }
  UCCL_LOG(INFO, UCCL_RDMA)
      << "SendConnection::maybe_push_compressed_meta - pushing wr_id=" << wr_id
      << " slot=" << push_slot
      << " decompress_offset=" << meta_to_push.decompress_offset
      << " compressed_size=" << meta_to_push.compressed_size
      << " ack_slot=" << meta_to_push.ack_slot << " user_remote_addr=0x"
      << std::hex << meta_to_push.user_remote_addr << std::dec;
  std::shared_lock<std::shared_mutex> lock(ctrl_channel_mutex_);
  if (ctrl_channel_) ctrl_channel_->push_write_meta(meta_to_push, push_slot);
}

bool SendConnection::DecompressArena::try_reserve(uint64_t bytes,
                                                  uint64_t* offset) {
  std::lock_guard<std::mutex> lk(mu);
  if (offset == nullptr || bytes == 0 || bytes > size) return false;
  if (head + bytes > size) head = 0;
  uint64_t start = head, end = head + bytes;
  auto it = inflight.lower_bound(start);
  bool overlap = false;
  if (it != inflight.end() && it->first < end) overlap = true;
  if (!overlap && it != inflight.begin()) {
    auto prev = std::prev(it);
    if (prev->first + prev->second > start) overlap = true;
  }
  if (overlap) return false;
  inflight.emplace(start, bytes);
  head = end;
  *offset = start;
  return true;
}

void SendConnection::DecompressArena::release(uint64_t offset) {
  std::lock_guard<std::mutex> lk(mu);
  inflight.erase(offset);
}

// ── RecvConnection: Lifecycle ────────────────────────────────────────────────

RecvConnection::RecvConnection() = default;

RecvConnection::~RecvConnection() {
  if (decompress_buf_) {
    // A host callback cannot free GPU memory. Drain pending decodes here
    // and close the data QPs before dropping the peer's write target.
    Compressor::get_instance().drain_decompression();
    channels_.clear();
  }
}

// ── RecvConnection: Channel registry ─────────────────────────────────────────

void RecvConnection::add_channel(uint32_t channel_id,
                                 std::shared_ptr<RDMADataChannel> channel) {
  RDMAConnection::add_channel(channel_id, channel);
}

std::shared_ptr<RDMADataChannel> RecvConnection::get_channel(
    uint32_t channel_id) const {
  auto result = RDMAConnection::get_channel(channel_id);
  return result;
}

size_t RecvConnection::channel_count() const {
  auto result = RDMAConnection::channel_count();
  if (ctrl_channel_) {
    result += 1;
  }
  return result;
}

size_t RecvConnection::data_channel_count() const {
  return RDMAConnection::channel_count();
}

std::unordered_map<uint32_t, std::shared_ptr<RDMADataChannel>> const&
RecvConnection::channels() const {
  return RDMAConnection::channels();
}

// ── RecvConnection: Compression recv path ────────────────────────────────────

void RecvConnection::set_remote_ack_ring(RemoteMemInfo const& m) {
  if (m.length == 0) return;
  remote_ack_ring_ = m;
}

void RecvConnection::set_decompress_buffer(
    std::shared_ptr<RegMemBlock> buffer) {
  decompress_buf_ = std::move(buffer);
}

void RecvConnection::handle_compressed_write_arrival(WriteReqMeta const& m) {
  UCCL_LOG(INFO, UCCL_RDMA)
      << "RecvConnection::handle_compressed_write_arrival - wr_id=" << m.wr_id
      << " decompress_offset=" << m.decompress_offset
      << " compressed_size=" << m.compressed_size
      << " total_uncomp=" << m.total_uncomp_size
      << " float_type=" << m.float_type << " ack_slot=" << m.ack_slot;
  auto decomp_buf = decompress_buf_;
  if (unlikely(!decomp_buf || remote_ack_ring_.length == 0)) {
    UCCL_LOG(WARN) << "handle_compressed_write_arrival: missing infra";
    return;
  }
  uint64_t slot_base =
      reinterpret_cast<uint64_t>(decomp_buf->addr) + m.decompress_offset;
  RemoteMemInfo in(slot_base, m.compressed_size, decomp_buf->mr_array,
                   MemoryType::GPU);
  RegMemBlock out(reinterpret_cast<void*>(m.user_remote_addr),
                  m.total_uncomp_size, MemoryType::GPU);

  // Keep the arena range reserved until the decompressor has consumed it.
  auto* ack = new AsyncAckCtx{
      m.wr_id, m.ack_slot, remote_ack_ring_.addr + m.ack_slot * sizeof(AckSlot),
      remote_ack_ring_.get_rkey_by_context_id(0), ctrl_channel_};

  Compressor::get_instance().decompress_async(
      in, out, static_cast<FloatType>(m.float_type), post_ack_host_fn, ack);
}

void RecvConnection::post_ack_host_fn(void* user_data) {
  std::unique_ptr<AsyncAckCtx> ctx(static_cast<AsyncAckCtx*>(user_data));
  ctx->ctrl_channel->post_ack_write(ctx->remote_ack_addr, ctx->remote_ack_rkey,
                                    ctx->ack_slot,
                                    static_cast<uint64_t>(ctx->wr_id) + 1);
}

// ── RecvConnection: Polling loop ─────────────────────────────────────────────

void RecvConnection::poll_and_process_completions() {
  std::shared_lock<std::shared_mutex> lock(mutex_);
  if (ctrl_channel_) {
    ctrl_channel_->noblocking_poll();
    for (auto const& meta : ctrl_channel_->drain_pending_write_metas()) {
      handle_compressed_write_arrival(meta);
    }
  }
  for (auto& [channel_id, channel] : channels_) {
    if (!channel) continue;
    bool polled = false;
    std::vector<CQMeta> cq_datas;
    polled = channel->poll_once(cq_datas);
    if (polled) {
      for (auto const& cq_data : cq_datas) {
        UCCL_LOG(INFO, UCCL_RDMA)
            << "RecvConnection::poll_and_process_completions - Channel "
            << channel_id << " polled completion: " << cq_data;
      }
    }
  }
  UCCL_LOG_EVERY_N(INFO, UCCL_RDMA, 100000000)
      << "RecvConnection::polling_loop - Still running, channels: "
      << channels_.size();
}

void RecvConnection::recv_routine() {
  std::lock_guard<std::mutex> guard(recv_routine_mu_);
  poll_and_process_completions();
}
