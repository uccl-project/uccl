#pragma once
#include "common.h"
#include "compression.h"
#include "rdma_ctrl_channel.h"
#include "rdma_data_channel.h"
#include "seq_num.h"
#include <cc/cc_state.h>
#include <cc/link_bandwidth.h>
#include <array>
#include <chrono>
#include <limits>
#include <optional>
#include <random>

class RDMAConnection {
 public:
  // ── Lifecycle ──────────────────────────────────────────────────────────────
  RDMAConnection();
  virtual ~RDMAConnection();

  // ── Channel registry ───────────────────────────────────────────────────────
  virtual void add_channel(uint32_t channel_id,
                           std::shared_ptr<RDMADataChannel> channel);

  virtual std::shared_ptr<RDMADataChannel> get_channel(
      uint32_t channel_id) const;

  virtual size_t channel_count() const;

  virtual std::unordered_map<uint32_t, std::shared_ptr<RDMADataChannel>> const&
  channels() const;

  // ── Channel selection ──────────────────────────────────────────────────────
  // Select next channel using round-robin algorithm
  // Returns: pair<channel_id, context_id>, or pair<0, 0> on failure
  std::pair<uint32_t, uint64_t> select_next_channel_round_robin();

  // Select next channel using random selection algorithm
  // Returns: pair<channel_id, context_id>, or pair<0, 0> on failure
  std::pair<uint32_t, uint64_t> select_next_channel_random();

  // Lock-free hot-path channel cache. `channels_` is append-only during
  // connection setup, so once cached the snapshot stays valid for the
  // connection's lifetime. Falls back through the locked path if not built.
  RDMADataChannel* get_channel_fast(uint32_t channel_id) const;

  // Select next channel via round-robin without acquiring `mutex_` in the
  // common case. Returns (channel_id, channel_ptr); on first call this
  // primes the cache under an exclusive lock.
  std::pair<uint32_t, RDMADataChannel*> select_next_channel_round_robin_fast();

 protected:
  void build_fast_channel_cache();

  mutable std::shared_mutex mutex_;
  std::unordered_map<uint32_t, std::shared_ptr<RDMADataChannel>> channels_;
  std::atomic<uint32_t> last_channel_id_;

  // Lock-free channel pointer cache (populated lazily on first hot-path use).
  mutable std::vector<RDMADataChannel*> fast_channels_;
  mutable std::atomic<size_t> fast_channel_count_{0};
  mutable std::atomic<bool> fast_channels_ready_{false};
};

class SendConnection : public RDMAConnection {
 public:
  // ── Types ──────────────────────────────────────────────────────────────────
  struct OneSidedBatchOp {
    void* local_addr = nullptr;
    size_t size = 0;
    MRArray const* local_mr_array = nullptr;
    FifoItem const* slot_item = nullptr;
  };

  struct RawBatchWait {
    int64_t wr_id = -1;
    size_t iov_count = 0;
  };

  // ── Lifecycle ──────────────────────────────────────────────────────────────
  explicit SendConnection(double link_bandwidth_bps = 400.0 * 1e9 / 8.0);

  ~SendConnection();

  // ── Channel registry ───────────────────────────────────────────────────────
  void add_channel(uint32_t channel_id,
                   std::shared_ptr<RDMADataChannel> channel) override;

  std::shared_ptr<RDMADataChannel> get_channel(
      uint32_t channel_id) const override;

  size_t channel_count() const override;

  size_t data_channel_count() const;

  std::unordered_map<uint32_t, std::shared_ptr<RDMADataChannel>> const&
  channels() const override;

  // ── Control channel ────────────────────────────────────────────────────────
  template <typename T>
  void set_control_channel(T&& ctrl_channel) {
    std::unique_lock<std::shared_mutex> lock(ctrl_channel_mutex_);
    if (ctrl_channel_) {
      throw std::runtime_error(
          "SendConnection: Control channel has already been set");
    }
    ctrl_channel_ = std::forward<T>(ctrl_channel);
  }

  // ── One-sided transfer ─────────────────────────────────────────────────────
  // Terminal posting failure; already-posted chunks have been drained.
  static constexpr int kPostError = -3;
  int64_t post_write_or_read(std::shared_ptr<RDMASendRequest> req);

  // True iff a write of msg_size bytes with this ctx would take the
  // split-first compression path in post_write_or_read().
  bool will_compress_write(SendType send_type, size_t msg_size,
                           CompressCtx const& compress_ctx) const;
  bool will_compress_write(std::shared_ptr<RDMASendRequest> const& req) const;

  // max_iov_bytes: largest iov in the batch. Small write batches below
  // kMinCompressBytes can stay on the raw path even when compression is
  // enabled.
  bool can_use_raw_one_sided_batch(SendType send_type,
                                   size_t max_iov_bytes = 0);

  // With window_full set, the call does not wait for room in the wr_id
  // window: if the whole batch does not fit, it posts nothing, takes no
  // wr_ids, sets *window_full and returns false.
  bool post_write_or_read_batch(SendType send_type, OneSidedBatchOp const* ops,
                                size_t num_ops, int64_t* wr_ids,
                                RawBatchWait* waits = nullptr,
                                size_t* num_waits = nullptr,
                                bool* window_full = nullptr);

  // ── Compression setup ──────────────────────────────────────────────────────
  void set_remote_decompress_buf(RemoteMemInfo const& m);

  void set_local_compression_buffers(std::shared_ptr<RegMemBlock> ring,
                                     std::shared_ptr<RegMemBlock> buffer);

  // ── Completion ─────────────────────────────────────────────────────────────
  bool check_completion(int64_t wr_id);
  // After check_completion() returned true: whether one of wr_id's WRs
  // completed in error.
  bool request_failed(int64_t wr_id) const;

  // ── Polling ────────────────────────────────────────────────────────────────
  void send_routine();

  // Flush any batched send WRs on all channels of this connection. Used to
  // amortize doorbell cost across many small RDMA writes/reads posted via
  // g_uccl_batch_post.
  void flush_batches();

 private:
  // ── Members ────────────────────────────────────────────────────────────────
  // Destroy the control QP before releasing the peer's ACK target.
  std::shared_ptr<RegMemBlock> ack_ring_;
  std::shared_ptr<RegMemBlock> compress_buffer_;
  std::shared_ptr<SendControlChannel> ctrl_channel_;
  mutable std::shared_mutex ctrl_channel_mutex_;
  std::shared_ptr<AtomicBitmapPacketTrackerMultiAck> tracker_;
  std::mutex send_routine_mu_;

  uccl::cc::CongestionControlState cc_;
  // The poller updates CC state; senders only read this window snapshot.
  std::atomic<size_t> cc_window_bytes_{0};
  std::atomic<uint32_t> chunk_tsc_counter_{0};
  // Keep byte bookkeeping independent of CQ polling and CC updates.
  std::mutex cc_send_mu_;
  std::unordered_map<uint32_t, size_t> cc_send_bytes_;

  // Compressed-write state
  RemoteMemInfo remote_decompress_buf_;
  struct PendingCompressed {
    WriteReqMeta meta;
    uint64_t arena_offset = 0;
    uint64_t arena_bytes = 0;
    bool meta_pushed = false;
  };
  std::mutex pending_compressed_mu_;
  std::unordered_map<uint32_t, PendingCompressed> pending_compressed_;
  std::atomic<size_t> pending_compressed_count_{0};

  // Per-chunk inflight byte counter for CC window checks.
  // Unlike tracker_->get_total_inflight_bytes() which only decreases when ALL
  // chunks of a message are acked, this counter decreases on each chunk CQE.
  std::atomic<size_t> cc_inflight_bytes_{0};

  // Pending chunked request state for per-chunk CC pacing.
  struct PendingChunkedState {
    std::shared_ptr<RDMASendRequest> req;
    std::vector<MessageChunk> chunks;
    size_t next_chunk_idx = 0;
    int remaining_expected_count = 0;
  };
  std::optional<PendingChunkedState> pending_chunked_;

  // ── Congestion control ─────────────────────────────────────────────────────
  // Bump-pointer allocator over the peer's decompress_buffer. Released by
  // poll_ack_ring() once the receiver's ack lands in ack_ring_.
  struct DecompressArena {
    uint64_t size = 0;
    uint64_t head = 0;
    std::map<uint64_t, uint64_t> inflight;  // offset → bytes
    std::mutex mu;

    bool try_reserve(uint64_t bytes, uint64_t* offset);

    void release(uint64_t offset);
  };
  DecompressArena decompress_arena_;

  size_t current_inflight_limit_bytes();

  // Return the inflight byte count, depends on CC enablement status
  size_t current_inflight_bytes();

  // ── Internal posting ───────────────────────────────────────────────────────
  // Reserve `count` consecutive wr_ids and return the first. Drives completions
  // until the tracker window has room for all of them.
  uint32_t reserve_wr_ids(uint32_t count);
  // One pass of that wait: returns the first wr_id, or -1 if the window still
  // has no room for all of them.
  int64_t try_reserve_wr_ids(uint32_t count);

  int64_t submit_request(RDMADataChannel* channel,
                         std::shared_ptr<RDMASendRequest> const& req,
                         bool immediate = false);

  void drain_failed_request(int64_t wr_id, size_t posted_chunks);

  // Send a request through the appropriate channel
  // Returns true on success, false on failure
  bool post_request_on_channel(std::shared_ptr<RDMASendRequest> req);

  // ── Chunked posting ────────────────────────────────────────────────────────
  // Build and post a single chunk from a split message.
  bool post_single_chunk(std::shared_ptr<RDMASendRequest> const& req,
                         MessageChunk const& chunk, size_t chunk_index,
                         size_t total_chunks, size_t num_channels,
                         int& expected_chunk_count);

  // Post remaining chunks from a previously paused request.
  // Returns 1 if done, 0 if CC-blocked, kPostError on posting failure.
  int drain_pending_chunks();

  bool post_chunked_request(std::shared_ptr<RDMASendRequest> req);

  // ── Compression send path ──────────────────────────────────────────────────
  // Post `num_chunks` equal-sized chunks of a compressed segment, round-robin
  // across data channels. Bypasses ChunkSplitStrategy to keep WR count low.
  bool post_compressed_segment(std::shared_ptr<RDMASendRequest> const& req,
                               size_t seg_size, size_t num_chunks,
                               size_t num_channels, size_t posted_before);

  // A compressed write waits for the peer's ACKs before it posts anything, so
  // no error CQE would end the wait if the peer died. Probe the peer with a
  // zero-byte write whenever the wait has lasted this long.
  static constexpr std::chrono::milliseconds kPeerProbeInterval{100};
  enum class PeerProbeState : uint8_t { kPending, kDone, kFailed };
  struct PeerProbe {
    SendConnection* conn = nullptr;
    uint64_t wr_id = 0;
    std::chrono::steady_clock::time_point last =
        std::chrono::steady_clock::now();
    explicit PeerProbe(SendConnection* c = nullptr) : conn(c) {}
    ~PeerProbe() {
      if (conn && wr_id != 0) conn->cancel_peer_probe(wr_id);
    }
    PeerProbe(PeerProbe const&) = delete;
    PeerProbe& operator=(PeerProbe const&) = delete;
  };
  void complete_peer_probe(uint64_t wr_id, bool failed);
  void cancel_peer_probe(uint64_t wr_id);
  std::atomic<uint32_t> next_probe_id_{1};
  std::mutex peer_probe_mu_;
  std::unordered_map<uint64_t, PeerProbeState> peer_probes_;
  // One turn of that wait. False once a probe has failed.
  bool wait_for_peer(PeerProbe& probe);

  // Two-phase compressed RDMA WRITE into one decompress_buffer slot.
  // WriteReqMeta is pushed after all data WCs land (see poll_data_channels).
  int64_t compress_write_request_split_first(
      std::shared_ptr<RDMASendRequest> req);

  // Push WriteReqMeta once all data WCs for wr_id have arrived.
  void maybe_push_compressed_meta(int64_t wr_id);

  // ── Polling internals ──────────────────────────────────────────────────────
  void poll_control_channel();

  void poll_data_channels();

  // Release arena slots for completed acks. Only scans in-flight entries.
  void poll_ack_ring();
};

class RecvConnection : public RDMAConnection {
 public:
  // ── Lifecycle ──────────────────────────────────────────────────────────────
  RecvConnection();

  ~RecvConnection();

  // ── Channel registry ───────────────────────────────────────────────────────
  void add_channel(uint32_t channel_id,
                   std::shared_ptr<RDMADataChannel> channel) override;

  std::shared_ptr<RDMADataChannel> get_channel(
      uint32_t channel_id) const override;

  size_t channel_count() const override;

  size_t data_channel_count() const;

  std::unordered_map<uint32_t, std::shared_ptr<RDMADataChannel>> const&
  channels() const override;

  // ── Control channel ────────────────────────────────────────────────────────
  template <typename T>
  void set_control_channel(T&& ctrl_channel) {
    if (ctrl_channel_) {
      throw std::runtime_error(
          "RecvConnection: Control channel has already been set");
    }
    ctrl_channel_ = std::forward<T>(ctrl_channel);
  }

  // ── Compression recv path
  // ────────────────────────────────────────────────────
  void set_remote_ack_ring(RemoteMemInfo const& m);

  void set_decompress_buffer(std::shared_ptr<RegMemBlock> buffer);

  void handle_compressed_write_arrival(WriteReqMeta const& m);

  struct AsyncAckCtx {
    int64_t wr_id;
    uint32_t ack_slot;
    uint64_t remote_ack_addr;
    uint32_t remote_ack_rkey;
    std::shared_ptr<RecvControlChannel> ctrl_channel;
  };

  static void post_ack_host_fn(void* user_data);

  // ── Polling ────────────────────────────────────────────────────────────────
  void poll_and_process_completions();

  void recv_routine();

 private:
  // ── Members ────────────────────────────────────────────────────────────────
  std::shared_ptr<RegMemBlock> decompress_buf_;
  std::shared_ptr<RecvControlChannel> ctrl_channel_;
  std::mutex recv_routine_mu_;
  RemoteMemInfo remote_ack_ring_;  // peer (sender) ack ring — write target
};
