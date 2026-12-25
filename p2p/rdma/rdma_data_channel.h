#pragma once
#include "common.h"
#include "post_retry.h"
#include "rdma_context.h"
#include "rdma_data_channel_impl.h"
#include "transport_type.h"
#include "util/debug.h"
#include "util/util.h"
#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

// When set on a thread, RDMADataChannel::submit_request() accumulates send
// requests in a per-channel batch instead of immediately posting them. The
// thread must subsequently call flush_batch() (typically via
// RDMAEndpoint::flush_all_sends()) to flush all pending work requests in a
// single doorbell per channel.
inline thread_local bool g_uccl_batch_post = false;

class RDMADataChannel {
 public:
  struct RawSendRequest {
    SendType send_type = SendType::Write;
    uint64_t wr_id = 0;
    uint64_t local_addr = 0;
    uint32_t local_len = 0;
    uint32_t local_key = 0;
    uint64_t remote_addr = 0;
    uint32_t remote_key = 0;
    ImmData imm_data = 0;
  };

  // ── Lifecycle ──────────────────────────────────────────────────────────────
  explicit RDMADataChannel(std::shared_ptr<RdmaContext> ctx,
                           uint32_t channel_id = 0);
  explicit RDMADataChannel(std::shared_ptr<RdmaContext> ctx,
                           ChannelMetaData const& remote_meta,
                           uint32_t channel_id = 0);

  RDMADataChannel(RDMADataChannel const&) = delete;
  RDMADataChannel& operator=(RDMADataChannel const&) = delete;

  ~RDMADataChannel();

  void establish_channel(ChannelMetaData const& remote_meta);

  // ── Send posting and batching ──────────────────────────────────────────────
  int64_t submit_request(std::shared_ptr<RDMASendRequest> req);

  // Immediate verbs post (bypasses g_uccl_batch_post). Returns 0 on success.
  int post_request(std::shared_ptr<RDMASendRequest> req);

  // Flush all accumulated batched send requests in one doorbell. Safe to call
  // when nothing is batched (returns 0). On a retryable error (see
  // is_retryable_post_error()) the requests that were not posted stay batched
  // for the next flush. After any other error, take_rejected() returns their
  // wr_ids.
  int flush_batch();
  // On a retryable error the caller reaps completions and calls again with the
  // same batch and posted, which counts the WRs already accepted.
  int post_raw_batch(std::vector<RawSendRequest> const& batch, size_t& posted);

  // Take the wr_ids of batched WRs that the QP rejected. They get no CQE, so
  // the caller must fail them. Returns false if there are none.
  bool take_rejected(std::vector<uint64_t>& wr_ids);

  // Post the drain WR that a full send queue or a broken QP did not take yet.
  // The poller calls this, since completions make room for it.
  void retry_drain();

  // ── Completion polling ─────────────────────────────────────────────────────
  // Given a CQE wr_id, return all wr_ids that should be acknowledged in the
  // tracker. With selective signaling, a single signaled CQE represents
  // completion of the WR with that wr_id plus the unsignaled WRs of the batch
  // paths posted since the previous signaled one. For CQEs that do not match
  // any pending group (i.e. immediate-path WRs that signaled themselves),
  // only the original wr_id is returned.
  void expand_completion(uint64_t cqe_wr_id, std::vector<uint64_t>& acks);

  // Same for an error CQE. Every WR that completes in error gets its own CQE,
  // signaled or not, so only the batch entries posted before cqe_wr_id are
  // implied, and they completed successfully (RC completes in order). Those
  // are appended to `succeeded`; cqe_wr_id itself is the caller's to fail.
  void expand_failed_completion(uint64_t cqe_wr_id,
                                std::vector<uint64_t>& succeeded);

  bool poll_once(std::vector<CQMeta>& cq_datas);

  // ── Ack writes ─────────────────────────────────────────────────────────────
  // Post an 8-byte RDMA WRITE ack to the sender's ack_ring.
  // Uses a pre-registered staging slot (bnxt_re rejects IBV_SEND_INLINE).
  int post_ack_write(uint64_t remote_addr, uint32_t remote_rkey,
                     uint32_t ack_slot, uint64_t value);

  // ── Accessors ──────────────────────────────────────────────────────────────
  std::shared_ptr<ChannelMetaData> get_local_meta() const;
  std::shared_ptr<ChannelMetaData> get_remote_meta() const;
  std::shared_ptr<RdmaContext> const get_context() const;
  uint64_t const get_context_id() const;
  uint32_t get_channel_id() const;

 protected:
  // The control QP can still access this ring until the base destructor.
  std::shared_ptr<RegMemBlock> write_meta_local_;

 private:
  // ── Constants ──────────────────────────────────────────────────────────────
  static constexpr uint64_t kAckSignalMarker = 0xACCAFEFEull;
  static constexpr uint32_t kAckSigEvery = 64;
  static constexpr size_t kMaxFlushWr = 256;
  static constexpr size_t kSignalEvery = 64;

  // ── Members ────────────────────────────────────────────────────────────────
  std::shared_ptr<RdmaContext> ctx_;
  uint32_t channel_id_;

  struct ibv_cq_ex* cq_ex_;
  struct ibv_qp* qp_;
  struct ibv_ah* ah_;

  std::shared_ptr<ChannelMetaData> local_meta_;
  std::shared_ptr<ChannelMetaData> remote_meta_;

  std::unique_ptr<RDMADataChannelImpl> impl_;

  // Per-channel buffer for batched doorbell posting. Protected by batch_mu_.
  std::vector<std::shared_ptr<RDMASendRequest>> batch_;
  size_t batch_bytes_ = 0;
  std::mutex batch_mu_;

  // Verbs posting on a QP must be single-producer. Serialize direct posts,
  // deferred flushes, raw vector batches, and ack writes on this channel.
  std::mutex post_mu_;

  // Selective-signaling state: when the CQE of a signaled WR of a batched post
  // arrives, the unsignaled WRs posted before it are guaranteed (by the RC
  // ordering rules) to have completed and can be acknowledged together. Each
  // entry is one such signaled WR, in post order on this channel's QP.
  struct PendingSignalGroup {
    uint64_t signal_wr_id;
    std::vector<uint64_t> unsignaled_wr_ids;
  };
  std::deque<PendingSignalGroup> pending_groups_;
  std::mutex pending_mu_;

  // wr_ids of batched WRs that the QP rejected; see take_rejected().
  std::vector<uint64_t> rejected_wr_ids_;
  std::atomic<bool> any_rejected_{false};
  std::mutex rejected_mu_;

  // wr_ids of unsignaled WRs on the QP that no signaled WR of the batch paths
  // follows yet. Guarded by pending_mu_: a failed WR's CQE removes it.
  std::vector<uint64_t> partial_wr_ids_;
  std::atomic<bool> drain_due_{false};  // see retry_drain()
  bool drain_failed_qp_ = false;        // guarded by post_mu_

  // WRs that the send queue ever took, and those of them whose completion was
  // polled, which is when the provider frees their slots. The posting side
  // (post_mu_) reads sq_retired_ only when the last value it saw leaves no
  // room, so that the two sides do not share a cache line on every post.
  // Ack writes are never retired here: only the control channel posts them, and
  // it posts no batches.
  uint64_t sq_posted_ = 0;               // guarded by post_mu_
  uint64_t sq_retired_seen_ = 0;         // guarded by post_mu_
  std::atomic<uint64_t> sq_retired_{0};  // written with pending_mu_ held

  uint32_t ack_unsig_count_ = 0;  // selective-signal counter for post_ack_write
  std::mutex ack_mu_;             // serializes ibv_post_send for ack WRs

  std::vector<uint64_t> ack_staging_;  // staging buffer for post_ack_write
  struct ibv_mr* ack_staging_mr_ = nullptr;

  // ── QP init and SGE helpers ────────────────────────────────────────────────
  struct ibv_cq_ex* get_cq() const;
  struct ibv_qp* get_qp() const;
  void init_qp();
  int prepare_sge_list(struct ibv_sge* sge,
                       std::shared_ptr<RDMASendRequest> req);

  // ── Verbs posting (internal) ───────────────────────────────────────────────
  int __post_request_ex(std::shared_ptr<RDMASendRequest> req);
  int __post_request(std::shared_ptr<RDMASendRequest> req);

  // Whether to post `count` more WRs with ibv_wr_* rather than ibv_post_send.
  // ibv_wr_* is the cheaper one for a batch, but may only be used when the send
  // queue has room: when it is full, mlx5 writes the address and SGE of the
  // rejected WR into the last posted one, which silently loses that write.
  // Called with post_mu_ held, which keeps other posts out.
  bool use_extended_post(size_t count);

  // Counts WRs whose completion was polled. Called with pending_mu_ held.
  void retire_sq_slots(size_t count);

  // Give the WRs in partial_wr_ids_ a completion after the rest of their list
  // was rejected: an unsignaled WR that succeeds has no CQE, and there may be
  // no later WR to report it. Posts a signaled zero-byte write behind them,
  // whose CQE proves that they are done. Called with post_mu_ held.
  void drain_unsignaled();

  // Post batch[posted..] using a single ibv_wr_start/ibv_wr_complete pair (one
  // doorbell). The QP takes all of them, and `posted` becomes batch.size(), or
  // none. SRD requires each WR to be signaled even when doorbell-batched; other
  // transports signal only the last.
  int __flush_batch_ex(
      std::vector<std::shared_ptr<RDMASendRequest>> const& batch,
      size_t& posted);
  int __post_raw_batch_ex(std::vector<RawSendRequest> const& batch,
                          size_t& posted);

  // Ends the batch opened with ibv_wr_start, and queues the signal group of its
  // last WR. `unsignaled` holds the wr_ids of the ones before it.
  int __complete_batch_ex(struct ibv_qp_ex* qpx, uint64_t last_wr_id,
                          std::vector<uint64_t> unsignaled);

  // Posts wrs[posted..] with ibv_post_send, choosing which WRs are signaled,
  // and advances posted over the ones the send queue accepted.
  int __post_wr_list(std::vector<struct ibv_send_wr>& wrs, size_t& posted);

  // Legacy verbs path: build a linked ibv_send_wr list and post once.
  // `posted` is advanced over the WRs that the QP took.
  int __flush_batch_legacy(
      std::vector<std::shared_ptr<RDMASendRequest>> const& batch,
      size_t& posted);

  int __post_raw_batch_legacy(std::vector<RawSendRequest> const& batch,
                              size_t& posted);
};
