#include "rdma_data_channel.h"
#if UCCL_P2P_ENABLE_EFA
#include "providers/efa_data_channel_impl.h"
#endif
#include "providers/ib_data_channel_impl.h"
#include "util/debug.h"
#include "util/util.h"
#include "wr_id.h"
#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cstring>
#include <sstream>
#include <utility>

// ── Provider factory ─────────────────────────────────────────────────────────

std::unique_ptr<RDMADataChannelImpl> create_rdma_data_channel_impl() {
#if UCCL_P2P_ENABLE_EFA
  if (is_efa_transport()) return std::make_unique<EFADataChannelImpl>();
#endif
  return std::make_unique<IBDataChannelImpl>();
}

// ── Lifecycle ────────────────────────────────────────────────────────────────

RDMADataChannel::RDMADataChannel(std::shared_ptr<RdmaContext> ctx,
                                 uint32_t channel_id)
    : ctx_(ctx),
      channel_id_(channel_id),
      cq_ex_(nullptr),
      qp_(nullptr),
      ah_(nullptr),
      local_meta_(std::make_shared<ChannelMetaData>()),
      remote_meta_(std::make_shared<ChannelMetaData>()),
      impl_(create_rdma_data_channel_impl()) {
  init_qp();
}

RDMADataChannel::RDMADataChannel(std::shared_ptr<RdmaContext> ctx,
                                 ChannelMetaData const& remote_meta,
                                 uint32_t channel_id)
    : ctx_(ctx),
      channel_id_(channel_id),
      cq_ex_(nullptr),
      qp_(nullptr),
      ah_(nullptr),
      local_meta_(std::make_shared<ChannelMetaData>()),
      remote_meta_(std::make_shared<ChannelMetaData>(remote_meta)),
      impl_(create_rdma_data_channel_impl()) {
  init_qp();
  establish_channel(remote_meta);
}

RDMADataChannel::~RDMADataChannel() {
  if (qp_) ibv_destroy_qp(qp_);
  if (ack_staging_mr_) ibv_dereg_mr(ack_staging_mr_);
  if (cq_ex_) ibv_destroy_cq(ibv_cq_ex_to_cq(cq_ex_));
}

void RDMADataChannel::establish_channel(ChannelMetaData const& remote_meta) {
  remote_meta_ = std::make_shared<ChannelMetaData>(remote_meta);
  if (is_efa_transport()) {
    ah_ = ctx_->create_ah(remote_meta_->gid);
  }
  impl_->connect_qp(qp_, ctx_, *remote_meta_);
  UCCL_LOG_EP << "RDMADataChannel connected to remote qpn=" << remote_meta.qpn;
}

// ── Send posting and batching ──────────────────────────────────────────────

int64_t RDMADataChannel::submit_request(std::shared_ptr<RDMASendRequest> req) {
  if (g_uccl_batch_post) {
    // Cap how many bytes we accumulate before forcing a doorbell. This
    // preserves pipelining for large iovs (each WR posts ~immediately)
    // while still amortizing the doorbell cost across many small iovs.
    static constexpr size_t kBatchFlushBytes = 32 * 1024;
    size_t req_size = req->get_local_len();
    bool should_flush;
    {
      std::lock_guard<std::mutex> lock(batch_mu_);
      batch_.push_back(std::move(req));
      batch_bytes_ += req_size;
      should_flush = batch_bytes_ >= kBatchFlushBytes;
    }
    if (should_flush) flush_batch();
    return 0;  // success; actual post deferred until flush_batch().
  }
  return post_request(req);
}

int RDMADataChannel::post_request(std::shared_ptr<RDMASendRequest> req) {
  std::lock_guard<std::mutex> post_lock(post_mu_);
  // Only EFA needs ibv_wr_*; for a single WR it is no cheaper, and see
  // use_extended_post().
  int const ret =
      is_efa_transport() ? __post_request_ex(req) : __post_request(req);
  if (likely(ret == 0)) ++sq_posted_;
  return ret;
}

bool RDMADataChannel::use_extended_post(size_t count) {
  if (is_efa_transport()) return true;
  if (uses_legacy_verbs_provider(ctx_->get_vendor_id())) return false;
  if (sq_posted_ - sq_retired_seen_ + count <= kMaxSendWr) return true;
  // Pairs with the release in expand_completion(): the slots counted there are
  // free in the provider's queue too.
  sq_retired_seen_ = sq_retired_.load(std::memory_order_acquire);
  return sq_posted_ - sq_retired_seen_ + count <= kMaxSendWr;
}

int RDMADataChannel::flush_batch() {
  // Taken before the batch is detached, so that WRs put back below cannot be
  // overtaken by another flush.
  std::lock_guard<std::mutex> post_lock(post_mu_);
  std::vector<std::shared_ptr<RDMASendRequest>> queued;
  {
    std::lock_guard<std::mutex> lock(batch_mu_);
    if (batch_.empty()) return 0;
    queued.swap(batch_);
    batch_bytes_ = 0;
  }
  // Posted in bounded pieces, so that a backlog can still fit into the send
  // queue.
  for (size_t begin = 0; begin < queued.size(); begin += kMaxFlushWr) {
    auto const first = queued.begin() + begin;
    std::vector<std::shared_ptr<RDMASendRequest>> const local(
        first, first + std::min(queued.size() - begin, kMaxFlushWr));
    size_t posted = 0;
    bool const extended = use_extended_post(local.size());
    int ret = extended ? __flush_batch_ex(local, posted)
                       : __flush_batch_legacy(local, posted);
    sq_posted_ += posted;
    if (is_retryable_post_error(ret)) {
      // The send queue is full or the post was interrupted. Keep what was not
      // posted: the requests are already tracked, and the next flush retries
      // them.
      std::lock_guard<std::mutex> lock(batch_mu_);
      for (size_t i = begin + posted; i < queued.size(); ++i)
        batch_bytes_ += queued[i]->get_local_len();
      batch_.insert(batch_.begin(), std::make_move_iterator(first + posted),
                    std::make_move_iterator(queued.end()));
    } else if (unlikely(ret != 0)) {
      std::lock_guard<std::mutex> lock(rejected_mu_);
      for (size_t i = begin + posted; i < queued.size(); ++i)
        rejected_wr_ids_.push_back(static_cast<uint64_t>(queued[i]->wr_id));
      any_rejected_.store(true, std::memory_order_release);
      drain_unsignaled();
    }
    if (ret != 0) return ret;
  }
  return 0;
}

int RDMADataChannel::post_raw_batch(std::vector<RawSendRequest> const& batch,
                                    size_t& posted) {
  if (batch.empty()) return 0;
  std::lock_guard<std::mutex> post_lock(post_mu_);
  size_t const before = posted;
  bool const extended = use_extended_post(batch.size() - posted);
  int ret = extended ? __post_raw_batch_ex(batch, posted)
                     : __post_raw_batch_legacy(batch, posted);
  sq_posted_ += posted - before;
  if (unlikely(ret != 0 && !is_retryable_post_error(ret))) {
    std::lock_guard<std::mutex> lock(rejected_mu_);
    for (size_t i = posted; i < batch.size(); ++i)
      rejected_wr_ids_.push_back(batch[i].wr_id);
    any_rejected_.store(true, std::memory_order_release);
    drain_unsignaled();
  }
  return ret;
}

bool RDMADataChannel::take_rejected(std::vector<uint64_t>& wr_ids) {
  if (likely(!any_rejected_.load(std::memory_order_acquire))) return false;
  std::lock_guard<std::mutex> lock(rejected_mu_);
  any_rejected_.store(false, std::memory_order_relaxed);
  wr_ids.clear();
  wr_ids.swap(rejected_wr_ids_);
  return !wr_ids.empty();
}

void RDMADataChannel::retry_drain() {
  if (likely(!drain_due_.load(std::memory_order_relaxed))) return;
  std::lock_guard<std::mutex> post_lock(post_mu_);
  drain_unsignaled();
}

void RDMADataChannel::drain_unsignaled() {
  std::lock_guard<std::mutex> lock(pending_mu_);
  if (partial_wr_ids_.empty()) {
    // Never needed, or their own error CQEs or a later batch retired them.
    drain_due_.store(false, std::memory_order_relaxed);
    return;
  }
  // The peer does not check the address and rkey of a zero-byte write.
  struct ibv_send_wr wr {};
  struct ibv_send_wr* bad_wr = nullptr;
  wr.wr_id = kDrainWrId;
  wr.opcode = IBV_WR_RDMA_WRITE;
  wr.send_flags = IBV_SEND_SIGNALED;
  int const ret = ibv_post_send(qp_, &wr, &bad_wr);
  drain_due_.store(ret != 0, std::memory_order_relaxed);
  if (ret == 0) {
    ++sq_posted_;
    pending_groups_.push_back({kDrainWrId, std::move(partial_wr_ids_)});
    partial_wr_ids_.clear();
    return;
  }
  if (ret == ENOMEM || ret == EAGAIN || ret == EINTR || drain_failed_qp_)
    return;
  // The QP is of no more use. Once it is in the error state, the WRs still on
  // it are flushed with a CQE each, and so is the drain WR of the next retry.
  UCCL_LOG(ERROR) << "The QP rejected a drain WR: " << ret << " "
                  << strerror(ret) << ", local_qpn=" << qp_->qp_num;
  struct ibv_qp_attr attr {};
  attr.qp_state = IBV_QPS_ERR;
  drain_failed_qp_ = ibv_modify_qp(qp_, &attr, IBV_QP_STATE) == 0;
}

// ── Completion polling ─────────────────────────────────────────────────────

void RDMADataChannel::expand_completion(uint64_t cqe_wr_id,
                                        std::vector<uint64_t>& acks) {
  std::lock_guard<std::mutex> lock(pending_mu_);
  if (!pending_groups_.empty() &&
      pending_groups_.front().signal_wr_id == cqe_wr_id) {
    auto& group = pending_groups_.front();
    acks.insert(acks.end(), group.unsignaled_wr_ids.begin(),
                group.unsignaled_wr_ids.end());
    acks.push_back(cqe_wr_id);
    retire_sq_slots(group.unsignaled_wr_ids.size() + 1);
    pending_groups_.pop_front();
    return;
  }
  acks.push_back(cqe_wr_id);
  retire_sq_slots(1);
}

void RDMADataChannel::expand_failed_completion(
    uint64_t cqe_wr_id, std::vector<uint64_t>& succeeded) {
  std::lock_guard<std::mutex> lock(pending_mu_);
  size_t const before = succeeded.size();
  // Every group posted before the failed WR has had its signaled CQE, so the
  // failed WR is in the oldest group. With no group left it may be one of the
  // unsignaled WRs at the tail of a list the QP took only in part, which no
  // signaled WR follows yet.
  auto& ids = pending_groups_.empty()
                  ? partial_wr_ids_
                  : pending_groups_.front().unsignaled_wr_ids;
  // The failed WR is located by its wr_id, so this relies on the ids in a
  // pending group being distinct; a repeated id would acknowledge the wrong
  // WRs as succeeded.
  auto it = std::find(ids.begin(), ids.end(), cqe_wr_id);
  if (it != ids.end()) {
    succeeded.insert(succeeded.end(), ids.begin(), it);
    ids.erase(ids.begin(), it + 1);
  } else if (!pending_groups_.empty() &&
             pending_groups_.front().signal_wr_id == cqe_wr_id) {
    succeeded.insert(succeeded.end(), ids.begin(), ids.end());
    pending_groups_.pop_front();
  }
  retire_sq_slots(succeeded.size() - before + 1);
}

void RDMADataChannel::retire_sq_slots(size_t count) {
  sq_retired_.store(sq_retired_.load(std::memory_order_relaxed) + count,
                    std::memory_order_release);
}

bool RDMADataChannel::poll_once(std::vector<CQMeta>& cq_datas) {
  uint32_t nb_post_recv = 0;
  bool result = impl_->poll_once(cq_ex_, cq_datas, channel_id_, nb_post_recv);
  impl_->lazy_post_recv_wrs_n(qp_, nb_post_recv, false);
  return result;
}

// ── Ack writes ─────────────────────────────────────────────────────────────

int RDMADataChannel::post_ack_write(uint64_t remote_addr, uint32_t remote_rkey,
                                    uint32_t ack_slot, uint64_t value) {
  ack_staging_[ack_slot] = value;
  ibv_sge sge{};
  sge.addr = reinterpret_cast<uintptr_t>(&ack_staging_[ack_slot]);
  sge.length = sizeof(uint64_t);
  sge.lkey = ack_staging_mr_->lkey;
  std::lock_guard<std::mutex> lk(ack_mu_);
  bool signaled = false;
  if (++ack_unsig_count_ >= kAckSigEvery) {
    signaled = true;
    ack_unsig_count_ = 0;
  }
  std::lock_guard<std::mutex> post_lock(post_mu_);
  ++sq_posted_;
  int rc = impl_->post_write(qp_, ah_, remote_meta_->qpn, kAckSignalMarker,
                             &sge, remote_addr, remote_rkey, signaled);
  if (unlikely(rc != 0)) {
    UCCL_LOG(WARN) << "post_ack_write provider post failed slot=" << ack_slot
                   << " rc=" << rc << " errno=" << errno << " remote_addr=0x"
                   << std::hex << remote_addr << " rkey=0x" << remote_rkey
                   << " lkey=0x" << ack_staging_mr_->lkey << std::dec;
  }
  return rc;
}

// ── Accessors ──────────────────────────────────────────────────────────────

std::shared_ptr<ChannelMetaData> RDMADataChannel::get_local_meta() const {
  return local_meta_;
}

std::shared_ptr<ChannelMetaData> RDMADataChannel::get_remote_meta() const {
  return remote_meta_;
}

std::shared_ptr<RdmaContext> const RDMADataChannel::get_context() const {
  return ctx_;
}

uint64_t const RDMADataChannel::get_context_id() const {
  return ctx_->get_context_id();
}

uint32_t RDMADataChannel::get_channel_id() const { return channel_id_; }

// ── QP init and SGE helpers ──────────────────────────────────────────────────

struct ibv_cq_ex* RDMADataChannel::get_cq() const {
  return cq_ex_;
}

struct ibv_qp* RDMADataChannel::get_qp() const {
  return qp_;
}

void RDMADataChannel::init_qp() {
  impl_->init_pre_alloc_resources();
  impl_->init_qp(ctx_, &cq_ex_, &qp_, local_meta_.get());
  // Staging buffer for post_ack_write (one slot per ack ring entry).
  ack_staging_.resize(kAckRingDepth, 0);
  ack_staging_mr_ =
      ibv_reg_mr(ctx_->get_pd(), ack_staging_.data(),
                 kAckRingDepth * sizeof(uint64_t), IBV_ACCESS_LOCAL_WRITE);
  assert(ack_staging_mr_);
}

int RDMADataChannel::prepare_sge_list(struct ibv_sge* sge,
                                      std::shared_ptr<RDMASendRequest> req) {
  uint32_t total_len = req->get_local_len();
  uint64_t local_addr = req->get_local_address();
  uint32_t local_key = req->get_local_key();
  sge[0].addr = local_addr;
  sge[0].length = total_len;
  sge[0].lkey = local_key;
  return 1;
}

// ── Verbs posting (internal) ─────────────────────────────────────────────────

int RDMADataChannel::__post_request_ex(std::shared_ptr<RDMASendRequest> req) {
  auto* qpx = ibv_qp_to_qp_ex(qp_);
  ibv_wr_start(qpx);
  // UCCL_LOG(INFO, UCCL_RDMA) << *req;
  qpx->wr_id = req->wr_id;
  qpx->comp_mask = 0;
  qpx->wr_flags = IBV_SEND_SIGNALED;

  if (req->send_type == SendType::Send) {
    ibv_wr_rdma_write_imm(qpx, req->get_remote_key(), req->get_remote_address(),
                          req->imm_data);
  } else if (req->send_type == SendType::Write) {
    ibv_wr_rdma_write(qpx, req->get_remote_key(), req->get_remote_address());
  } else if (req->send_type == SendType::Read) {
    ibv_wr_rdma_read(qpx, req->get_remote_key(), req->get_remote_address());
  } else {
    UCCL_LOG(ERROR) << "Unknown SendType in RDMADataChannel::post_request";
    return -1;
  }

  struct ibv_sge sge[1];
  int num_sge = prepare_sge_list(sge, req);

  ibv_wr_set_sge_list(qpx, num_sge, sge);

  impl_->set_dst_address(qpx, ah_, remote_meta_->qpn);

  int ret = ibv_wr_complete(qpx);
  if (ret && !is_retryable_post_error(ret)) {
    std::ostringstream sge_info;
    sge_info << "[";
    for (int i = 0; i < num_sge; ++i) {
      if (i > 0) sge_info << ", ";
      sge_info << "{addr:0x" << std::hex << sge[i].addr << ", len:" << std::dec
               << sge[i].length << ", lkey:0x" << std::hex << sge[i].lkey
               << std::dec << "}";
    }
    sge_info << "]";

    UCCL_LOG(ERROR) << "ibv_wr_complete failed in post_request: " << ret << " "
                    << strerror(ret) << ", ah_=" << (void*)ah_
                    << ", remote_qpn=" << remote_meta_->qpn
                    << ", local_qpn=" << qp_->qp_num << ", wr_id=" << req->wr_id
                    << ", remote_key=" << req->get_remote_key()
                    << ", remote_addr=0x" << std::hex
                    << req->get_remote_address()
                    << ", local_key=" << req->get_local_key()
                    << ", num_sge=" << num_sge
                    << ", sge_list=" << sge_info.str() << std::dec;
  }
  return ret;
}

int RDMADataChannel::__post_request(std::shared_ptr<RDMASendRequest> req) {
  struct ibv_send_wr wr;
  struct ibv_send_wr* bad_wr = nullptr;
  struct ibv_sge sge[1];

  memset(&wr, 0, sizeof(wr));
  // UCCL_LOG(INFO, UCCL_RDMA) << *req;

  wr.wr_id = req->wr_id;
  wr.send_flags = IBV_SEND_SIGNALED;

  int num_sge = prepare_sge_list(sge, req);
  wr.sg_list = sge;
  wr.num_sge = num_sge;

  if (req->send_type == SendType::Send) {
    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    wr.wr.rdma.remote_addr = req->get_remote_address();
    wr.wr.rdma.rkey = req->get_remote_key();
    wr.imm_data = req->imm_data;
  } else if (req->send_type == SendType::Write) {
    wr.opcode = IBV_WR_RDMA_WRITE;
    wr.wr.rdma.remote_addr = req->get_remote_address();
    wr.wr.rdma.rkey = req->get_remote_key();
  } else if (req->send_type == SendType::Read) {
    wr.opcode = IBV_WR_RDMA_READ;
    wr.wr.rdma.remote_addr = req->get_remote_address();
    wr.wr.rdma.rkey = req->get_remote_key();
  } else {
    UCCL_LOG(ERROR) << "Unknown SendType in RDMADataChannel::post_request";
    return -1;
  }

  int ret = ibv_post_send(qp_, &wr, &bad_wr);

  if (ret && !is_retryable_post_error(ret)) {
    std::ostringstream sge_info;
    sge_info << "[";
    for (int i = 0; i < num_sge; ++i) {
      if (i > 0) sge_info << ", ";
      sge_info << "{addr:0x" << std::hex << sge[i].addr << ", len:" << std::dec
               << sge[i].length << ", lkey:0x" << std::hex << sge[i].lkey
               << std::dec << "}";
    }
    sge_info << "]";

    UCCL_LOG(ERROR) << "ibv_post_send failed: " << ret << " " << strerror(ret)
                    << ", ah_=" << (void*)ah_
                    << ", remote_qpn=" << remote_meta_->qpn
                    << ", local_qpn=" << qp_->qp_num << ", wr_id=" << req->wr_id
                    << ", remote_key=" << req->get_remote_key()
                    << ", remote_addr=0x" << std::hex
                    << req->get_remote_address() << ", num_sge=" << num_sge
                    << ", sge_list=" << sge_info.str();
  }
  return ret;
}

int RDMADataChannel::__complete_batch_ex(struct ibv_qp_ex* qpx,
                                         uint64_t last_wr_id,
                                         std::vector<uint64_t> unsignaled) {
  // Every WR of an EFA batch is signaled, so it needs no group.
  if (is_efa_transport()) return ibv_wr_complete(qpx);
  // Held from the post until the group is queued: another thread may poll the
  // CQEs of these WRs as soon as they are posted, and must find the group.
  std::lock_guard<std::mutex> lock(pending_mu_);
  int const ret = ibv_wr_complete(qpx);
  if (ret) return ret;
  // The last WR also acknowledges what a partly accepted list left behind.
  if (unlikely(!partial_wr_ids_.empty())) {
    unsignaled.insert(unsignaled.begin(), partial_wr_ids_.begin(),
                      partial_wr_ids_.end());
    partial_wr_ids_.clear();
  }
  if (!unsignaled.empty())
    pending_groups_.push_back({last_wr_id, std::move(unsignaled)});
  return 0;
}

int RDMADataChannel::__flush_batch_ex(
    std::vector<std::shared_ptr<RDMASendRequest>> const& batch,
    size_t& posted) {
  if (posted == batch.size()) return 0;
  // SGE storage must remain valid until ibv_wr_complete.
  std::vector<struct ibv_sge> sges(batch.size());
  size_t const last = batch.size() - 1;
  bool const signal_all = is_efa_transport();
  std::vector<uint64_t> unsignaled;
  if (!signal_all) unsignaled.reserve(last - posted);
  auto* qpx = ibv_qp_to_qp_ex(qp_);
  ibv_wr_start(qpx);
  for (size_t i = posted; i < batch.size(); ++i) {
    auto const& req = batch[i];
    qpx->wr_id = req->wr_id;
    qpx->comp_mask = 0;
    qpx->wr_flags = (signal_all || i == last) ? IBV_SEND_SIGNALED : 0;
    if (req->send_type == SendType::Send) {
      ibv_wr_rdma_write_imm(qpx, req->get_remote_key(),
                            req->get_remote_address(), req->imm_data);
    } else if (req->send_type == SendType::Write) {
      ibv_wr_rdma_write(qpx, req->get_remote_key(), req->get_remote_address());
    } else if (req->send_type == SendType::Read) {
      ibv_wr_rdma_read(qpx, req->get_remote_key(), req->get_remote_address());
    } else {
      UCCL_LOG(ERROR) << "Unknown SendType in __flush_batch_ex";
      ibv_wr_abort(qpx);
      return -1;
    }
    int num_sge = prepare_sge_list(&sges[i], req);
    ibv_wr_set_sge_list(qpx, num_sge, &sges[i]);
    impl_->set_dst_address(qpx, ah_, remote_meta_->qpn);
    if (!signal_all && i != last)
      unsignaled.push_back(static_cast<uint64_t>(req->wr_id));
  }
  int ret = __complete_batch_ex(qpx, static_cast<uint64_t>(batch[last]->wr_id),
                                std::move(unsignaled));
  if (ret) {
    if (!is_retryable_post_error(ret)) {
      UCCL_LOG(ERROR) << "ibv_wr_complete failed in __flush_batch_ex: " << ret
                      << " " << strerror(ret) << ", batch_size=" << batch.size()
                      << ", local_qpn=" << qp_->qp_num;
    }
    return ret;
  }
  posted = batch.size();
  return 0;
}

int RDMADataChannel::__post_wr_list(std::vector<struct ibv_send_wr>& wrs,
                                    size_t& posted) {
  // Besides the last WR, every kSignalEvery-th unsignaled one is signaled: a
  // queue filled by partly accepted lists still has a completion to wait for.
  // Held across the post, so that no CQE is expanded before its group exists.
  std::lock_guard<std::mutex> lock(pending_mu_);
  size_t unsignaled = partial_wr_ids_.size();
  for (size_t i = posted; i < wrs.size(); ++i) {
    bool const last = i + 1 == wrs.size();
    bool const signal = last || unsignaled + 1 >= kSignalEvery;
    wrs[i].send_flags = signal ? IBV_SEND_SIGNALED : 0;
    wrs[i].next = last ? nullptr : &wrs[i + 1];
    unsignaled = signal ? 0 : unsignaled + 1;
  }
  struct ibv_send_wr* bad_wr = nullptr;
  int ret = ibv_post_send(qp_, wrs.data() + posted, &bad_wr);
  size_t end = wrs.size();
  if (ret) end = bad_wr ? bad_wr - wrs.data() : posted;
  // A signaled WR acknowledges the unsignaled ones posted before it.
  for (; posted < end; ++posted) {
    auto const& wr = wrs[posted];
    if (!(wr.send_flags & IBV_SEND_SIGNALED)) {
      partial_wr_ids_.push_back(wr.wr_id);
    } else if (!partial_wr_ids_.empty()) {
      pending_groups_.push_back({wr.wr_id, partial_wr_ids_});
      partial_wr_ids_.clear();
    }
  }
  return ret;
}

int RDMADataChannel::__flush_batch_legacy(
    std::vector<std::shared_ptr<RDMASendRequest>> const& batch,
    size_t& posted) {
  if (batch.empty()) return 0;
  std::vector<struct ibv_send_wr> wrs(batch.size());
  std::vector<struct ibv_sge> sges(batch.size());
  for (size_t i = 0; i < batch.size(); ++i) {
    auto const& req = batch[i];
    auto& wr = wrs[i];
    std::memset(&wr, 0, sizeof(wr));
    wr.wr_id = req->wr_id;
    int num_sge = prepare_sge_list(&sges[i], req);
    wr.sg_list = &sges[i];
    wr.num_sge = num_sge;
    if (req->send_type == SendType::Send) {
      wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
      wr.wr.rdma.remote_addr = req->get_remote_address();
      wr.wr.rdma.rkey = req->get_remote_key();
      wr.imm_data = req->imm_data;
    } else if (req->send_type == SendType::Write) {
      wr.opcode = IBV_WR_RDMA_WRITE;
      wr.wr.rdma.remote_addr = req->get_remote_address();
      wr.wr.rdma.rkey = req->get_remote_key();
    } else if (req->send_type == SendType::Read) {
      wr.opcode = IBV_WR_RDMA_READ;
      wr.wr.rdma.remote_addr = req->get_remote_address();
      wr.wr.rdma.rkey = req->get_remote_key();
    } else {
      UCCL_LOG(ERROR) << "Unknown SendType in __flush_batch_legacy";
      return -1;
    }
  }
  int ret = __post_wr_list(wrs, posted);
  if (ret && !is_retryable_post_error(ret)) {
    UCCL_LOG(ERROR) << "ibv_post_send failed in __flush_batch_legacy: " << ret
                    << " " << strerror(ret) << ", batch_size=" << batch.size()
                    << ", local_qpn=" << qp_->qp_num;
  }
  return ret;
}

int RDMADataChannel::__post_raw_batch_ex(
    std::vector<RawSendRequest> const& batch, size_t& posted) {
  if (posted == batch.size()) return 0;
  std::vector<struct ibv_sge> sges(batch.size());
  size_t const last = batch.size() - 1;
  bool const signal_all = is_efa_transport();
  std::vector<uint64_t> unsignaled;
  if (!signal_all) unsignaled.reserve(last - posted);
  auto* qpx = ibv_qp_to_qp_ex(qp_);
  ibv_wr_start(qpx);
  for (size_t i = posted; i < batch.size(); ++i) {
    auto const& req = batch[i];
    qpx->wr_id = req.wr_id;
    qpx->comp_mask = 0;
    qpx->wr_flags = (signal_all || i == last) ? IBV_SEND_SIGNALED : 0;
    if (req.send_type == SendType::Send) {
      ibv_wr_rdma_write_imm(qpx, req.remote_key, req.remote_addr, req.imm_data);
    } else if (req.send_type == SendType::Write) {
      ibv_wr_rdma_write(qpx, req.remote_key, req.remote_addr);
    } else if (req.send_type == SendType::Read) {
      ibv_wr_rdma_read(qpx, req.remote_key, req.remote_addr);
    } else {
      UCCL_LOG(ERROR) << "Unknown SendType in __post_raw_batch_ex";
      ibv_wr_abort(qpx);
      return -1;
    }
    sges[i].addr = req.local_addr;
    sges[i].length = req.local_len;
    sges[i].lkey = req.local_key;
    ibv_wr_set_sge_list(qpx, 1, &sges[i]);
    impl_->set_dst_address(qpx, ah_, remote_meta_->qpn);
    if (!signal_all && i != last) unsignaled.push_back(req.wr_id);
  }
  int ret = __complete_batch_ex(qpx, batch[last].wr_id, std::move(unsignaled));
  if (ret) {
    if (!is_retryable_post_error(ret)) {
      UCCL_LOG(ERROR) << "ibv_wr_complete failed in __post_raw_batch_ex: "
                      << ret << " " << strerror(ret)
                      << ", batch_size=" << batch.size()
                      << ", local_qpn=" << qp_->qp_num;
    }
    return ret;
  }
  posted = batch.size();
  return 0;
}

int RDMADataChannel::__post_raw_batch_legacy(
    std::vector<RawSendRequest> const& batch, size_t& posted) {
  if (batch.empty()) return 0;
  std::vector<struct ibv_send_wr> wrs(batch.size());
  std::vector<struct ibv_sge> sges(batch.size());
  for (size_t i = 0; i < batch.size(); ++i) {
    auto const& req = batch[i];
    auto& wr = wrs[i];
    std::memset(&wr, 0, sizeof(wr));
    wr.wr_id = req.wr_id;
    sges[i].addr = req.local_addr;
    sges[i].length = req.local_len;
    sges[i].lkey = req.local_key;
    wr.sg_list = &sges[i];
    wr.num_sge = 1;
    if (req.send_type == SendType::Send) {
      wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
      wr.wr.rdma.remote_addr = req.remote_addr;
      wr.wr.rdma.rkey = req.remote_key;
      wr.imm_data = req.imm_data;
    } else if (req.send_type == SendType::Write) {
      wr.opcode = IBV_WR_RDMA_WRITE;
      wr.wr.rdma.remote_addr = req.remote_addr;
      wr.wr.rdma.rkey = req.remote_key;
    } else if (req.send_type == SendType::Read) {
      wr.opcode = IBV_WR_RDMA_READ;
      wr.wr.rdma.remote_addr = req.remote_addr;
      wr.wr.rdma.rkey = req.remote_key;
    } else {
      UCCL_LOG(ERROR) << "Unknown SendType in __post_raw_batch_legacy";
      return -1;
    }
  }
  int ret = __post_wr_list(wrs, posted);
  if (ret && !is_retryable_post_error(ret)) {
    UCCL_LOG(ERROR) << "ibv_post_send failed in __post_raw_batch_legacy: "
                    << ret << " " << strerror(ret)
                    << ", batch_size=" << batch.size()
                    << ", local_qpn=" << qp_->qp_num;
  }
  return ret;
}
