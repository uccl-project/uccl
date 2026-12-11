#include "ib_data_channel_impl.h"
#include "util/debug.h"
#include "util/util.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#define GID_INDEX_DEFAULT 3
#define SERVICE_LEVEL 3
#define MIN_RNR_TIMER 12
#define TRAFFIC_CLASS 104

#define RNR_RETRY 7
#define RETRY_CNT 7
#define TIMEOUT 14
static constexpr uint32_t kDefaultMaxReadAtomic = 16;
static constexpr int kMaxCqe = kMaxSendWr + kMaxRecvWr;
static constexpr uint64_t kRecvWrIdMask = 1ull << 63;

static inline uint8_t get_read_atomic_depth(char const* env_name,
                                            uint8_t device_cap) {
  uint32_t requested = kDefaultMaxReadAtomic;
  if (char const* env = std::getenv(env_name)) {
    char* end = nullptr;
    unsigned long value = std::strtoul(env, &end, 10);
    if (end != env && value > 0) requested = static_cast<uint32_t>(value);
  }
  uint32_t cap = device_cap == 0 ? 1 : static_cast<uint32_t>(device_cap);
  return static_cast<uint8_t>(std::max<uint32_t>(1, std::min(requested, cap)));
}

void IBDataChannelImpl::init_qp(std::shared_ptr<RdmaContext> ctx,
                                struct ibv_cq_ex** cq_ex, struct ibv_qp** qp,
                                ChannelMetaData* local_meta) {
  *cq_ex = (struct ibv_cq_ex*)ibv_create_cq(ctx->get_ctx(), kMaxCqe, nullptr,
                                            nullptr, 0);
  assert(*cq_ex);

  struct ibv_qp_init_attr_ex qp_attr = {};
  memset(&qp_attr, 0, sizeof(qp_attr));

  uint32_t vendor_id = ctx->get_vendor_id();
  if (is_intel_vendor(vendor_id)) {  // Intel irdma
    // Does not support IBV_QP_INIT_ATTR_SEND_OPS_FLAGS.
    qp_attr.comp_mask = IBV_QP_INIT_ATTR_PD;
  } else {
    qp_attr.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
    qp_attr.send_ops_flags = IBV_QP_EX_WITH_RDMA_WRITE |
                             IBV_QP_EX_WITH_RDMA_WRITE_WITH_IMM |
                             IBV_QP_EX_WITH_RDMA_READ;
  }

  qp_attr.cap.max_send_wr = kMaxSendWr;
  qp_attr.cap.max_recv_wr = kMaxRecvWr;
  qp_attr.cap.max_send_sge = kMaxSendSeg;
  qp_attr.cap.max_recv_sge = kMaxRecvSeg;
  qp_attr.cap.max_inline_data = 0;

  qp_attr.send_cq = ibv_cq_ex_to_cq(*cq_ex);
  qp_attr.recv_cq = ibv_cq_ex_to_cq(*cq_ex);

  qp_attr.pd = ctx->get_pd();
  qp_attr.qp_context = ctx->get_ctx();
  qp_attr.sq_sig_all = 0;

  qp_attr.qp_type = IBV_QPT_RC;
  *qp = ibv_create_qp_ex(ctx->get_ctx(), &qp_attr);
  assert(*qp);

  struct ibv_qp_attr attr = {};
  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_INIT;
  attr.port_num = kPortNum;
  attr.pkey_index = 0;
  attr.qp_access_flags =
      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
  int const init_qp_rc = ibv_modify_qp(
      *qp, &attr,
      IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
  if (unlikely(init_qp_rc != 0)) {
    UCCL_LOG(ERROR) << "ibv_modify_qp INIT failed, rc=" << init_qp_rc
                    << ", errno=" << errno << " (" << strerror(errno) << ")";
    throw std::runtime_error("ibv_modify_qp INIT failed");
  }

  local_meta->gid = ctx->detect_gid(GID_INDEX_DEFAULT);
  local_meta->qpn = (*qp)->qp_num;
  local_meta->lid = ctx->query_lid(kPortNum);
}

void IBDataChannelImpl::connect_qp(struct ibv_qp* qp,
                                   std::shared_ptr<RdmaContext> ctx,
                                   ChannelMetaData const& remote_meta) {
  ibrc_qp_rtr_rts(qp, ctx, remote_meta);
}

void IBDataChannelImpl::ibrc_qp_rtr_rts(struct ibv_qp* qp,
                                        std::shared_ptr<RdmaContext> ctx,
                                        ChannelMetaData const& remote_meta) {
  int flags = 0;
  struct ibv_qp_attr attr = {};
  struct ibv_port_attr port_attr;
  int const query_port_rc =
      ibv_query_port(ctx->get_ctx(), kPortNum, &port_attr);
  if (unlikely(query_port_rc != 0)) {
    UCCL_LOG(ERROR) << "ibv_query_port failed, rc=" << query_port_rc
                    << ", errno=" << errno << " (" << strerror(errno) << ")";
    throw std::runtime_error("ibv_query_port failed");
  }

  // RTR
  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTR;
  attr.path_mtu = port_attr.active_mtu;
  attr.dest_qp_num = remote_meta.qpn;
  attr.rq_psn = 0;
  attr.max_dest_rd_atomic = get_read_atomic_depth(
      "UCCL_P2P_RDMA_MAX_DEST_RD_ATOMIC", ctx->get_max_qp_rd_atom());
  attr.min_rnr_timer = MIN_RNR_TIMER;
  if (port_attr.link_layer == IBV_LINK_LAYER_ETHERNET) {
    // RoCE
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = kPortNum;
    attr.ah_attr.sl = get_sl_from_env(SERVICE_LEVEL);
    attr.ah_attr.src_path_bits = 0;
    attr.ah_attr.grh.traffic_class = get_tc_from_env(TRAFFIC_CLASS);
    attr.ah_attr.grh.hop_limit = 64;
    memcpy(&attr.ah_attr.grh.dgid, remote_meta.gid.raw, 16);
    attr.ah_attr.grh.sgid_index = ctx->get_gid_index(GID_INDEX_DEFAULT);
  } else if (port_attr.link_layer == IBV_LINK_LAYER_INFINIBAND) {
    // Infiniband
    attr.ah_attr.is_global = 0;
    attr.ah_attr.dlid = remote_meta.lid;
    attr.ah_attr.port_num = kPortNum;
    attr.ah_attr.sl = 0;
    attr.ah_attr.src_path_bits = 0;
    attr.ah_attr.static_rate = 0;
    memset(&attr.ah_attr.grh, 0, sizeof(attr.ah_attr.grh));
  } else {
    UCCL_LOG(ERROR) << "Unknown link layer: " << port_attr.link_layer;
    throw std::runtime_error("Unknown link layer");
  }

  flags = IBV_QP_STATE | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
          IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER | IBV_QP_AV;
  int const rtr_rc = ibv_modify_qp(qp, &attr, flags);
  if (unlikely(rtr_rc != 0)) {
    UCCL_LOG(ERROR) << "ibv_modify_qp RTR failed, rc=" << rtr_rc
                    << ", errno=" << errno << " (" << strerror(errno) << ")";
    throw std::runtime_error("ibv_modify_qp RTR failed");
  }

  lazy_post_recv_wrs_n(qp, kMaxRecvWr, true);

  // RTS
  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTS;
  attr.timeout = TIMEOUT;
  attr.retry_cnt = RETRY_CNT;
  attr.rnr_retry = RNR_RETRY;
  attr.sq_psn = 0;
  attr.max_rd_atomic = get_read_atomic_depth("UCCL_P2P_RDMA_MAX_RD_ATOMIC",
                                             ctx->get_max_qp_init_rd_atom());
  flags = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
          IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
  int const rts_rc = ibv_modify_qp(qp, &attr, flags);
  if (unlikely(rts_rc != 0)) {
    UCCL_LOG(ERROR) << "ibv_modify_qp RTS failed, rc=" << rts_rc
                    << ", errno=" << errno << " (" << strerror(errno) << ")";
    throw std::runtime_error("ibv_modify_qp RTS failed");
  }
}

bool IBDataChannelImpl::poll_once(struct ibv_cq_ex* cq_ex,
                                  std::vector<CQMeta>& cq_datas,
                                  uint32_t channel_id, uint32_t& nb_post_recv) {
  nb_post_recv = 0;
  if (!cq_ex) {
    UCCL_LOG(INFO, UCCL_P2P)
        << "poll_once - channel_id: " << channel_id << ", cq_ex_ is null";
    return false;
  }

  struct ibv_wc pre_alloc_wcs[kBatchPollCqe];
  auto cq = ibv_cq_ex_to_cq(cq_ex);
  int ret = ibv_poll_cq(cq, kBatchPollCqe, pre_alloc_wcs);

  if (ret <= 0) {
    return false;
  }

  for (int i = 0; i < ret; i++) {
    auto wc = &pre_alloc_wcs[i];
    uint64_t wr_id = wc->wr_id;
    auto status = wc->status;
    if (unlikely(status != IBV_WC_SUCCESS)) {
      if (status == IBV_WC_WR_FLUSH_ERR) {
        // Cascade flush after a QP error; root cause logged by primary CQE.
        UCCL_LOG_EVERY_N(WARN, 1000) << "poll_once - channel_id: " << channel_id
                                     << ", WR_FLUSH_ERR, qp_num=0x" << std::hex
                                     << wc->qp_num << std::dec;
      } else {
        UCCL_LOG(WARN) << "poll_once - channel_id: " << channel_id
                       << ", CQE error, wr_id=" << wr_id
                       << ", status=" << status << " ("
                       << ibv_wc_status_str(status) << ")"
                       << ", opcode=" << wc->opcode
                       << ", byte_len=" << wc->byte_len << ", vendor_err=0x"
                       << std::hex << wc->vendor_err << ", qp_num=0x"
                       << wc->qp_num << ", wc_flags=0x" << wc->wc_flags
                       << std::dec;
      }
      // A flushed recv WR is not a failed send: its low bits (0..31) would be
      // taken for a message seq and retire that message early.
      if (wr_id & kRecvWrIdMask) continue;
      // Report the failed WR so its request completes as failed instead of
      // waiting forever for an ack. Only wr_id is defined for an error CQE.
      CQMeta cq_data{};
      cq_data.wr_id = wr_id;
      cq_data.status = status;
      cq_datas.emplace_back(cq_data);
    } else {
      CQMeta cq_data{};
      cq_data.wr_id = wr_id;
      cq_data.op_code = wc->opcode;
      // SEND/WRITE send completions do not define byte_len. In particular,
      // mlx5 leaves it untouched in the caller's WC array for these opcodes.
      if (wc->opcode == IBV_WC_RECV ||
          wc->opcode == IBV_WC_RECV_RDMA_WITH_IMM ||
          wc->opcode == IBV_WC_RDMA_READ || wc->opcode == IBV_WC_COMP_SWAP ||
          wc->opcode == IBV_WC_FETCH_ADD) {
        cq_data.len = wc->byte_len;
      }

      if (cq_data.op_code == IBV_WC_RECV_RDMA_WITH_IMM) {
        cq_data.imm = wc->imm_data;
        nb_post_recv++;
      } else {
        cq_data.imm = 0;
      }

      cq_datas.emplace_back(cq_data);
    }
  }

  return !cq_datas.empty();
}

void IBDataChannelImpl::lazy_post_recv_wrs_n(struct ibv_qp* qp, uint32_t n,
                                             bool force) {
  pending_post_recv_ += n;
  while (pending_post_recv_ >= kBatchPostRecvWr) {
    struct ibv_recv_wr* bad_wr = nullptr;
    pre_alloc_recv_wrs_[kBatchPostRecvWr - 1].next = nullptr;
    int const post_recv_rc = ibv_post_recv(qp, pre_alloc_recv_wrs_, &bad_wr);
    if (unlikely(post_recv_rc != 0)) {
      UCCL_LOG(ERROR) << "ibv_post_recv failed, rc=" << post_recv_rc << " ("
                      << strerror(post_recv_rc) << "), errno=" << errno << " ("
                      << strerror(errno) << ")";
      throw std::runtime_error("ibv_post_recv failed");
    }
    pre_alloc_recv_wrs_[kBatchPostRecvWr - 1].next =
        (kBatchPostRecvWr == kMaxRecvWr)
            ? nullptr
            : &pre_alloc_recv_wrs_[kBatchPostRecvWr];
    pending_post_recv_ -= kBatchPostRecvWr;
  }

  if (force && pending_post_recv_) {
    struct ibv_recv_wr* bad_wr = nullptr;
    pre_alloc_recv_wrs_[pending_post_recv_ - 1].next = nullptr;
    int const post_recv_rc = ibv_post_recv(qp, pre_alloc_recv_wrs_, &bad_wr);
    if (unlikely(post_recv_rc != 0)) {
      UCCL_LOG(ERROR) << "ibv_post_recv failed, rc=" << post_recv_rc << " ("
                      << strerror(post_recv_rc) << "), errno=" << errno << " ("
                      << strerror(errno) << ")";
      throw std::runtime_error("ibv_post_recv failed");
    }
    pre_alloc_recv_wrs_[pending_post_recv_ - 1].next =
        (pending_post_recv_ == kMaxRecvWr)
            ? nullptr
            : &pre_alloc_recv_wrs_[pending_post_recv_];
    pending_post_recv_ = 0;
  }
}

void IBDataChannelImpl::set_dst_address(struct ibv_qp_ex* qpx,
                                        struct ibv_ah* ah,
                                        uint32_t remote_qpn) {
  // IB RC doesn't need UD address setup
  (void)qpx;
  (void)ah;
  (void)remote_qpn;
}

int IBDataChannelImpl::post_write(struct ibv_qp* qp, struct ibv_ah* ah,
                                  uint32_t remote_qpn, uint64_t wr_id,
                                  struct ibv_sge* sge, uint64_t remote_addr,
                                  uint32_t remote_rkey, bool signaled) {
  (void)ah;
  (void)remote_qpn;
  ibv_send_wr wr{};
  wr.wr_id = wr_id;
  wr.opcode = IBV_WR_RDMA_WRITE;
  wr.sg_list = sge;
  wr.num_sge = 1;
  wr.wr.rdma.remote_addr = remote_addr;
  wr.wr.rdma.rkey = remote_rkey;
  wr.send_flags = signaled ? IBV_SEND_SIGNALED : 0;
  ibv_send_wr* bad = nullptr;
  return ibv_post_send(qp, &wr, &bad);
}

void IBDataChannelImpl::init_pre_alloc_resources() {
  pre_alloc_recv_wrs_ = new struct ibv_recv_wr[kMaxRecvWr];
  pending_post_recv_ = 0;
  for (int i = 0; i < kMaxRecvWr; i++) {
    pre_alloc_recv_wrs_[i] = {};
    pre_alloc_recv_wrs_[i].wr_id = kRecvWrIdMask | static_cast<uint64_t>(i);
    pre_alloc_recv_wrs_[i].next =
        (i == kMaxRecvWr - 1) ? nullptr : &pre_alloc_recv_wrs_[i + 1];
  }
}
