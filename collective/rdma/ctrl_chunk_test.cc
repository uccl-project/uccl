#include "transport.h"
#include <chrono>
#include <cstring>
#include <iostream>

using namespace uccl;

// Requires one active RDMA NIC. Sends every ACK batch size that uc_post_acks()
// can build over a UD QP connected to itself, into receives sized like those of
// the control QP.
int main() {
  UCCL_CHECK(RDMAFactory::init_devs() > 0) << "No RDMA device";
  auto* dev = RDMAFactory::get_factory_dev(0);

  constexpr size_t kChunk = CtrlChunkBuffPool::kChunkSize;
  constexpr size_t kPkt = CtrlChunkBuffPool::kPktSize;
  constexpr size_t kSendOffset = kChunk;
  ibv_qp* qp;
  ibv_cq* cq;
  ibv_mr* mr;
  util_rdma_create_qp(dev->context, &qp, IBV_QPT_UD, false, false, &cq, false,
                      16, dev->pd, dev->ib_port_num, &mr, nullptr,
                      kSendOffset + kPkt * kMaxBatchCQ, 1, 1, 1, 1);
  ibv_qp_attr attr = {};
  attr.qp_state = IBV_QPS_RTR;
  UCCL_CHECK(ibv_modify_qp(qp, &attr, IBV_QP_STATE) == 0);
  attr = {};
  attr.qp_state = IBV_QPS_RTS;
  attr.sq_psn = BASE_PSN;
  UCCL_CHECK(ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_SQ_PSN) == 0);
  auto* ah = util_rdma_create_ah(dev->pd, dev->ib_port_num, dev->gid,
                                 dev->port_attr, dev->is_roce, dev->gid_idx);
  UCCL_CHECK(ah != nullptr);

  auto* base = static_cast<uint8_t*>(mr->addr);
  for (uint32_t num_ack = 1; num_ack <= kMaxBatchCQ; ++num_ack) {
    uint32_t const bytes = kPkt * num_ack;
    std::memset(base, 0, kChunk);
    std::memset(base + kSendOffset, num_ack, bytes);

    ibv_sge recv_sge = {(uint64_t)base, kChunk, mr->lkey};
    ibv_recv_wr recv_wr = {};
    recv_wr.sg_list = &recv_sge;
    recv_wr.num_sge = 1;
    ibv_recv_wr* bad_recv;
    UCCL_CHECK(ibv_post_recv(qp, &recv_wr, &bad_recv) == 0);

    ibv_sge send_sge = {(uint64_t)(base + kSendOffset), bytes, mr->lkey};
    ibv_send_wr send_wr = {};
    send_wr.sg_list = &send_sge;
    send_wr.num_sge = 1;
    send_wr.opcode = IBV_WR_SEND_WITH_IMM;
    send_wr.send_flags = IBV_SEND_SIGNALED;
    send_wr.imm_data = htonl(num_ack);
    send_wr.wr.ud.ah = ah;
    send_wr.wr.ud.remote_qpn = qp->qp_num;
    send_wr.wr.ud.remote_qkey = qp->qp_num;
    ibv_send_wr* bad_send;
    UCCL_CHECK(ibv_post_send(qp, &send_wr, &bad_send) == 0);

    bool sent = false, received = false;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!sent || !received) {
      if (std::chrono::steady_clock::now() > deadline) {
        std::cerr << "FAIL: " << num_ack << " ACKs (" << bytes
                  << " bytes) were " << (sent ? "sent" : "not sent")
                  << " but never received into a " << kChunk
                  << "-byte control buffer\n";
        return 1;
      }
      ibv_wc wc;
      int n = ibv_poll_cq(cq, 1, &wc);
      UCCL_CHECK(n >= 0);
      if (n == 0) continue;
      if (wc.status != IBV_WC_SUCCESS) {
        std::cerr << "FAIL: " << num_ack << " ACKs (" << bytes
                  << " bytes): " << ibv_wc_status_str(wc.status) << '\n';
        return 1;
      }
      if (wc.opcode != IBV_WC_RECV) {
        sent = true;
        continue;
      }
      received = true;
      UCCL_CHECK(ntohl(wc.imm_data) == num_ack);
      UCCL_CHECK(wc.byte_len == UD_ADDITION + bytes);
      UCCL_CHECK(std::memcmp(base + UD_ADDITION, base + kSendOffset, bytes) ==
                 0);
    }
  }
  std::cout << "PASS: received batches of 1 to " << kMaxBatchCQ << " ACKs\n";

  ibv_destroy_ah(ah);
  ibv_destroy_qp(qp);
  ibv_destroy_cq(cq);
  UCCL_CHECK(ibv_dereg_mr(mr) == 0);
  UCCL_CHECK(munmap(base, kSendOffset + kPkt * kMaxBatchCQ) == 0);
  return 0;
}
