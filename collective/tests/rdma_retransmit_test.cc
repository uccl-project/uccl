#include "util/list.h"
#include <arpa/inet.h>
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// Two RDMAContexts exchange messages over a link that loses packets. The code
// that sends, retransmits, receives and acknowledges a chunk is compiled from
// collective/rdma. The types around it and the NIC are host doubles.
using namespace uccl;

// A failed check fails the test case instead of ending the process.
struct Check {
  bool ok;
  char const* what;
  ~Check() noexcept(false) {
    if (!ok) throw std::runtime_error(what);
  }
  template <typename T>
  Check& operator<<(T const&) {
    return *this;
  }
};
#define UCCL_CHECK(condition) \
  Check { static_cast<bool>(condition), "CHECK failed: " #condition }
#define UCCL_DCHECK UCCL_CHECK
#define UCCL_LOG_IF(level, condition) UCCL_CHECK(!(condition))
#define UCCL_LOG_IO UCCL_CHECK(true)
#define EXPECT(condition) \
  if (!(condition))       \
  throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #condition)
#define likely(x) (x)
#define unlikely(x) (x)

constexpr uint32_t kChunk = 64 << 10;
constexpr uint32_t kPaths = 4;
constexpr int kSrqWqes = 256;
constexpr size_t kSackBitmapSize = 128;
constexpr size_t kReassemblyMaxSeqnoDistance = kSackBitmapSize;
constexpr uint32_t kMaxReq = 16;
constexpr uint32_t kMAXRXOOO = 8, kMAXCumWQE = 4, kMAXCumBytes = 4 * kChunk;
constexpr uint32_t MAX_FLOW = 1, kTotalQP = 1, kSignalInterval = 1;
constexpr int ROCE_DUP_ACK_THRES = 32;
constexpr uint32_t ROCE_IPV4_HDR_OVERHEAD = 0, IB_HDR_OVERHEAD = 0;
constexpr uint32_t MAX_CHUNK_IB_4096_HDR_OVERHEAD = 0;
constexpr uint32_t MAX_CHUNK_ROCE_IPV4_4096_HDR_OVERHEAD = 0;
constexpr bool kTestNoHWTimestamp = true;
constexpr double freq_ghz = 1;
inline uint64_t rdtsc() { return 0; }
inline uint64_t to_usec(uint64_t tsc, double) { return tsc; }
inline uint32_t ucclParamNUM_ENGINES() { return 1; }
inline uint32_t ucclParamCHUNK_SIZE_KB() { return kChunk >> 10; }
#include "recv_size.inc"

struct __attribute__((packed)) be16_t {
  uint16_t raw;
  be16_t() = default;
  be16_t(uint16_t v) : raw(htons(v)) {}
  uint16_t value() const { return ntohs(raw); }
};
struct __attribute__((packed)) be64_t {
  uint64_t raw;
  be64_t() = default;
  be64_t(uint64_t v) : raw(v) {}
  uint64_t value() const { return raw; }
};

enum { IBV_WR_RDMA_WRITE_WITH_IMM, IBV_WR_SEND };
enum { IBV_SEND_SIGNALED = 2 };
union ibv_gid {};
struct ibv_port_attr {};
struct ibv_ah;
struct ibv_wc {
  uint32_t byte_len;
  uint32_t imm_data = 0;
  uint32_t qp_num = 0;
};
struct ibv_sge {
  uint64_t addr;
  uint32_t length;
  uint32_t lkey;
};
struct ibv_send_wr {
  uint64_t wr_id;
  ibv_send_wr* next;
  ibv_sge* sg_list;
  int num_sge;
  int opcode;
  int send_flags;
  uint32_t imm_data;
  struct {
    struct {
      uint64_t remote_addr;
      uint32_t rkey;
    } rdma;
  } wr;
};
struct Message {
  int opcode;
  uint64_t wr_id;
  std::vector<char> bytes;
};
struct ibv_qp {
  uint32_t qp_num = 0;
  size_t depth = 1024;
  std::deque<Message> posted;
};
inline int ibv_post_send(ibv_qp* qp, ibv_send_wr* wr, ibv_send_wr** bad_wr) {
  for (; wr; wr = wr->next) {
    if (qp->posted.size() == qp->depth) {
      *bad_wr = wr;
      return ENOMEM;
    }
    Message message{wr->opcode, wr->wr_id, {}};
    for (int i = 0; i < wr->num_sge; i++) {
      auto* data = reinterpret_cast<char*>(wr->sg_list[i].addr);
      message.bytes.insert(message.bytes.end(), data,
                           data + wr->sg_list[i].length);
    }
    qp->posted.push_back(std::move(message));
  }
  return 0;
}

struct CQEDesc {
  uint64_t data;
};
#include "csn.inc"
struct PCB {
  static constexpr size_t kSackBitmapBucketSize = 64;
#include "pcb.inc"
};
#include "imm_data.inc"
#include "remote_ctx.inc"
#include "retr_hdr.inc"
#include "rx_tracking.inc"
#include "sack_hdr.inc"
struct CtrlChunkBuffPool {
  static constexpr size_t kPktSize = sizeof(UcclSackHdr);
};

struct PollCtx {
  bool done = false;
};
inline void uccl_wakeup(PollCtx* ctx) { ctx->done = true; }
struct ucclRequest {
  void* context;
  int mid;
  PollCtx* poll_ctx;
  struct {
    uint64_t data_len[1];
    struct {
      uint32_t size;
    } elems[1];
  } recv;
  struct {
    uint32_t data_len;
    uint64_t laddr, raddr;
    uint32_t lkey, rkey, rid, sent_offset;
  } send;
};
struct RecvRequest {
  enum type { UNUSED, RECV } type;
  ucclRequest* ureq;
  uint32_t received_bytes[1];
};
struct wr_ex {
  ibv_send_wr wr;
  ibv_sge sge;
  ucclRequest* ureq;
  uint32_t qpidx;
  uint32_t rtx_first_piece;
};

// Buffers that must all be back when nothing is in flight.
struct Pool {
  size_t element;
  std::vector<uint64_t> free_list;
  std::vector<std::vector<char>> storage;
  Pool(size_t n, size_t element) : element(element) {
    for (size_t i = 0; i < n; i++) {
      storage.emplace_back(element);
      free_list.push_back(reinterpret_cast<uint64_t>(storage[i].data()));
    }
  }
  bool full() { return free_list.size() == storage.size(); }
  int alloc_buff(uint64_t* addr) {
    if (free_list.empty()) return -1;
    *addr = free_list.back();
    free_list.pop_back();
    return 0;
  }
  void free_buff(uint64_t addr) { free_list.push_back(addr); }
};

struct SharedIOContext {
  Pool hdrs{256, 64}, descs{1024, sizeof(CQEDesc)};
  // Receive WQEs that the NIC can still use.
  int srq_wqes = kSrqWqes;
  uint32_t num_retr_hdrs() { return hdrs.free_list.size(); }
  void push_retr_hdr(uint64_t addr) { hdrs.free_buff(addr); }
  uint64_t pop_retr_hdr() {
    uint64_t addr;
    UCCL_CHECK(hdrs.alloc_buff(&addr) == 0);
    return addr;
  }
  uint32_t get_retr_hdr_lkey() { return 0; }
  void push_cqe_desc(CQEDesc* desc) {
    descs.free_buff(reinterpret_cast<uint64_t>(desc));
  }
  CQEDesc* pop_cqe_desc() {
    uint64_t addr;
    UCCL_CHECK(descs.alloc_buff(&addr) == 0);
    return reinterpret_cast<CQEDesc*>(addr);
  }
  // Only for ACKs that do not wait for the end of the batch.
  uint64_t pop_ctrl_chunk() { throw std::logic_error("pop_ctrl_chunk"); }
  bool is_rc_mode() { return false; }
  bool bypass_pacing() { return true; }
};

class RDMAContext;
struct SubUcclFlow {
  struct Tracking {
    struct Chunk {
      struct wr_ex* wr_ex;
      uint32_t csn;
    };
    Pool* pool;
    std::deque<Chunk> chunks;
    bool empty() { return chunks.empty(); }
    Chunk get_unacked_chunk_from_idx(uint32_t i) {
      UCCL_CHECK(i < chunks.size());
      return chunks[i];
    }
    void track_chunk(ucclRequest*, struct wr_ex* chunk, uint64_t, uint32_t csn,
                     bool) {
      chunks.push_back({chunk, csn});
    }
    uint64_t ack_transmitted_chunks(void*, RDMAContext*, uint32_t n, uint64_t,
                                    uint64_t, uint64_t, uint32_t* unacked) {
      for (; n; n--) {
        *unacked -= chunks.front().wr_ex->sge.length;
        pool->free_buff(reinterpret_cast<uint64_t>(chunks.front().wr_ex));
        chunks.pop_front();
      }
      return 0;
    }
  } txtracking;
  uint32_t fid_ = 0;
  PCB pcb;
  RXTracking rxtracking;
  struct {
    list_head ack_link;
  } ack;
  uint16_t next_ack_path_ = 0;
  uint32_t unacked_bytes_ = 0;
  uint32_t in_wheel_cnt_ = 0;
  RecvRequest reqs_[kMaxReq]{};
  RecvRequest* get_recvreq_by_id(int id) { return &reqs_[id]; }
  void free_recvreq(RecvRequest* req) { *req = {}; }
  void update_scoreboard_rtt(uint64_t, uint32_t) {}
};
struct UcclFlow {
  SubUcclFlow* sub_flows_[1];
  uint32_t flowid() { return 0; }
};

class RDMAContext {
 public:
  enum class RetransmitResult { kSent, kRetryLater };
  RDMAContext(uint32_t mtu) : mtu_bytes_(mtu) {
    for (uint32_t i = 0; i < kPaths; i++) dp_qps_.push_back({&qps_[i]});
    subflow_.txtracking.pool = &wr_ex_;
    INIT_LIST_HEAD(&subflow_.ack.ack_link);
    INIT_LIST_HEAD(&ack_list_);
  }
  bool rc_mode() { return false; }
  bool senderCC_tx_message(struct ucclRequest* ureq);
  bool post_chunk(struct wr_ex* wr_ex);
  RetransmitResult try_retransmit_chunk(SubUcclFlow*, struct wr_ex*);
  template <typename T>
  void uc_rx_chunk(T* wc);
  template <typename T>
  void uc_rx_rtx_chunk(T* wc, uint64_t chunk_addr);
  template <typename T>
  void uc_rx_ack(T* wc, UcclSackHdr* ucclsackh);
  void craft_ack(SubUcclFlow*, uint64_t chunk_addr, int idx_in_chunk);
  void try_update_csn(SubUcclFlow*);
  void try_post_acks(int, uint64_t, bool) {}

  uint32_t select_qpidx_pot(uint32_t, void*) { return path_; }
  uint32_t EventOnChunkSize(SubUcclFlow*, uint32_t remaining) {
    return std::min(remaining, chunk_size_);
  }
  bool EventOnQueueData(SubUcclFlow*, struct wr_ex*, uint32_t, uint64_t) {
    return false;
  }
  bool EventOnTxRTXData(SubUcclFlow*, struct wr_ex*) { return true; }
  void EventOnTxRTXDataAbort(SubUcclFlow*, struct wr_ex*) {}
  void EventOnRxData(SubUcclFlow*, IMMData*) {}
  void EventOnRxRTXData(SubUcclFlow*, IMMData*) {}
  void EventOnRxACK(SubUcclFlow*, UcclSackHdr*) {}
  void EventOnRxNACK(SubUcclFlow*, UcclSackHdr*) {}
  void fast_retransmit_for_flow(SubUcclFlow*) { fast_retransmits_++; }
  void arm_timer_for_flow(SubUcclFlow*) {}
  void rearm_timer_for_flow(SubUcclFlow*) {}
  void disarm_timer_for_flow(SubUcclFlow*) {}
  uint64_t convert_nic_to_host(uint64_t t) { return t; }
  bool is_roce() { return true; }

  SharedIOContext io_;
  SharedIOContext* io_ctx_ = &io_;
  Pool wr_ex_{64, sizeof(struct wr_ex)};
  Pool* wr_ex_pool_ = &wr_ex_;
  ibv_qp qps_[kPaths];
  struct QP {
    ibv_qp* qp;
    uint32_t signal_cnt_ = 0;
  };
  std::vector<QP> dp_qps_;
  uint32_t path_ = 0;
  uint32_t qpn2idx_[kPaths]{};
  uint32_t port_entropy_ = kPaths;
  uint32_t engine_offset_ = 0;
  uint32_t unacked_ = 0;
  uint32_t* engine_unacked_bytes_ = &unacked_;
  uint32_t chunk_size_ = kChunk;
  int wheel_ = 0;
  int fast_retransmits_ = 0;
  SubUcclFlow subflow_;
  UcclFlow flow_{{&subflow_}};
  void* sender_flow_tbl_[MAX_FLOW] = {&flow_};
  void* receiver_flow_tbl_[MAX_FLOW] = {&flow_};
  list_head ack_list_;
  RemoteRDMAContext remote_ctx_{};
#include "mtu.inc"
};
#include "craft_ack.inc"
#include "receive.inc"
#include "receive_ack.inc"
}
#include "receive_original.inc"
#include "retransmit.inc"
#include "send.inc"

// The words of the QPN exchange that follow the QPNs.
struct UcclRDMAEngine {
  struct {
    ibv_qp* ctrl_qp_;
  } io_ctx_;
  static constexpr int size = sizeof(uint32_t);
  void send_peer(RDMAContext* rdma_ctx, char* buf, uint64_t peer_id) {
    struct {
      uint64_t peer_id;
    } ctrl_work{peer_id};
#include "send_peer.inc"
  }
  void recv_peer(RDMAContext* rdma_ctx, char* buf) {
#include "recv_peer.inc"
  }
}
}
;

struct Link {
  RDMAContext tx, rx;
  double loss;
  std::mt19937 rng{1};
  std::vector<Message> held;
  std::vector<char> src, dst;
  PollCtx poll_ctx;
  ucclRequest send{}, recv{};

  Link(uint32_t mtu, double loss, bool old_peer = false)
      : tx(mtu), rx(mtu), loss(loss) {
    ibv_qp ctrl_qp;
    UcclRDMAEngine engine{{&ctrl_qp}};
    for (auto* ctx : {&tx, &rx}) {
      char buf[3 * sizeof(uint32_t)] = {};
      engine.send_peer(ctx, buf, 7);
      // A build from before kPeerRtxPieces sends its peer id and nothing else,
      // and keeps the low 16 bits of what it gets.
      uint32_t word;
      memcpy(&word, buf + 2 * sizeof(word), sizeof(word));
      EXPECT(static_cast<uint16_t>(word) == 7);
      word = 7;
      if (old_peer) memcpy(buf + 2 * sizeof(word), &word, sizeof(word));
      engine.recv_peer(ctx, buf);
      EXPECT(ctx->remote_ctx_.remote_peer_id == 7);
    }
  }

  // Posts a message of which the network loses every original chunk.
  void start(uint32_t len) {
    src.resize(len + 1);
    for (auto& c : src) c = static_cast<char>(rng());
    dst.assign(len + 1, 0);
    poll_ctx.done = false;
    recv = {};
    recv.context = &rx.flow_;
    recv.poll_ctx = &poll_ctx;
    recv.recv.elems[0].size = len;
    rx.subflow_.reqs_[0] = {RecvRequest::RECV, &recv, {0}};
    send = {};
    send.context = &tx.flow_;
    send.send.data_len = len;
    send.send.laddr = reinterpret_cast<uint64_t>(src.data());
    send.send.raddr = reinterpret_cast<uint64_t>(dst.data());
    EXPECT(tx.senderCC_tx_message(&send));
    for (auto& qp : tx.qps_) qp.posted.clear();
  }

  // Delivers the original chunk, which start() has taken off the link.
  void deliver_original(uint32_t idx) {
    auto* chunk = tx.subflow_.txtracking.get_unacked_chunk_from_idx(idx).wr_ex;
    memcpy(reinterpret_cast<void*>(chunk->wr.wr.rdma.remote_addr),
           reinterpret_cast<void*>(chunk->sge.addr), chunk->sge.length);
    ibv_wc wc{chunk->sge.length, chunk->wr.imm_data, 0};
    rx.uc_rx_chunk(&wc);
  }

  // Completes what tx has posted and carries it over the link, or holds it.
  void carry(bool hold = false) {
    for (auto& qp : tx.qps_) {
      for (; !qp.posted.empty(); qp.posted.pop_front()) {
        auto& message = qp.posted.front();
        if (message.opcode != IBV_WR_SEND) continue;
        auto* desc = reinterpret_cast<CQEDesc*>(message.wr_id);
        tx.io_.push_retr_hdr(desc->data);
        tx.io_.push_cqe_desc(desc);
        if (hold)
          held.push_back(message);
        else
          arrive(message);
      }
    }
  }

  // The first packet of a SEND takes a WQE. If another one is lost, the NIC
  // neither completes that WQE nor uses it again.
  void arrive(Message const& message) {
    std::bernoulli_distribution lost(loss);
    if (lost(rng) || rx.io_.srq_wqes == 0) return;
    rx.io_.srq_wqes--;
    for (size_t i = rx.mtu_bytes_; i < message.bytes.size(); i += rx.mtu_bytes_)
      if (lost(rng)) return;
    EXPECT(message.bytes.size() <= kRetrChunkSize);
    auto bytes = message.bytes;
    ibv_wc wc{static_cast<uint32_t>(bytes.size())};
    rx.uc_rx_rtx_chunk(&wc, reinterpret_cast<uint64_t>(bytes.data()));
    rx.io_.srq_wqes++;
  }

  bool take_ack() {
    bool queued = !list_empty(&rx.subflow_.ack.ack_link);
    if (queued) list_del(&rx.subflow_.ack.ack_link);
    INIT_LIST_HEAD(&rx.subflow_.ack.ack_link);
    return queued;
  }
  void ack() {
    if (!take_ack()) return;
    UcclSackHdr hdr;
    rx.craft_ack(&rx.subflow_, reinterpret_cast<uint64_t>(&hdr), 0);
    ibv_wc wc{};
    tx.uc_rx_ack(&wc, &hdr);
  }

  RDMAContext::RetransmitResult retransmit(uint32_t idx = 0) {
    auto chunk = tx.subflow_.txtracking.get_unacked_chunk_from_idx(idx);
    return tx.try_retransmit_chunk(&tx.subflow_, chunk.wr_ex);
  }

  // Retransmits the oldest chunk until the message has arrived.
  void finish() {
    for (int i = 0; !tx.subflow_.txtracking.empty(); i++) {
      EXPECT(rx.io_.srq_wqes > 0);
      EXPECT(i < 100000);
      retransmit();
      carry();
      ack();
    }
    EXPECT(poll_ctx.done);
    EXPECT(recv.recv.data_len[0] == send.send.data_len);
    dst.back() = src.back();
    EXPECT(dst == src);
    EXPECT(tx.io_.hdrs.full() && tx.io_.descs.full() && tx.wr_ex_.full());
  }
  void transfer(uint32_t len) {
    start(len);
    finish();
  }
};

void lost_packets() {
  // With the largest MTU a chunk and its header fit in one packet.
  for (uint32_t mtu : {1024u, 4096u, 2 * kChunk}) {
    Link link(mtu, 0.1);
    for (int i = 0; i < 40; i++)
      for (uint32_t len : {0u, 1u, mtu - 25, mtu - 24, mtu - 23, mtu,
                           kChunk - 1, kChunk, 3 * kChunk + 777})
        link.transfer(len);
    EXPECT(link.rx.io_.srq_wqes == kSrqWqes);
  }
}

void lost_final_ack() {
  Link link(4096, 0);
  link.start(kChunk);
  link.deliver_original(0);
  // The message is complete, and its only ACK gets lost.
  EXPECT(link.poll_ctx.done && link.take_ack());
  link.retransmit();
  link.carry();
  link.ack();
  EXPECT(link.tx.subflow_.txtracking.empty());
  link.finish();
}

void received_before() {
  Link link(4096, 0);
  link.start(3 * kChunk);
  // The ACKs get lost: every chunk is retransmitted after it has arrived.
  for (uint32_t idx : {1, 0, 2}) {
    link.retransmit(idx);
    link.carry();
    EXPECT(link.take_ack());
    link.retransmit(idx);
    link.carry();
    EXPECT(link.take_ack());
  }
  EXPECT(link.poll_ctx.done);

  // These ACKs do not mean that a chunk is missing.
  Link again(4096, 0);
  again.start(2 * kChunk);
  for (int i = 0; i < 2 * ROCE_DUP_ACK_THRES; i++) {
    again.retransmit(1);
    again.carry();
    again.ack();
  }
  EXPECT(again.tx.fast_retransmits_ == 0);
  again.finish();
}

void late_retransmission() {
  Link link(4096, 0);
  link.start(kChunk);
  link.retransmit();
  link.carry(true);
  link.finish();
  auto late = std::move(link.held);
  for (int i = 0; i < 200; i++) link.transfer(1);
  // The CSN of the late chunk is ahead of the window again.
  link.start(kChunk);
  for (size_t i = 0; i < late.size(); i += 2) link.arrive(late[i]);
  if (late.size() == 1) EXPECT(link.rx.subflow_.pcb.sack_bitmap_count == 0);
  link.finish();
  for (int i = 0; i < 54; i++) link.transfer(1);
  link.loss = 0.1;
  link.transfer(kChunk);
}

void peer_without_pieces() {
  Link link(4096, 0, true);
  link.start(kChunk);
  link.retransmit();
  std::vector<Message> sends;
  for (auto& qp : link.tx.qps_)
    sends.insert(sends.end(), qp.posted.begin(), qp.posted.end());
  EXPECT(sends.size() == 1);
  // The target address and the immediate data, then the whole chunk.
  auto& bytes = sends[0].bytes;
  uint64_t addr;
  uint32_t imm;
  EXPECT(bytes.size() == 12 + kChunk);
  memcpy(&addr, bytes.data(), 8);
  memcpy(&imm, bytes.data() + 8, 4);
  auto* chunk = link.tx.subflow_.txtracking.chunks[0].wr_ex;
  EXPECT(addr == link.send.send.raddr && imm == chunk->wr.imm_data);
  EXPECT(memcmp(bytes.data() + 12, link.src.data(), kChunk) == 0);
  link.finish();
  link.loss = 0.01;
  for (int i = 0; i < 20; i++) link.transfer(kChunk);
}

void full_send_queue() {
  Link link(4096, 0);
  auto& tx = link.tx;
  // A new chunk goes to the next path with room.
  tx.qps_[0].depth = tx.qps_[1].depth = 0;
  link.start(kChunk);
  EXPECT(tx.subflow_.txtracking.chunks[0].wr_ex->qpidx == 2);
  link.finish();
  // Without room on any path the message stays queued, and nothing is lost.
  for (auto& qp : tx.qps_) qp.depth = 0;
  link.send.send.sent_offset = 0;
  auto csn = tx.subflow_.pcb.snd_nxt;
  EXPECT(!tx.senderCC_tx_message(&link.send));
  EXPECT(tx.subflow_.pcb.snd_nxt == csn && tx.wr_ex_.full());
  EXPECT(tx.subflow_.txtracking.empty() && tx.unacked_ == 0);
  // A retransmission posts what fits and gives the rest back.
  for (auto& qp : tx.qps_) qp.depth = 1;
  link.start(kChunk);
  for (auto& qp : tx.qps_) qp.depth = 0;
  EXPECT(link.retransmit() == RDMAContext::RetransmitResult::kRetryLater);
  EXPECT(tx.io_.hdrs.full() && tx.io_.descs.full());
  for (auto& qp : tx.qps_) qp.depth = 5;
  link.loss = 0.1;
  link.retransmit();
  link.carry();
  // The headers are in use until the NIC has sent their packets.
  for (auto& qp : tx.qps_) qp.depth = 1024;
  int posted = 0;
  while (link.retransmit() == RDMAContext::RetransmitResult::kSent) posted++;
  EXPECT(posted > 0);
  link.finish();
}

void nearly_full_send_queue() {
  // Every retransmission finds room for fewer SENDs than the chunk has pieces.
  for (auto [room, rounds] : {std::pair{1, 17}, {5, 4}, {16, 2}}) {
    Link link(4096, 0);
    for (auto& qp : link.tx.qps_) qp.depth = room;
    link.start(kChunk);
    for (int i = 0; !link.tx.subflow_.txtracking.empty(); i++) {
      EXPECT(i < rounds);
      link.retransmit();
      link.carry();
      link.ack();
    }
    link.finish();
    link.loss = 0.1;
    for (int i = 0; i < 20; i++) link.transfer(kChunk);
  }
}

int main() {
  struct {
    char const* name;
    void (*run)();
  } cases[] = {{"lost packets", lost_packets},
               {"lost final ACK", lost_final_ack},
               {"chunk received before", received_before},
               {"late retransmission", late_retransmission},
               {"peer without pieces", peer_without_pieces},
               {"full send queue", full_send_queue},
               {"nearly full send queue", nearly_full_send_queue}};
  int failed = 0;
  for (auto& c : cases) {
    std::string result = "PASS";
    try {
      c.run();
    } catch (std::exception const& e) {
      result = std::string("FAIL: ") + e.what();
      failed++;
    }
    std::cout << c.name << ": " << result << "\n";
  }
  return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
