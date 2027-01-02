#include "cc/eqds.h"
#include <arpa/inet.h>
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// receiverCC_tx_message(), senderCC_tx_message() and post_chunk() are compiled
// from collective/rdma. The types around them and the send queues are host
// doubles.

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
#define UCCL_LOG_IO UCCL_CHECK(true)
#define EXPECT(condition) \
  if (!(condition))       \
  throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #condition)
#define likely(x) (x)

constexpr uint32_t kChunk = 4096;
constexpr uint32_t kPaths = 4;
constexpr uint32_t kSignalInterval = 1;
constexpr uint32_t ROCE_IPV4_HDR_OVERHEAD = 0, IB_HDR_OVERHEAD = 0;
constexpr uint32_t MAX_CHUNK_IB_4096_HDR_OVERHEAD = 0;
constexpr uint32_t MAX_CHUNK_ROCE_IPV4_4096_HDR_OVERHEAD = 0;
inline uint64_t rdtsc() { return 0; }

enum { IBV_SEND_SIGNALED = 2 };
struct ibv_sge {
  uint64_t addr;
  uint32_t length;
  uint32_t lkey;
};
struct ibv_send_wr {
  uint64_t wr_id;
  int send_flags;
  uint32_t imm_data;
  struct {
    struct {
      uint64_t remote_addr;
      uint32_t rkey;
    } rdma;
  } wr;
};
// A send queue that holds depth work requests.
struct ibv_qp {
  size_t depth;
  std::vector<uint32_t> posted;
};
inline int ibv_post_send(ibv_qp* qp, ibv_send_wr* wr, ibv_send_wr**) {
  if (qp->posted.size() == qp->depth) return ENOMEM;
  qp->posted.push_back(ntohl(wr->imm_data));
  return 0;
}

#include "csn.inc"
#include "imm_data.inc"

struct ucclRequest {
  void* context;
  int mid;
  struct {
    uint32_t data_len;
    uint64_t laddr, raddr;
    uint32_t lkey, rkey, rid, sent_offset;
    int inc_backlog;
  } send;
};
struct wr_ex {
  ibv_send_wr wr;
  ibv_sge sge;
  ucclRequest* ureq;
  uint32_t qpidx;
};
struct Pool {
  int in_use = 0;
  int alloc_buff(uint64_t* addr) {
    in_use++;
    *addr = reinterpret_cast<uint64_t>(new wr_ex{});
    return 0;
  }
  void free_buff(uint64_t addr) {
    in_use--;
    delete reinterpret_cast<wr_ex*>(addr);
  }
};
struct SharedIOContext {
  bool bypass_pacing_;
  bool is_rc_mode() { return false; }
  bool bypass_pacing() { return bypass_pacing_; }
};
enum SenderCCA { SENDER_CCA_NONE, SENDER_CCA_TIMELY };
constexpr SenderCCA kSenderCCA = SENDER_CCA_TIMELY;
struct SubUcclFlow {
  struct {
    std::vector<wr_ex*> chunks;
    void track_chunk(ucclRequest*, wr_ex* chunk, uint64_t, uint32_t, bool) {
      chunks.push_back(chunk);
    }
  } txtracking;
  struct {
    UINT_CSN snd_nxt{0};
    UINT_CSN get_snd_nxt() {
      UINT_CSN seqno = snd_nxt;
      snd_nxt += 1;
      return seqno;
    }
    uccl::eqds::EQDSCC eqds_cc;
    struct {
      uint32_t get_wnd() const { return 1u << 20; }
    } timely_cc;
  } pcb;
  uint32_t backlog_bytes_ = 0;
  bool in_rtx = false;
  uint32_t unacked_bytes_ = 0;
  uint32_t in_wheel_cnt_ = 0;
};
namespace uccl {
namespace eqds {
#include "eqds_target.inc"
}  // namespace eqds
}  // namespace uccl
struct UcclFlow {
  SubUcclFlow* sub_flows_[1];
  uint32_t flowid() { return 0; }
};

struct RDMAContext {
  virtual ~RDMAContext() = default;
  bool receiverCC_tx_message(ucclRequest* ureq);
  bool senderCC_tx_message(ucclRequest* ureq);
  bool post_chunk(struct wr_ex* wr_ex);
  uint32_t select_qpidx_pot(uint32_t, void*) { return 1; }
  virtual uint32_t EventOnSelectPath(SubUcclFlow* subflow,
                                     uint32_t chunk_size) {
    return select_qpidx_pot(chunk_size, subflow);
  }
  virtual uint32_t EventOnChunkSize(SubUcclFlow*, uint32_t remaining) {
    return std::min(remaining, chunk_size_);
  }
  bool EventOnQueueData(SubUcclFlow*, wr_ex*, uint32_t, uint64_t) {
    return false;
  }
  void drain_rtx_queue(SubUcclFlow*) {}
  void arm_timer_for_flow(SubUcclFlow*) {}
  bool is_roce() { return true; }

  RDMAContext(bool bypass_pacing, std::vector<size_t> depths)
      : io_{bypass_pacing} {
    for (auto depth : depths) qps_.push_back({depth});
    for (auto& qp : qps_) dp_qps_.push_back({&qp});
  }
  SharedIOContext io_;
  SharedIOContext* io_ctx_ = &io_;
  Pool pool_;
  Pool* wr_ex_pool_ = &pool_;
  std::vector<ibv_qp> qps_;
  struct QP {
    ibv_qp* qp;
    uint32_t signal_cnt_ = 0;
  };
  std::vector<QP> dp_qps_;
  uint32_t port_entropy_ = kPaths;
  uint32_t engine_offset_ = 0;
  uint32_t unacked_ = 0;
  uint32_t* engine_unacked_bytes_ = &unacked_;
  uint32_t chunk_size_ = kChunk;
  uint32_t mtu_bytes_ = 4096;
  int wheel_ = 0;
};
#include "send.inc"

struct EQDSContext : RDMAContext {
  using RDMAContext::RDMAContext;
#include "eqds_chunk.inc"
};

// Every path prefers queue 1.
struct Sender {
  RDMAContext ctx;
  SubUcclFlow subflow;
  UcclFlow flow{{&subflow}};
  ucclRequest ureq{&flow, 0, {}};
  Sender(bool bypass_pacing, std::vector<size_t> depths, uint32_t chunks)
      : ctx(bypass_pacing, depths) {
    ureq.send.data_len = chunks * kChunk;
  }
  ~Sender() {
    for (auto* chunk : subflow.txtracking.chunks) delete chunk;
  }
  bool send() { return ctx.senderCC_tx_message(&ureq); }
  // The chunks went out once each, in order, and are tracked on their path.
  void check(uint32_t chunks) {
    auto& tracked = subflow.txtracking.chunks;
    EXPECT(tracked.size() == chunks);
    EXPECT(ureq.send.sent_offset == chunks * kChunk);
    EXPECT(ctx.unacked_ == chunks * kChunk);
    EXPECT(subflow.unacked_bytes_ == chunks * kChunk);
    EXPECT(subflow.pcb.snd_nxt.to_uint32() == chunks);
    EXPECT(ctx.pool_.in_use == static_cast<int>(chunks));
    std::vector<size_t> next(kPaths, 0);
    for (uint32_t i = 0; i < chunks; i++) {
      uint32_t const path = tracked[i]->qpidx;
      uint32_t const imm = ctx.qps_[path].posted.at(next[path]++);
      EXPECT(IMMData(imm).GetCSN() == i);
      EXPECT(tracked[i]->wr.wr.rdma.remote_addr == i * kChunk);
    }
  }
};

void next_path(bool bypass_pacing) {
  Sender sender(bypass_pacing, {8, 2, 0, 8}, 8);
  EXPECT(sender.send());
  sender.check(8);
  EXPECT(sender.ctx.qps_[1].posted.size() == 2);
  EXPECT(sender.ctx.qps_[3].posted.size() == 6);
}

void all_full(bool bypass_pacing) {
  Sender sender(bypass_pacing, {1, 1, 1, 1}, 6);
  EXPECT(!sender.send());
  sender.check(4);
  // The engine calls again in every loop until a queue takes the chunk.
  EXPECT(!sender.send());
  sender.check(4);
  for (auto& qp : sender.ctx.qps_) qp.depth = 8;
  EXPECT(sender.send());
  sender.check(6);
}

struct EQDSSender {
  EQDSContext ctx;
  SubUcclFlow subflow;
  UcclFlow flow{{&subflow}};
  ucclRequest ureq{&flow, 0, {}};
  uint32_t total_chunks;
  EQDSSender(std::vector<size_t> depths, uint32_t chunks)
      : ctx(true, depths), total_chunks(chunks) {
    ureq.send.data_len = chunks * kChunk;
  }
  ~EQDSSender() {
    for (auto* chunk : subflow.txtracking.chunks) delete chunk;
  }
  bool send() { return ctx.receiverCC_tx_message(&ureq); }
  void check(uint32_t chunks) {
    auto& tracked = subflow.txtracking.chunks;
    EXPECT(tracked.size() == chunks);
    EXPECT(ureq.send.sent_offset == chunks * kChunk);
    EXPECT(subflow.backlog_bytes_ == (total_chunks - chunks) * kChunk);
    EXPECT(subflow.pcb.eqds_cc.credit() ==
           uccl::eqds::EQDSCC::kEQDSMaxCwnd - chunks * kChunk);
    EXPECT(ctx.unacked_ == chunks * kChunk);
    EXPECT(subflow.unacked_bytes_ == chunks * kChunk);
    EXPECT(subflow.pcb.snd_nxt.to_uint32() == chunks);
    EXPECT(ctx.pool_.in_use == static_cast<int>(chunks));
    std::vector<size_t> next(kPaths, 0);
    for (uint32_t i = 0; i < chunks; i++) {
      uint32_t const path = tracked[i]->qpidx;
      uint32_t const imm = ctx.qps_[path].posted.at(next[path]++);
      EXPECT(IMMDataEQDS(imm).GetCSN() == i);
      EXPECT(tracked[i]->wr.wr.rdma.remote_addr == i * kChunk);
    }
  }
};

void eqds_next_path() {
  EQDSSender sender({8, 2, 0, 8}, 8);
  EXPECT(sender.send());
  sender.check(8);
  EXPECT(sender.ctx.qps_[1].posted.size() == 2);
  EXPECT(sender.ctx.qps_[3].posted.size() == 6);
}

void eqds_all_full() {
  EQDSSender sender({1, 1, 1, 1}, 6);
  EXPECT(!sender.send());
  sender.check(4);
  uccl::eqds::PullQuanta const target_after_four =
      sender.subflow.pcb.eqds_cc.last_sent_pull_target_;
  // Repeated engine loops while queues remain full must preserve credit,
  // backlog, pull target, CSN, and wr_ex buffers.
  EXPECT(!sender.send());
  sender.check(4);
  EXPECT(sender.subflow.pcb.eqds_cc.last_sent_pull_target_ ==
         target_after_four);
  for (auto& qp : sender.ctx.qps_) qp.depth = 8;
  EXPECT(sender.send());
  sender.check(6);
}

int main() {
  struct {
    char const* name;
    void (*run)(bool);
  } cases[] = {{"full send queue", next_path},
               {"all send queues full", all_full}};
  int failed = 0;
  for (auto& c : cases) {
    for (bool bypass_pacing : {true, false}) {
      std::string result = "PASS";
      try {
        c.run(bypass_pacing);
      } catch (std::exception const& e) {
        result = std::string("FAIL: ") + e.what();
        failed++;
      }
      std::cout << c.name << (bypass_pacing ? "" : ", pacing on") << ": "
                << result << "\n";
    }
  }
  struct {
    char const* name;
    void (*run)();
  } eqds_cases[] = {{"eqds full send queue", eqds_next_path},
                    {"eqds all send queues full", eqds_all_full}};
  for (auto& c : eqds_cases) {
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
