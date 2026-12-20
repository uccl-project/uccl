#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#define UCCL_CHECK UCCL_DCHECK
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

// Host doubles for the verbs and transport types the pacing path touches. The
// wheel member, its setup in the RDMAContext constructor and the functions
// that queue on the wheel and drain it are compiled from collective/rdma.
struct timing_wheel_args_t {
  double freq_ghz_;
  uint64_t wslot_width_tsc_;
  uint64_t horizon_tsc_;
  size_t bkt_pool_;
  double link_bw_;
};
struct wheel_ent_t {
  uint64_t sslot_;
};
struct TimingWheel {
  static inline int built = 0;
  static inline int caught_up = 0;
  TimingWheel(timing_wheel_args_t = {}) { built++; }
  void catchup() { caught_up++; }
  void reap(size_t) {}
  bool queue_on_timing_wheel(double, size_t*, size_t, void* wr, size_t, bool) {
    ready_queue_.push_back({reinterpret_cast<uint64_t>(wr)});
    return true;
  }
  std::deque<wheel_ent_t> ready_queue_;
};

constexpr double freq_ghz = 2;
constexpr double kWheelSlotWidthUs = .5;
constexpr double kWheelHorizonUs = 1000;
constexpr size_t kBktPoolSize = 64;
constexpr uint32_t kMaxBurstTW = 8;
constexpr uint32_t kSignalInterval = 1;
constexpr uint32_t kMaxUnAckedBytesPerEngineHighForRoCE = 1 << 20;
constexpr uint32_t kMaxUnAckedBytesPerEngineHighForIB = 1 << 20;
constexpr int IBV_SEND_SIGNALED = 2;
inline uint64_t us_to_cycles(double us, double ghz) { return us * 1000 * ghz; }
inline uint64_t rdtsc() { return 0; }
#define UCCL_DCHECK(condition) \
  if (condition) {             \
  } else                       \
    std::cerr
#define UCCL_LOG_IO UCCL_DCHECK(true)

struct ibv_send_wr {
  int send_flags;
  uint32_t imm_data;
};
struct ibv_sge {
  uint32_t length;
};
struct ibv_qp {
  std::vector<ibv_send_wr*> posted;
};
inline int ibv_post_send(ibv_qp* qp, ibv_send_wr* wr, ibv_send_wr**) {
  qp->posted.push_back(wr);
  return 0;
}
struct ucclRequest {
  void* context;
};
struct wr_ex {
  ibv_send_wr wr;
  ibv_sge sge;
  ucclRequest* ureq;
  uint32_t qpidx;
};
struct IMMData {
  explicit IMMData(uint32_t) {}
  uint32_t GetCSN() { return 0; }
  uint32_t GetHINT() { return 0; }
};
struct SubUcclFlow {
  struct {
    struct {
      double rate_ = 0;
      size_t prev_desired_tx_tsc_ = 0;
    } timely_cc;
  } pcb;
  struct {
    int chunks = 0;
    void track_chunk(ucclRequest*, wr_ex*, uint64_t, uint32_t, bool) {
      chunks++;
    }
  } txtracking;
  uint32_t in_wheel_cnt_ = 0;
};
struct UcclFlow {
  SubUcclFlow* sub_flows_[1];
};
struct SharedIOContext {
  bool bypass_pacing_;
  bool bypass_pacing() { return bypass_pacing_; }
  bool is_rc_mode() { return true; }
};
struct RDMAFactory {
  double link_bw = 100e9;
  static RDMAFactory* get_factory_dev(int) {
    static RDMAFactory dev;
    return &dev;
  }
};

class RDMAContext {
 public:
  RDMAContext(SharedIOContext* io_ctx, uint32_t* engine_unacked_bytes,
              ibv_qp* qp)
      : io_ctx_(io_ctx), engine_unacked_bytes_(engine_unacked_bytes) {
    dp_qps_[0].qp = qp;
    auto* factory_dev = RDMAFactory::get_factory_dev(0);
#include "wheel_setup.inc"
  }
  virtual ~RDMAContext() = default;
  virtual bool EventOnQueueData(SubUcclFlow* subflow, struct wr_ex* wr_ex,
                                uint32_t full_chunk_size, uint64_t now) = 0;
  void burst_timing_wheel(void);
  bool post_chunk(struct wr_ex* wr_ex);
  uint32_t port_entropy_ = 1;

 protected:
  bool is_roce() { return true; }
  uint32_t select_qpidx_pot(uint32_t, SubUcclFlow*) { return 0; }
  void arm_timer_for_flow(SubUcclFlow*) {}

  SharedIOContext* io_ctx_;
  uint32_t* engine_unacked_bytes_;
  uint32_t engine_offset_ = 0;
  struct {
    ibv_qp* qp;
    uint32_t signal_cnt_ = 0;
  } dp_qps_[1];
#include "wheel_member.inc"
};
#include "burst_timing_wheel.inc"
#include "post_chunk.inc"

class TimelyRDMAContext : public RDMAContext {
 public:
  using RDMAContext::RDMAContext;
#include "queue_data.inc"
};

struct UcclRDMAEngine {
  SharedIOContext io_ctx_;
  std::unordered_map<int, RDMAContext*> rdma_ctx_map_;
  void handle_timing_wheel(void);
};
#include "handle_timing_wheel.inc"

// A peer gets one RDMAContext on each engine, four by default.
constexpr int kContexts = 4;

bool run(bool bypass_pacing, int want_wheels) {
  TimingWheel::built = TimingWheel::caught_up = 0;
  UcclRDMAEngine engine{{bypass_pacing}};
  uint32_t unacked_bytes = 0;
  ibv_qp qp;
  std::vector<std::unique_ptr<TimelyRDMAContext>> contexts;
  for (int i = 0; i < kContexts; i++) {
    contexts.push_back(std::make_unique<TimelyRDMAContext>(
        &engine.io_ctx_, &unacked_bytes, &qp));
    engine.rdma_ctx_map_[i] = contexts[i].get();
  }

  SubUcclFlow subflow;
  UcclFlow flow{{&subflow}};
  ucclRequest ureq{&flow};
  wr_ex chunk{};
  chunk.ureq = &ureq;
  std::vector<ibv_send_wr*> want_posted;
  if (!bypass_pacing) {
    // senderCC_tx_message() only reaches the wheel with pacing on, and counts
    // the chunks the wheel takes.
    if (contexts[0]->EventOnQueueData(&subflow, &chunk, 4096, rdtsc()))
      subflow.in_wheel_cnt_++;
    want_posted.push_back(&chunk.wr);
  }
  // The second pass must find nothing left to send.
  engine.handle_timing_wheel();
  engine.handle_timing_wheel();

  bool ok = TimingWheel::built == want_wheels &&
            TimingWheel::caught_up == want_wheels && qp.posted == want_posted &&
            subflow.txtracking.chunks == (int)want_posted.size() &&
            subflow.in_wheel_cnt_ == 0;
  std::cout << "bypass_pacing=" << bypass_pacing << ": built "
            << TimingWheel::built << " timing wheels, want " << want_wheels
            << "; posted " << qp.posted.size() << " chunks, want "
            << want_posted.size() << (ok ? ": PASS\n" : ": FAIL\n");
  return ok;
}

int main() {
  bool bypassed = run(true, 0);
  bool paced = run(false, kContexts);
  return bypassed && paced ? EXIT_SUCCESS : EXIT_FAILURE;
}
