"""Proxy QUIET must wait for all sibling D2H rings and in-flight ops.

Compiles the real Proxy command-collection, mixed-posting, and completion
retirement paths from ep/src/proxy.cpp against lightweight CPU doubles.
"""

import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

EP = Path(__file__).resolve().parents[1]

PROGRAM = r"""
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#define __host__
#define __device__
#define __forceinline__ inline

#include "ll_put_limits.hpp"

constexpr size_t kMaxOutstandingSends = 2048;
[[maybe_unused]] constexpr size_t kNumProxyThs = 4;
constexpr size_t kMaxInflightNormal = 8;
constexpr size_t kMaxInflightLowLatency = 32;
constexpr size_t kMaxInflightBytes = SIZE_MAX;
constexpr int kLargeAtomicValue = 33550000;
constexpr int kMaxSendAtomicValue = 16383;

inline size_t get_max_inflight_normal() { return kMaxInflightNormal; }
inline size_t get_max_inflight_low_latency() { return kMaxInflightLowLatency; }
inline size_t get_max_inflight_bytes() { return kMaxInflightBytes; }
inline void cpu_relax() {}
inline int cudaDeviceSynchronize() { return 0; }

struct ibv_cq {};
struct ibv_wc {
  uint64_t wr_id = 0;
  int opcode = 0;
};

@TRANSFER_CMD@

namespace mscclpp {
struct ProxyTrigger {
  uint64_t fst = 0;
  uint64_t snd = 0;
};

class Fifo {
 public:
  void push_cmd(TransferCmd const& cmd) {
    ProxyTrigger trig{};
    uint64_t fst = static_cast<uint64_t>(static_cast<uint8_t>(cmd.cmd_type));
    fst |= static_cast<uint64_t>(cmd.dst_rank) << 8;
    fst |= static_cast<uint64_t>(cmd.bytes_and_val) << 16;
    fst |= static_cast<uint64_t>(cmd.expert_idx) << 48;
    uint64_t snd = static_cast<uint64_t>(cmd.req_rptr);
    uint32_t hi = (get_base_cmd(cmd.cmd_type) == CmdType::ATOMIC)
                      ? static_cast<uint32_t>(cmd.value)
                      : cmd.req_lptr;
    snd |= static_cast<uint64_t>(hi) << 32;
    snd ^= (1ULL << 63);
    trig.fst = fst;
    trig.snd = snd;
    q_.push_back(trig);
  }

  ProxyTrigger poll() const {
    if (q_.empty()) return ProxyTrigger{};
    return q_.front();
  }

  void pop() {
    assert(!q_.empty());
    q_.pop_front();
    ++pop_count_;
  }

  size_t size() const { return q_.size(); }
  size_t pop_count() const { return pop_count_; }

 private:
  std::deque<ProxyTrigger> q_;
  size_t pop_count_ = 0;
};
}  // namespace mscclpp

namespace d2hq {
inline void decode_packed_transfer_cmd(uint64_t fst, uint64_t snd,
                                       TransferCmd& out) noexcept {
  snd ^= (1ULL << 63);
  out = TransferCmd{};
  uint8_t const cmd_type_u8 = static_cast<uint8_t>(fst & 0xFFull);
  uint8_t const dst_rank_u8 = static_cast<uint8_t>((fst >> 8) & 0xFFull);
  uint32_t const bytes_and_val_u32 =
      static_cast<uint32_t>((fst >> 16) & 0xFFFFFFFFull);
  uint16_t const idx_or_off_u16 =
      static_cast<uint16_t>((fst >> 48) & 0xFFFFull);
  uint32_t const req_rptr_u32 = static_cast<uint32_t>(snd & 0xFFFFFFFFull);
  uint32_t const req_lptr_u32 =
      static_cast<uint32_t>((snd >> 32) & 0xFFFFFFFFull);

  out.cmd_type = static_cast<CmdType>(cmd_type_u8);
  out.dst_rank = dst_rank_u8;
  out.bytes_and_val = bytes_and_val_u32;
  out.expert_idx = idx_or_off_u16;
  out.req_rptr = req_rptr_u32;
  if (get_base_cmd(out.cmd_type) == CmdType::ATOMIC) {
    out.value = static_cast<int32_t>(req_lptr_u32);
  } else {
    out.req_lptr = req_lptr_u32;
  }
}

inline TransferCmd decode_from_trigger(
    mscclpp::ProxyTrigger const& trig) noexcept {
  TransferCmd c{};
  decode_packed_transfer_cmd(trig.fst, trig.snd, c);
  return c;
}

struct FakeRing {
  static constexpr size_t kCap = 64;
  uint64_t head = 0;
  uint64_t tail = 0;
  TransferCmd buf[kCap]{};
  bool acked[kCap]{};

  void push_cmd(TransferCmd const& cmd) {
    buf[head % kCap] = cmd;
    acked[head % kCap] = false;
    ++head;
  }
  uint64_t volatile_head() const noexcept { return head; }
  CmdType volatile_load_cmd_type(size_t idx) const noexcept {
    return buf[idx % kCap].cmd_type;
  }
  TransferCmd& load_cmd_entry(size_t idx) noexcept { return buf[idx % kCap]; }
  void volatile_clear_cmd_type(size_t idx) noexcept {
    buf[idx % kCap].cmd_type = CmdType::EMPTY;
  }
  void mark_acked(size_t idx) noexcept { acked[idx % kCap] = true; }
  uint64_t advance_tail_from_mask() noexcept {
    while (tail < head && acked[tail % kCap]) {
      acked[tail % kCap] = false;
      ++tail;
    }
    return tail;
  }
  size_t capacity() const noexcept { return kCap; }
};

struct HostD2HHandle {
#ifdef USE_MSCCLPP_FIFO_BACKEND
  mscclpp::Fifo* fifo = nullptr;
#else
  FakeRing* ring = nullptr;
  uint64_t volatile_head() const noexcept { return ring->volatile_head(); }
  CmdType volatile_load_cmd_type(size_t idx) const noexcept {
    return ring->volatile_load_cmd_type(idx);
  }
  TransferCmd& load_cmd_entry(size_t idx) noexcept {
    return ring->load_cmd_entry(idx);
  }
  void volatile_clear_cmd_type(size_t idx) noexcept {
    ring->volatile_clear_cmd_type(idx);
  }
  void mark_acked(size_t idx) noexcept { ring->mark_acked(idx); }
  uint64_t advance_tail_from_mask() noexcept {
    return ring->advance_tail_from_mask();
  }
  size_t capacity() const noexcept { return ring->capacity(); }
#endif
};
}  // namespace d2hq

struct PendingUpdate {
  uint64_t id = 0;
  bool operator<(PendingUpdate const& o) const { return id < o.id; }
};

struct CopyRingBuffer {};

struct PeerMeta {
  std::string ip;
};

struct ProxyCtx {
  ibv_cq* cq = nullptr;
  bool quiet_inflight = false;
  int64_t quiet_wr = -1;
  bool barrier_inflight = false;
  int64_t barrier_wr = -1;
};

inline ibv_cq* get_cq(ProxyCtx& ctx) { return ctx.cq; }

struct EPAdaptiveSleeper {
  void update_timer() {}
};

struct CxiTransport {
  std::vector<uint64_t> posted_writes;
  std::vector<uint64_t> posted_atomics;
  void post_write(int, uint64_t wr_id, uint64_t, uint64_t, size_t, bool) {
    posted_writes.push_back(wr_id);
  }
  void post_atomic_add(int, uint64_t wr_id, uint64_t, int64_t, bool) {
    posted_atomics.push_back(wr_id);
  }
};

static std::atomic<size_t> current_inflight_bytes{0};
static constexpr uint64_t kCxiInternalWrId = 0xFFFFFFFFFFFFFFFFULL;

struct MockNic {
  std::vector<uint64_t> posted_writes;
  std::vector<uint64_t> posted_atomics;
  std::deque<ibv_wc> ready_cqes;
  int poll_limit = kMaxOutstandingSends;
  bool inject_pending_remote_atomic = false;
  uint64_t next_remote_atomic_id = 1;

  void reset() {
    posted_writes.clear();
    posted_atomics.clear();
    ready_cqes.clear();
    poll_limit = kMaxOutstandingSends;
    inject_pending_remote_atomic = false;
    next_remote_atomic_id = 1;
  }

  void complete_wr(uint64_t wr_id) {
    ibv_wc cqe{};
    cqe.wr_id = wr_id;
    cqe.opcode = 1;  // local send/write completion
    ready_cqes.push_back(cqe);
  }

  void enqueue_remote_atomic() {
    ibv_wc cqe{};
    cqe.wr_id = next_remote_atomic_id++;
    cqe.opcode = 2;  // remote atomic completion
    ready_cqes.push_back(cqe);
  }
};

static MockNic g_nic;

void post_rdma_async_batched(ProxyCtx&, void*, size_t,
                             std::vector<uint64_t> const& wrs,
                             std::vector<TransferCmd> const&,
                             std::vector<std::unique_ptr<ProxyCtx>> const&, int,
                             int, bool) {
  for (auto wr : wrs) g_nic.posted_writes.push_back(wr);
}

void post_atomic_operations(ProxyCtx&, std::vector<uint64_t> const& wrs,
                            std::vector<TransferCmd> const&,
                            std::vector<std::unique_ptr<ProxyCtx>> const&, int,
                            int, std::unordered_set<uint64_t>&, bool) {
  for (auto wr : wrs) g_nic.posted_atomics.push_back(wr);
}

int poll_cq_once(ibv_cq*, ibv_wc* wc, int max_cqes) {
  max_cqes = std::min(max_cqes, g_nic.poll_limit);
  int n = 0;
  while (n < max_cqes && !g_nic.ready_cqes.empty()) {
    wc[n++] = g_nic.ready_cqes.front();
    g_nic.ready_cqes.pop_front();
  }
  return n;
}

void local_process_completions(ProxyCtx&,
                               std::unordered_set<uint64_t>& acked_wrs, int,
                               ibv_wc* wc, int ne, std::vector<ProxyCtx*>&) {
  for (int i = 0; i < ne; ++i) {
    if (wc[i].opcode == 1) {
      acked_wrs.insert(wc[i].wr_id);
    }
  }
}

void remote_process_completions(ProxyCtx&, int, CopyRingBuffer&, int ne,
                                ibv_wc* wc, std::vector<ProxyCtx*>&, void*, int,
                                int,
                                std::set<PendingUpdate>& pending_atomic_updates,
                                int, int, bool) {
  for (int i = 0; i < ne; ++i) {
    if (wc[i].opcode == 2) {
      pending_atomic_updates.insert(PendingUpdate{wc[i].wr_id});
    }
  }
}

void apply_pending_updates(ProxyCtx&, std::set<PendingUpdate>&, void*, int,
                           int) {}

@POLL_CQ_DUAL@

class Proxy {
 public:
  struct Config {
    std::vector<d2hq::HostD2HHandle> d2h_queues;
    void* gpu_buffer = nullptr;
    int rank = 0;
    int thread_idx = 0;
    int num_ranks = 2;
    int num_experts = 8;
    int num_nodes = 2;
    bool use_normal_mode = true;
  } cfg_;

  ProxyCtx ctx_;
  CopyRingBuffer ring;
  EPAdaptiveSleeper adaptive_sleeper_;
  std::vector<uint64_t> wrs_to_post;
  std::vector<TransferCmd> cmds_to_post;
  std::unordered_set<uint64_t> acked_wrs_;
  std::vector<PeerMeta> peers_;
  std::vector<std::unique_ptr<ProxyCtx>> ctxs_for_all_ranks_;
  std::vector<ProxyCtx*> ctx_by_tag_;
  void* atomic_buffer_ptr_ = nullptr;
  bool use_cxi_transport_ = false;
  CxiTransport* cxi_transport_ = nullptr;
  size_t cxi_outstanding_ops_ = 0;
  @QUIET_FIELDS@

#ifdef USE_MSCCLPP_FIFO_BACKEND
  std::vector<uint64_t> fifo_seq_;
  std::vector<std::deque<std::pair<uint64_t, size_t>>> fifo_pending_;
  std::vector<std::deque<int>> fifo_pending_dst_;
  std::vector<size_t> dst_pending_;
#else
  std::vector<uint64_t> ring_tails_;
  std::vector<size_t> ring_seen_;
#endif

  bool use_cxi_transport() const { return use_cxi_transport_; }
  CxiTransport* cxi_transport_for_rank(int) const { return cxi_transport_; }
  void send_barrier(uint64_t) {}
  void poll_cxi_completions() {}

  void notify_gpu_completion(uint64_t& my_tail);
  void post_gpu_command(uint64_t& my_tail, size_t& seen, bool cq_empty);
  void post_cxi_commands(std::vector<uint64_t> const& wrs_to_post,
                         std::vector<TransferCmd> const& cmds_to_post);
  void post_gpu_commands_mixed(std::vector<uint64_t> const& wrs_to_post,
                               std::vector<TransferCmd> const& cmds_to_post);
  @QUIET_METHODS@

  void init_rings(size_t num_rings, bool use_cxi = false) {
    use_cxi_transport_ = use_cxi;
    peers_ = {{"10.0.0.1"}, {"10.0.0.2"}};
    ctxs_for_all_ranks_.clear();
    ctxs_for_all_ranks_.push_back(std::make_unique<ProxyCtx>());
    ctxs_for_all_ranks_.push_back(std::make_unique<ProxyCtx>());
#ifdef USE_MSCCLPP_FIFO_BACKEND
    fifo_seq_.assign(num_rings, 0);
    fifo_pending_.assign(num_rings, {});
    fifo_pending_dst_.assign(num_rings, {});
    dst_pending_.assign(256, 0);
#else
    ring_tails_.assign(num_rings, 0);
    ring_seen_.assign(num_rings, 0);
#endif
  }

  // Simulate one iteration of run_dual()
  void step_dual(uint64_t& my_tail, size_t& seen,
                 std::set<PendingUpdate>& pending_atomic_updates) {
    @DUAL_STEP@
  }
};

@NOTIFY_AND_POST@
@QUIET_AND_MIXED@

static TransferCmd make_write(uint8_t dst_rank = 1, uint32_t bytes = 4096) {
  TransferCmd cmd{};
  cmd.cmd_type = CmdType::WRITE;
  cmd.dst_rank = dst_rank;
  cmd.bytes = bytes;
  return cmd;
}

[[maybe_unused]] static TransferCmd make_atomic(uint8_t dst_rank = 1,
                                                int32_t value = 1) {
  TransferCmd cmd{};
  cmd.cmd_type = CmdType::ATOMIC;
  cmd.dst_rank = dst_rank;
  cmd.value = value;
  return cmd;
}

static TransferCmd make_quiet() {
  TransferCmd cmd{};
  cmd.cmd_type = CmdType::QUIET;
  return cmd;
}

static void fail(char const* name, char const* msg) {
  std::fprintf(stderr, "FAIL [%s]: %s\n", name, msg);
  std::exit(1);
}

#ifdef USE_MSCCLPP_FIFO_BACKEND

static void test_sibling_ring_inflight_write() {
  g_nic.reset();
  current_inflight_bytes.store(0);
  ibv_cq cq{};
  Proxy proxy;
  proxy.ctx_.cq = &cq;
  mscclpp::Fifo fifos[4];
  proxy.cfg_.d2h_queues.resize(4);
  for (int i = 0; i < 4; ++i) proxy.cfg_.d2h_queues[i].fifo = &fifos[i];
  proxy.init_rings(4);

  // Sibling ring 1 has an RDMA write; ring 0 posts QUIET.
  fifos[1].push_cmd(make_write());
  fifos[0].push_cmd(make_quiet());

  uint64_t my_tail = 0;
  size_t seen = 0;
  std::set<PendingUpdate> pending_remote;

  // Run 10 iterations with NO NIC completions (well past old 3 empty polls).
  for (int iter = 0; iter < 10; ++iter) {
    proxy.step_dual(my_tail, seen, pending_remote);
    if (fifos[0].pop_count() != 0) {
      fail("sibling_ring_inflight_write",
           "QUIET popped from ring 0 while sibling ring 1 write is in flight");
    }
  }
  if (g_nic.posted_writes.size() != 1) {
    fail("sibling_ring_inflight_write", "Expected 1 posted write on ring 1");
  }

  // Now deliver the CQE for ring 1's write.
  g_nic.complete_wr(g_nic.posted_writes[0]);
  for (int iter = 0; iter < 5 && fifos[0].pop_count() == 0; ++iter) {
    proxy.step_dual(my_tail, seen, pending_remote);
  }
  if (fifos[0].pop_count() != 1 || proxy.ctx_.quiet_inflight ||
      proxy.ctx_.quiet_wr != -1) {
    fail("sibling_ring_inflight_write",
         "QUIET did not complete cleanly after sibling write finished");
  }
}

static void test_sibling_ring_exceeds_inflight_budget() {
  g_nic.reset();
  current_inflight_bytes.store(0);
  ibv_cq cq{};
  Proxy proxy;
  proxy.ctx_.cq = &cq;
  proxy.cfg_.use_normal_mode = true;  // kMaxInflightNormal == 8
  mscclpp::Fifo fifos[4];
  proxy.cfg_.d2h_queues.resize(4);
  for (int i = 0; i < 4; ++i) proxy.cfg_.d2h_queues[i].fifo = &fifos[i];
  proxy.init_rings(4);

  // Queue 12 writes (> kMaxInflightNormal=8) on sibling ring 2, QUIET on ring 0.
  for (int i = 0; i < 12; ++i) fifos[2].push_cmd(make_write());
  fifos[0].push_cmd(make_quiet());

  uint64_t my_tail = 0;
  size_t seen = 0;
  std::set<PendingUpdate> pending_remote;

  // Pass 1 posts only the first 8 writes; 4 remain unpolled in fifos[2].
  proxy.step_dual(my_tail, seen, pending_remote);
  if (g_nic.posted_writes.size() != 8) {
    fail("sibling_exceeds_budget", "Expected first batch of 8 writes");
  }
  if (fifos[0].pop_count() != 0) {
    fail("sibling_exceeds_budget",
         "QUIET completed while 4 writes were still queued in sibling FIFO");
  }

  // Complete the first 8 writes; next passes must read & post remaining 4.
  for (size_t i = 0; i < 8; ++i) g_nic.complete_wr(g_nic.posted_writes[i]);
  for (int iter = 0; iter < 6; ++iter) {
    proxy.step_dual(my_tail, seen, pending_remote);
    if (fifos[0].pop_count() != 0) {
      fail("sibling_exceeds_budget",
           "QUIET completed before remaining 4 sibling writes completed");
    }
  }
  if (g_nic.posted_writes.size() != 12) {
    fail("sibling_exceeds_budget",
         "Remaining 4 writes on sibling ring were not posted");
  }

  // Complete writes 8..10 (leave write 11 still in flight).
  for (size_t i = 8; i < 11; ++i) g_nic.complete_wr(g_nic.posted_writes[i]);
  for (int iter = 0; iter < 5; ++iter) {
    proxy.step_dual(my_tail, seen, pending_remote);
    if (fifos[0].pop_count() != 0) {
      fail("sibling_exceeds_budget",
           "QUIET completed while final write #11 was still in flight");
    }
  }

  // Complete final write #11.
  g_nic.complete_wr(g_nic.posted_writes[11]);
  for (int iter = 0; iter < 5 && fifos[0].pop_count() == 0; ++iter) {
    proxy.step_dual(my_tail, seen, pending_remote);
  }
  if (fifos[0].pop_count() != 1) {
    fail("sibling_exceeds_budget",
         "QUIET did not complete after all 12 sibling writes finished");
  }
}

static void test_out_of_order_completions() {
  g_nic.reset();
  current_inflight_bytes.store(0);
  ibv_cq cq{};
  Proxy proxy;
  proxy.ctx_.cq = &cq;
  mscclpp::Fifo fifos[2];
  proxy.cfg_.d2h_queues.resize(2);
  for (int i = 0; i < 2; ++i) proxy.cfg_.d2h_queues[i].fifo = &fifos[i];
  proxy.init_rings(2);

  fifos[1].push_cmd(make_write());
  fifos[1].push_cmd(make_write());
  fifos[0].push_cmd(make_quiet());

  uint64_t my_tail = 0;
  size_t seen = 0;
  std::set<PendingUpdate> pending_remote;
  proxy.step_dual(my_tail, seen, pending_remote);

  // Complete second write out-of-order (like EFA SRD); first is still in flight.
  g_nic.complete_wr(g_nic.posted_writes[1]);
  for (int iter = 0; iter < 5; ++iter) {
    proxy.step_dual(my_tail, seen, pending_remote);
    if (fifos[0].pop_count() != 0) {
      fail("out_of_order_completions",
           "QUIET completed while earlier out-of-order write was still unacked");
    }
  }

  // Now complete first write.
  g_nic.complete_wr(g_nic.posted_writes[0]);
  for (int iter = 0; iter < 5 && fifos[0].pop_count() == 0; ++iter) {
    proxy.step_dual(my_tail, seen, pending_remote);
  }
  if (fifos[0].pop_count() != 1) {
    fail("out_of_order_completions",
         "QUIET did not complete after both writes finished");
  }
}

static void test_remote_pending_atomic_updates_preserved() {
  g_nic.reset();
  current_inflight_bytes.store(0);
  ibv_cq cq{};
  Proxy proxy;
  proxy.ctx_.cq = &cq;
  proxy.cfg_.use_normal_mode = false;
  mscclpp::Fifo fifos[2];
  proxy.cfg_.d2h_queues.resize(2);
  for (int i = 0; i < 2; ++i) proxy.cfg_.d2h_queues[i].fifo = &fifos[i];
  proxy.init_rings(2);

  fifos[1].push_cmd(make_write());
  fifos[0].push_cmd(make_quiet());

  // Enqueue a remote atomic CQE that arrives right as QUIET is processed.
  g_nic.enqueue_remote_atomic();

  uint64_t my_tail = 0;
  size_t seen = 0;
  std::set<PendingUpdate> pending_remote;

  // Step once: polls remote atomic into caller's pending_remote and posts write/QUIET.
  // With old quiet_cq(), if a remote atomic arrives during QUIET polling it gets
  // parked in quiet_cq()'s stack-local set and destroyed on return.
  proxy.step_dual(my_tail, seen, pending_remote);
  g_nic.enqueue_remote_atomic();
  proxy.step_dual(my_tail, seen, pending_remote);

  if (pending_remote.size() != 2) {
    fail("remote_pending_atomic_updates_preserved",
         "Remote atomic update was dropped instead of kept in run_dual set");
  }

  g_nic.complete_wr(g_nic.posted_writes[0]);
  for (int iter = 0; iter < 5 && fifos[0].pop_count() == 0; ++iter) {
    proxy.step_dual(my_tail, seen, pending_remote);
  }
  if (fifos[0].pop_count() != 1 || pending_remote.size() != 2) {
    fail("remote_pending_atomic_updates_preserved",
         "QUIET completion failed or corrupted pending remote updates");
  }
}

static void test_back_to_back_quiets_and_empty_quiet() {
  g_nic.reset();
  current_inflight_bytes.store(0);
  ibv_cq cq{};
  Proxy proxy;
  proxy.ctx_.cq = &cq;
  mscclpp::Fifo fifos[2];
  proxy.cfg_.d2h_queues.resize(2);
  for (int i = 0; i < 2; ++i) proxy.cfg_.d2h_queues[i].fifo = &fifos[i];
  proxy.init_rings(2);

  uint64_t my_tail = 0;
  size_t seen = 0;
  std::set<PendingUpdate> pending_remote;

  // Empty QUIET (no prior writes) must complete cleanly without hanging.
  fifos[0].push_cmd(make_quiet());
  for (int iter = 0; iter < 5 && fifos[0].pop_count() < 1; ++iter) {
    proxy.step_dual(my_tail, seen, pending_remote);
  }
  if (fifos[0].pop_count() != 1) {
    fail("back_to_back_quiets", "Empty QUIET did not complete");
  }

  // Second QUIET with a write on ring 0 ahead of QUIET and a write on ring 1.
  fifos[0].push_cmd(make_write());
  fifos[0].push_cmd(make_quiet());
  fifos[1].push_cmd(make_write());

  proxy.step_dual(my_tail, seen, pending_remote);
  if (g_nic.posted_writes.size() != 2) {
    fail("back_to_back_quiets", "Expected 2 posted writes in round 2");
  }
  // Complete ring 1 write first; ring 0 write still in flight.
  g_nic.complete_wr(g_nic.posted_writes[1]);
  for (int iter = 0; iter < 5; ++iter) {
    proxy.step_dual(my_tail, seen, pending_remote);
    if (fifos[0].pop_count() != 2) {
      // pop_count == 2: 1 from empty quiet + 1 from ring 0's write pop
      fail("back_to_back_quiets",
           "Second QUIET completed while ring 0's own write was still in flight");
    }
  }
  // Complete ring 0 write.
  g_nic.complete_wr(g_nic.posted_writes[0]);
  for (int iter = 0; iter < 5 && fifos[0].pop_count() < 3; ++iter) {
    proxy.step_dual(my_tail, seen, pending_remote);
  }
  if (fifos[0].pop_count() != 3 || proxy.ctx_.quiet_inflight ||
      proxy.ctx_.quiet_wr != -1) {
    fail("back_to_back_quiets", "Second QUIET did not complete cleanly");
  }

  // No outstanding sends, but the peer's credits span several polls.
  g_nic.poll_limit = 1;
  constexpr size_t credits = 4;
  for (size_t i = 0; i < credits; ++i) g_nic.enqueue_remote_atomic();
  fifos[0].push_cmd(make_quiet());
  for (int iter = 0; iter < 8 && fifos[0].pop_count() < 4; ++iter) {
    proxy.step_dual(my_tail, seen, pending_remote);
  }
  if (fifos[0].pop_count() != 4 || pending_remote.size() != credits) {
    fail("back_to_back_quiets", "QUIET did not drain the receive CQ");
  }
}

static void test_atomic_and_nonzero_ring_quiet() {
  g_nic.reset();
  current_inflight_bytes.store(0);
  ibv_cq cq{};
  Proxy proxy;
  proxy.ctx_.cq = &cq;
  mscclpp::Fifo fifos[4];
  proxy.cfg_.d2h_queues.resize(4);
  for (int i = 0; i < 4; ++i) proxy.cfg_.d2h_queues[i].fifo = &fifos[i];
  proxy.init_rings(4);

  // Submit QUIET on ring 2 while lower-index sibling ring 0 has an atomic and
  // ring 1 has a write. Even if a lower-index ring gets an op right before
  // QUIET is read, the next full pass must drain and fence it.
  fifos[0].push_cmd(make_atomic());
  fifos[1].push_cmd(make_write());
  fifos[2].push_cmd(make_quiet());

  uint64_t my_tail = 0;
  size_t seen = 0;
  std::set<PendingUpdate> pending_remote;

  proxy.step_dual(my_tail, seen, pending_remote);
  if (g_nic.posted_atomics.size() != 1 || g_nic.posted_writes.size() != 1) {
    fail("atomic_and_nonzero_ring_quiet",
         "Expected 1 atomic on ring 0 and 1 write on ring 1");
  }
  if (fifos[2].pop_count() != 0) {
    fail("atomic_and_nonzero_ring_quiet",
         "QUIET completed while atomic and write were still in flight");
  }

  // Complete only the write; atomic is still in flight.
  g_nic.complete_wr(g_nic.posted_writes[0]);
  for (int iter = 0; iter < 5; ++iter) {
    proxy.step_dual(my_tail, seen, pending_remote);
    if (fifos[2].pop_count() != 0) {
      fail("atomic_and_nonzero_ring_quiet",
           "QUIET completed while sibling ring 0 atomic was still in flight");
    }
  }

  // Complete the atomic; QUIET must now finish.
  g_nic.complete_wr(g_nic.posted_atomics[0]);
  for (int iter = 0; iter < 5 && fifos[2].pop_count() == 0; ++iter) {
    proxy.step_dual(my_tail, seen, pending_remote);
  }
  if (fifos[2].pop_count() != 1 || proxy.ctx_.quiet_inflight ||
      proxy.ctx_.quiet_wr != -1) {
    fail("atomic_and_nonzero_ring_quiet",
         "QUIET did not complete after sibling atomic finished");
  }
}

static void test_cxi_quiet_path() {
  g_nic.reset();
  current_inflight_bytes.store(0);
  CxiTransport cxi;
  Proxy proxy;
  proxy.cxi_transport_ = &cxi;
  mscclpp::Fifo fifos[2];
  proxy.cfg_.d2h_queues.resize(2);
  for (int i = 0; i < 2; ++i) proxy.cfg_.d2h_queues[i].fifo = &fifos[i];
  proxy.init_rings(2, /*use_cxi=*/true);

  fifos[1].push_cmd(make_write());
  fifos[0].push_cmd(make_quiet());

  uint64_t my_tail = 0;
  size_t seen = 0;
  std::set<PendingUpdate> pending_remote;

  proxy.step_dual(my_tail, seen, pending_remote);
  if (proxy.cxi_outstanding_ops_ != 1 || fifos[0].pop_count() != 0) {
    fail("cxi_quiet_path", "CXI QUIET should wait for outstanding CXI ops");
  }

  // Still in flight on next pass.
  proxy.step_dual(my_tail, seen, pending_remote);
  if (fifos[0].pop_count() != 0) {
    fail("cxi_quiet_path", "CXI QUIET completed while cxi_outstanding_ops_ > 0");
  }

  // Complete CXI op.
  proxy.acked_wrs_.insert(cxi.posted_writes[0]);
  proxy.cxi_outstanding_ops_ = 0;
  for (int iter = 0; iter < 5 && fifos[0].pop_count() == 0; ++iter) {
    proxy.step_dual(my_tail, seen, pending_remote);
  }
  if (fifos[0].pop_count() != 1) {
    fail("cxi_quiet_path", "CXI QUIET did not complete after CXI op finished");
  }
}

#else

static void test_non_fifo_sibling_ring_quiet() {
  g_nic.reset();
  current_inflight_bytes.store(0);
  ibv_cq cq{};
  Proxy proxy;
  proxy.ctx_.cq = &cq;
  d2hq::FakeRing rings[2];
  proxy.cfg_.d2h_queues.resize(2);
  for (int i = 0; i < 2; ++i) proxy.cfg_.d2h_queues[i].ring = &rings[i];
  proxy.init_rings(2);

  rings[1].push_cmd(make_write());
  rings[0].push_cmd(make_quiet());

  uint64_t my_tail = 0;
  size_t seen = 0;
  std::set<PendingUpdate> pending_remote;

  for (int iter = 0; iter < 8; ++iter) {
    proxy.step_dual(my_tail, seen, pending_remote);
    if (rings[0].tail != 0) {
      fail("non_fifo_sibling_ring_quiet",
           "Non-FIFO QUIET advanced tail while sibling ring write was in flight");
    }
  }

  g_nic.complete_wr(g_nic.posted_writes[0]);
  for (int iter = 0; iter < 5 && rings[0].tail == 0; ++iter) {
    proxy.step_dual(my_tail, seen, pending_remote);
  }
  if (rings[0].tail != 1 || rings[1].tail != 1) {
    fail("non_fifo_sibling_ring_quiet",
         "Non-FIFO QUIET did not advance tail after sibling write finished");
  }
}

#endif

int main() {
#ifdef USE_MSCCLPP_FIFO_BACKEND
  test_sibling_ring_inflight_write();
  test_sibling_ring_exceeds_inflight_budget();
  test_out_of_order_completions();
  test_remote_pending_atomic_updates_preserved();
  test_back_to_back_quiets_and_empty_quiet();
  test_atomic_and_nonzero_ring_quiet();
  test_cxi_quiet_path();
#else
  test_non_fifo_sibling_ring_quiet();
#endif
  return 0;
}
"""


def block(path: str, start: str, end: str) -> str:
    text = (EP / path).read_text()
    begin = text.index(start)
    return text[begin : text.index(end, begin)]


class ProxyQuietTest(unittest.TestCase):
    def _build_and_run(self, extra_flags: list[str]) -> None:
        compiler = shlex.split(os.environ.get("CXX", "g++"))
        if shutil.which(compiler[0]) is None:
            self.skipTest("no C++ compiler")

        proxy_cpp = (EP / "src/proxy.cpp").read_text()
        use_new = "bool Proxy::has_outstanding_ops_for_quiet(" in proxy_cpp

        if use_new:
            quiet_fields = "bool quiet_pending_ = false;\n  uint64_t quiet_wr_ = 0;"
            quiet_methods = (
                "bool has_outstanding_ops_for_quiet() const;\n"
                "  void try_complete_quiet();"
            )
            quiet_start = "bool Proxy::has_outstanding_ops_for_quiet("
        else:
            quiet_fields = (
                "bool cxi_quiet_pending_ = false;\n  uint64_t cxi_quiet_wr_ = 0;"
            )
            quiet_methods = (
                "void complete_cxi_quiet();\n"
                "  void quiet(std::vector<uint64_t> wrs, std::vector<TransferCmd> cmds);\n"
                "  void quiet_cq();"
            )
            quiet_start = "void Proxy::complete_cxi_quiet("

        program = (
            PROGRAM.replace(
                "@TRANSFER_CMD@",
                block(
                    "include/ring_buffer.cuh", "enum class CmdType", "struct CopyTask"
                ),
            )
            .replace(
                "@POLL_CQ_DUAL@",
                block(
                    "src/rdma.cpp", "int poll_cq_dual(", "void apply_pending_updates("
                ),
            )
            .replace(
                "@DUAL_STEP@",
                block(
                    "src/proxy.cpp",
                    "bool cq_empty = true;",
                    "#ifdef USE_RECEIVER_BARRIER",
                ),
            )
            .replace("@QUIET_FIELDS@", quiet_fields)
            .replace("@QUIET_METHODS@", quiet_methods)
            .replace(
                "@NOTIFY_AND_POST@",
                block(
                    "src/proxy.cpp",
                    "void Proxy::notify_gpu_completion(",
                    "void Proxy::run_local() {",
                ),
            )
            .replace(
                "@QUIET_AND_MIXED@",
                block("src/proxy.cpp", quiet_start, "void Proxy::destroy() {"),
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp, "test_proxy_quiet.cpp")
            binary = Path(tmp, "test_proxy_quiet")
            source.write_text(program)
            flags = [
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                "-Wno-sign-compare",
                "-Wno-format",
                f"-I{EP / 'include'}",
                *extra_flags,
            ]
            subprocess.run(
                [*compiler, *flags, str(source), "-o", str(binary)], check=True
            )
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_fifo_backend_quiet_fences_all_rings_and_inflight_ops(self):
        self._build_and_run(["-DUSE_MSCCLPP_FIFO_BACKEND"])

    def test_non_fifo_backend_quiet_fences_all_rings_and_inflight_ops(self):
        self._build_and_run([])


if __name__ == "__main__":
    unittest.main()
