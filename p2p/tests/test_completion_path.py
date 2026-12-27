"""The send completion path, from posting a batch to retiring its messages.

This compiles the batch posting paths, the signal group expansion, the IB CQ
poll with its recv WR filter, submit_request and poll_data_channels from the
RDMA sources against a CQ and QP made of CPU test doubles. The doubles can
deliver CQEs while the post call has not returned yet. It also compiles the
compressed write path (compress_write_request_split_first and the metadata push
that follows its completion), with the data WRs replaced by test doubles.
"""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

STUBS = r"""
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <vector>
#include "rdma/wr_id.h"
#include "util/seq_num.h"

#define likely(x) (x)
#define unlikely(x) (x)
#define UCCL_LOG(...) std::ostringstream()
#define UCCL_LOG_EVERY_N(...) std::ostringstream()

enum ibv_wc_status { IBV_WC_SUCCESS, IBV_WC_WR_FLUSH_ERR, IBV_WC_RETRY_EXC_ERR };
enum ibv_wc_opcode { IBV_WC_RDMA_WRITE, IBV_WC_RDMA_READ, IBV_WC_RECV,
  IBV_WC_RECV_RDMA_WITH_IMM, IBV_WC_COMP_SWAP, IBV_WC_FETCH_ADD };
enum { IBV_SEND_SIGNALED = 1 };
enum { IBV_QP_STATE = 1, IBV_QPS_ERR = 6 };
enum { IBV_WR_RDMA_WRITE, IBV_WR_RDMA_WRITE_WITH_IMM, IBV_WR_RDMA_READ };
struct ibv_wc {
  uint64_t wr_id; ibv_wc_status status; ibv_wc_opcode opcode;
  uint32_t byte_len, vendor_err, qp_num, wc_flags, imm_data;
};
struct ibv_cq_ex { std::mutex mu; std::deque<ibv_wc> wcs; };
using ibv_cq = ibv_cq_ex;
inline ibv_cq* ibv_cq_ex_to_cq(ibv_cq_ex* cq) { return cq; }
inline int ibv_poll_cq(ibv_cq* cq, int n, ibv_wc* out) {
  std::lock_guard<std::mutex> lock(cq->mu);
  int i = 0;
  for (; i < n && !cq->wcs.empty(); ++i) {
    out[i] = cq->wcs.front();
    cq->wcs.pop_front();
  }
  return i;
}
inline char const* ibv_wc_status_str(ibv_wc_status) { return "error"; }

struct ibv_ah {};
struct ibv_qp { uint32_t qp_num = 1; };
struct ibv_qp_ex { uint64_t wr_id; uint32_t comp_mask; unsigned wr_flags; };
struct ibv_sge { uint64_t addr; uint32_t length, lkey; };
struct ibv_send_wr {
  uint64_t wr_id; ibv_send_wr* next; ibv_sge* sg_list; int num_sge;
  int opcode; int send_flags; uint32_t imm_data;
  struct { struct { uint64_t remote_addr; uint32_t rkey; } rdma; } wr;
};
// Runs while the WRs are on the wire and the post call has not returned.
std::function<void()> on_post;
inline ibv_qp_ex* ibv_qp_to_qp_ex(ibv_qp*) { static ibv_qp_ex qpx; return &qpx; }
inline void ibv_wr_start(ibv_qp_ex*) {}
inline void ibv_wr_rdma_write_imm(ibv_qp_ex*, uint32_t, uint64_t, uint32_t) {}
inline void ibv_wr_rdma_write(ibv_qp_ex*, uint32_t, uint64_t) {}
inline void ibv_wr_rdma_read(ibv_qp_ex*, uint32_t, uint64_t) {}
inline void ibv_wr_set_sge_list(ibv_qp_ex*, size_t, ibv_sge const*) {}
inline void ibv_wr_abort(ibv_qp_ex*) {}
// What the post call returns, and how many WRs of a list the QP then took.
int post_error = 0;
int posted_before_error = 0;
std::vector<ibv_send_wr> sent;  // the WRs that ibv_post_send took
int failed_qps = 0;             // calls that move a QP to the error state
struct ibv_qp_attr { int qp_state; };
inline int ibv_modify_qp(ibv_qp*, ibv_qp_attr* attr, int mask) {
  if (mask == IBV_QP_STATE && attr->qp_state == IBV_QPS_ERR) ++failed_qps;
  return 0;
}
inline int ibv_wr_complete(ibv_qp_ex*) {
  if (on_post) on_post();
  return post_error;
}
inline int ibv_post_send(ibv_qp*, ibv_send_wr* wr, ibv_send_wr** bad_wr) {
  if (on_post) on_post();
  for (int n = 0; wr; wr = wr->next, ++n) {
    if (post_error && n == posted_before_error) {
      *bad_wr = wr;
      return post_error;
    }
    sent.push_back(*wr);
  }
  return 0;
}

struct CQMeta {
  uint64_t wr_id; ibv_wc_opcode op_code; uint32_t len; uint32_t imm;
  ibv_wc_status status = IBV_WC_SUCCESS;
};
constexpr int kBatchPollCqe = 16;
struct IBDataChannelImpl {
  bool poll_once(ibv_cq_ex* cq_ex, std::vector<CQMeta>& cq_datas,
                 uint32_t channel_id, uint32_t& nb_post_recv);
  void set_dst_address(ibv_qp_ex*, ibv_ah*, uint32_t) {}
};

enum class SendType { Send, Write, Read };
struct RawSendRequest {
  uint64_t wr_id; SendType send_type; uint64_t local_addr; uint32_t local_len;
  uint32_t local_key; uint64_t remote_addr; uint32_t remote_key;
  uint32_t imm_data;
};
struct RegMemBlock { void* addr = nullptr; size_t size = 0; };
struct RKeyArray {};
enum class MemoryType { Host };
enum class FloatType : uint32_t { kUndefined };
struct CompressCtx {
  FloatType get_float_type() const { return FloatType::kUndefined; }
};
struct RemoteMemInfo {
  uint64_t addr = 0;
  RKeyArray rkey_array;
  size_t length = 0;
  MemoryType type = MemoryType::Host;
  RemoteMemInfo() = default;
  RemoteMemInfo(uint64_t a, size_t len, RKeyArray const& rkey, MemoryType t)
      : addr(a), rkey_array(rkey), length(len), type(t) {}
  uint32_t get_rkey_by_context_id(size_t) const { return 0; }
};
struct ChunkSplitStrategy { static constexpr uint64_t kMaxSplitNum = 16; };
struct WriteReqMeta {
  uint64_t user_remote_addr, decompress_offset;
  uint32_t user_rkey, total_uncomp_size, compressed_size, float_type, ack_slot;
  int64_t wr_id;
};
struct AckSlot { std::atomic<uint64_t> value; };
constexpr size_t kAckRingDepth = 8;
struct SendControlChannel {
  std::vector<std::pair<WriteReqMeta, uint32_t>> pushed;
  bool push_write_meta(WriteReqMeta const& meta, uint32_t slot) {
    pushed.emplace_back(meta, slot);
    return true;
  }
};

struct RDMASendRequest {
  int64_t wr_id = -1;
  SendType send_type = SendType::Write;
  uint32_t imm_data = 0;
  uint32_t channel_id = 0;
  std::shared_ptr<RegMemBlock> local_mem;
  std::shared_ptr<RemoteMemInfo> remote_mem;
  std::shared_ptr<CompressCtx> compress_ctx;
  uint32_t get_remote_key() const { return 0; }
  uint64_t get_remote_address() const { return 0; }
  size_t get_local_len() const { return 4096; }
};
struct ChannelMetaData { uint32_t qpn = 2; };
bool legacy_provider = false;
inline bool uses_legacy_verbs_provider(uint32_t) { return legacy_provider; }
struct RdmaContext { uint32_t get_vendor_id() const { return 0; } };

struct Compressor {
  static Compressor& get_instance() { static Compressor c; return c; }
  // The split step leaves the first segment in the request, the encode step
  // the second one.
  void compress_split_one_batch(std::shared_ptr<RDMASendRequest> const& req) {
    req->local_mem->size = 4096;
  }
  uint32_t compress_encode_one_batch(
      std::shared_ptr<RDMASendRequest> const& req) {
    req->local_mem->size = 1024;
    return 1024;
  }
};

struct RDMADataChannel {
  struct PendingSignalGroup {
    uint64_t signal_wr_id;
    std::vector<uint64_t> unsignaled_wr_ids;
  };
  std::deque<PendingSignalGroup> pending_groups_;
  std::mutex pending_mu_;
  std::shared_ptr<RdmaContext> ctx_ = std::make_shared<RdmaContext>();
  std::vector<std::shared_ptr<RDMASendRequest>> batch_;
  size_t batch_bytes_ = 0;
  std::mutex batch_mu_, post_mu_, rejected_mu_;
  std::vector<uint64_t> rejected_wr_ids_;
  std::atomic<bool> any_rejected_{false};
  std::vector<uint64_t> partial_wr_ids_;
  std::atomic<bool> drain_due_{false};
  bool drain_failed_qp_ = false;
  static constexpr size_t kSignalEvery = 64;
  ibv_qp qp_storage;
  ibv_qp* qp_ = &qp_storage;
  ibv_ah* ah_ = nullptr;
  std::shared_ptr<ChannelMetaData> remote_meta_ =
      std::make_shared<ChannelMetaData>();
  std::unique_ptr<IBDataChannelImpl> impl_ =
      std::make_unique<IBDataChannelImpl>();
  ibv_cq_ex cq;
  std::vector<uint64_t> posted;
  std::deque<int> post_errors;  // what the next post_request() calls return

  bool is_efa_transport() const { return false; }
  int prepare_sge_list(ibv_sge*, std::shared_ptr<RDMASendRequest> const&) {
    return 1;
  }
  void expand_completion(uint64_t cqe_wr_id, std::vector<uint64_t>& acks);
  void expand_failed_completion(uint64_t cqe_wr_id,
                                std::vector<uint64_t>& succeeded);
  int __flush_batch_ex(
      std::vector<std::shared_ptr<RDMASendRequest>> const& batch);
  int __flush_batch_legacy(
      std::vector<std::shared_ptr<RDMASendRequest>> const& batch,
      size_t& posted);
  int __post_raw_batch_ex(std::vector<RawSendRequest> const& batch);
  int __post_raw_batch_legacy(std::vector<RawSendRequest> const& batch,
                              size_t& posted);
  int flush_batch();
  int post_raw_batch(std::vector<RawSendRequest> const& batch);
  bool take_rejected(std::vector<uint64_t>& wr_ids);
  void retry_drain();
  void drain_unsignaled();
  int __post_wr_list(std::vector<ibv_send_wr>& wrs, size_t& posted);
  bool poll_once(std::vector<CQMeta>& cq_datas) {
    uint32_t nb_post_recv = 0;
    return impl_->poll_once(&cq, cq_datas, 0, nb_post_recv);
  }
  int post_request(std::shared_ptr<RDMASendRequest> const& req) {
    if (!post_errors.empty()) {
      int const error = post_errors.front();
      post_errors.pop_front();
      return error;
    }
    posted.push_back(static_cast<uint64_t>(req->wr_id));
    return 0;
  }
  int submit_request(std::shared_ptr<RDMASendRequest> const& req) {
    return post_request(req);
  }
  void complete(uint64_t wr_id, ibv_wc_status status) {
    std::lock_guard<std::mutex> lock(cq.mu);
    cq.wcs.push_back({wr_id, status, IBV_WC_RDMA_WRITE, 0, 0, 0, 0, 0});
  }
};

struct CongestionControl {
  bool on = false;
  bool enabled() const { return on; }
  void onAck(uint32_t, size_t) {}
  size_t getWindowBytes() const { return 0; }
  void recordSendTsc(uint32_t) {}
};
bool g_uccl_batch_post = false;
thread_local bool uccl_saw_cqe_error = false;

struct SendConnection {
  std::shared_mutex mutex_;
  std::map<uint32_t, std::unique_ptr<RDMADataChannel>> channels_;
  CongestionControl cc_;
  std::mutex cc_send_mu_;
  std::unordered_map<uint32_t, size_t> cc_send_bytes_;
  std::atomic<size_t> cc_window_bytes_{0}, cc_inflight_bytes_{0};
  std::atomic<uint32_t> chunk_tsc_counter_{0};
  std::unique_ptr<AtomicBitmapPacketTrackerMultiAck> tracker_ =
      std::make_unique<AtomicBitmapPacketTrackerMultiAck>(0);
  void poll_ack_ring() {}
  std::function<void()> on_flush, on_send_routine;
  void flush_batches() { if (on_flush) on_flush(); }
  void send_routine() { if (on_send_routine) on_send_routine(); }
  uint32_t reserve_wr_ids(uint32_t count);
  int64_t try_reserve_wr_ids(uint32_t count);
  int64_t submit_request(RDMADataChannel* channel,
                         std::shared_ptr<RDMASendRequest> const& req,
                         bool immediate);
  void poll_data_channels();
  void maybe_push_compressed_meta(int64_t wr_id);
  int64_t compress_write_request_split_first(
      std::shared_ptr<RDMASendRequest> req);

  static constexpr int kPostError = -3;
  struct PendingCompressed {
    WriteReqMeta meta;
    uint64_t arena_offset = 0;
    uint64_t arena_bytes = 0;
    bool meta_pushed = false;
  };
  struct DecompressArena {
    uint64_t size = 0;
    uint64_t head = 0;
    std::map<uint64_t, uint64_t> inflight;
    std::mutex mu;
    bool try_reserve(uint64_t bytes, uint64_t* offset);
    void release(uint64_t offset);
  };
  std::shared_ptr<SendControlChannel> ctrl_channel_ =
      std::make_shared<SendControlChannel>();
  std::shared_mutex ctrl_channel_mutex_;
  std::shared_ptr<RegMemBlock> ack_ring_ = std::make_shared<RegMemBlock>();
  std::vector<AckSlot> ack_slots_ = std::vector<AckSlot>(kAckRingDepth);
  RemoteMemInfo remote_decompress_buf_;
  std::mutex pending_compressed_mu_;
  std::unordered_map<uint32_t, PendingCompressed> pending_compressed_;
  std::atomic<size_t> pending_compressed_count_{0};
  DecompressArena decompress_arena_;
  SendConnection() { ack_ring_->addr = ack_slots_.data(); }

  // Doubles for the posting side: the data WRs are not on a real QP, so the
  // test decides what the NIC does while a segment is being posted.
  int drained = 0;
  std::function<bool(size_t num_chunks, size_t posted_before)> on_segment;
  size_t data_channel_count() const { return 1; }
  std::pair<uint32_t, RDMADataChannel*> select_next_channel_round_robin_fast() {
    return {1, channel(1)};
  }
  bool post_compressed_segment(std::shared_ptr<RDMASendRequest> const&, size_t,
                               size_t num_chunks, size_t,
                               size_t posted_before) {
    return on_segment(num_chunks, posted_before);
  }
  void drain_failed_request(int64_t, size_t) { ++drained; }

  RDMADataChannel* channel(uint32_t id) {
    auto& slot = channels_[id];
    if (!slot) slot = std::make_unique<RDMADataChannel>();
    return slot.get();
  }
  uint32_t message(uint32_t chunks) {
    return tracker_->send_packet(4096, chunks);
  }
  // pending: not complete yet. done / failed: complete, with that outcome.
  char const* state(uint32_t id) const {
    if (!tracker_->is_acknowledged(id)) return "pending";
    return tracker_->is_failed(id) ? "failed" : "done";
  }
};
"""

CHECKS = r"""
int failures = 0;
void check(bool ok, std::string const& what) {
  if (ok) return;
  std::cerr << "FAIL: " << what << '\n';
  ++failures;
}
void expect(SendConnection& conn, uint32_t id, std::string const& want,
            std::string const& what) {
  check(conn.state(id) == want,
        what + ": message is " + conn.state(id) + ", want " + want);
}

// Posts {first, second} as one batch, the second WR signaled.
int post(int path, RDMADataChannel* ch, uint32_t first, uint32_t second) {
  legacy_provider = path % 2 == 1;
  if (path < 2) {
    auto a = std::make_shared<RDMASendRequest>();
    auto b = std::make_shared<RDMASendRequest>();
    a->wr_id = first;
    b->wr_id = second;
    ch->batch_ = {a, b};
    return ch->flush_batch();
  }
  RawSendRequest a{}, b{};
  a.wr_id = first;
  b.wr_id = second;
  a.send_type = b.send_type = SendType::Write;
  return ch->post_raw_batch({a, b});
}

// Another thread polls the signaled WR's CQE before the post call returns.
void poll_during_post() {
  char const* const names[] = {"flush ex", "flush legacy", "raw ex",
                               "raw legacy"};
  for (int path = 0; path < 4; ++path) {
    for (ibv_wc_status status : {IBV_WC_SUCCESS, IBV_WC_RETRY_EXC_ERR}) {
      SendConnection conn;
      RDMADataChannel* ch = conn.channel(1);
      uint32_t first = conn.message(1), second = conn.message(1);
      std::thread poller;
      on_post = [&] {
        ch->complete(second, status);
        poller = std::thread([&] { conn.poll_data_channels(); });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      };
      check(post(path, ch, first, second) == 0, "post");
      on_post = nullptr;
      poller.join();
      std::string const what = std::string(names[path]) +
                               (status ? " with an error CQE" : "");
      // The unsignaled WR has no CQE of its own and completed fine.
      expect(conn, first, "done", what + ", unsignaled WR");
      expect(conn, second, status ? "failed" : "done", what + ", signaled WR");
      check(ch->pending_groups_.empty(), what + ": stale signal group");
    }
  }
}

// Some providers reject posts to a QP in the error state. A rejected WR has no
// CQE, so its message must fail without one; a WR that the QP took must not.
void a_rejected_batch_fails_its_messages() {
  char const* const names[] = {"flush ex", "flush legacy", "raw ex",
                               "raw legacy"};
  for (int path = 0; path < 4; ++path) {
    for (int taken = 0; taken <= path % 2; ++taken) {
      SendConnection conn;
      RDMADataChannel* ch = conn.channel(1);
      uint32_t first = conn.message(1), second = conn.message(1);
      post_error = EINVAL;
      posted_before_error = taken;
      std::string const what = std::string(names[path]) + ", rejected after " +
                               std::to_string(taken) + " WRs";
      check(post(path, ch, first, second) == EINVAL, what + ": post");
      post_error = 0;
      conn.poll_data_channels();
      expect(conn, first, taken ? "pending" : "failed", what + ", first WR");
      expect(conn, second, "failed", what + ", second WR");
      if (taken) {
        ch->complete(first, IBV_WC_WR_FLUSH_ERR);
        conn.poll_data_channels();
        expect(conn, first, "failed", what + ", first WR after its CQE");
      }
      uint32_t next = conn.message(1);
      conn.poll_data_channels();
      expect(conn, next, "pending", what + ", a later message");
    }
  }
}

// What the NIC does with the WRs in `sent`: one that succeeds has a CQE only if
// it is signaled; one that fails, and each one after it, always has a CQE.
void finish_sent(RDMADataChannel* ch, uint64_t failed_wr_id = UINT64_MAX) {
  bool broken = false;
  for (auto const& wr : sent) {
    if (wr.wr_id == failed_wr_id) {
      ch->complete(wr.wr_id, IBV_WC_RETRY_EXC_ERR);
      broken = true;
    } else if (broken) {
      ch->complete(wr.wr_id, IBV_WC_WR_FLUSH_ERR);
    } else if (wr.send_flags & IBV_SEND_SIGNALED) {
      ch->complete(wr.wr_id, IBV_WC_SUCCESS);
    }
  }
  sent.clear();
}

// Posts one write per id as a batch on a provider that has only ibv_post_send.
int post_list(bool raw, RDMADataChannel* ch, std::vector<uint32_t> const& ids) {
  legacy_provider = true;
  std::vector<RawSendRequest> raws;
  for (uint32_t id : ids) {
    RawSendRequest wr{};
    wr.wr_id = id;
    wr.send_type = SendType::Write;
    raws.push_back(wr);
    auto req = std::make_shared<RDMASendRequest>();
    req->wr_id = id;
    if (!raw) ch->batch_.push_back(req);
  }
  return raw ? ch->post_raw_batch(raws) : ch->flush_batch();
}

// The QP takes A and B, both unsignaled, and rejects C, and nothing is posted
// after them. A and B must stay pending while the NIC may read their buffers,
// and complete once it is done. `drain_error`: what the QP answers to the WR
// that is to report them, until the first poll after that.
void the_accepted_part_of_a_rejected_list_completes(bool raw, bool b_fails,
                                                    int drain_error) {
  std::string const what = std::string(raw ? "raw" : "flushed") +
                           " list, C rejected, " +
                           (b_fails ? "B fails" : "A and B succeed") +
                           ", drain error " + std::to_string(drain_error);
  SendConnection conn;
  RDMADataChannel* ch = conn.channel(1);
  uint32_t a = conn.message(1), b = conn.message(1), c = conn.message(1);
  sent.clear();
  failed_qps = 0;
  int posts = 0;
  post_error = EINVAL;
  posted_before_error = 2;
  on_post = [&] {
    if (++posts == 1) return;
    post_error = drain_error;
    posted_before_error = 0;
  };
  check(post_list(raw, ch, {a, b, c}) == EINVAL, what + ": post");
  conn.poll_data_channels();
  expect(conn, a, "pending", what + ", A on the wire");
  expect(conn, b, "pending", what + ", B on the wire");
  expect(conn, c, "failed", what + ", C");
  check(failed_qps == (drain_error == EINVAL), what + ": QP state");
  on_post = nullptr;
  post_error = 0;
  finish_sent(ch, b_fails ? b : UINT64_MAX);
  for (int i = 0; i < 128; ++i) {
    conn.poll_data_channels();
    finish_sent(ch);
  }
  expect(conn, a, "done", what + ", A");
  expect(conn, b, b_fails ? "failed" : "done", what + ", B");
  check(ch->partial_wr_ids_.empty() && ch->pending_groups_.empty(),
        what + ": retired WRs are still pending a signal");
  posts = 0;
  on_post = [&] { ++posts; };
  conn.poll_data_channels();
  on_post = nullptr;
  check(posts == 0, what + ": a drain WR posted with nothing to drain");
  uint32_t next = conn.message(1);
  check(post_list(raw, ch, {next}) == 0, what + ": a later post");
  finish_sent(ch);
  conn.poll_data_channels();
  expect(conn, next, "done", what + ", a later message");
}

// The QP refuses every further WR and flushes the ones it has, each with its
// own CQE. No drain WR is needed then.
void a_qp_that_takes_no_drain_wr() {
  SendConnection conn;
  RDMADataChannel* ch = conn.channel(1);
  uint32_t a = conn.message(1), b = conn.message(1), c = conn.message(1);
  sent.clear();
  failed_qps = 0;
  post_error = EINVAL;
  posted_before_error = 2;
  on_post = [&] { if (sent.size() == 2) posted_before_error = 0; };
  check(post_list(true, ch, {a, b, c}) == EINVAL, "no drain WR: post");
  for (int i = 0; i < 3; ++i) conn.poll_data_channels();
  check(failed_qps == 1, "no drain WR: the QP goes to the error state once");
  expect(conn, a, "pending", "no drain WR, A on the wire");
  ch->complete(a, IBV_WC_WR_FLUSH_ERR);
  ch->complete(b, IBV_WC_WR_FLUSH_ERR);
  for (int i = 0; i < 3; ++i) conn.poll_data_channels();
  expect(conn, a, "failed", "no drain WR, A");
  expect(conn, b, "failed", "no drain WR, B");
  check(!ch->drain_due_ && ch->partial_wr_ids_.empty(), "no drain WR: retired");
  on_post = nullptr;
  post_error = posted_before_error = 0;
}

// A list longer than the send queue: the queue holds nothing but this list, so
// room for the drain WR appears only if a WR of the list reports completion.
void a_list_that_fills_the_send_queue() {
  constexpr size_t kDepth = 100;
  SendConnection conn;
  RDMADataChannel* ch = conn.channel(1);
  std::vector<uint32_t> ids;
  for (size_t i = 0; i < kDepth + 1; ++i) ids.push_back(conn.message(1));
  sent.clear();
  post_error = ENOMEM;
  on_post = [&] { posted_before_error = int(kDepth - sent.size()); };
  check(post_list(true, ch, ids) == ENOMEM, "full queue: post");
  check(sent.size() == kDepth, "full queue: WRs taken");
  for (int i = 0; i < 128; ++i) {
    // Polling a CQE frees the slots up to its WR.
    size_t freed = 0;
    for (size_t n = 0; n < sent.size(); ++n) {
      if (!(sent[n].send_flags & IBV_SEND_SIGNALED)) continue;
      ch->complete(sent[n].wr_id, IBV_WC_SUCCESS);
      freed = n + 1;
    }
    conn.poll_data_channels();
    sent.erase(sent.begin(), sent.begin() + freed);
  }
  on_post = nullptr;
  post_error = posted_before_error = 0;
  size_t done = 0;
  for (size_t i = 0; i < kDepth; ++i)
    done += conn.state(ids[i]) == std::string("done");
  check(done == kDepth, "full queue: " + std::to_string(done) + " of " +
                            std::to_string(kDepth) + " WRs taken are done");
  expect(conn, ids[kDepth], "failed", "full queue, the WR it did not take");
}

// The proxy reports a transfer whose post the QP rejected like one that got an
// error CQE. A full send queue is retried, and is no failure.
void a_rejected_post_marks_its_task() {
  for (int error : {ENOMEM, EINVAL}) {
    SendConnection conn;
    RDMADataChannel* ch = conn.channel(1);
    auto req = std::make_shared<RDMASendRequest>();
    req->wr_id = conn.message(1);
    ch->post_errors = {error};
    uccl_saw_cqe_error = false;
    int const want = error == ENOMEM ? 0 : error;
    check(conn.submit_request(ch, req, true) == want, "submit");
    check(uccl_saw_cqe_error == (want != 0), "the task's error flag");
  }
}

// The same when the QP rejects the batch that is posted ahead of a request.
void a_rejected_batch_ahead_of_a_request_marks_its_task() {
  SendConnection conn;
  RDMADataChannel* ch = conn.channel(1);
  auto queued = std::make_shared<RDMASendRequest>();
  queued->wr_id = conn.message(1);
  ch->batch_.push_back(queued);
  auto req = std::make_shared<RDMASendRequest>();
  req->wr_id = conn.message(1);
  g_uccl_batch_post = legacy_provider = true;
  post_error = EINVAL;
  uccl_saw_cqe_error = false;
  check(conn.submit_request(ch, req, true) == EINVAL, "submit after a batch");
  check(uccl_saw_cqe_error, "the task's error flag after a rejected batch");
  check(ch->posted.empty(), "a request was posted after a rejected batch");
  g_uccl_batch_post = legacy_provider = false;
  post_error = 0;
}

void a_flushed_recv_wr_retires_no_message() {
  SendConnection conn;
  RDMADataChannel* ch = conn.channel(1);
  uint32_t id = conn.message(1);
  ch->complete(kRecvWrIdMask | id, IBV_WC_WR_FLUSH_ERR);
  conn.poll_data_channels();
  expect(conn, id, "pending", "after the flushed recv WR");
  ch->complete(id, IBV_WC_SUCCESS);
  conn.poll_data_channels();
  expect(conn, id, "done", "after its own CQE");
}

void a_failed_batch_leaves_the_chunk_on_a_healthy_qp_pending() {
  SendConnection conn;
  RDMADataChannel* bad = conn.channel(1);
  RDMADataChannel* good = conn.channel(2);
  uint32_t split = conn.message(2);  // one chunk on each QP
  uint32_t other = conn.message(1);
  check(post(1, bad, split, other) == 0, "post");
  bad->complete(split, IBV_WC_RETRY_EXC_ERR);
  bad->complete(other, IBV_WC_WR_FLUSH_ERR);
  conn.poll_data_channels();
  expect(conn, other, "failed", "after the batch failed");
  expect(conn, split, "pending", "with a chunk on the healthy QP");
  good->complete(split, IBV_WC_SUCCESS);
  conn.poll_data_channels();
  expect(conn, split, "failed", "after the healthy QP's chunk");
}

// With congestion control the wr_id carries a TSC id above the message seq.
void the_tsc_counter_crosses_30_bits() {
  SendConnection conn;
  conn.cc_.on = true;
  conn.chunk_tsc_counter_ = 0x3ffffffeu;
  RDMADataChannel* ch = conn.channel(1);
  uint32_t id = conn.message(4);
  auto req = std::make_shared<RDMASendRequest>();
  req->wr_id = id;
  for (int i = 0; i < 4; ++i)
    check(conn.submit_request(ch, req, true) == 0, "submit");
  check(req->wr_id == id, "the request's wr_id is restored");
  check(ch->posted.size() == 4, "four WRs posted");
  uint32_t const tsc[] = {0x3ffffffeu, 0x3fffffffu, 0, 1};
  for (size_t i = 0; i < ch->posted.size(); ++i) {
    uint64_t const wid = ch->posted[i];
    check(!(wid & kRecvWrIdMask), "a send wr_id looks like a recv WR");
    check(!(wid & kNoMessageWrIdMask), "a send wr_id looks like a drain WR");
    check(wr_id_tsc_id(wid) == tsc[i], "TSC id wraps at 30 bits");
    check(wr_id_msg_seq(wid) == id, "message seq survives");
    // The first WR past the wrap fails: its CQE must not be filtered.
    ch->complete(wid, i == 2 ? IBV_WC_WR_FLUSH_ERR : IBV_WC_SUCCESS);
  }
  conn.poll_data_channels();
  expect(conn, id, "failed", "after all four CQEs");
  check(conn.cc_send_bytes_.empty() && conn.cc_inflight_bytes_ == 0,
        "CC credit returned");
}

// A compressed write has three data chunks: two for the first segment and one
// for the second. Until compress_write_request_split_first has posted them all
// the expected ACK count is UINT32_MAX, so a poller that drains their CQEs in
// the meantime cannot complete the write. `early`: the poller drains them
// before the final count is set; `failed_chunk`: the chunk whose CQE failed.
void a_compressed_write(bool early, int failed_chunk, std::string what) {
  SendConnection conn;
  RDMADataChannel* ch = conn.channel(1);
  uint32_t const arena_bytes = 8192;
  conn.decompress_arena_.size = arena_bytes;
  uint32_t id = conn.message(1);
  auto req = std::make_shared<RDMASendRequest>();
  req->wr_id = id;
  req->local_mem = std::make_shared<RegMemBlock>();
  req->local_mem->size = arena_bytes;
  req->remote_mem = std::make_shared<RemoteMemInfo>();
  conn.on_segment = [&](size_t chunks, size_t posted_before) {
    if (!early) return true;
    for (size_t i = 0; i < chunks; ++i)
      ch->complete(id, int(posted_before + i) == failed_chunk
                           ? IBV_WC_RETRY_EXC_ERR
                           : IBV_WC_SUCCESS);
    // The poller is done with every CQE before the post call returns.
    std::thread([&] { conn.poll_data_channels(); }).join();
    return true;
  };
  check(conn.compress_write_request_split_first(req) == id, what + ": posted");
  check(conn.drained == 0, what + ": the post was drained");
  auto& pushed = conn.ctrl_channel_->pushed;
  if (!early) {
    // The CQEs come after the final count: they push the metadata.
    expect(conn, id, "pending", what + ", before the CQEs");
    check(pushed.empty(), what + ": metadata pushed before the CQEs");
    for (int i = 0; i < 3; ++i) ch->complete(id, IBV_WC_SUCCESS);
    conn.poll_data_channels();
  }
  if (failed_chunk >= 0) {
    expect(conn, id, "failed", what);
    check(pushed.empty(), what + ": metadata pushed for a failed write");
    check(conn.pending_compressed_.empty() &&
              conn.pending_compressed_count_ == 0,
          what + ": the failed write is still pending");
    uint64_t offset = 0;
    check(conn.decompress_arena_.try_reserve(arena_bytes, &offset),
          what + ": the arena stays reserved after the failed write");
    return;
  }
  expect(conn, id, "done", what);
  check(pushed.size() == 1, what + ": " + std::to_string(pushed.size()) +
                                " metadata pushes, want 1");
  if (pushed.size() != 1) return;
  check(pushed[0].second == compressed_write_slot(id) &&
            pushed[0].first.wr_id == int64_t(id) &&
            pushed[0].first.compressed_size == 1024,
        what + ": wrong metadata");
  auto it = conn.pending_compressed_.find(compressed_write_slot(id));
  check(it != conn.pending_compressed_.end() && it->second.meta_pushed,
        what + ": the entry waits for the receiver's ACK");
  conn.maybe_push_compressed_meta(id);
  check(pushed.size() == 1, what + ": a second call pushed again");
}

// The window is full and its oldest request is the only pending one. Its WR
// still sits in a batch that no one has posted, so the sender that waits for
// room has to post it and then poll its CQE.
void a_full_window_waits_for_the_oldest_request() {
  constexpr uint32_t kWindow = 65536;
  SendConnection conn;
  RDMADataChannel* ch = conn.channel(1);
  check(conn.reserve_wr_ids(kWindow) == 0, "full window: first wr_id");
  for (uint32_t id = 0; id < kWindow; ++id) conn.tracker_->init_packet(id, 1);
  for (uint32_t id = 1; id < kWindow; ++id) conn.tracker_->acknowledge(id);

  bool batched = true;
  int rounds = 0;
  conn.on_flush = [&] {
    if (batched) ch->complete(0, IBV_WC_SUCCESS);
    batched = false;
  };
  conn.on_send_routine = [&] {
    conn.poll_data_channels();
    if (++rounds < 1000) return;
    std::cerr << "full window: the sender never got its wr_ids\n";
    std::exit(1);
  };
  check(conn.reserve_wr_ids(2) == kWindow, "full window: next wr_ids");
  check(!batched, "full window: the batch was not posted");
  expect(conn, 0, "done", "full window: the oldest request");
  int const waited = rounds;
  check(conn.reserve_wr_ids(1) == kWindow + 2, "room left: next wr_id");
  check(rounds == waited, "a sender with room in the window does not wait");
}

// A caller that cannot wait for room: it drives the connection once and
// takes no wr_id while the oldest request stays pending.
void a_full_window_does_not_hold_a_caller_that_cannot_wait() {
  constexpr uint32_t kWindow = 65536;
  SendConnection conn;
  check(conn.try_reserve_wr_ids(kWindow) == 0, "try: first wr_id");
  for (uint32_t id = 0; id < kWindow; ++id) conn.tracker_->init_packet(id, 1);
  for (uint32_t id = 1; id < kWindow; ++id) conn.tracker_->acknowledge(id);

  int flushes = 0, rounds = 0;
  conn.on_flush = [&] { ++flushes; };
  conn.on_send_routine = [&] { ++rounds; };
  check(conn.try_reserve_wr_ids(2) == -1, "try: the window is full");
  check(rounds == 1 && flushes == 1, "try: one pass, then return");
  check(conn.try_reserve_wr_ids(1) == -1, "try: still full");

  // Room appears while it drives: the same call takes the wr_ids.
  conn.on_send_routine = [&] { conn.tracker_->acknowledge(0); };
  check(conn.try_reserve_wr_ids(2) == kWindow, "try: no wr_id was lost");
}

int main() {
  poll_during_post();
  a_full_window_waits_for_the_oldest_request();
  a_full_window_does_not_hold_a_caller_that_cannot_wait();
  a_compressed_write(false, -1, "late CQEs");
  a_compressed_write(true, -1, "early CQEs");
  a_compressed_write(true, 1, "early CQEs, one failed");
  a_rejected_batch_fails_its_messages();
  for (bool raw : {true, false})
    for (bool b_fails : {true, false})
      for (int drain_error : {0, ENOMEM, EINVAL})
        the_accepted_part_of_a_rejected_list_completes(raw, b_fails,
                                                       drain_error);
  a_qp_that_takes_no_drain_wr();
  a_list_that_fills_the_send_queue();
  a_rejected_post_marks_its_task();
  a_rejected_batch_ahead_of_a_request_marks_its_task();
  a_flushed_recv_wr_retires_no_message();
  a_failed_batch_leaves_the_chunk_on_a_healthy_qp_pending();
  the_tsc_counter_crosses_30_bits();
  return failures ? 1 : 0;
}
"""


class CompletionPathTests(unittest.TestCase):
    def test_completions_retire_the_right_messages(self):
        compiler = os.environ.get("CXX", "c++")
        if not shutil.which(compiler):
            raise RuntimeError(f"C++ compiler unavailable: {compiler}")

        def definitions(path, *signatures):
            text = (ROOT / "p2p" / path).read_text()
            found = []
            for signature in signatures:
                start = text.index(signature)
                found.append(text[start : text.index("\n}\n", start) + 3])
            return "".join(found)

        source = (
            STUBS
            + definitions(
                "rdma/providers/ib_data_channel_impl.cc",
                "bool IBDataChannelImpl::poll_once(",
            )
            + definitions(
                "rdma/rdma_data_channel.cc",
                "int RDMADataChannel::flush_batch(",
                "int RDMADataChannel::post_raw_batch(",
                "bool RDMADataChannel::take_rejected(",
                "void RDMADataChannel::retry_drain(",
                "void RDMADataChannel::drain_unsignaled(",
                "void RDMADataChannel::expand_completion(",
                "void RDMADataChannel::expand_failed_completion(",
                "int RDMADataChannel::__post_wr_list(",
                "int RDMADataChannel::__flush_batch_ex(",
                "int RDMADataChannel::__flush_batch_legacy(",
                "int RDMADataChannel::__post_raw_batch_ex(",
                "int RDMADataChannel::__post_raw_batch_legacy(",
            )
            + definitions(
                "rdma/rdma_connection.cc",
                "static constexpr uint32_t compressed_write_slot(",
                "uint32_t SendConnection::reserve_wr_ids(",
                "int64_t SendConnection::try_reserve_wr_ids(",
                "int64_t SendConnection::submit_request(",
                "void SendConnection::poll_data_channels(",
                "void SendConnection::maybe_push_compressed_meta(",
                "int64_t SendConnection::compress_write_request_split_first(",
                "bool SendConnection::DecompressArena::try_reserve(",
                "void SendConnection::DecompressArena::release(",
            )
            + CHECKS
        )
        with tempfile.TemporaryDirectory() as directory:
            main = Path(directory) / "completion_path.cc"
            main.write_text(source)
            executable = Path(directory) / "completion-path"
            command = (
                [compiler, "-std=c++17", "-pthread", "-I", str(ROOT / "p2p")]
                + shlex.split(os.environ.get("CXXFLAGS", ""))
                + [str(main), str(ROOT / "p2p/util/seq_num.cc")]
                + ["-o", str(executable)]
                + shlex.split(os.environ.get("LDFLAGS", ""))
            )
            result = subprocess.run(command, text=True, capture_output=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run(
                [str(executable)], text=True, capture_output=True, timeout=60
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
