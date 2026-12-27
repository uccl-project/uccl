"""The send completion path, from posting a batch to retiring its messages.

This compiles the batch posting paths, the signal group expansion, the IB CQ
poll with its recv WR filter, submit_request and poll_data_channels from the
RDMA sources against a CQ and QP made of CPU test doubles. The doubles can
deliver CQEs while the post call has not returned yet. It also compiles the
compressed write path (compress_write_request_split_first and the metadata push
that follows its completion), with the data WRs replaced by test doubles, on
two connections that share the process-wide compression buffer.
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
#include "rdma/post_retry.h"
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
struct ibv_cq_ex {
  std::mutex mu;
  std::deque<ibv_wc> wcs;
  std::atomic<int> taken{0};  // CQEs that pollers have taken so far
};
using ibv_cq = ibv_cq_ex;
inline ibv_cq* ibv_cq_ex_to_cq(ibv_cq_ex* cq) { return cq; }
inline int ibv_poll_cq(ibv_cq* cq, int n, ibv_wc* out) {
  std::lock_guard<std::mutex> lock(cq->mu);
  int i = 0;
  for (; i < n && !cq->wcs.empty(); ++i) {
    out[i] = cq->wcs.front();
    cq->wcs.pop_front();
  }
  if (i > 0) cq->taken += i;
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
// ibv_post_send takes only this many WRs of a list and returns post_error, as
// with a full send queue. ibv_wr_complete takes the whole list or nothing.
size_t post_accept = SIZE_MAX;
int post_error = ENOMEM;
int extended_posts = 0, list_posts = 0;  // calls of either kind
std::vector<ibv_send_wr> sent;  // the WRs that ibv_post_send took
int failed_qps = 0;             // calls that move a QP to the error state
struct ibv_qp_attr { int qp_state; };
inline int ibv_modify_qp(ibv_qp*, ibv_qp_attr* attr, int mask) {
  if (mask == IBV_QP_STATE && attr->qp_state == IBV_QPS_ERR) ++failed_qps;
  return 0;
}
inline int ibv_wr_complete(ibv_qp_ex*) {
  ++extended_posts;
  if (on_post) on_post();
  return post_accept == 0 ? post_error : 0;
}
inline int ibv_post_send(ibv_qp*, ibv_send_wr* wr, ibv_send_wr** bad_wr) {
  ++list_posts;
  if (on_post) on_post();
  for (size_t n = 0; wr; wr = wr->next, ++n) {
    if (n == post_accept) {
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
struct MRArray { void copy_from(MRArray const&) {} };
struct RegMemBlock { void* addr = nullptr; size_t size = 0; MRArray mr_array; };
struct MessageChunk {
  uint64_t offset; size_t size;
  MessageChunk(uint64_t o, size_t s) : offset(o), size(s) {}
};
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
  RDMASendRequest() = default;
  RDMASendRequest(std::shared_ptr<RegMemBlock> local,
                  std::shared_ptr<RemoteMemInfo> remote)
      : local_mem(std::move(local)), remote_mem(std::move(remote)) {}
  uint32_t get_remote_key() const { return 0; }
  uint64_t get_remote_address() const { return 0; }
  size_t get_local_len() const { return 4096; }
};
struct ChannelMetaData { uint32_t qpn = 2; };

struct Compressor {
  static Compressor& get_instance() { static Compressor c; return c; }
  // One compression buffer per process, as in compression.h.
  std::mutex buffer_mu;
  std::unique_lock<std::mutex> lock_compress_buffer() {
    return std::unique_lock<std::mutex>(buffer_mu);
  }
  // Runs when a write starts to fill the buffer.
  std::function<void(RDMASendRequest const&)> on_split;
  // The split step leaves the first segment in the request, the encode step
  // the second one.
  void compress_split_one_batch(std::shared_ptr<RDMASendRequest> const& req) {
    if (on_split) on_split(*req);
    req->local_mem->size = 4096;
  }
  uint32_t compress_encode_one_batch(
      std::shared_ptr<RDMASendRequest> const& req) {
    req->local_mem->size = 1024;
    return 1024;
  }
};

constexpr int kMaxSendWr = 8;  // send queue depth
bool legacy_provider = false;
inline bool uses_legacy_verbs_provider(uint32_t) { return legacy_provider; }
struct RdmaContext { uint32_t get_vendor_id() const { return 0; } };

struct RDMADataChannel {
  struct PendingSignalGroup {
    uint64_t signal_wr_id;
    std::vector<uint64_t> unsignaled_wr_ids;
  };
  std::deque<PendingSignalGroup> pending_groups_;
  std::mutex pending_mu_;
  std::vector<std::shared_ptr<RDMASendRequest>> batch_;
  size_t batch_bytes_ = 0;
  std::mutex batch_mu_, post_mu_, rejected_mu_;
  std::vector<uint64_t> rejected_wr_ids_;
  std::atomic<bool> any_rejected_{false};
  std::vector<uint64_t> partial_wr_ids_;
  std::atomic<bool> drain_due_{false};
  bool drain_failed_qp_ = false;
  uint64_t sq_posted_ = 0, sq_retired_seen_ = 0;
  std::atomic<uint64_t> sq_retired_{0};
  std::shared_ptr<RdmaContext> ctx_ = std::make_shared<RdmaContext>();
  static constexpr size_t kSignalEvery = 64;
  static constexpr size_t kMaxFlushWr = 256;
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

  bool efa = false;
  bool is_efa_transport() const { return efa; }
  int prepare_sge_list(ibv_sge*, std::shared_ptr<RDMASendRequest> const&) {
    return 1;
  }
  void expand_completion(uint64_t cqe_wr_id, std::vector<uint64_t>& acks);
  void expand_failed_completion(uint64_t cqe_wr_id,
                                std::vector<uint64_t>& succeeded);
  bool use_extended_post(size_t count);
  void retire_sq_slots(size_t count);
  int __complete_batch_ex(ibv_qp_ex* qpx, uint64_t last_wr_id,
                          std::vector<uint64_t> unsignaled);
  int __flush_batch_ex(
      std::vector<std::shared_ptr<RDMASendRequest>> const& batch,
      size_t& posted);
  int __flush_batch_legacy(
      std::vector<std::shared_ptr<RDMASendRequest>> const& batch,
      size_t& posted);
  int __post_raw_batch_ex(std::vector<RawSendRequest> const& batch,
                          size_t& posted);
  int __post_raw_batch_legacy(std::vector<RawSendRequest> const& batch,
                              size_t& posted);
  int flush_batch();
  int post_raw_batch(std::vector<RawSendRequest> const& batch, size_t& posted);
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
  bool check_completion(int64_t wr_id);
  bool request_failed(int64_t wr_id) const;
  void drain_failed_request(int64_t wr_id, size_t posted_chunks);
  bool post_compressed_segment(std::shared_ptr<RDMASendRequest> const& req,
                               size_t seg_size, size_t num_chunks,
                               size_t num_channels, size_t posted_before);
  void maybe_push_compressed_meta(int64_t wr_id);
  int64_t compress_write_request_split_first(
      std::shared_ptr<RDMASendRequest> req);
  static constexpr std::chrono::milliseconds kPeerProbeInterval{5};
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
  bool wait_for_peer(PeerProbe& probe);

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
  // test decides what the NIC does with each chunk of a compressed write.
  // on_chunk gets the chunk's index in the write and returns whether the post
  // was accepted.
  std::function<bool(size_t index)> on_chunk;
  size_t chunks_posted = 0;
  std::shared_ptr<RegMemBlock> compress_buffer_ =
      std::make_shared<RegMemBlock>();
  size_t data_channel_count() const { return 1; }
  std::pair<uint32_t, RDMADataChannel*> select_next_channel_round_robin_fast() {
    return {1, channel(1)};
  }
  bool post_single_chunk(std::shared_ptr<RDMASendRequest> const&,
                         MessageChunk const&, size_t, size_t, size_t, int&) {
    if (!on_chunk(chunks_posted)) return false;
    ++chunks_posted;
    return true;
  }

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

// Posts {first, second} as one batch, the second WR signaled. With `dispatch`,
// through the function that picks the path: EFA always uses the ex ones, and
// signals every WR; some providers have only the legacy ones.
int post(int path, RDMADataChannel* ch, uint32_t first, uint32_t second,
         bool dispatch = false) {
  ch->efa = dispatch && path % 2 == 0;
  legacy_provider = !ch->efa;
  size_t posted = 0;
  if (path < 2) {
    auto a = std::make_shared<RDMASendRequest>();
    auto b = std::make_shared<RDMASendRequest>();
    a->wr_id = first;
    b->wr_id = second;
    if (dispatch) {
      ch->batch_ = {a, b};
      return ch->flush_batch();
    }
    return path == 0 ? ch->__flush_batch_ex({a, b}, posted)
                     : ch->__flush_batch_legacy({a, b}, posted);
  }
  RawSendRequest a{}, b{};
  a.wr_id = first;
  b.wr_id = second;
  a.send_type = b.send_type = SendType::Write;
  if (dispatch) return ch->post_raw_batch({a, b}, posted);
  return path == 2 ? ch->__post_raw_batch_ex({a, b}, posted)
                   : ch->__post_raw_batch_legacy({a, b}, posted);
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
      post_accept = taken;
      std::string const what = std::string(names[path]) + ", rejected after " +
                               std::to_string(taken) + " WRs";
      check(post(path, ch, first, second, true) == EINVAL, what + ": post");
      post_error = ENOMEM;
      post_accept = SIZE_MAX;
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
  size_t posted = 0;
  return raw ? ch->post_raw_batch(raws, posted) : ch->flush_batch();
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
  post_accept = 2;
  on_post = [&] {
    if (++posts == 1) return;
    if (drain_error) {
      post_error = drain_error;
      post_accept = 0;
    } else {
      post_accept = SIZE_MAX;
    }
  };
  check(post_list(raw, ch, {a, b, c}) == EINVAL, what + ": post");
  conn.poll_data_channels();
  expect(conn, a, "pending", what + ", A on the wire");
  expect(conn, b, "pending", what + ", B on the wire");
  expect(conn, c, "failed", what + ", C");
  check(failed_qps == (drain_error == EINVAL), what + ": QP state");
  on_post = nullptr;
  post_error = ENOMEM;
  post_accept = SIZE_MAX;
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
  post_accept = 2;
  on_post = [&] { if (sent.size() == 2) post_accept = 0; };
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
  post_error = ENOMEM;
  post_accept = SIZE_MAX;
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
  int posts = 0;
  on_post = [&] {
    if (++posts == 1) {
      post_error = EINVAL;
      post_accept = kDepth;
    } else {
      post_error = ENOMEM;
      post_accept = kDepth - sent.size();
    }
  };
  check(post_list(true, ch, ids) == EINVAL, "full queue: post");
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
  post_error = ENOMEM;
  post_accept = SIZE_MAX;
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
  post_accept = 0;
  uccl_saw_cqe_error = false;
  check(conn.submit_request(ch, req, true) == EINVAL, "submit after a batch");
  check(uccl_saw_cqe_error, "the task's error flag after a rejected batch");
  check(ch->posted.empty(), "a request was posted after a rejected batch");
  g_uccl_batch_post = legacy_provider = false;
  post_error = ENOMEM;
  post_accept = SIZE_MAX;
}

// The peer owes a decompression ACK, so a compressed write waits for its arena
// space or its ACK slot with nothing of its own on the wire. It must give up
// if the peer is dead, and keep waiting if the peer is only slow.
void a_compressed_write_waits_for_the_peer(bool dead, bool slot_taken) {
  std::string const what = std::string(dead ? "dead" : "slow") + " peer, " +
                           (slot_taken ? "ACK slot taken" : "arena full");
  SendConnection conn;
  RDMADataChannel* ch = conn.channel(1);
  uint32_t const bytes = 8192;
  conn.decompress_arena_.size = bytes;
  uint64_t held = 0;
  uint32_t const id = conn.message(1);
  if (slot_taken) {
    SendConnection::PendingCompressed older{};
    older.meta.wr_id = int64_t{id} + kAckRingDepth;
    conn.pending_compressed_.emplace(id % kAckRingDepth, older);
    conn.pending_compressed_count_ = 1;
  } else {
    check(conn.decompress_arena_.try_reserve(bytes, &held), what + ": setup");
  }
  auto req = std::make_shared<RDMASendRequest>();
  req->wr_id = id;
  req->local_mem = std::make_shared<RegMemBlock>();
  req->local_mem->size = bytes;
  req->remote_mem = std::make_shared<RemoteMemInfo>();
  conn.on_chunk = [&](size_t) {
    ch->complete(id, IBV_WC_SUCCESS);
    return true;
  };
  size_t probes = 0;
  auto const deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  conn.on_send_routine = [&] {
    while (probes < ch->posted.size())
      ch->complete(ch->posted[probes++],
                   dead ? IBV_WC_RETRY_EXC_ERR : IBV_WC_SUCCESS);
    conn.poll_data_channels();
    if (!dead && probes == 3) {  // the ACK arrives after all
      if (slot_taken) {
        conn.pending_compressed_.erase(id % kAckRingDepth);
        conn.pending_compressed_count_ = 0;
      } else {
        conn.decompress_arena_.release(held);
      }
      ++probes;
    }
    if (std::chrono::steady_clock::now() < deadline) return;
    std::cerr << "FAIL: " << what << ": the write never returned\n";
    std::exit(1);
  };
  uccl_saw_cqe_error = false;
  int64_t const ret = conn.compress_write_request_split_first(req);
  if (!dead) {
    check(ret == id, what + ": the write was not posted");
    check(!uccl_saw_cqe_error, what + ": spurious cqe_error");
    expect(conn, id, "done", what);
    check(conn.peer_probes_.empty(), what + ": leaked peer probe");
    return;
  }
  check(ret == SendConnection::kPostError, what + ": no error reported");
  check(uccl_saw_cqe_error, what + ": uccl_saw_cqe_error not set");
  check(probes == 1 && conn.chunks_posted == 0, what + ": data was posted");
  check(conn.peer_probes_.empty(), what + ": leaked peer probe");
  if (!slot_taken) conn.decompress_arena_.release(held);
  check(conn.decompress_arena_.try_reserve(bytes, &held),
        what + ": the write keeps its arena space");
}

// The oldest WR ID is waiting for an arena while the next 65535 IDs have
// completed: the tracker window is full, yet the probe still fires using its
// own non-message WR ID and reports the dead peer with uccl_saw_cqe_error.
void a_compressed_write_probes_a_dead_peer_with_a_full_window() {
  constexpr uint32_t kWindow = 65536;
  constexpr uint64_t bytes = 4096;
  SendConnection conn;
  conn.decompress_arena_.size = bytes;
  uint64_t held = 0;
  check(conn.decompress_arena_.try_reserve(bytes, &held), "full-win: reserve");
  RDMADataChannel* ch = conn.channel(1);
  check(conn.reserve_wr_ids(kWindow) == 0, "full-win: first wr_id");
  conn.tracker_->init_packet(0, 1);
  for (uint32_t i = 1; i < kWindow; ++i) {
    conn.tracker_->init_packet(i, 1);
    conn.tracker_->acknowledge(i);
  }
  check(conn.try_reserve_wr_ids(1) < 0, "full-win: tracker window is full");

  auto req = std::make_shared<RDMASendRequest>();
  req->wr_id = 0;
  req->local_mem = std::make_shared<RegMemBlock>();
  req->local_mem->size = bytes;
  req->remote_mem = std::make_shared<RemoteMemInfo>();

  size_t probes = 0;
  auto const deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);
  conn.on_send_routine = [&] {
    while (probes < ch->posted.size()) {
      uint64_t const wid = ch->posted[probes++];
      check(is_peer_probe_wr_id(wid), "full-win: probe has probe wr_id");
      ch->complete(wid, IBV_WC_RETRY_EXC_ERR);
    }
    conn.poll_data_channels();
    if (std::chrono::steady_clock::now() < deadline) return;
    std::cerr << "FAIL: full-win: the write never returned\n";
    std::exit(1);
  };
  uccl_saw_cqe_error = false;
  int64_t const ret = conn.compress_write_request_split_first(req);
  check(ret == SendConnection::kPostError, "full-win: no error reported");
  check(uccl_saw_cqe_error, "full-win: uccl_saw_cqe_error not set");
  check(probes == 1 && conn.chunks_posted == 0, "full-win: probe count");
  check(conn.peer_probes_.empty(), "full-win: leaked peer probe");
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

// The QP takes only the first two WRs of a list, both unsignaled, and the
// second one fails before the rest is posted. No signaled WR follows them yet,
// so they are in no signal group. The first one completed (RC order) and has
// no CQE of its own.
void a_failed_wr_of_a_partly_posted_list() {
  SendConnection conn;
  RDMADataChannel* ch = conn.channel(1);
  uint32_t a = conn.message(1), b = conn.message(1), c = conn.message(1);
  std::vector<std::shared_ptr<RDMASendRequest>> list;
  for (uint32_t id : {a, b, c}) {
    list.push_back(std::make_shared<RDMASendRequest>());
    list.back()->wr_id = id;
  }
  size_t posted = 0;
  post_accept = 2;
  check(ch->__flush_batch_legacy(list, posted) == ENOMEM && posted == 2,
        "partly posted list: the QP took two WRs");
  post_accept = SIZE_MAX;
  ch->complete(b, IBV_WC_RETRY_EXC_ERR);
  conn.poll_data_channels();
  expect(conn, a, "done", "partly posted list, the WR before the failed one");
  expect(conn, b, "failed", "partly posted list, the failed WR");
  expect(conn, c, "pending", "partly posted list, the WR not posted yet");
  // flush_batch() posts the rest later; the QP is in error and flushes it.
  posted = 0;
  check(ch->__flush_batch_legacy({list[2]}, posted) == 0 && posted == 1,
        "partly posted list: the rest posted");
  ch->complete(c, IBV_WC_WR_FLUSH_ERR);
  conn.poll_data_channels();
  expect(conn, c, "failed", "partly posted list, the flushed WR");
  check(ch->partial_wr_ids_.empty() && ch->pending_groups_.empty(),
        "partly posted list: retired WRs are still pending a signal");
}

// With a full send queue, mlx5's ibv_wr_* damages the last posted WR. So the ex
// paths may only run when every WR of the batch has a free slot, and a slot is
// free only once a completion for it was polled.
void a_batch_uses_the_ex_path_only_while_it_fits(bool raw) {
  std::string const what = raw ? "raw batch" : "flushed batch";
  SendConnection conn;
  RDMADataChannel* ch = conn.channel(1);
  legacy_provider = false;
  extended_posts = list_posts = 0;
  std::vector<uint32_t> ids;
  size_t posted = 0;
  std::vector<RawSendRequest> raws;
  auto post_two = [&] {
    posted = 0;
    raws.clear();
    for (int i = 0; i < 2; ++i) {
      ids.push_back(conn.message(1));
      RawSendRequest wr{};
      wr.wr_id = ids.back();
      wr.send_type = SendType::Write;
      raws.push_back(wr);
      auto req = std::make_shared<RDMASendRequest>();
      req->wr_id = ids.back();
      if (!raw) ch->batch_.push_back(req);
    }
    return raw ? ch->post_raw_batch(raws, posted) : ch->flush_batch();
  };
  auto post_rest = [&] {
    return raw ? ch->post_raw_batch(raws, posted) : ch->flush_batch();
  };
  auto finish = [&](size_t index) {
    ch->complete(ids[index], IBV_WC_SUCCESS);
    conn.poll_data_channels();
  };
  for (int i = 0; i < kMaxSendWr / 2; ++i) check(post_two() == 0, what);
  check(extended_posts == kMaxSendWr / 2 && list_posts == 0,
        what + ": the queue has room for all, but the ex path was not used");
  // The queue is full. It takes one WR of the next list, as if the provider had
  // more room than was asked for.
  post_accept = 1;
  check(post_two() == ENOMEM, what + ": a full queue");
  post_accept = 0;
  check(post_rest() == ENOMEM, what + ": a full queue, again");
  post_accept = SIZE_MAX;
  check(extended_posts == kMaxSendWr / 2 && list_posts == 2,
        what + ": the ex path ran on a full queue");
  finish(1);
  finish(3);
  // One WR is left to post, and it follows an unsignaled one.
  check(post_rest() == 0, what + ": the rest");
  check(extended_posts == kMaxSendWr / 2 + 1 && list_posts == 2,
        what + ": the ex path was not used again after completions");
  for (size_t i = 5; i < ids.size(); i += 2) finish(i);
  for (uint32_t id : ids) expect(conn, id, "done", what);
  check(ch->sq_posted_ == ch->sq_retired_ && ch->partial_wr_ids_.empty() &&
            ch->pending_groups_.empty(),
        what + ": " + std::to_string(ch->sq_posted_ - ch->sq_retired_) +
            " WRs still counted in the queue");
  // A failed WR frees its slot and those of the WRs before it; the provider
  // reports each later one on its own.
  check(post_two() == 0 && post_two() == 0, what + ": two more");
  size_t const n = ids.size();
  for (size_t i = n - 3; i < n; ++i)
    ch->complete(ids[i], i == n - 3 ? IBV_WC_RETRY_EXC_ERR : IBV_WC_WR_FLUSH_ERR);
  conn.poll_data_channels();
  expect(conn, ids[n - 4], "done", what + ", before the failed WR");
  expect(conn, ids[n - 1], "failed", what + ", after the failed WR");
  check(ch->sq_posted_ == ch->sq_retired_, what + ": failed WRs still counted");
  // These NICs have no ibv_wr_*.
  legacy_provider = true;
  int const before = extended_posts;
  check(post_two() == 0 && extended_posts == before,
        what + ": the ex path ran on a legacy provider");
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
  auto& pushed = conn.ctrl_channel_->pushed;
  conn.on_chunk = [&](size_t index) {
    if (!early) return true;
    ch->complete(id, int(index) == failed_chunk ? IBV_WC_RETRY_EXC_ERR
                                                : IBV_WC_SUCCESS);
    // The poller is done with the CQE before the post call returns.
    std::thread([&] { conn.poll_data_channels(); }).join();
    return true;
  };
  bool delivered = false;
  conn.on_send_routine = [&] {
    if (!early && !delivered) {
      // The CQEs come after the final count: they push the metadata.
      expect(conn, id, "pending", what + ", before the CQEs");
      check(pushed.empty(), what + ": metadata pushed before the CQEs");
      for (int i = 0; i < 3; ++i)
        ch->complete(id, i == failed_chunk ? IBV_WC_RETRY_EXC_ERR
                                           : IBV_WC_SUCCESS);
      delivered = true;
    }
    conn.poll_data_channels();
  };
  check(conn.compress_write_request_split_first(req) == id, what + ": posted");
  if (failed_chunk >= 0) {
    expect(conn, id, "failed", what);
    check(conn.request_failed(id), what + ": request_failed() is false");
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

// A poller counts the last CQE of a compressed write while the write sets its
// final chunk count. One of the two must complete the write: it holds the
// compression buffer that every connection shares until then. The writes go one
// after another, so a write that kept the buffer would block the next one.
void the_last_cqe_races_the_final_count(bool failed) {
  std::string const what = std::string("last CQE ") +
                           (failed ? "failed" : "succeeded") +
                           ", racing the final count";
  constexpr int kWrites = 100000;
  SendConnection conn;
  RDMADataChannel* ch = conn.channel(1);
  conn.decompress_arena_.size = 8192;
  auto& pushed = conn.ctrl_channel_->pushed;
  auto& buffer_mu = Compressor::get_instance().buffer_mu;
  std::atomic<int> posted{0}, polled{0};
  auto wait_for = [](std::atomic<int>& counter, int value) {
    for (int spins = 0; counter.load() < value; ++spins)
      if (spins > 1000) std::this_thread::yield();
  };
  // The poller takes every CQE, one per chunk.
  std::thread poller([&] {
    for (int i = 1; i <= 3 * kWrites; ++i) {
      wait_for(posted, i);
      conn.poll_data_channels();
      polled.store(i);
    }
  });
  int stuck = 0, stuck_with_buffer = 0, wrong_outcome = 0, buffer_kept = 0;
  int chunks = 0, empty_polls = 0, delay = 0;
  uint32_t id = 0;
  conn.on_chunk = [&](size_t index) {
    bool const last = index == 2;
    ch->complete(id, last && failed ? IBV_WC_RETRY_EXC_ERR : IBV_WC_SUCCESS);
    posted.store(++chunks);
    if (!last) {
      wait_for(polled, chunks);
      return true;
    }
    // The poller has the last CQE but still has to reach the tracker. Give it
    // the head start that makes both sides get there together.
    wait_for(ch->cq.taken, chunks);
    for (std::atomic<int> i{0}; i < delay; ++i) {
    }
    return true;
  };
  conn.on_flush = [&] {
    if (chunks % 3 != 0) return;  // the final count is not set yet
    if (!conn.check_completion(id))
      ++delay;
    else if (delay > 0)
      --delay;
  };
  conn.on_send_routine = [&] {
    wait_for(polled, chunks);
    conn.poll_data_channels();
    if (++empty_polls != 128) return;
    // Every CQE is counted and the write still waits. Set the count again to
    // go on.
    ++stuck;
    // This thread holds the lock, so another one has to try it.
    std::thread([&] {
      if (buffer_mu.try_lock())
        buffer_mu.unlock();
      else
        ++stuck_with_buffer;
    }).join();
    conn.tracker_->update_expected_ack_count(id, 3);
  };
  for (int i = 0; i < kWrites; ++i) {
    id = conn.message(1);
    auto req = std::make_shared<RDMASendRequest>();
    req->wr_id = id;
    req->local_mem = std::make_shared<RegMemBlock>();
    req->local_mem->size = 8192;
    req->remote_mem = std::make_shared<RemoteMemInfo>();
    conn.chunks_posted = 0;
    empty_polls = 0;
    int64_t const ret = conn.compress_write_request_split_first(req);
    if (buffer_mu.try_lock())
      buffer_mu.unlock();
    else
      ++buffer_kept;
    wait_for(polled, chunks);
    if (ret != id || conn.request_failed(id) != failed ||
        pushed.size() != (failed ? 0 : 1) ||
        conn.pending_compressed_.size() != pushed.size())
      ++wrong_outcome;
    // The receiver's ACK frees the slot and the arena space.
    if (!failed) {
      conn.pending_compressed_.clear();
      conn.pending_compressed_count_ = 0;
      conn.decompress_arena_.release(0);
    }
    pushed.clear();
  }
  poller.join();
  std::string const of = " of " + std::to_string(kWrites) + " writes ";
  check(stuck == 0, what + ": " + std::to_string(stuck) + of +
                        "never completed, " +
                        std::to_string(stuck_with_buffer) +
                        " of them with the compression buffer locked");
  check(buffer_kept == 0,
        what + ": " + std::to_string(buffer_kept) + of + "kept the buffer");
  check(wrong_outcome == 0, what + ": " + std::to_string(wrong_outcome) + of +
                                "had a wrong outcome");
}

// Two connections write compressed data at once; they share the one
// compression buffer. On the failing connection one WR stays on the wire after
// the buffer is filled: the last one, which then fails with retry exceeded, or
// (`post_rejected`) the second one, which completes after the post of the third
// one was rejected. The healthy connection must not fill the buffer while that
// WR may still read it, and must go on as soon as it has completed.
void two_connections_one_failed_write(bool post_rejected) {
  using Clock = std::chrono::steady_clock;
  std::string const what = post_rejected
                               ? "two connections, a post rejected"
                               : "two connections, the last WR failed";
  struct Writer {
    SendConnection conn;
    RDMADataChannel* ch = conn.channel(1);
    uint32_t id = conn.message(1);
    std::shared_ptr<RDMASendRequest> req = std::make_shared<RDMASendRequest>();
    int64_t ret = 0;
    Writer() {
      conn.decompress_arena_.size = 8192;
      req->wr_id = id;
      req->local_mem = std::make_shared<RegMemBlock>();
      req->local_mem->size = 8192;
      req->remote_mem = std::make_shared<RemoteMemInfo>();
    }
  } failing, healthy;
  size_t const late_chunk = post_rejected ? 1 : 2;
  std::atomic<bool> late_posted{false}, healthy_split{false},
      healthy_polled{false}, healthy_returned{false};
  failing.conn.on_chunk = [&](size_t index) {
    if (post_rejected && index == 2) return false;  // no CQE for this one
    if (index == late_chunk) {
      late_posted = true;
    } else {
      failing.ch->complete(failing.id, IBV_WC_SUCCESS);
    }
    return true;
  };
  failing.conn.on_send_routine = [&] { failing.conn.poll_data_channels(); };
  healthy.conn.on_chunk = [&](size_t) {
    healthy.ch->complete(healthy.id, IBV_WC_SUCCESS);
    return true;
  };
  healthy.conn.on_send_routine = [&] {
    healthy_polled = true;
    healthy.conn.poll_data_channels();
  };
  Compressor::get_instance().on_split = [&](RDMASendRequest const& req) {
    if (&req == healthy.req.get()) healthy_split = true;
  };

  std::thread failing_thread([&] {
    failing.ret = failing.conn.compress_write_request_split_first(failing.req);
  });
  while (!late_posted) std::this_thread::yield();
  std::thread healthy_thread([&] {
    healthy.ret = healthy.conn.compress_write_request_split_first(healthy.req);
    healthy_returned = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  check(!healthy_split, what + ": the healthy connection filled the buffer " +
                            "while a WR of the other write was on the wire");
  // The NIC is done with the last WR of the failing write.
  failing.ch->complete(failing.id, post_rejected ? IBV_WC_SUCCESS
                                                 : IBV_WC_RETRY_EXC_ERR);
  auto const deadline = Clock::now() + std::chrono::milliseconds(500);
  auto const progressed = [&] { return healthy_polled || healthy_returned; };
  while (!progressed() && Clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  if (!progressed()) {
    // The writers are stuck and cannot be joined.
    std::cerr << "FAIL: " << what << ": the healthy connection did not reach "
              << "its first poll within 500 ms after the failed write's last "
              << "WR completed\n";
    std::_Exit(1);
  }
  healthy_thread.join();
  failing_thread.join();
  Compressor::get_instance().on_split = nullptr;
  failing.conn.poll_data_channels();

  check(healthy.ret == healthy.id, what + ": the healthy write was not posted");
  expect(healthy.conn, healthy.id, "done", what + ", healthy write");
  check(healthy.conn.ctrl_channel_->pushed.size() == 1,
        what + ": healthy write's metadata not pushed once");
  if (post_rejected) {
    check(failing.ret == SendConnection::kPostError,
          what + ": the rejected post was not reported");
  } else {
    check(failing.ret == failing.id, what + ": the failing write's wr_id");
    expect(failing.conn, failing.id, "failed", what + ", failed write");
  }
  check(failing.conn.ctrl_channel_->pushed.empty(),
        what + ": metadata pushed for the failed write");
  check(failing.conn.pending_compressed_.empty() &&
            failing.conn.pending_compressed_count_ == 0,
        what + ": the failed write keeps its ACK slot");
  uint64_t offset = 0;
  check(failing.conn.decompress_arena_.try_reserve(8192, &offset),
        what + ": the failed write keeps its arena space");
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
  two_connections_one_failed_write(false);
  two_connections_one_failed_write(true);
  a_compressed_write(false, -1, "late CQEs");
  a_compressed_write(true, -1, "early CQEs");
  a_compressed_write(true, 1, "early CQEs, one failed");
  for (bool failed : {false, true}) the_last_cqe_races_the_final_count(failed);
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
  for (bool dead : {true, false})
    for (bool slot_taken : {false, true})
      a_compressed_write_waits_for_the_peer(dead, slot_taken);
  a_compressed_write_probes_a_dead_peer_with_a_full_window();
  a_compressed_write(false, 2, "late CQEs, the last one failed");
  a_failed_wr_of_a_partly_posted_list();
  for (bool raw : {true, false})
    a_batch_uses_the_ex_path_only_while_it_fits(raw);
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
                "bool RDMADataChannel::use_extended_post(",
                "void RDMADataChannel::retire_sq_slots(",
                "int RDMADataChannel::__complete_batch_ex(",
                "int RDMADataChannel::__flush_batch_ex(",
                "int RDMADataChannel::__flush_batch_legacy(",
                "int RDMADataChannel::__post_raw_batch_ex(",
                "int RDMADataChannel::__post_raw_batch_legacy(",
                "int RDMADataChannel::__post_wr_list(",
            )
            + definitions(
                "rdma/rdma_connection.cc",
                "static constexpr uint32_t compressed_write_slot(",
                "uint32_t SendConnection::reserve_wr_ids(",
                "int64_t SendConnection::try_reserve_wr_ids(",
                "int64_t SendConnection::submit_request(",
                "void SendConnection::poll_data_channels(",
                "bool SendConnection::check_completion(",
                "bool SendConnection::request_failed(",
                "void SendConnection::drain_failed_request(",
                "bool SendConnection::post_compressed_segment(",
                "void SendConnection::maybe_push_compressed_meta(",
                "void SendConnection::complete_peer_probe(",
                "void SendConnection::cancel_peer_probe(",
                "bool SendConnection::wait_for_peer(",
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
            # Without optimization the threads of the last-CQE race hardly ever
            # overlap.
            command = (
                [compiler, "-std=c++17", "-O2", "-pthread", "-I", str(ROOT / "p2p")]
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
