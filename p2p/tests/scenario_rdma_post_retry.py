"""Check retryable post errors and peer buffer registration lifetimes.

The code under test is cut out of rdma_data_channel.cc and rdma_endpoint.cc and
compiled against stand-ins for the verbs, so that errors can be injected.
"""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

COMMON = r"""
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#define likely(value) (value)
#define unlikely(value) (value)
#define UCCL_LOG(level) std::cerr
static void require(bool value, char const* reason) {
  if (!value) throw std::runtime_error(reason);
}
"""

FLUSH_STUBS = r"""
#include "post_retry.h"
struct RDMASendRequest {
  int wr_id;
  uint32_t len;
  uint32_t get_local_len() const { return len; }
};
using Requests = std::vector<std::shared_ptr<RDMASendRequest>>;
struct RDMADataChannel {
  static constexpr size_t kMaxFlushWr = 256;
  std::mutex post_mu_;
  std::mutex batch_mu_;
  Requests batch_;
  size_t batch_bytes_ = 0;
  std::mutex rejected_mu_;
  std::vector<uint64_t> rejected_wr_ids_;
  std::atomic<bool> any_rejected_{false};
  uint64_t sq_posted_ = 0;
  bool efa = false;
  // The `fail_call`-th post fails with `code` after accepting `accept` requests.
  int code = 0;
  size_t accept = 0;
  int fail_call = 1;
  int calls = 0;
  std::vector<int> posted_ids;
  bool use_extended_post(size_t) const { return efa; }
  int __flush_batch_legacy(Requests const& local, size_t& posted) {
    bool const fail = code && ++calls == fail_call;
    size_t const n = fail ? accept : local.size();
    for (size_t i = 0; i < n; ++i) posted_ids.push_back(local[i]->wr_id);
    posted = n;
    return fail ? code : 0;
  }
  int __flush_batch_ex(Requests const& local, size_t& posted) {
    // The extended verbs accept all of a batch or none of it.
    if (code && ++calls == fail_call) return code;
    for (auto const& req : local) posted_ids.push_back(req->wr_id);
    posted = local.size();
    return 0;
  }
  int drains = 0;
  void drain_unsignaled() { ++drains; }
  int flush_batch();
  void add(int count) {
    for (int i = 0; i < count; ++i) {
      uint32_t const len = 100 + i;
      batch_.push_back(
          std::make_shared<RDMASendRequest>(RDMASendRequest{next_id++, len}));
      batch_bytes_ += len;
    }
  }
  int next_id = 0;
};
"""

FLUSH_SCENARIOS = r"""
static std::vector<int> ids(RDMADataChannel const& ch) {
  std::vector<int> out;
  for (auto const& req : ch.batch_) out.push_back(req->wr_id);
  return out;
}
static size_t bytes(RDMADataChannel const& ch) {
  size_t sum = 0;
  for (auto const& req : ch.batch_) sum += req->len;
  return sum;
}
int main() {
  int cases = 0;
  for (bool efa : {false, true}) {
    for (int code : {ENOMEM, EAGAIN, EINTR}) {
      // Part of a batch is accepted; the rest is kept, in order, and the next
      // flush posts it.
      RDMADataChannel ch;
      ch.efa = efa;
      ch.add(10);
      ch.code = code;
      ch.accept = 4;
      require(ch.flush_batch() == code, "the error is returned");
      size_t const kept = efa ? 10 : 6;
      require(ch.batch_.size() == kept, "unposted requests are kept");
      require(ch.batch_.front()->wr_id == (efa ? 0 : 4), "kept from the first");
      require(ch.batch_bytes_ == bytes(ch), "byte count follows the batch");
      require(ch.flush_batch() == 0, "the retry succeeds");
      require(ch.batch_.empty() && ch.batch_bytes_ == 0, "batch is drained");
      require(ch.posted_ids.size() == 10, "every request is posted");
      for (int i = 0; i < 10; ++i)
        require(ch.posted_ids[i] == i, "requests are posted once, in order");
      require(!ch.any_rejected_ && ch.rejected_wr_ids_.empty(), "none failed");
      require(ch.sq_posted_ == 10, "each posted WR counts once");
      require(ch.drains == 0, "the retry signals what was accepted");
      ++cases;
    }
    // A later piece of a large backlog fails: the pieces before it are
    // posted, it and everything after it stay.
    for (int code : {ENOMEM, EAGAIN, EINTR}) {
      RDMADataChannel ch;
      ch.efa = efa;
      ch.add(300);
      ch.code = code;
      ch.fail_call = 2;
      ch.accept = 10;
      require(ch.flush_batch() == code, "the error is returned");
      size_t const kept = efa ? 44 : 34;
      require(ch.batch_.size() == kept, "the failed piece is kept");
      require(ch.batch_.front()->wr_id == (efa ? 256 : 266), "kept from the gap");
      require(ch.batch_.back()->wr_id == 299, "kept up to the end");
      require(ch.batch_bytes_ == bytes(ch), "byte count follows the batch");
      require(ch.posted_ids.size() == (efa ? 256u : 266u), "earlier pieces");
      require(ch.flush_batch() == 0, "the retry succeeds");
      require(ch.posted_ids.size() == 300, "every request is posted");
      for (int i = 0; i < 300; ++i)
        require(ch.posted_ids[i] == i, "requests are posted once, in order");
      ++cases;
    }
    // Other errors are not retried.
    RDMADataChannel ch;
    ch.efa = efa;
    ch.add(5);
    ch.code = EINVAL;
    ch.accept = 2;
    require(ch.flush_batch() == EINVAL, "the error is returned");
    require(ch.batch_.empty() && ch.batch_bytes_ == 0, "not retried");
    // They fail their messages instead: all that the QP did not take.
    std::vector<uint64_t> const want =
        efa ? std::vector<uint64_t>{0, 1, 2, 3, 4} : std::vector<uint64_t>{2, 3, 4};
    require(ch.any_rejected_ && ch.rejected_wr_ids_ == want, "rejected");
    require(ch.sq_posted_ == ch.posted_ids.size(), "only taken WRs count");
    // No later WR of the batch will signal the ones the QP took.
    require(ch.drains == 1, "taken WRs are drained");
    ++cases;
  }
  require(is_retryable_post_error(ENOMEM) && is_retryable_post_error(EAGAIN) &&
              is_retryable_post_error(EINTR) && !is_retryable_post_error(0) &&
              !is_retryable_post_error(EINVAL),
          "predicate");
  std::cout << "flush_batch cases passed: " << cases << std::endl;
  return 0;
}
"""

REG_STUBS = r"""
#include <shared_mutex>
struct ibv_mr {
  int id;
};
enum class MemoryType { GPU };
constexpr uint32_t kNICContextNumber = 4;
static size_t const kDecompressMaxBytes = 2 * 4096;
struct RdmaContext {
  int id;
  bool fail = false;
  struct ibv_mr* reg_mem(void*, size_t) const {
    if (fail) return nullptr;
    return new ibv_mr{id};
  }
  static std::vector<int> deregistered;
  static void dereg_mem(struct ibv_mr* mr) {
    deregistered.push_back(mr->id);
    delete mr;
  }
};
std::vector<int> RdmaContext::deregistered;
struct RegMemBlock {
  RegMemBlock() = default;
  RegMemBlock(void* ptr, size_t length, MemoryType) : addr(ptr), size(length) {}
  void* addr = nullptr;
  size_t size = 0;
  std::array<ibv_mr*, kNICContextNumber> mrs{};
  void set_mr_by_context_id(uint32_t id, ibv_mr* mr) { mrs[id] = mr; }
  ibv_mr* get_mr_by_context_id(uint32_t id) const { return mrs[id]; }
};
struct Allocator {
  bool full = false;
  std::shared_ptr<RegMemBlock> allocate(size_t size, MemoryType) {
    if (full) throw std::runtime_error("Failed to allocate memory");
    auto block = std::make_shared<RegMemBlock>();
    block->addr = block.get();
    block->size = size;
    return block;
  }
};
struct Compressor {
  std::shared_ptr<RegMemBlock> first = std::make_shared<RegMemBlock>();
  static Compressor& get_instance() {
    static Compressor instance;
    return instance;
  }
  std::shared_ptr<RegMemBlock> get_compress_buffer() const { return first; }
  std::shared_ptr<RegMemBlock> get_decompress_buffer() const { return first; }
};
#define GPU_RT_CHECK(call) (call)
static int gpuSetDevice(int) { return 0; }
namespace uccl { int get_dev_idx(void*) { return 0; } }
struct RDMAEndpoint {
  int gpu_index_ = 0;
  std::vector<std::shared_ptr<RdmaContext>> contexts_;
  std::unique_ptr<Allocator> allocator_ = std::make_unique<Allocator>();
  bool reg_mem(std::shared_ptr<RegMemBlock> reg_block);
  static bool dereg_mem(std::shared_ptr<RegMemBlock> reg_block);
  std::shared_ptr<RegMemBlock> compress_buffer_;
  void init_compressor();
  std::shared_ptr<RegMemBlock> new_decompress_buffer();
  struct PendingPeer { int setup_fd; };
  std::shared_mutex accepted_meta_mutex_;
  std::unordered_map<uint64_t, PendingPeer> accepted_meta_;
  std::unordered_map<uint64_t, std::shared_ptr<RegMemBlock>> buffers;
  void remove_peer(uint64_t peer_id) { buffers.erase(peer_id); }
  void discard_incomplete_peers(int fd);
};
"""

REG_SCENARIOS = r"""
static std::vector<std::shared_ptr<RdmaContext>> make(
    std::vector<int> const& ids, int failing) {
  std::vector<std::shared_ptr<RdmaContext>> contexts;
  std::unordered_map<int, std::shared_ptr<RdmaContext>> by_id;
  for (int id : ids) {
    auto& slot = by_id[id];
    if (!slot) {
      slot = std::make_shared<RdmaContext>();
      slot->id = id;
      slot->fail = id == failing;
    }
    contexts.push_back(slot);  // contexts of one NIC are shared
  }
  return contexts;
}
int main() {
  auto storage = Compressor::get_instance().first;
  storage->addr = storage.get();
  storage->size = 4096;
  {
    RDMAEndpoint left, right;
    left.contexts_ = make({1, 1}, -1);
    right.contexts_ = make({2, 2}, -1);
    left.init_compressor();
    right.init_compressor();
    require(left.compress_buffer_->mrs[0]->id == 1 &&
            right.compress_buffer_->mrs[0]->id == 2 && !storage->mrs[0],
            "each endpoint owns the registrations for its own contexts");
  }
  require(RdmaContext::deregistered.size() == 2, "send registrations released");
  RdmaContext::deregistered.clear();
  RDMAEndpoint owner;
  owner.contexts_ = make({4}, -1);
  auto first = owner.new_decompress_buffer();
  require(first->addr == storage->addr && !storage->mrs[0],
          "the first peer borrows storage with its own registration");
  int cases = 0;
  {
    RDMAEndpoint ep;
    ep.contexts_ = make({1, 1, 2, 3}, -1);
    auto extra = ep.new_decompress_buffer();
    require(extra && extra->addr != first->addr, "distinct live buffers");
    require(!ep.new_decompress_buffer(), "limit reached");
    // One control socket can close with a mix of ready and partial peers.
    owner.accepted_meta_ = {{1, {7}}, {2, {-1}}, {3, {8}}, {4, {7}}};
    owner.buffers.emplace(1, std::move(first));
    owner.discard_incomplete_peers(7);
    if (owner.accepted_meta_.size() != 2 || !owner.accepted_meta_.count(2) ||
        !owner.accepted_meta_.count(3)) {
      throw std::runtime_error("close must drop only that socket's incomplete peers");
    }
    first = owner.new_decompress_buffer();
    require(first && first->addr == storage->addr, "first slot reclaimed");
    auto held = extra;
    extra.reset();
    require(RdmaContext::deregistered == std::vector<int>{4}, "extra still held");
    held.reset();
    auto got = RdmaContext::deregistered;
    std::sort(got.begin(), got.end());
    require(got == std::vector<int>{1, 2, 3, 4},
            "release each owned registration once");
    ++cases;
  }
  struct Case {
    std::vector<int> ids;
    int failing;
    std::vector<int> expected;  // MRs registered before the failure
  };
  for (Case const& c : {Case{{1, 2}, 2, {1}}, Case{{1, 1, 2}, 2, {1}},
                        Case{{1, 2, 3}, 3, {1, 2}},
                        Case{{1, 2, 2, 3}, 3, {1, 2}}, Case{{1, 2}, 1, {}}}) {
    RdmaContext::deregistered.clear();
    RDMAEndpoint ep;
    ep.contexts_ = make(c.ids, c.failing);
    require(!ep.new_decompress_buffer(),
            "a peer whose buffer is not registered gets none");
    auto got = RdmaContext::deregistered;
    require(got.size() == c.expected.size(),
            "each registered MR is deregistered once");
    for (int id : c.expected) {
      bool found = false;
      for (int g : got) found = found || g == id;
      require(found, "the MR of an earlier context is deregistered");
    }
    ++cases;
  }
  owner.allocator_->full = true;
  require(!owner.new_decompress_buffer(),
          "a peer whose buffer is not allocated gets none");
  owner.allocator_->full = false;
  require(owner.new_decompress_buffer() != nullptr,
          "a failed peer returned the extra slot");
  std::cout << "registration cases passed: " << cases << std::endl;
  return 0;
}
"""


def build_and_run(directory, name, program, include):
    executable = Path(directory) / name
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O1",
            "-g",
            "-fsanitize=address,undefined",
            "-I",
            str(include),
            "-x",
            "c++",
            "-",
            "-o",
            str(executable),
        ],
        input=program,
        text=True,
        check=True,
        timeout=120,
    )
    subprocess.run([str(executable)], check=True, timeout=60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    rdma = Path(__file__).resolve().parents[1] / "rdma"
    parser.add_argument("--rdma-dir", type=Path, default=rdma)
    args = parser.parse_args()

    def cut(text, first, last):
        return text[text.index(first) : text.index(last)]

    channel = (args.rdma_dir / "rdma_data_channel.cc").read_text()
    flush = cut(
        channel,
        "int RDMADataChannel::flush_batch() {",
        "int RDMADataChannel::post_raw_batch(",
    )
    endpoint = (args.rdma_dir / "rdma_endpoint.cc").read_text()
    decompress = cut(
        endpoint,
        "static std::shared_ptr<RegMemBlock> own_peer_mrs(",
        "// ── Accessors",
    )
    registration = cut(
        endpoint,
        "bool RDMAEndpoint::reg_mem(",
        "void RDMAEndpoint::prepare_compress_ctx(",
    )
    discard = cut(
        endpoint,
        "void RDMAEndpoint::discard_incomplete_peers(",
        "// ── One-sided transfer and completion",
    )
    with tempfile.TemporaryDirectory() as directory:
        build_and_run(
            directory,
            "flush-batch",
            COMMON + FLUSH_STUBS + flush + FLUSH_SCENARIOS,
            args.rdma_dir,
        )
        build_and_run(
            directory,
            "reg-rollback",
            COMMON + REG_STUBS + decompress + registration + discard + REG_SCENARIOS,
            args.rdma_dir,
        )


if __name__ == "__main__":
    main()
