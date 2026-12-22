"""Posting behaviour of the blocking vector paths.

They must hold every registration until they return, because a dereg() from
another thread can arrive while later iovs are still to be posted, and they
must stop posting once a completion has failed. This compiles readv, writev
and run_raw_one_sided_pipeline from engine.cc with CPU transport doubles.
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
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

#define likely(x) (x)
#define unlikely(x) (x)
#define UCCL_DCHECK(value) assert(value)
#define UCCL_LOG(...) std::cerr
enum class SendType { Write, Read };
struct FifoItem {};
struct MRArray {};
struct P2PMhandle { MRArray mr_array; bool compress_only = false;
  void* registered_addr = nullptr; size_t registered_len = 0;
  int compress_ctx = 0; };
struct MR { P2PMhandle* mhandle_; };
struct Conn { struct { uint64_t peer_id = 1; } uccl_conn_id_; };
struct UcclRequest { int64_t engine_idx = 0; bool failed = false; };

size_t posted = 0;
bool fail_completions = false;
// The registration every iov uses; dereg() drops the registry's reference.
std::shared_ptr<MR> registry;
bool released = false;
size_t posted_after_release = 0;
bool dereg_on_first_post = false;
void on_post(size_t count) {
  posted += count;
  if (released) posted_after_release += count;
  if (dereg_on_first_post) registry.reset();
}

struct SendConnection {
  struct OneSidedBatchOp { void* local_addr; size_t size;
    MRArray const* local_mr_array; FifoItem const* slot_item; };
  struct RawBatchWait { int64_t wr_id = -1; size_t iov_count = 0; };
  bool raw = false;
  bool can_use_raw_one_sided_batch(SendType, size_t) { return raw; }
  bool will_compress_write(SendType, size_t, int) { return false; }
  bool post_write_or_read_batch(SendType, OneSidedBatchOp const*, size_t count,
      int64_t* ids, RawBatchWait* waits, size_t* num_waits) {
    on_post(count);
    for (size_t i = 0; i < count; ++i) { ids[i] = i; waits[i] = {ids[i], 1}; }
    *num_waits = count;
    return true;
  }
};
struct Transport { SendConnection* group; };

thread_local bool inside_python = false;
inline void check_python_signals() {}
bool g_uccl_batch_post = false;
inline SendConnection* uccl_resolve_send_group(Transport* t, uint64_t) { return t->group; }
inline bool raw_one_sided_batch_eligible(std::vector<size_t> const&, size_t) { return true; }
inline size_t max_iov_bytes(std::vector<size_t> const&, size_t) { return 4096; }
inline bool remote_extents_fit(std::vector<size_t> const&, std::vector<FifoItem> const&, size_t) { return true; }
inline int post_one() { on_post(1); return 0; }
#define uccl_write_async_on_group(...) post_one()
#define uccl_read_async_on_group(...) post_one()
#define uccl_write_async(...) post_one()
#define uccl_read_async(...) post_one()
inline bool is_retryable_post_failure(int) { return false; }
inline bool is_terminal_post_failure(int) { return false; }
inline bool is_cxi_transport() { return false; }
inline void uccl_drive_send(Transport*) {}
inline void uccl_drive_recv(Transport*) {}
inline void uccl_flush_send(Transport*) {}
template <typename... Args> void uccl_flush_send_group(Args&&...) {}
template <typename... Args> void uccl_drive_send_group(Args&&...) {}
inline bool uccl_check_wr_fast(SendConnection*, int64_t) { return true; }
inline bool uccl_wr_failed(SendConnection*, int64_t) { return fail_completions; }
inline bool uccl_check_ureq_once(Transport*, UcclRequest* r) {
  r->failed = fail_completions;
  return true;
}

struct Endpoint {
  static constexpr size_t kMaxInflightOps = 256;
  static size_t max_one_sided_inflight_ops() { return 8; }
  Conn conn;
  P2PMhandle handle;
  Transport* ep_;
  Conn* get_conn(uint64_t) { return &conn; }
  P2PMhandle* get_mhandle(uint64_t) { return registry ? registry->mhandle_ : nullptr; }
  std::shared_ptr<MR> pin_mr(uint64_t) { return registry; }
  void register_mr() {
    registry.reset();  // runs the old deleter before the flag is cleared
    released = false;
    registry = std::shared_ptr<MR>(new MR{&handle},
        [](MR* mr) { released = true; delete mr; });
  }
#define VECTOR_ARGS uint64_t, std::vector<uint64_t> const&, \
    std::vector<void*> const&, std::vector<size_t> const&, \
    std::vector<FifoItem> const&, size_t
  bool readv(VECTOR_ARGS);
  bool writev(VECTOR_ARGS);
  bool run_raw_one_sided_pipeline(SendConnection*, SendType,
      std::vector<P2PMhandle*> const&, std::vector<void*> const&,
      std::vector<size_t> const&, std::vector<FifoItem> const&, size_t);
};
"""

CHECKS = r"""
int main() {
  constexpr size_t kIovs = 24, kWindow = 8;
  char buffer[1] = {};
  std::vector<uint64_t> mrs(kIovs, 1);
  std::vector<void*> addrs(kIovs, buffer);
  std::vector<size_t> sizes(kIovs, 1);
  std::vector<FifoItem> slots(kIovs);
  int failures = 0;
  // raw pipeline, per-iov with a send group (writev/readv fast path), and
  // per-iov without one.
  for (int path = 0; path < 3; ++path) {
    for (bool write : {true, false}) {
      for (int scenario = 0; scenario < 3; ++scenario) {
        bool const fail = scenario == 1, dereg = scenario == 2;
        SendConnection group;
        group.raw = path == 0;
        Transport transport{path == 2 ? nullptr : &group};
        Endpoint endpoint;
        endpoint.ep_ = &transport;
        endpoint.register_mr();
        posted = posted_after_release = 0;
        fail_completions = fail;
        dereg_on_first_post = dereg;
        bool ok = write ? endpoint.writev(1, mrs, addrs, sizes, slots, kIovs)
                        : endpoint.readv(1, mrs, addrs, sizes, slots, kIovs);
        size_t const want = fail ? kWindow : kIovs;
        // A deregistration mid-transfer takes effect only after return.
        bool const held = !dereg || (released && posted_after_release == 0);
        if (ok == fail || posted != want || !held) {
          std::cerr << "path " << path << (write ? " writev" : " readv")
                    << " scenario " << scenario << ": returned " << ok
                    << ", posted " << posted << ", want " << want
                    << ", posted after release " << posted_after_release << '\n';
          ++failures;
        }
      }
    }
  }
  return failures ? 1 : 0;
}
"""


class BlockingVectorPostTests(unittest.TestCase):
    def test_registrations_held_and_failures_stop_posting(self):
        compiler = os.environ.get("CXX", "c++")
        if not shutil.which(compiler):
            raise RuntimeError(f"C++ compiler unavailable: {compiler}")
        engine = (ROOT / "p2p/engine.cc").read_text()

        def definition(signature):
            start = engine.index(signature)
            return engine[start : engine.index("\n}\n", start) + 3]

        source = (
            STUBS
            + definition("bool Endpoint::readv(")
            + definition("bool Endpoint::run_raw_one_sided_pipeline(")
            + definition("bool Endpoint::writev(")
            + CHECKS
        )
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "post-after-failure"
            command = (
                [compiler, "-std=c++17", "-pthread"]
                + shlex.split(os.environ.get("CXXFLAGS", ""))
                + ["-x", "c++", "-", "-o", str(executable)]
                + shlex.split(os.environ.get("LDFLAGS", ""))
            )
            result = subprocess.run(
                command, input=source, text=True, capture_output=True, timeout=60
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run(
                [str(executable)], text=True, capture_output=True, timeout=60
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
