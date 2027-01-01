"""Verify memory registrations stay pinned across scalar transfers and advertise.

This compiles TransferStatus from p2p/engine.h and the production MR lifetime,
scalar read/write, direct async read/write, advertise and poll_async paths from
p2p/engine.cc with CPU transport doubles.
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
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#define likely(x) (x)
#define unlikely(x) (x)
struct NullStream {
  template <typename T>
  NullStream& operator<<(T const&) {
    return *this;
  }
};
#define UCCL_DCHECK(value) (assert(value), NullStream())
#define UCCL_LOG(...) NullStream()

struct FifoItem {
  uint64_t addr = 0;
  size_t size = 0;
};
struct CompressCtx {
  void reset() {}
};
struct P2PMhandle {
  uint64_t id = 0;
  bool compress_only = false;
  CompressCtx compress_ctx;
};
struct MR {
  uint64_t mr_id_;
  P2PMhandle* mhandle_;
};
struct Conn {
  struct {
    uint64_t peer_id = 1;
  } uccl_conn_id_;
};
struct UcclRequest {
  uint64_t token = 0;
  bool failed = false;
};
struct SendConnection {
  static constexpr int kPostError = -2;
};
struct Transport {
  SendConnection* group = nullptr;
};
struct UnifiedTask {
  struct TransferStatus* status_ptr = nullptr;
};

namespace uccl::device {
struct Backend {
  static constexpr bool staged_network = false;
};
}  // namespace uccl::device

struct Staging {
  bool read(uint64_t, void*, size_t, FifoItem const&) { return false; }
  bool write(uint64_t, void*, size_t, FifoItem const&) { return false; }
  bool advertise(uint64_t, void*, size_t, char*) { return false; }
};

struct Sleeper {
  void maybe_wake_proxy_thread() {}
};

struct jring_t {};
inline int jring_mp_enqueue_bulk(jring_t*, void const*, unsigned, unsigned*) {
  return 1;
}

thread_local bool inside_python = false;
inline void check_python_signals() {}
inline bool remote_extent_fits(size_t size, FifoItem const& item) {
  return size <= item.size;
}
inline bool is_retryable_post_failure(int rc) { return rc == -1; }
inline bool is_terminal_post_failure(int rc) {
  return rc == SendConnection::kPostError;
}

struct Endpoint;
Endpoint* g_ep = nullptr;
std::unordered_map<P2PMhandle const*, bool> g_live_handles;
int g_dereg_calls = 0;
int g_post_calls = 0;
int g_poll_calls = 0;
int g_advertise_calls = 0;
bool g_retry_first_post = false;
bool g_fail_post = false;
bool g_dereg_on_first_post = false;
bool g_dereg_on_first_poll = false;
bool g_dereg_on_first_advertise = false;
int g_polls_before_done = 1;
bool g_fail_completion = false;
bool g_saw_freed_handle = false;
uint64_t g_active_mr_id = 0;

void uccl_deregmr(Transport*, P2PMhandle* mh) {
  ++g_dereg_calls;
  g_live_handles.erase(mh);
}

inline SendConnection* uccl_resolve_send_group(Transport* t, uint64_t) {
  return t ? t->group : nullptr;
}

inline void uccl_drive_recv(Transport*) {}
"""

ENDPOINT_DECL = r"""
enum class TaskType { WRITE_NET, READ_NET };

struct Endpoint {
  static constexpr size_t kDirectAsyncNetThreshold = 256 * 1024;
  Transport* ep_ = nullptr;
  Staging staging_;
  jring_t* send_unified_task_ring_ = nullptr;
  jring_t* recv_unified_task_ring_ = nullptr;
  Sleeper send_proxy_adaptive_sleeper_;
  Sleeper recv_proxy_adaptive_sleeper_;
  mutable std::shared_mutex mr_mu_;
  std::unordered_map<uint64_t, std::shared_ptr<MR>> mr_id_to_mr_;
  std::shared_ptr<Conn> conn_ = std::make_shared<Conn>();

  std::shared_ptr<Conn> get_conn(uint64_t) const { return conn_; }
  std::shared_ptr<MR> make_mr(uint64_t id, P2PMhandle* handle);
  bool dereg(uint64_t mr_id);
  MR* get_mr(uint64_t mr_id) const;
  std::shared_ptr<MR> pin_mr(uint64_t mr_id) const;
  P2PMhandle* get_mhandle(uint64_t mr_id) const;

  std::shared_ptr<UnifiedTask> create_net_task(uint64_t, uint64_t, TaskType,
                                               void*, size_t, FifoItem const&) {
    return std::make_shared<UnifiedTask>();
  }

  uint64_t add_mr(uint64_t id, bool compress_only = false) {
    auto* mh = new P2PMhandle{id, compress_only, {}};
    g_live_handles[mh] = true;
    std::unique_lock<std::shared_mutex> lock(mr_mu_);
    mr_id_to_mr_[id] = make_mr(id, mh);
    return id;
  }

  bool read(uint64_t conn_id, uint64_t mr_id, void* dst, size_t size,
            FifoItem const& slot_item);
  bool read_async(uint64_t conn_id, uint64_t mr_id, void* dst, size_t size,
                  FifoItem const& slot_item, uint64_t* transfer_id);
  bool write(uint64_t conn_id, uint64_t mr_id, void* src, size_t size,
             FifoItem const& slot_item);
  bool write_async(uint64_t conn_id, uint64_t mr_id, void* src, size_t size,
                   FifoItem const& slot_item, uint64_t* transfer_id);
  bool advertise(uint64_t mr_id, void* addr, size_t len, char* out_buf);
  bool advertisev(std::vector<uint64_t> mr_id_v, std::vector<void*> addr_v,
                  std::vector<size_t> len_v, std::vector<char*> out_buf_v,
                  size_t num_iovs);
  bool poll_async(uint64_t transfer_id, bool* is_done,
                  bool keep_cqe_error = false);
};

inline void check_handle_live(P2PMhandle const* mh) {
  if (g_live_handles.find(mh) == g_live_handles.end()) {
    g_saw_freed_handle = true;
    return;
  }
  // Dereference under ASan so a freed P2PMhandle also traps immediately.
  volatile uint64_t seen = mh->id;
  (void)seen;
}

inline int post_impl(P2PMhandle* mh, UcclRequest* ureq) {
  ++g_post_calls;
  check_handle_live(mh);
  ureq->token = reinterpret_cast<uint64_t>(mh);
  if (g_post_calls == 1 && g_dereg_on_first_post) {
    assert(g_ep->dereg(g_active_mr_id));
  }
  if (g_post_calls == 1 && g_retry_first_post) {
    return -1;
  }
  if (g_fail_post) {
    return SendConnection::kPostError;
  }
  return 0;
}

inline int uccl_read_async(Transport*, Conn*, P2PMhandle* mh, void*, size_t,
                           FifoItem const&, UcclRequest* ureq) {
  return post_impl(mh, ureq);
}

inline int uccl_write_async(Transport*, Conn*, P2PMhandle* mh, void*, size_t,
                            FifoItem const&, UcclRequest* ureq) {
  return post_impl(mh, ureq);
}

inline int uccl_write_async_on_group(SendConnection*, Conn*, P2PMhandle* mh,
                                     void*, size_t, FifoItem const&,
                                     UcclRequest* ureq) {
  return post_impl(mh, ureq);
}

inline bool uccl_poll_ureq_once(Transport*, UcclRequest* ureq) {
  ++g_poll_calls;
  auto const* mh = reinterpret_cast<P2PMhandle const*>(ureq->token);
  check_handle_live(mh);
  if (g_poll_calls == 1 && g_dereg_on_first_poll) {
    assert(g_ep->dereg(g_active_mr_id));
  }
  if (g_poll_calls < g_polls_before_done) {
    return false;
  }
  ureq->failed = g_fail_completion;
  return true;
}

inline int prepare_fifo_metadata(Transport*, P2PMhandle* mh, void const*,
                                 size_t, char*) {
  ++g_advertise_calls;
  check_handle_live(mh);
  if (g_advertise_calls == 1 && g_dereg_on_first_advertise) {
    assert(g_ep->dereg(g_active_mr_id));
  }
  check_handle_live(mh);
  return 0;
}
"""

CHECKS = r"""
void reset_scenario(uint64_t mr_id) {
  g_dereg_calls = 0;
  g_post_calls = 0;
  g_poll_calls = 0;
  g_advertise_calls = 0;
  g_retry_first_post = false;
  g_fail_post = false;
  g_dereg_on_first_post = false;
  g_dereg_on_first_poll = false;
  g_dereg_on_first_advertise = false;
  g_polls_before_done = 1;
  g_fail_completion = false;
  g_saw_freed_handle = false;
  g_active_mr_id = mr_id;
}

int main() {
  SendConnection group;
  char buf[64] = {};
  FifoItem slot{0x1000, sizeof(buf)};

  // 1. Blocking scalar read() and write() (with and without a send group):
  // dereg() during retry and during in-flight polling must defer release until
  // the transfer returns.
  for (int path = 0; path < 3; ++path) {
    for (bool dereg_on_post : {true, false}) {
      Transport transport{path == 1 ? &group : nullptr};
      Endpoint ep;
      ep.ep_ = &transport;
      g_ep = &ep;
      uint64_t const mr_id = ep.add_mr(10);
      reset_scenario(mr_id);
      g_retry_first_post = dereg_on_post;
      g_dereg_on_first_post = dereg_on_post;
      g_dereg_on_first_poll = !dereg_on_post;
      g_polls_before_done = 2;

      bool ok = (path == 0) ? ep.read(1, mr_id, buf, sizeof(buf), slot)
                            : ep.write(1, mr_id, buf, sizeof(buf), slot);
      if (!ok || g_saw_freed_handle || g_dereg_calls != 1) {
        std::cerr << "blocking path " << path
                  << " dereg_on_post=" << dereg_on_post
                  << ": ok=" << ok << " freed=" << g_saw_freed_handle
                  << " deregs=" << g_dereg_calls << '\n';
        return 1;
      }
    }
  }

  // 2. Direct async read_async() and write_async() (size <= threshold):
  // dereg() after submission must keep the MR alive until poll_async() sees
  // completion.
  for (bool is_write : {false, true}) {
    Transport transport{&group};
    Endpoint ep;
    ep.ep_ = &transport;
    g_ep = &ep;
    uint64_t const mr_id = ep.add_mr(20);
    reset_scenario(mr_id);
    g_polls_before_done = 2;

    uint64_t xfer_id = 0;
    bool ok = is_write
                  ? ep.write_async(1, mr_id, buf, sizeof(buf), slot, &xfer_id)
                  : ep.read_async(1, mr_id, buf, sizeof(buf), slot, &xfer_id);
    if (!ok || xfer_id == 0) {
      std::cerr << "direct async submit failed\n";
      return 2;
    }
    assert(ep.dereg(mr_id));
    if (g_dereg_calls != 0) {
      std::cerr << "direct async MR deregistered while transfer in flight\n";
      return 3;
    }

    bool done = false;
    assert(ep.poll_async(xfer_id, &done) && !done);
    if (g_saw_freed_handle || g_dereg_calls != 0) {
      std::cerr << "direct async MR deregistered before completion poll\n";
      return 4;
    }

    assert(ep.poll_async(xfer_id, &done) && done);
    if (g_saw_freed_handle || g_dereg_calls != 1) {
      std::cerr << "direct async MR not released on completion\n";
      return 5;
    }
  }

  // 3. Direct async CQE error with keep_cqe_error=true:
  // TransferStatus stays alive for later polls, but the finished transfer must
  // still release its pinned MR once completion is observed.
  {
    Transport transport{&group};
    Endpoint ep;
    ep.ep_ = &transport;
    g_ep = &ep;
    uint64_t const mr_id = ep.add_mr(30);
    reset_scenario(mr_id);
    g_polls_before_done = 2;
    g_fail_completion = true;

    uint64_t xfer_id = 0;
    assert(ep.write_async(1, mr_id, buf, sizeof(buf), slot, &xfer_id));
    assert(ep.dereg(mr_id));
    assert(g_dereg_calls == 0);

    bool done = false;
    assert(ep.poll_async(xfer_id, &done, /*keep_cqe_error=*/true) && !done);
    assert(g_dereg_calls == 0);

    // Completion arrives with a CQE error: keep_cqe_error reports not-done,
    // keeps TransferStatus alive, and releases the pinned MR.
    assert(!ep.poll_async(xfer_id, &done, /*keep_cqe_error=*/true) && !done);
    if (g_saw_freed_handle || g_dereg_calls != 1) {
      std::cerr << "kept CQE-error status did not release pinned MR\n";
      return 6;
    }
    // Final poll without keep_cqe_error deletes TransferStatus cleanly.
    assert(!ep.poll_async(xfer_id, &done, /*keep_cqe_error=*/false) && done);
    assert(g_dereg_calls == 1);
  }

  // 4. Direct async terminal post failure after mid-retry dereg() releases MR.
  {
    Transport transport{&group};
    Endpoint ep;
    ep.ep_ = &transport;
    g_ep = &ep;
    uint64_t const mr_id = ep.add_mr(40);
    reset_scenario(mr_id);
    g_retry_first_post = true;
    g_dereg_on_first_post = true;
    g_fail_post = true;

    uint64_t xfer_id = 1;
    assert(!ep.read_async(1, mr_id, buf, sizeof(buf), slot, &xfer_id));
    if (xfer_id != 0 || g_saw_freed_handle || g_dereg_calls != 1) {
      std::cerr << "failed direct async post mishandled MR lifetime\n";
      return 7;
    }
  }

  // 5. advertise() and advertisev() keep every MR pinned through metadata
  // serialization even if dereg() runs concurrently.
  {
    Transport transport{&group};
    Endpoint ep;
    ep.ep_ = &transport;
    g_ep = &ep;
    uint64_t const mr_id = ep.add_mr(50);
    reset_scenario(mr_id);
    g_dereg_on_first_advertise = true;
    char out[64] = {};
    assert(ep.advertise(mr_id, buf, sizeof(buf), out));
    if (g_saw_freed_handle || g_dereg_calls != 1) {
      std::cerr << "advertise() did not pin MR across prepare_fifo_metadata\n";
      return 8;
    }
  }
  {
    Transport transport{&group};
    Endpoint ep;
    ep.ep_ = &transport;
    g_ep = &ep;
    uint64_t const mr_id = ep.add_mr(60);
    reset_scenario(mr_id);
    g_dereg_on_first_advertise = true;
    char out0[64] = {}, out1[64] = {};
    assert(ep.advertisev({mr_id, mr_id}, {buf, buf}, {sizeof(buf), sizeof(buf)},
                         {out0, out1}, 2));
    if (g_saw_freed_handle || g_dereg_calls != 1 || g_advertise_calls != 2) {
      std::cerr << "advertisev() did not pin MRs across all iovs\n";
      return 9;
    }
  }

  // 6. Queued read_async() (> threshold) still rejects compress_only MRs.
  {
    Transport transport{&group};
    Endpoint ep;
    ep.ep_ = &transport;
    g_ep = &ep;
    uint64_t const mr_id = ep.add_mr(70, /*compress_only=*/true);
    reset_scenario(mr_id);
    FifoItem large_slot{0x1000, 512 * 1024};
    uint64_t xfer_id = 1;
    assert(!ep.read_async(1, mr_id, buf, 512 * 1024, large_slot, &xfer_id));
    assert(xfer_id == 0);
    assert(ep.dereg(mr_id) && g_dereg_calls == 1);
  }

  return 0;
}
"""


def _between(text, start, end):
    begin = text.index(start)
    return text[begin : text.index(end, begin)]


def _function(text, signature):
    start = text.index(signature)
    return text[start : text.index("\n}\n", start) + 3]


class MrReleaseTests(unittest.TestCase):
    def test_registrations_stay_pinned_until_transfer_finishes(self):
        compiler = os.environ.get("CXX", "c++")
        if not shutil.which(compiler):
            raise RuntimeError(f"C++ compiler unavailable: {compiler}")
        engine_h = (ROOT / "p2p/engine.h").read_text()
        engine = (ROOT / "p2p/engine.cc").read_text()
        source = (
            STUBS
            + _between(engine_h, "struct TransferStatus {", "\n};")
            + "\n};\n"
            + ENDPOINT_DECL
            + _function(engine, "std::shared_ptr<MR> Endpoint::make_mr(")
            + _function(engine, "bool Endpoint::dereg(")
            + _function(engine, "MR* Endpoint::get_mr(")
            + _function(engine, "std::shared_ptr<MR> Endpoint::pin_mr(")
            + _function(engine, "P2PMhandle* Endpoint::get_mhandle(")
            + _function(engine, "bool Endpoint::read(")
            + _function(engine, "bool Endpoint::read_async(")
            + _function(engine, "bool Endpoint::write(")
            + _function(engine, "bool Endpoint::write_async(")
            + _function(engine, "bool Endpoint::advertise(")
            + _function(engine, "bool Endpoint::advertisev(")
            + _function(engine, "bool Endpoint::poll_async(")
            + CHECKS
        )
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "mr-release-test"
            command = (
                [compiler, "-std=c++17", "-pthread", "-UNDEBUG"]
                + shlex.split(os.environ.get("CXXFLAGS", ""))
                + ["-x", "c++", "-", "-o", str(executable)]
                + shlex.split(os.environ.get("LDFLAGS", ""))
            )
            built = subprocess.run(
                command, input=source, text=True, capture_output=True, timeout=60
            )
            self.assertEqual(built.returncode, 0, built.stderr)
            ran = subprocess.run(
                [str(executable)], text=True, capture_output=True, timeout=60
            )
            self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)


if __name__ == "__main__":
    unittest.main()
