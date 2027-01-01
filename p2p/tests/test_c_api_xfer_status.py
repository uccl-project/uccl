"""Run the C API transfer status calls with CPU doubles.

This compiles TransferStatus, Endpoint::poll_async and the two C entry points
from the production sources. It is not a substitute for hardware tests.
"""

import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

STUBS = r"""
#include <atomic>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <memory>

#define UCCL_LOG(...) std::cerr

struct Conn {};
struct MR {};
struct UnifiedTask {};
struct UcclRequest { bool failed = false; };
struct uccl_ep_t {};
inline bool uccl_poll_ureq_once(uccl_ep_t*, UcclRequest*) { return true; }
"""

ENDPOINT = r"""
struct Endpoint {
  uccl_ep_t* ep_ = nullptr;
  @POLL_ASYNC@
};
struct uccl_engine { Endpoint* endpoint; };
struct uccl_conn { uccl_engine* engine; };
typedef uccl_conn uccl_conn_t;
"""

HELPERS = r"""
struct Transfer {
  uint64_t id;
  TransferStatus* status;
  // Expires once the status object has been deleted.
  std::weak_ptr<UnifiedTask> alive;
};

Transfer make_transfer(bool done, bool success) {
  auto* status = new TransferStatus();
  auto task = std::make_shared<UnifiedTask>();
  status->task_ptr = task;
  status->success = success;
  status->done.store(done);
  return {reinterpret_cast<uint64_t>(status), status, task};
}

Endpoint endpoint;
uccl_engine engine{&endpoint};
uccl_conn conn{&engine};
"""

STATUS_CHECKS = r"""
int main() {
  Transfer pending = make_transfer(false, true);
  assert(!uccl_engine_xfer_status(&conn, pending.id));
  assert(!pending.alive.expired());

  Transfer ok = make_transfer(true, true);
  assert(uccl_engine_xfer_status(&conn, ok.id));
  assert(ok.alive.expired());

  // A completion queue error must not look like a finished transfer, and a
  // caller that keeps polling must not reach freed memory.
  Transfer failed = make_transfer(true, false);
  failed.status->cqe_error = true;
  for (int i = 0; i < 3; ++i)
    assert(!uccl_engine_xfer_status(&conn, failed.id));
  assert(!failed.alive.expired());

  // Same through the network request path.
  Transfer net = make_transfer(false, true);
  net.status->poll_net_ureq = true;
  net.status->ureq.failed = true;
  for (int i = 0; i < 3; ++i)
    assert(!uccl_engine_xfer_status(&conn, net.id));
  assert(!net.alive.expired());
}
"""

OTHER_FAILURE_CHECKS = r"""
int main() {
  // Any other failure that ends a transfer still ends the wait: true, released.
  Transfer failed = make_transfer(true, false);
  assert(uccl_engine_xfer_status(&conn, failed.id));
  assert(failed.alive.expired());
}
"""

POLL_CHECKS = r"""
int main() {
  Transfer pending = make_transfer(false, true);
  assert(uccl_engine_xfer_poll(&conn, pending.id) == UCCL_XFER_PENDING);
  assert(!pending.alive.expired());

  Transfer ok = make_transfer(true, true);
  assert(uccl_engine_xfer_poll(&conn, ok.id) == UCCL_XFER_DONE);
  assert(ok.alive.expired());

  Transfer failed = make_transfer(true, false);
  assert(uccl_engine_xfer_poll(&conn, failed.id) == UCCL_XFER_FAILED);
  assert(failed.alive.expired());

  // The old call leaves a completion queue error for the new one to report.
  Transfer seen = make_transfer(true, false);
  seen.status->cqe_error = true;
  assert(!uccl_engine_xfer_status(&conn, seen.id));
  assert(uccl_engine_xfer_poll(&conn, seen.id) == UCCL_XFER_FAILED);
  assert(seen.alive.expired());

  // The Python binding calls poll_async with two arguments and still releases.
  Transfer py = make_transfer(true, false);
  py.status->cqe_error = true;
  bool is_done = false;
  assert(!endpoint.poll_async(py.id, &is_done) && is_done);
  assert(py.alive.expired());
}
"""


def between(text, start, end):
    begin = text.index(start)
    return text[begin : text.index(end, begin)]


class CApiXferStatusTests(unittest.TestCase):
    def run_checks(self, checks):
        compiler = os.environ.get("CXX", "c++")
        if not shutil.which(compiler):
            raise RuntimeError(f"C++ compiler unavailable: {compiler}")
        engine_h = (ROOT / "p2p/engine.h").read_text()
        engine = (ROOT / "p2p/engine.cc").read_text()
        c_api_h = (ROOT / "p2p/uccl_engine.h").read_text()
        c_api = (ROOT / "p2p/uccl_engine.cc").read_text()
        declaration = re.search(r"bool poll_async\([^;]*;", engine_h).group(0)
        state_type = re.search(
            r"typedef enum uccl_xfer_state \{.*?\} uccl_xfer_state_t;",
            c_api_h,
            re.S,
        )
        source = (
            STUBS
            + between(engine_h, "struct TransferStatus {", "\n};")
            + "\n};\n"
            + ENDPOINT.replace("@POLL_ASYNC@", declaration)
            + (state_type.group(0) if state_type else "")
            + between(
                engine,
                "bool Endpoint::poll_async(",
                "int Endpoint::get_sock_fd(",
            )
            + between(
                c_api,
                "bool uccl_engine_xfer_status(",
                "int uccl_engine_start_listener(",
            )
            + HELPERS
            + checks
        )
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "xfer-status-test"
            command = (
                [compiler, "-std=c++17", "-UNDEBUG"]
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
            return ran.stderr

    def test_completion_error_is_not_reported_done(self):
        log = self.run_checks(STATUS_CHECKS)
        # Logged once per failed transfer, not once per poll.
        self.assertEqual(log.count("Transfer failed"), 2, log)

    def test_other_failures_still_end_the_wait(self):
        log = self.run_checks(OTHER_FAILURE_CHECKS)
        self.assertEqual(log.count("Transfer failed"), 1, log)

    def test_xfer_poll_reports_the_outcome(self):
        self.run_checks(POLL_CHECKS)


if __name__ == "__main__":
    unittest.main()
