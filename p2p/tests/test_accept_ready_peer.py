"""Run the production RDMA accept loop with CPU doubles."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

DOUBLES = r"""
#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>

#define UCCL_LOG(...) std::clog
constexpr size_t kQpNumPerChannel = 2;

struct ConnID { void* context; int sock_fd; int dev; uint64_t peer_id; };
struct AcceptedMeta { std::string ip; uint16_t port; int gpu_id; };
struct RecvGroup {
  size_t channels = 0;
  size_t channel_count() const { return channels; }
};
struct RDMAEndpoint {
  std::atomic<bool> stop_accept_{false};
  std::shared_mutex accepted_meta_mutex_;
  std::unordered_map<uint64_t, AcceptedMeta> accepted_meta_;
  std::unordered_map<uint64_t, std::shared_ptr<RecvGroup>> groups;
  std::shared_ptr<RecvGroup> get_or_create_recv_group(uint64_t peer_id) {
    auto& group = groups[peer_id];
    if (!group) group = std::make_shared<RecvGroup>();
    return group;
  }
  void add(uint64_t peer_id, size_t channels) {
    accepted_meta_[peer_id] = {"peer" + std::to_string(peer_id), 1, 0};
    get_or_create_recv_group(peer_id)->channels = channels;
  }
  ConnID uccl_accept(std::string& remote_ip, int* remote_gpuidx);
};
"""

CHECKS = r"""
int main() {
  // The map has no fixed order, so add the ready peer first and then last.
  constexpr uint64_t ready = 0, incomplete = 1;
  for (bool ready_first : {true, false}) {
    RDMAEndpoint endpoint;
    if (ready_first) endpoint.add(ready, kQpNumPerChannel + 1);
    endpoint.add(incomplete, 1);
    if (!ready_first) endpoint.add(ready, kQpNumPerChannel + 1);
    std::string ip;
    auto accept = std::async(std::launch::async, [&] {
      return endpoint.uccl_accept(ip, nullptr).peer_id;
    });
    bool stuck =
        accept.wait_for(std::chrono::seconds(2)) != std::future_status::ready;
    endpoint.stop_accept_ = true;
    if (stuck || accept.get() != ready || ip != "peer0") {
      std::cerr << "accept did not return the ready peer\n";
      return 1;
    }
    if (endpoint.accepted_meta_.count(incomplete) != 1) return 2;
  }
}
"""


def _function(path, signature):
    text = (ROOT / path).read_text()
    start = text.index(signature)
    return text[start : text.index("\n}\n", start) + 3]


class AcceptReadyPeerTests(unittest.TestCase):
    def test_incomplete_peer_does_not_block_a_ready_one(self):
        source = (
            DOUBLES
            + _function(
                "p2p/rdma/rdma_endpoint.cc", "ConnID RDMAEndpoint::uccl_accept("
            )
            + CHECKS
        )
        compiler = os.environ.get("CXX", "c++")
        self.assertIsNotNone(shutil.which(compiler))
        with tempfile.TemporaryDirectory() as directory:
            exe = str(Path(directory) / "test")
            result = subprocess.run(
                [compiler, "-std=c++17", "-pthread", "-x", "c++", "-", "-o", exe],
                input=source,
                text=True,
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run([exe], text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
