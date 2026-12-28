"""Run the production channel cache with CPU doubles."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

DOUBLES = r"""
#include <atomic>
#include <chrono>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <vector>

#define likely(x) (x)
#define unlikely(x) (x)

struct RDMADataChannel {};
std::promise<void> second_build, first_done, second_cleared, checked;

template <typename T>
void wait(std::promise<T>& event) {
  event.get_future().wait_for(std::chrono::seconds(1));
}

// Lets a second build start before the first one ends, and holds it right after
// it has cleared the array.
struct ChannelArray : std::vector<RDMADataChannel*> {
  std::atomic<int> builds{0};
  void assign(size_t n, RDMADataChannel* value) {
    bool first = builds++ == 0;
    if (first) {
      wait(second_build);
    } else {
      second_build.set_value();
      wait(first_done);
    }
    std::vector<RDMADataChannel*>::assign(n, value);
    if (!first) {
      second_cleared.set_value();
      wait(checked);
    }
  }
};

struct RDMAConnection {
  std::shared_mutex mutex_;
  std::map<uint32_t, std::shared_ptr<RDMADataChannel>> channels_;
  ChannelArray fast_channels_;
  std::atomic<size_t> fast_channel_count_{0};
  std::atomic<bool> fast_channels_ready_{false};
  std::atomic<uint32_t> last_channel_id_{0};
  std::pair<uint32_t, RDMADataChannel*> select_next_channel_round_robin_fast();
  void build_fast_channel_cache();
};
"""

CHECKS = r"""
int main() {
  RDMAConnection connection;
  for (uint32_t id = 1; id <= 4; ++id) {
    connection.channels_[id] = std::make_shared<RDMADataChannel>();
  }
  auto select = [&] {
    return connection.select_next_channel_round_robin_fast().second != nullptr;
  };
  auto a = std::async(std::launch::async, select);
  auto b = std::async(std::launch::async, select);
  while (!connection.fast_channels_ready_) std::this_thread::yield();
  first_done.set_value();
  if (connection.fast_channels_.builds > 1) wait(second_cleared);
  bool ok = select();
  checked.set_value();
  ok = a.get() && ok;
  ok = b.get() && ok;
  if (!ok) {
    std::cerr << "No channel selected while another thread built the cache\n";
    return 1;
  }
}
"""


def _function(path, signature):
    text = (ROOT / path).read_text()
    start = text.index(signature)
    return text[start : text.index("\n}\n", start) + 3]


class ChannelCacheTests(unittest.TestCase):
    def test_concurrent_first_selections(self):
        source = (
            DOUBLES
            + "std::pair<uint32_t, RDMADataChannel*>\n"
            + _function(
                "p2p/rdma/rdma_connection.cc",
                "RDMAConnection::select_next_channel_round_robin_fast() {",
            )
            + _function(
                "p2p/rdma/rdma_connection.cc",
                "void RDMAConnection::build_fast_channel_cache() {",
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
