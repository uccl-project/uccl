"""Run the production connection release path with CPU transport doubles."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

DOUBLES = r"""
#include <cassert>
#include <cstdint>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct Conn {
  struct { uint64_t peer_id = 0; } uccl_conn_id_;
  bool is_local_ = false;
  bool shm_attached_ = false;
  uint64_t rdma_loopback_conn_id_ = UINT64_MAX;
  struct { void* ring = nullptr; int shm_fd = -1; size_t shm_size = 0; } remote_inbox_;
};
struct Endpoint {
  Endpoint* ep_ = this;
  std::shared_mutex conn_mu_;
  std::unordered_map<uint64_t, std::shared_ptr<Conn>> conn_id_to_conn_;
  std::unordered_map<std::string, uint64_t> remote_endpoint_to_conn_id_;
  std::shared_ptr<Conn> make_conn(Conn* conn);
  bool remove_remote_endpoint(uint64_t conn_id);
};
struct uccl_engine { Endpoint* endpoint; };
struct uccl_conn { uint64_t conn_id; uccl_engine* engine; };
typedef uccl_conn uccl_conn_t;

int rings_detached = 0;
std::vector<uint64_t> closed_peers;
namespace uccl {
void detach_shared_ring(void*, int, size_t) { ++rings_detached; }
}
void uccl_engine_stop_listener(uccl_conn_t*) {}
void uccl_remove_peer(Endpoint* endpoint, uint64_t peer_id) {
  // Other connections must be able to start transfers while QPs are closed.
  assert(std::async(std::launch::async, [&] {
    return std::shared_lock<std::shared_mutex>(endpoint->conn_mu_,
                                               std::try_to_lock).owns_lock();
  }).get());
  closed_peers.push_back(peer_id);
}
"""

CHECKS = r"""
Conn* network(uint64_t peer_id) {
  auto* conn = new Conn;
  conn->uccl_conn_id_.peer_id = peer_id;
  return conn;
}
int main() {
  Endpoint endpoint;
  uccl_engine engine{&endpoint};
  auto& conns = endpoint.conn_id_to_conn_;
  using Peers = std::vector<uint64_t>;

  // A transfer in flight keeps the removed connection's peer open.
  conns[1] = endpoint.make_conn(network(7));
  auto transfer = conns.at(1);
  uccl_engine_conn_destroy(new uccl_conn{1, &engine});
  assert(conns.empty() && closed_peers.empty());
  transfer.reset();
  assert(closed_peers == Peers{7});

  // An IPC connection is not a transport peer, whatever its unused id says.
  // Its RDMA loopback connection is, and goes with it.
  auto* local = new Conn;
  local->is_local_ = local->shm_attached_ = true;
  local->rdma_loopback_conn_id_ = 3;
  conns[2] = endpoint.make_conn(local);
  conns[3] = endpoint.make_conn(network(8));
  uccl_engine_conn_destroy(new uccl_conn{2, &engine});
  assert(conns.empty() && rings_detached == 1);
  assert((closed_peers == Peers{7, 8}));

  uccl_engine_conn_destroy(nullptr);
}
"""


def _function(path, signature):
    text = (ROOT / path).read_text()
    start = text.index(signature)
    return text[start : text.index("\n}\n", start) + 3]


class ConnectionReleaseTests(unittest.TestCase):
    def test_peer_is_closed_after_its_last_transfer(self):
        source = (
            DOUBLES
            + _function("p2p/engine.cc", "std::shared_ptr<Conn> Endpoint::make_conn(")
            + _function("p2p/engine.cc", "bool Endpoint::remove_remote_endpoint(")
            + _function("p2p/uccl_engine.cc", "void uccl_engine_conn_destroy(")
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
            result = subprocess.run([exe], text=True, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
