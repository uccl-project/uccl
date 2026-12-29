"""Run the production connection release path with CPU transport doubles."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

DOUBLES = r"""
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

thread_local bool inside_python = true;
std::promise<void> waiter_polled;
auto waiter_ready = waiter_polled.get_future().share();
void check_python_signals() {
  static std::once_flag once;
  std::call_once(once, [] { waiter_polled.set_value(); });
}

struct Conn {
  struct { uint64_t peer_id = 0; } uccl_conn_id_;
  bool is_local_ = false;
  bool shm_attached_ = false;
  uint64_t conn_id_ = 2;
  std::string ip_addr_;
  uint16_t remote_port_ = 0;
  std::atomic<uint64_t> rdma_loopback_conn_id_{UINT64_MAX};
  std::thread::id loopback_dialer_{};
  struct { void* ring = nullptr; int shm_fd = -1; size_t shm_size = 0; } remote_inbox_;
};
struct Endpoint {
  Endpoint* ep_ = this;
  std::shared_mutex conn_mu_;
  std::unordered_map<uint64_t, std::shared_ptr<Conn>> conn_id_to_conn_;
  std::unordered_map<std::string, uint64_t> remote_endpoint_to_conn_id_;
  std::shared_ptr<Conn> make_conn(Conn* conn);
  bool remove_remote_endpoint(uint64_t conn_id);
  std::condition_variable_any loopback_cv_;
  bool connect_loopback(Conn& parent);
  bool remove_during_connect = false;
  int dials = 0;
  void start_passive_accept() {}
  bool accept(std::string& ip, int& gpu, uint64_t& id) {
    ip = "127.0.0.1";
    gpu = 0;
    id = 1;
    return true;
  }
  int get_sock_fd(uint64_t) { return STDIN_FILENO; }
  std::string get_oob_conn_key(uint64_t) { return {}; }
  bool connect(std::string, int, int, uint64_t&);
};
struct uccl_engine { Endpoint* endpoint; };
using uccl_engine_t = uccl_engine;
bool is_nccl_transport() { return false; }
CONNECTION
typedef uccl_conn uccl_conn_t;

int rings_detached = 0;
std::vector<uint64_t> closed_peers;
namespace uccl {
void detach_shared_ring(void*, int, size_t) { ++rings_detached; }
}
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
bool Endpoint::connect(std::string, int, int, uint64_t& id) {
  if (remove_during_connect) {
    remove_remote_endpoint(2);
  } else if (waiter_ready.wait_for(std::chrono::seconds(2)) !=
             std::future_status::ready) {
    throw std::runtime_error("Second transfer did not wait for the first dial");
  }
  std::unique_lock lock(conn_mu_);
  id = 2 + ++dials;
  conn_id_to_conn_[id] = make_conn(network(id + 5));
  return true;
}
int main() {
  Endpoint endpoint;
  uccl_engine engine{&endpoint};
  auto& conns = endpoint.conn_id_to_conn_;
  using Peers = std::vector<uint64_t>;

  // A transfer in flight keeps the removed connection's peer open.
  conns[1] = endpoint.make_conn(network(7));
  auto transfer = conns.at(1);
  // RDMA accept uses zero as a placeholder, not an owned socket.
  char ip[64];
  int gpu;
  auto* accepted = uccl_engine_accept(&engine, ip, sizeof(ip), &gpu);
  if (!accepted || uccl_engine_start_listener(accepted) ||
      uccl_engine_start_listener(accepted) == 0) {
    std::cerr << "Expected one listener registration\n";
    return 1;
  }
  uccl_engine_conn_destroy(accepted);
  if (fcntl(STDIN_FILENO, F_GETFD) < 0) {
    std::cerr << "Connection teardown closed stdin\n";
    return 1;
  }
  assert(conns.empty() && closed_peers.empty());
  transfer.reset();
  assert(closed_peers == Peers{7});

  // An IPC connection is not a transport peer, whatever its unused id says.
  // Its RDMA loopback connection is, and goes with it.
  auto* local = new Conn;
  local->is_local_ = local->shm_attached_ = true;
  conns[2] = endpoint.make_conn(local);
  auto first = std::async(std::launch::async, [&] {
    return endpoint.connect_loopback(*local);
  });
  if (!endpoint.connect_loopback(*local) || !first.get() || endpoint.dials != 1) {
    std::cerr << "Expected one loopback dial for both transfers\n";
    return 1;
  }
  uccl_engine_conn_destroy(new uccl_conn{2, &engine});
  assert(conns.empty() && rings_detached == 1);
  assert((closed_peers == Peers{7, 8}));

  // A transfer keeps the removed IPC parent alive while its dial finishes.
  auto parent = endpoint.make_conn(new Conn);
  parent->is_local_ = true;
  conns[2] = parent;
  endpoint.remove_during_connect = true;
  try {
    endpoint.connect_loopback(*parent);
    std::cerr << "Expected removal to invalidate the transfer\n";
    return 1;
  } catch (std::runtime_error const& e) {
    if (std::string(e.what()) != "Invalid conn_id after loopback connect") throw;
  }
  if (!conns.empty() || closed_peers != Peers{7, 8, 9}) {
    std::cerr << "Expected to close the orphaned loopback\n";
    return 1;
  }

  uccl_engine_conn_destroy(nullptr);
}
"""


def _function(path, signature):
    text = (ROOT / path).read_text()
    start = text.index(signature)
    return text[start : text.index("\n}\n", start) + 3]


class ConnectionReleaseTests(unittest.TestCase):
    def test_peer_is_closed_after_its_last_transfer(self):
        api = (ROOT / "p2p/uccl_engine.cc").read_text()
        start = api.index("struct uccl_conn {")
        source = (
            DOUBLES.replace("CONNECTION", api[start : api.index("\n};", start) + 3])
            + _function("p2p/uccl_engine.cc", "uccl_conn_t* uccl_engine_accept(")
            + _function("p2p/uccl_engine.cc", "int uccl_engine_start_listener(")
            + _function("p2p/uccl_engine.cc", "int uccl_engine_stop_listener(")
            + _function("p2p/engine.cc", "std::shared_ptr<Conn> Endpoint::make_conn(")
            + _function("p2p/engine.cc", "bool Endpoint::connect_loopback(")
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
            result = subprocess.run(
                [exe],
                stdin=subprocess.DEVNULL,
                text=True,
                capture_output=True,
                timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
