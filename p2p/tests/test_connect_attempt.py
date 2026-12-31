"""Run the production RDMA connect handshake with CPU transport doubles."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "p2p/rdma/rdma_endpoint.cc"

DOUBLES = r"""
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <ostream>
#include <set>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

struct Log {
  template <typename T>
  Log& operator<<(T const&) { return *this; }
  Log& operator<<(std::ostream& (*)(std::ostream&)) { return *this; }
};
#define UCCL_LOG(...) Log()

constexpr uint32_t INVALID_PEER_ID = UINT32_MAX;
constexpr uint32_t kControlChannelID = 0;
constexpr int kQpNumPerChannel = 4;
constexpr size_t kWriteMetaRingBytes = 64;
enum class ChannelType { Control, Data };
enum class MemoryType { HOST };
struct RegMemBlock {};
struct ChannelMetaData {};
struct RdmaContext {
  void* get_ctx() { return nullptr; }
};
struct RemoteMemInfo {
  RemoteMemInfo() = default;
  explicit RemoteMemInfo(std::shared_ptr<RegMemBlock>) {}
  size_t length = 0;
};
struct MetaInfoToExchange {
  int32_t peer_id = 0;
  ChannelType flag = ChannelType::Data;
  ChannelMetaData channel_meta;
  RemoteMemInfo decompress_buf_meta, write_meta_ring_meta;
  MetaInfoToExchange() = default;
  MetaInfoToExchange(int32_t pid, int32_t, std::shared_ptr<ChannelMetaData>,
                     std::shared_ptr<RemoteMemInfo>, ChannelType f, int,
                     uint16_t = 0)
      : peer_id(pid), flag(f) {}
};
std::string serialize(MetaInfoToExchange const& m) {
  return m.flag == ChannelType::Control ? "control" : "data";
}
template <typename T>
T deserialize(std::string const&) {
  return T();
}
int live_control_channels = 0;
bool fail_control_establish = false;
struct SendControlChannel {
  SendControlChannel(std::shared_ptr<RdmaContext>, std::shared_ptr<RegMemBlock>,
                     uint32_t) {
    ++live_control_channels;
  }
  ~SendControlChannel() { --live_control_channels; }
  std::shared_ptr<ChannelMetaData> get_local_meta() { return nullptr; }
  void establish_channel(ChannelMetaData const&) {
    if (fail_control_establish)
      throw std::runtime_error("ibv_modify_qp RTR failed");
  }
  void bind_write_meta_ring(std::shared_ptr<RegMemBlock>,
                            RemoteMemInfo const&) {}
};
int live_channels = 0;
int created_channels = 0;
struct RDMADataChannel {
  RDMADataChannel(std::shared_ptr<RdmaContext>, uint32_t) {
    ++live_channels;
    ++created_channels;
  }
  ~RDMADataChannel() { --live_channels; }
  std::shared_ptr<ChannelMetaData> get_local_meta() { return nullptr; }
  void establish_channel(ChannelMetaData const&) {}
};

int live_groups = 0, polled_groups = 0;
struct SendConnection {
  explicit SendConnection(double) { ++live_groups; }
  ~SendConnection() { --live_groups; }
  template <typename T>
  void set_control_channel(T&& ctrl) {
    assert(!ctrl_);
    ctrl_ = std::forward<T>(ctrl);
  }
  void add_channel(uint32_t id, std::shared_ptr<RDMADataChannel> ch) {
    channels_[id] = ch;
  }
  void set_remote_decompress_buf(RemoteMemInfo const&) {}
  void set_local_ack_ring(std::shared_ptr<RegMemBlock>) {}
  void send_routine() { ++polled_groups; }
  std::shared_ptr<SendControlChannel> ctrl_;
  std::map<uint32_t, std::shared_ptr<RDMADataChannel>> channels_;
};
struct RecvConnection {};
namespace uccl::cc {
double get_link_bandwidth_bps(void*, char const*) { return 1.0; }
}

struct OOBMetaData {
  std::string server_ip;
  int server_port;
};
struct Allocator {
  std::shared_ptr<RegMemBlock> allocate(size_t, MemoryType,
                                        std::shared_ptr<RdmaContext>) {
    return std::make_shared<RegMemBlock>();
  }
};
struct OobServer {
  uint16_t get_port() { return 1; }
};
using Clock = std::chrono::steady_clock;
// As the real client does, queues the callbacks of each connection and gives
// a response to the oldest one. The peer answers the requests of the channel
// types in `answer` and leaves the others unanswered.
struct OobClient {
  std::mutex mu;
  std::function<std::string(Clock::time_point)> connect =
      [](Clock::time_point) { return "peer:1"; };
  std::function<void(std::string const&, std::string const&)> on_send;
  std::vector<Clock::time_point> deadlines;
  std::vector<Clock::time_point> attempts;
  std::set<std::string> answer = {"control", "data"};
  std::map<std::string, std::deque<std::function<void(std::string const&)>>>
      waiting;
  int unshared = 0;
  std::string open(Clock::time_point deadline, bool reuse) {
    std::lock_guard<std::mutex> lock(mu);
    deadlines.push_back(deadline);
    attempts.push_back(Clock::now());
    std::string key = connect(deadline);
    if (key.empty()) return key;
    if (!reuse) key += "#" + std::to_string(unshared++);
    waiting[key];
    return key;
  }
  std::string connect_to_server(
      std::string const&, int,
      Clock::time_point deadline = Clock::time_point::max()) {
    return open(deadline, true);
  }
  std::string connect_unshared(std::string const&, int,
                               Clock::time_point deadline) {
    return open(deadline, false);
  }
  void disconnect(std::string const& key) {
    std::deque<std::function<void(std::string const&)>> dropped;
    {
      std::lock_guard<std::mutex> lock(mu);
      auto it = waiting.find(key);
      if (it == waiting.end()) return;
      dropped.swap(it->second);
      waiting.erase(it);
    }
  }
  void deliver_oldest(std::string const& key, std::string const& reply = "") {
    std::function<void(std::string const&)> oldest;
    {
      std::lock_guard<std::mutex> lock(mu);
      auto it = waiting.find(key);
      if (it == waiting.end() || it->second.empty()) return;
      oldest = std::move(it->second.front());
      it->second.pop_front();
    }
    // Match EpollClient::parse_responses(): log and swallow std::exception
    // without closing the OOB connection.
    try {
      oldest(reply);
    } catch (std::exception const&) {
    }
  }
  bool send_meta(std::string const& key, std::string const& payload,
                 std::function<void(std::string const&)> callback) {
    std::function<void(std::string const&)> oldest;
    std::function<void(std::string const&, std::string const&)> hook;
    {
      std::lock_guard<std::mutex> lock(mu);
      auto it = waiting.find(key);
      if (it == waiting.end()) return false;
      auto& callbacks = it->second;
      callbacks.push_back(std::move(callback));
      if (answer.count(payload)) {
        oldest = std::move(callbacks.front());
        callbacks.pop_front();
      }
      hook = on_send;
    }
    if (oldest) {
      // Match EpollClient::parse_responses(): log and swallow std::exception
      // without closing the OOB connection.
      try {
        oldest("");
      } catch (std::exception const&) {
      }
    }
    if (hook) hook(key, payload);
    return true;
  }
};

class RDMAEndpoint {
 public:
  RDMAEndpoint() {
    peer_oob_meta_[0] = std::make_shared<OOBMetaData>(OOBMetaData{"ip", 1});
  }
  int build_connect(uint64_t peer_id, bool sync = true, int timeout_ms = 10000);
  std::string const build_oob_connect(uint64_t peer_id, int timeout_ms);
  bool build_control_channel(std::string const& oob_con, uint64_t peer_id,
                             std::shared_ptr<SendConnection> const& group,
                             bool sync = true, int timeout_ms = 10000);
  bool build_data_channels(std::string const& oob_con, uint64_t peer_id,
                           std::shared_ptr<SendConnection> const& group,
                           bool sync = true, int timeout_ms = 10000);
  uint64_t handle_send_meta_response(std::shared_ptr<RDMADataChannel> channel,
                                     std::string const& response);
  std::shared_ptr<SendConnection> new_send_group() const;
  void set_send_compression_peer_meta(SendConnection& group,
                                      MetaInfoToExchange const& peer);
  void send_routine();
  void remove_peer(uint64_t peer_id);
  void fill_compression_meta(MetaInfoToExchange&) const {}
  std::shared_ptr<RdmaContext> get_context_by_channel_id(uint32_t) const {
    return contexts_[0];
  }

  int gpu_index_ = 0;
  std::vector<std::shared_ptr<RdmaContext>> contexts_{
      std::make_shared<RdmaContext>()};
  std::shared_ptr<Allocator> allocator_ = std::make_shared<Allocator>();
  std::shared_ptr<OobClient> oob_client_ = std::make_shared<OobClient>();
  std::shared_ptr<OobServer> oob_server_ = std::make_shared<OobServer>();
  std::shared_ptr<RegMemBlock> write_meta_ring_ =
      std::make_shared<RegMemBlock>();
  std::shared_ptr<RegMemBlock> ack_ring_;
  mutable std::shared_mutex send_channel_mutex_;
  std::unordered_map<uint64_t, std::shared_ptr<SendConnection>>
      send_channel_groups_;
  mutable std::shared_mutex recv_channel_mutex_;
  std::unordered_map<uint64_t, std::shared_ptr<RecvConnection>>
      recv_channel_groups_;
  std::unordered_map<uint64_t, std::shared_ptr<OOBMetaData>> peer_oob_meta_;
  mutable std::shared_mutex peer_oob_conn_keys_mutex_;
  std::unordered_map<uint64_t, std::string> peer_oob_conn_keys_;
};
"""

OOB_CHECKS = r"""
using std::chrono::milliseconds;
int main() {
  // One refusal, then the peer would accept: a 20 ms budget ends after the
  // refusal instead of retrying a second later.
  {
    RDMAEndpoint ep;
    auto& oob = *ep.oob_client_;
    oob.connect = [&](Clock::time_point) {
      return oob.deadlines.size() == 1 ? "" : "peer:1";
    };
    auto start = Clock::now();
    assert(ep.build_oob_connect(0, 20).empty());
    auto end = Clock::now();
    assert(end - start < milliseconds(500));
    assert(oob.deadlines.size() == 1);
    assert(oob.deadlines[0] >= start + milliseconds(20) &&
           oob.deadlines[0] <= end + milliseconds(20));
  }
  // A connect that would never complete waits until the call's deadline.
  {
    RDMAEndpoint ep;
    auto& oob = *ep.oob_client_;
    oob.connect = [](Clock::time_point deadline) {
      std::this_thread::sleep_until(deadline);
      return "";
    };
    auto start = Clock::now();
    assert(ep.build_oob_connect(0, 50).empty());
    assert(Clock::now() - start < milliseconds(500));
    assert(oob.deadlines.size() == 1);
  }
  // A retry still happens while the budget lasts, with the same deadline.
  {
    RDMAEndpoint ep;
    auto& oob = *ep.oob_client_;
    oob.connect = [&](Clock::time_point) {
      return oob.deadlines.size() == 1 ? "" : "peer:1";
    };
    assert(ep.build_oob_connect(0, 3000) == "peer:1#0");
    assert(oob.deadlines.size() == 2);
    assert(oob.attempts[1] - oob.attempts[0] >= milliseconds(1000));
    assert(oob.deadlines[1] == oob.deadlines[0]);
  }
}
"""

ATTEMPT_CHECKS = r"""
int main() {
  RDMAEndpoint ep;
  auto& oob = *ep.oob_client_;
  // Peer 9 was accepted from the same server; its notifications use the
  // connection that connect_to_server shares.
  std::string const shared = oob.connect_to_server("ip", 1);
  ep.peer_oob_conn_keys_[9] = shared;

  // Peers 0 to 3 keep the connection open and leave requests unanswered: 0 and
  // 1 the data requests, 2 and 3 the control request too. Peer 4, the next
  // attempt to the same server, gets every response.
  for (uint64_t peer = 0; peer < 5; ++peer) {
    ep.peer_oob_meta_[peer] = ep.peer_oob_meta_[0];
    oob.answer = peer < 2   ? std::set<std::string>{"control"}
                 : peer < 4 ? std::set<std::string>{}
                            : std::set<std::string>{"control", "data"};
    assert(ep.build_connect(peer, true, 5) == (peer < 4 ? -1 : 4));
  }

  // The failed attempts kept no group, channel or connection.
  assert(live_groups == 1 && live_channels == kQpNumPerChannel);
  ep.send_routine();
  assert(polled_groups == 1);
  auto& group = *ep.send_channel_groups_.at(4);
  assert(group.ctrl_ && group.channels_.size() == kQpNumPerChannel);
  std::string const own = ep.peer_oob_conn_keys_.at(4);
  assert(oob.waiting.size() == 2 && oob.waiting.count(shared) &&
         oob.waiting.count(own));

  // Removing a peer closes the connection only if it is the peer's own.
  ep.remove_peer(9);
  assert(oob.waiting.size() == 2);
  ep.remove_peer(4);
  assert(live_groups == 0 && live_channels == 0 && live_control_channels == 0);
  assert(oob.waiting.size() == 1 && oob.waiting.count(shared));
  assert(ep.peer_oob_conn_keys_.empty());
}
"""

CONTROL_DROP_CHECKS = r"""
using std::chrono::milliseconds;
int main() {
  // 1. Peer closes the OOB connection while build_control_channel() is waiting
  // for the control reply: fail right away instead of waiting out the timeout,
  // and do not enter build_data_channels().
  {
    RDMAEndpoint ep;
    auto& oob = *ep.oob_client_;
    created_channels = 0;
    oob.answer = {"data"};
    std::thread closer;
    oob.on_send = [&](std::string const& key, std::string const& payload) {
      if (payload == "control") {
        closer = std::thread([&oob, key] {
          std::this_thread::sleep_for(milliseconds(20));
          oob.disconnect(key);
        });
      }
    };
    auto start = Clock::now();
    int rc = ep.build_connect(0, true, 5000);
    auto elapsed = Clock::now() - start;
    if (closer.joinable()) closer.join();
    assert(rc == -1);
    assert(elapsed < milliseconds(1000));
    assert(created_channels == 0);
    assert(live_groups == 0 && live_channels == 0 &&
           live_control_channels == 0);
    assert(ep.send_channel_groups_.empty());
    assert(oob.waiting.empty());
  }

  // 2. The control response callback throws while the OOB connection stays
  // open (as EpollClient::parse_responses() catches std::exception), both
  // synchronously before wait_for() and asynchronously while blocked in
  // wait_for(): fail right away instead of stalling or registering a
  // SendConnection with a null control channel.
  for (bool async_reply : {false, true}) {
    RDMAEndpoint ep;
    auto& oob = *ep.oob_client_;
    ep.peer_oob_meta_[1] = ep.peer_oob_meta_[0];
    created_channels = 0;
    fail_control_establish = true;
    std::thread responder;
    if (async_reply) {
      oob.answer = {"data"};
      oob.on_send = [&](std::string const& key, std::string const& payload) {
        if (payload == "control") {
          responder = std::thread([&oob, key] {
            std::this_thread::sleep_for(milliseconds(20));
            oob.deliver_oldest(key);
          });
        }
      };
    } else {
      oob.answer = {"control", "data"};
    }
    auto start = Clock::now();
    int rc = ep.build_connect(0, true, 5000);
    auto elapsed = Clock::now() - start;
    if (responder.joinable()) responder.join();
    fail_control_establish = false;
    oob.on_send = nullptr;
    assert(rc == -1);
    assert(elapsed < milliseconds(1000));
    assert(created_channels == 0);
    assert(live_groups == 0 && live_channels == 0 &&
           live_control_channels == 0);
    assert(ep.send_channel_groups_.empty());
    assert(oob.waiting.empty());

    // A subsequent healthy attempt still succeeds cleanly.
    oob.answer = {"control", "data"};
    assert(ep.build_connect(1, true, 5000) == 1);
    assert(created_channels == kQpNumPerChannel);
    auto& group = *ep.send_channel_groups_.at(1);
    assert(group.ctrl_ && group.channels_.size() == kQpNumPerChannel);
    ep.remove_peer(1);
    assert(live_groups == 0 && live_channels == 0 &&
           live_control_channels == 0);
  }
}
"""


def _function(signature):
    text = (ROOT / SOURCE).read_text()
    start = text.index(signature)
    return text[start : text.index("\n}\n", start) + 3]


def _run(checks, *signatures):
    source = DOUBLES + "".join(_function(s) for s in signatures) + checks
    compiler = os.environ.get("CXX", "c++")
    assert shutil.which(compiler), compiler
    with tempfile.TemporaryDirectory() as directory:
        exe = str(Path(directory) / "test")
        result = subprocess.run(
            [compiler, "-std=c++17", "-pthread", "-x", "c++", "-", "-o", exe],
            input=source,
            text=True,
            capture_output=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        result = subprocess.run([exe], text=True, capture_output=True, timeout=30)
        assert result.returncode == 0, result.stderr


class ConnectAttemptTests(unittest.TestCase):
    def test_oob_connect_stops_at_deadline(self):
        _run(OOB_CHECKS, "std::string const RDMAEndpoint::build_oob_connect(")

    def test_failed_attempt_leaves_no_send_group(self):
        _run(
            ATTEMPT_CHECKS,
            "int RDMAEndpoint::build_connect(",
            "std::string const RDMAEndpoint::build_oob_connect(",
            "bool RDMAEndpoint::build_control_channel(",
            "bool RDMAEndpoint::build_data_channels(",
            "uint64_t RDMAEndpoint::handle_send_meta_response(",
            "std::shared_ptr<SendConnection> RDMAEndpoint::new_send_group(",
            "void RDMAEndpoint::set_send_compression_peer_meta(",
            "void RDMAEndpoint::send_routine() {",
            "void RDMAEndpoint::remove_peer(",
        )

    def test_dropped_control_handshake_fails_immediately(self):
        _run(
            CONTROL_DROP_CHECKS,
            "int RDMAEndpoint::build_connect(",
            "std::string const RDMAEndpoint::build_oob_connect(",
            "bool RDMAEndpoint::build_control_channel(",
            "bool RDMAEndpoint::build_data_channels(",
            "uint64_t RDMAEndpoint::handle_send_meta_response(",
            "std::shared_ptr<SendConnection> RDMAEndpoint::new_send_group(",
            "void RDMAEndpoint::set_send_compression_peer_meta(",
            "void RDMAEndpoint::send_routine() {",
            "void RDMAEndpoint::remove_peer(",
        )


if __name__ == "__main__":
    unittest.main()
