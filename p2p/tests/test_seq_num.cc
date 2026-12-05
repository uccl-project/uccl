#include "util/seq_num.h"
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define CHECK(condition)                                                 \
  do {                                                                   \
    if (!(condition))                                                    \
      throw std::runtime_error(std::string(__func__) + ": " #condition); \
  } while (false)

// A connection's tracker starts at 0 and takes one id per posted request, so
// starting at 2^32 - 8 gives the state of a connection after 2^32 - 8 requests.
constexpr uint32_t kNearWrap = 0xFFFFFFF8u;

void requests_after_the_wrap_complete_only_when_acknowledged() {
  AtomicBitmapPacketTrackerMultiAck tracker(kNearWrap);
  std::vector<uint32_t> ids;
  for (int i = 0; i < 16; ++i) ids.push_back(tracker.send_packet(4096));
  CHECK(ids.back() == 7);

  for (uint32_t id : ids) CHECK(!tracker.is_acknowledged(id));
  CHECK(tracker.get_inflight_count() == 16);
  CHECK(tracker.get_total_inflight_bytes() == 16 * 4096);

  for (uint32_t id : ids) tracker.acknowledge(id);
  for (uint32_t id : ids) CHECK(tracker.is_acknowledged(id));
  CHECK(tracker.get_inflight_count() == 0);

  uint32_t next = tracker.send_packet(4096);
  CHECK(!tracker.is_acknowledged(next));
  tracker.acknowledge(next);
  CHECK(tracker.is_acknowledged(next));
}

void chunked_request_after_the_wrap_waits_for_every_chunk() {
  AtomicBitmapPacketTrackerMultiAck tracker(kNearWrap);
  // A request posted before the wrap stays pending, so the window base stays
  // behind the wrap while the chunked request is updated and acknowledged.
  uint32_t before = tracker.send_packet();
  for (int i = 0; i < 7; ++i) tracker.acknowledge(tracker.send_packet());
  uint32_t id = tracker.send_packet(1 << 20);
  CHECK(id == 0);

  CHECK(tracker.update_expected_ack_count(id, 4));
  for (int i = 0; i < 3; ++i) tracker.acknowledge(id);
  CHECK(!tracker.is_acknowledged(id));
  tracker.acknowledge(id);
  CHECK(tracker.is_acknowledged(id));
  CHECK(tracker.get_inflight_count() == 1);

  tracker.acknowledge(before);
  CHECK(tracker.get_inflight_count() == 0);
}

int main() {
  using Test = void (*)();
  std::vector<std::pair<char const*, Test>> tests = {
      {"requests after the wrap",
       requests_after_the_wrap_complete_only_when_acknowledged},
      {"chunked request after the wrap",
       chunked_request_after_the_wrap_waits_for_every_chunk},
  };
  size_t failures = 0;
  for (auto const& test : tests) {
    try {
      test.second();
      std::cout << "PASS: " << test.first << '\n';
    } catch (std::exception const& error) {
      ++failures;
      std::cerr << "FAIL: " << test.first << ": " << error.what() << '\n';
    }
  }
  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
