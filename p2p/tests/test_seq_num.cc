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

// AtomicBitmapPacketTrackerMultiAck::WINDOW_SIZE
constexpr uint32_t kWindow = 65536;

void a_failed_chunk_fails_the_whole_request() {
  AtomicBitmapPacketTrackerMultiAck tracker(0);
  uint32_t ok = tracker.send_packet(4096, 3);
  uint32_t bad = tracker.send_packet(4096, 3);
  for (int i = 0; i < 3; ++i) tracker.acknowledge(ok);
  tracker.acknowledge(bad);
  tracker.acknowledge(bad, /*failed=*/true);
  // A failed chunk still counts as a completion, but the request is only
  // complete once every chunk has one.
  CHECK(!tracker.is_acknowledged(bad));
  tracker.acknowledge(bad);

  CHECK(tracker.is_acknowledged(ok));
  CHECK(!tracker.is_failed(ok));
  CHECK(tracker.is_acknowledged(bad));
  CHECK(tracker.is_failed(bad));
}

void failures_are_reported_on_both_sides_of_the_wrap() {
  AtomicBitmapPacketTrackerMultiAck tracker(kNearWrap);
  std::vector<uint32_t> ids;
  for (int i = 0; i < 16; ++i) ids.push_back(tracker.send_packet(4096));
  CHECK(ids.front() == kNearWrap);
  CHECK(ids.back() == 7);

  for (size_t i = 0; i < ids.size(); ++i)
    tracker.acknowledge(ids[i], /*failed=*/i % 3 == 0);
  for (size_t i = 0; i < ids.size(); ++i) {
    CHECK(tracker.is_acknowledged(ids[i]));
    CHECK(tracker.is_failed(ids[i]) == (i % 3 == 0));
  }
  CHECK(!tracker.is_failed(ids.back() + 1));  // not sent yet
}

void a_reused_slot_starts_without_the_old_failure() {
  AtomicBitmapPacketTrackerMultiAck tracker(0);
  uint32_t first = tracker.send_packet();
  tracker.acknowledge(first, /*failed=*/true);
  CHECK(tracker.is_failed(first));

  uint32_t last = first;
  for (uint32_t i = 0; i < kWindow; ++i) {
    last = tracker.send_packet();
    tracker.acknowledge(last);
  }
  CHECK(last == first + kWindow);  // takes over first's slot
  CHECK(!tracker.is_failed(last));
  // first is older than the window; its own outcome is still reported.
  CHECK(tracker.is_failed(first));
}

void a_late_poll_keeps_its_outcome_after_another_request_failed() {
  AtomicBitmapPacketTrackerMultiAck tracker(0);
  uint32_t good = tracker.send_packet();
  uint32_t bad = tracker.send_packet();
  tracker.acknowledge(good);
  tracker.acknowledge(bad, /*failed=*/true);
  for (uint32_t i = 0; i < kWindow; ++i)
    tracker.acknowledge(tracker.send_packet());
  CHECK(tracker.is_acknowledged(good));
  CHECK(!tracker.is_failed(good));
  CHECK(tracker.is_failed(bad));
}

void a_late_poll_succeeds_on_a_tracker_without_failures() {
  AtomicBitmapPacketTrackerMultiAck tracker(0);
  uint32_t first = tracker.send_packet();
  tracker.acknowledge(first);
  for (uint32_t i = 0; i < kWindow; ++i)
    tracker.acknowledge(tracker.send_packet());
  CHECK(tracker.is_acknowledged(first));
  CHECK(!tracker.is_failed(first));
}

int main() {
  using Test = void (*)();
  std::vector<std::pair<char const*, Test>> tests = {
      {"requests after the wrap",
       requests_after_the_wrap_complete_only_when_acknowledged},
      {"chunked request after the wrap",
       chunked_request_after_the_wrap_waits_for_every_chunk},
      {"a failed chunk fails the whole request",
       a_failed_chunk_fails_the_whole_request},
      {"failures on both sides of the wrap",
       failures_are_reported_on_both_sides_of_the_wrap},
      {"a reused slot starts clean",
       a_reused_slot_starts_without_the_old_failure},
      {"a late poll keeps its outcome",
       a_late_poll_keeps_its_outcome_after_another_request_failed},
      {"a late poll on a clean tracker succeeds",
       a_late_poll_succeeds_on_a_tracker_without_failures},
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
