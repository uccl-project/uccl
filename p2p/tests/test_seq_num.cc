#include "util/seq_num.h"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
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

void a_full_window_hands_out_no_more_ids() {
  // A request a full window ahead of a pending one would read as acknowledged
  // before it completes, and its failure would be dropped.
  for (uint32_t start : {0u, kNearWrap}) {
    AtomicBitmapPacketTrackerMultiAck tracker(start);
    uint32_t stalled = tracker.send_packet();
    for (uint32_t i = 1; i < kWindow; ++i)
      tracker.acknowledge(tracker.send_packet());
    CHECK(tracker.send_packet() == -1);
    CHECK(tracker.reserve(1) == -1);
    CHECK(!tracker.is_acknowledged(stalled));

    tracker.acknowledge(stalled);
    int64_t next = tracker.send_packet();
    CHECK(next == static_cast<uint32_t>(start + kWindow));
    CHECK(!tracker.is_acknowledged(next));
    tracker.acknowledge(next, /*failed=*/true);
    CHECK(tracker.is_acknowledged(next));
    CHECK(tracker.is_failed(next));
  }
}

void a_reservation_takes_all_its_ids_or_none() {
  AtomicBitmapPacketTrackerMultiAck tracker(0);
  uint32_t first = tracker.send_packet();
  for (uint32_t i = 1; i < kWindow - 2; ++i) tracker.send_packet();
  CHECK(tracker.reserve(3) == -1);
  CHECK(tracker.reserve(2) == kWindow - 2);  // nothing was taken above
  CHECK(tracker.reserve(1) == -1);
  tracker.acknowledge(first);
  CHECK(tracker.reserve(1) == kWindow);
}

void concurrent_senders_stay_inside_the_window() {
  AtomicBitmapPacketTrackerMultiAck tracker(0);
  uint32_t stalled = tracker.send_packet();
  std::atomic<uint32_t> sent{1};
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([&] {
      for (int64_t id; (id = tracker.send_packet()) >= 0;) {
        sent.fetch_add(1);
        tracker.acknowledge(id);
      }
    });
  }
  for (auto& thread : threads) thread.join();
  CHECK(sent.load() == kWindow);
  CHECK(!tracker.is_acknowledged(stalled));
}

void a_reused_slot_keeps_its_own_acks() {
  // With the window full, a sender takes a slot the moment it is freed. Neither
  // retiring the old request nor the second of two threads that find it
  // complete may touch the new one.
  constexpr uint32_t kRequests = 6 * kWindow;
  AtomicBitmapPacketTrackerMultiAck tracker(0);
  std::vector<std::atomic<bool>> posted(kWindow);
  std::atomic<bool> stop{false};
  auto send = [&] {
    int64_t id = tracker.send_packet(1, std::numeric_limits<uint32_t>::max());
    if (id < 0) return;
    posted[id % kWindow].store(true);
    tracker.update_expected_ack_count(static_cast<uint32_t>(id), 2);
  };
  for (uint32_t i = 0; i < kWindow; ++i) send();
  std::vector<std::thread> senders;
  for (int i = 0; i < 4; ++i) {
    senders.emplace_back([&] {
      while (!stop.load()) send();
    });
  }

  uint32_t early = 0, lost = 0;
  for (uint32_t id = 0; id < kRequests && lost == 0; ++id) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!posted[id % kWindow].exchange(false) && lost == 0) {
      if (std::chrono::steady_clock::now() > deadline) ++lost;
      std::this_thread::yield();
    }
    if (lost != 0) break;
    tracker.acknowledge(id);
    if (tracker.is_acknowledged(id)) ++early;
    tracker.acknowledge(id);
    deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!tracker.is_acknowledged(id)) {
      if (std::chrono::steady_clock::now() > deadline) {
        ++lost;
        break;
      }
      std::this_thread::yield();
    }
  }
  stop.store(true);
  for (auto& sender : senders) sender.join();
  CHECK(early == 0);
  CHECK(lost == 0);
}

void the_last_ack_races_the_final_count(bool failed) {
  // A compressed write learns its number of chunks only after posting them. The
  // poller may count the last CQE while the sender sets the final count.
  constexpr int kTrials = 500000;
  AtomicBitmapPacketTrackerMultiAck tracker(0);
  std::atomic<int> sent{0}, ready{0}, done{0};
  std::atomic<uint32_t> id{0};
  auto wait_for = [](std::atomic<int>& counter, int value) {
    for (int spins = 0; counter.load() < value; ++spins)
      if (spins > 1000) std::this_thread::yield();
  };
  auto delay = [](int steps) {
    for (std::atomic<int> i{0}; i.load(std::memory_order_relaxed) < steps;)
      i.store(i.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
  };
  std::thread poller([&] {
    for (int i = 1; i <= kTrials; ++i) {
      wait_for(sent, i);
      uint32_t const request = id.load();
      tracker.acknowledge(request);
      tracker.acknowledge(request);
      // Both threads leave together, with a varying head start for either.
      ready.fetch_add(1);
      wait_for(ready, 2 * i);
      delay(i % 32);
      tracker.acknowledge(request, failed);
      done.store(i);
    }
  });
  int pending = 0, wrong_outcome = 0;
  for (int i = 1; i <= kTrials; ++i) {
    uint32_t const request =
        tracker.send_packet(4096, std::numeric_limits<uint32_t>::max());
    id.store(request);
    sent.store(i);
    ready.fetch_add(1);
    wait_for(ready, 2 * i);
    delay(i / 32 % 32);
    tracker.update_expected_ack_count(request, 3);
    wait_for(done, i);
    if (!tracker.is_acknowledged(request)) {
      ++pending;
      tracker.update_expected_ack_count(request, 3);  // go on counting
    }
    if (tracker.is_failed(request) != failed) ++wrong_outcome;
  }
  poller.join();
  if (pending != 0)
    std::cerr << pending << " of " << kTrials << " requests stay pending\n";
  CHECK(pending == 0);
  CHECK(wrong_outcome == 0);
}

void an_acknowledged_request_never_reads_as_pending_again() {
  // Of each pair the odd request fails first and the even one retires both. A
  // poller that saw the odd request complete then reads it again while the base
  // moves past it, as the code that reports its outcome does.
  constexpr uint32_t kPairs = 300000;
  AtomicBitmapPacketTrackerMultiAck tracker(0);
  std::atomic<uint32_t> failed{0}, seen{0};
  std::atomic<bool> stop{false};
  std::thread retire([&] {
    for (uint32_t i = 0; i < kPairs; ++i) {
      uint32_t even = tracker.send_packet();
      uint32_t odd = tracker.send_packet();
      tracker.acknowledge(odd, /*failed=*/true);
      failed.store(odd, std::memory_order_release);
      while (seen.load(std::memory_order_acquire) != odd) {
      }
      tracker.acknowledge(even);
    }
    stop.store(true);
  });
  uint32_t pending_again = 0, successes = 0;
  for (uint32_t last = 0; !stop.load();) {
    uint32_t odd = failed.load(std::memory_order_acquire);
    if (odd == last) {
      if (odd != 0 && !tracker.is_acknowledged(odd)) ++pending_again;
      continue;
    }
    last = odd;
    if (!tracker.is_acknowledged(odd)) ++pending_again;
    if (!tracker.is_failed(odd)) ++successes;
    seen.store(odd, std::memory_order_release);
  }
  retire.join();
  CHECK(pending_again == 0);
  CHECK(successes == 0);
}

void acks_taken_together_count_like_single_ones() {
  AtomicBitmapPacketTrackerMultiAck tracker(kWindow - 2);
  uint32_t const split = tracker.send_packet(0, 3);
  uint32_t const failed = tracker.send_packet(0, 2);
  uint32_t const whole = tracker.send_packet();
  uint32_t const open = tracker.send_packet();
  tracker.acknowledge(failed, /*failed=*/true);
  // `split` appears once per chunk and still misses one.
  tracker.acknowledge_all({split, whole, failed, split});
  CHECK(!tracker.is_acknowledged(split));
  CHECK(tracker.is_acknowledged(whole) && !tracker.is_failed(whole));
  CHECK(tracker.is_acknowledged(failed) && tracker.is_failed(failed));
  CHECK(!tracker.is_acknowledged(open));
  CHECK(tracker.get_inflight_count() == 2);
  // Nothing is retired behind `split`, so the window is still held.
  CHECK(tracker.reserve(kWindow - 3) < 0);
  tracker.acknowledge_all({});
  tracker.acknowledge_all({split});
  CHECK(tracker.is_acknowledged(split) && !tracker.is_failed(split));
  // Late acks of retired seq_nums do not touch the slot's next owner.
  int64_t const next = tracker.reserve(kWindow - 1);
  CHECK(next == open + 1);
  for (uint32_t i = 0; i < kWindow - 1; ++i) tracker.init_packet(next + i, 0);
  tracker.acknowledge_all({split, whole});
  CHECK(!tracker.is_acknowledged(split + kWindow));
  CHECK(!tracker.is_acknowledged(whole + kWindow));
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
      {"a full window hands out no more ids",
       a_full_window_hands_out_no_more_ids},
      {"a reservation takes all or none",
       a_reservation_takes_all_its_ids_or_none},
      {"concurrent senders stay inside the window",
       concurrent_senders_stay_inside_the_window},
      {"a reused slot keeps its own acks", a_reused_slot_keeps_its_own_acks},
      {"the last ack races the final count",
       [] { the_last_ack_races_the_final_count(false); }},
      {"the last failed ack races the final count",
       [] { the_last_ack_races_the_final_count(true); }},
      {"acks taken together count like single ones",
       acks_taken_together_count_like_single_ones},
      {"an acknowledged request never reads as pending again",
       an_acknowledged_request_never_reads_as_pending_again},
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
