#include "seq_num.h"

BitmapPacketTracker::BitmapPacketTracker(uint32_t initial_seq)
    : ack_bitmap_(WINDOW_SIZE, false),
      base_seq_num_(initial_seq),
      next_seq_num_(initial_seq) {}

uint32_t BitmapPacketTracker::send_packet() {
  uint32_t seq_num = next_seq_num_++;
  if (seq_num - base_seq_num_ >= WINDOW_SIZE) {
    slide_window();
  }
  ack_bitmap_[seq_num % WINDOW_SIZE] = false;
  return seq_num;
}

void BitmapPacketTracker::acknowledge(uint32_t seq_num) {
  if (seq_num >= base_seq_num_ && seq_num - base_seq_num_ < WINDOW_SIZE) {
    ack_bitmap_[seq_num % WINDOW_SIZE] = true;
    slide_window();
  }
}

bool BitmapPacketTracker::is_acknowledged(uint32_t seq_num) const {
  if (seq_num < base_seq_num_ || seq_num - base_seq_num_ >= WINDOW_SIZE) {
    return true;
  }
  return ack_bitmap_[seq_num % WINDOW_SIZE];
}

std::vector<uint32_t> BitmapPacketTracker::get_unacknowledged_packets() const {
  std::vector<uint32_t> unacked;
  for (uint32_t i = 0; i < WINDOW_SIZE; ++i) {
    uint32_t seq_num = base_seq_num_ + i;
    if (seq_num < next_seq_num_ && !ack_bitmap_[i]) {
      unacked.push_back(seq_num);
    }
  }
  return unacked;
}

void BitmapPacketTracker::slide_window() {
  while (base_seq_num_ < next_seq_num_ &&
         ack_bitmap_[base_seq_num_ % WINDOW_SIZE]) {
    ack_bitmap_[base_seq_num_ % WINDOW_SIZE] = false;
    base_seq_num_++;
  }
}

AtomicBitmapPacketTracker::AtomicBitmapPacketTracker(uint32_t initial_seq)
    : ack_bitmap_(WINDOW_SIZE),
      packet_sizes_(WINDOW_SIZE),
      base_seq_num_(initial_seq),
      next_seq_num_(initial_seq) {
  for (size_t i = 0; i < WINDOW_SIZE; ++i) {
    ack_bitmap_[i].store(false, std::memory_order_relaxed);
    packet_sizes_[i].store(0, std::memory_order_relaxed);
  }
}

uint32_t AtomicBitmapPacketTracker::send_packet(size_t packet_size) {
  uint32_t seq_num = next_seq_num_.fetch_add(1, std::memory_order_acq_rel);
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  if (seq_num - base >= WINDOW_SIZE) {
    slide_window();
  }
  ack_bitmap_[seq_num % WINDOW_SIZE].store(false, std::memory_order_release);
  packet_sizes_[seq_num % WINDOW_SIZE].store(packet_size,
                                             std::memory_order_release);
  return seq_num;
}

void AtomicBitmapPacketTracker::acknowledge(uint32_t seq_num) {
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  if (seq_num >= base && seq_num - base < WINDOW_SIZE) {
    ack_bitmap_[seq_num % WINDOW_SIZE].store(true, std::memory_order_release);
    slide_window();
  }
}

bool AtomicBitmapPacketTracker::is_acknowledged(uint32_t seq_num) const {
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  if (seq_num < base || seq_num - base >= WINDOW_SIZE) {
    return true;
  }
  return ack_bitmap_[seq_num % WINDOW_SIZE].load(std::memory_order_acquire);
}

std::vector<uint32_t> AtomicBitmapPacketTracker::get_unacknowledged_packets()
    const {
  std::vector<uint32_t> unacked;
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  uint32_t next = next_seq_num_.load(std::memory_order_acquire);
  for (uint32_t i = 0; i < WINDOW_SIZE; ++i) {
    uint32_t seq_num = base + i;
    if (seq_num < next &&
        !ack_bitmap_[seq_num % WINDOW_SIZE].load(std::memory_order_acquire)) {
      unacked.push_back(seq_num);
    }
  }
  return unacked;
}

uint32_t AtomicBitmapPacketTracker::get_inflight_count() const {
  uint32_t count = 0;
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  uint32_t next = next_seq_num_.load(std::memory_order_acquire);
  for (uint32_t i = 0; i < WINDOW_SIZE; ++i) {
    uint32_t seq_num = base + i;
    if (seq_num < next &&
        !ack_bitmap_[seq_num % WINDOW_SIZE].load(std::memory_order_acquire)) {
      count++;
    }
  }
  return count;
}

size_t AtomicBitmapPacketTracker::get_packet_size(uint32_t seq_num) const {
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  if (seq_num < base || seq_num - base >= WINDOW_SIZE) {
    return 0;  // Packet is outside the window
  }
  return packet_sizes_[seq_num % WINDOW_SIZE].load(std::memory_order_acquire);
}

size_t AtomicBitmapPacketTracker::get_total_inflight_bytes() const {
  size_t total_bytes = 0;
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  uint32_t next = next_seq_num_.load(std::memory_order_acquire);
  for (uint32_t i = 0; i < WINDOW_SIZE; ++i) {
    uint32_t seq_num = base + i;
    if (seq_num < next &&
        !ack_bitmap_[seq_num % WINDOW_SIZE].load(std::memory_order_acquire)) {
      total_bytes +=
          packet_sizes_[seq_num % WINDOW_SIZE].load(std::memory_order_acquire);
    }
  }
  return total_bytes;
}

void AtomicBitmapPacketTracker::slide_window() {
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  uint32_t next = next_seq_num_.load(std::memory_order_acquire);

  while (base < next &&
         ack_bitmap_[base % WINDOW_SIZE].load(std::memory_order_acquire)) {
    ack_bitmap_[base % WINDOW_SIZE].store(false, std::memory_order_release);
    packet_sizes_[base % WINDOW_SIZE].store(0, std::memory_order_release);
    // Try to advance base_seq_num_ atomically
    if (base_seq_num_.compare_exchange_weak(base, base + 1,
                                            std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
      base++;
    } else {
      // Another thread advanced it, reload and continue
      base = base_seq_num_.load(std::memory_order_acquire);
    }
    next = next_seq_num_.load(std::memory_order_acquire);
  }
}

AtomicBitmapPacketTrackerMultiAck::AtomicBitmapPacketTrackerMultiAck(
    uint32_t initial_seq)
    : ack_bitmap_(WINDOW_SIZE),
      expected_ack_count_(WINDOW_SIZE),
      current_ack_count_(WINDOW_SIZE),
      packet_sizes_(WINDOW_SIZE),
      failed_(WINDOW_SIZE),
      base_seq_num_(initial_seq),
      next_seq_num_(initial_seq) {
  for (size_t i = 0; i < WINDOW_SIZE; ++i) {
    ack_bitmap_[i].store(false, std::memory_order_relaxed);
    failed_[i].store(false, std::memory_order_relaxed);
    expected_ack_count_[i].store(1, std::memory_order_relaxed);
    current_ack_count_[i].store(0, std::memory_order_relaxed);
    packet_sizes_[i].store(0, std::memory_order_relaxed);
  }
}

uint32_t AtomicBitmapPacketTrackerMultiAck::send_packet(size_t packet_size,
                                                        uint32_t expected_ack) {
  uint32_t seq_num = next_seq_num_.fetch_add(1, std::memory_order_acq_rel);
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);

  if (seq_num - base >= WINDOW_SIZE) {
    slide_window();
  }

  size_t pos = seq_num % WINDOW_SIZE;

  ack_bitmap_[pos].store(false, std::memory_order_release);
  failed_[pos].store(false, std::memory_order_release);
  expected_ack_count_[pos].store(expected_ack, std::memory_order_release);
  current_ack_count_[pos].store(0, std::memory_order_release);
  packet_sizes_[pos].store(packet_size, std::memory_order_release);

  return seq_num;
}

void AtomicBitmapPacketTrackerMultiAck::acknowledge(uint32_t seq_num,
                                                    bool failed) {
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  if (seq_num - base >= WINDOW_SIZE) return;

  size_t pos = seq_num % WINDOW_SIZE;
  // Publish the failure before the ack that may complete the seq_num.
  if (failed) {
    failed_[pos].store(true, std::memory_order_release);
    any_failed_.store(true, std::memory_order_release);
  }

  uint32_t cur =
      current_ack_count_[pos].fetch_add(1, std::memory_order_acq_rel) + 1;

  uint32_t need = expected_ack_count_[pos].load(std::memory_order_acquire);

  if (cur >= need) {
    // Fully acknowledged
    ack_bitmap_[pos].store(true, std::memory_order_release);
    slide_window();
  }
}

bool AtomicBitmapPacketTrackerMultiAck::update_expected_ack_count(
    uint32_t seq_num, uint32_t new_expected_ack) {
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  uint32_t next = next_seq_num_.load(std::memory_order_acquire);

  // If seq outside window -> cannot update
  if (seq_num - base >= next - base || seq_num - base >= WINDOW_SIZE) {
    return false;
  }

  size_t pos = seq_num % WINDOW_SIZE;

  // Update expected ack count
  expected_ack_count_[pos].store(new_expected_ack, std::memory_order_release);

  // If new expected count is already satisfied, mark as acked
  uint32_t cur = current_ack_count_[pos].load(std::memory_order_acquire);

  if (cur >= new_expected_ack) {
    ack_bitmap_[pos].store(true, std::memory_order_release);
    slide_window();
  }

  return true;
}

bool AtomicBitmapPacketTrackerMultiAck::is_acknowledged(
    uint32_t seq_num) const {
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);

  if (seq_num - base >= WINDOW_SIZE) {
    return true;
  }

  return ack_bitmap_[seq_num % WINDOW_SIZE].load(std::memory_order_acquire);
}

bool AtomicBitmapPacketTrackerMultiAck::is_failed(uint32_t seq_num) const {
  uint32_t next = next_seq_num_.load(std::memory_order_acquire);
  // Ids wrap at 2^32: test the distance back from next, not the order of
  // the two ids.
  uint32_t distance = next - seq_num;
  if (distance == 0) return false;
  // The slot now belongs to a later id, so this one's outcome is gone. After
  // any failure report it as failed: the connection is broken, and a wrong
  // success would hand the caller data that may never have arrived.
  if (distance > WINDOW_SIZE)
    return any_failed_.load(std::memory_order_acquire);
  return failed_[seq_num % WINDOW_SIZE].load(std::memory_order_acquire);
}

std::vector<uint32_t>
AtomicBitmapPacketTrackerMultiAck::get_unacknowledged_packets() const {
  std::vector<uint32_t> unacked;
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  uint32_t next = next_seq_num_.load(std::memory_order_acquire);

  for (uint32_t i = 0; i < WINDOW_SIZE; ++i) {
    uint32_t seq_num = base + i;
    if (i < next - base &&
        !ack_bitmap_[seq_num % WINDOW_SIZE].load(std::memory_order_acquire)) {
      unacked.push_back(seq_num);
    }
  }
  return unacked;
}

uint32_t AtomicBitmapPacketTrackerMultiAck::get_inflight_count() const {
  uint32_t count = 0;
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  uint32_t next = next_seq_num_.load(std::memory_order_acquire);

  for (uint32_t i = 0; i < WINDOW_SIZE; ++i) {
    uint32_t seq_num = base + i;
    if (i < next - base &&
        !ack_bitmap_[seq_num % WINDOW_SIZE].load(std::memory_order_acquire)) {
      count++;
    }
  }
  return count;
}

size_t AtomicBitmapPacketTrackerMultiAck::get_packet_size(
    uint32_t seq_num) const {
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  if (seq_num - base >= WINDOW_SIZE) {
    return 0;
  }
  return packet_sizes_[seq_num % WINDOW_SIZE].load(std::memory_order_acquire);
}

size_t AtomicBitmapPacketTrackerMultiAck::get_total_inflight_bytes() const {
  size_t total = 0;
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  uint32_t next = next_seq_num_.load(std::memory_order_acquire);

  for (uint32_t i = 0; i < WINDOW_SIZE; ++i) {
    uint32_t seq_num = base + i;
    if (i < next - base &&
        !ack_bitmap_[seq_num % WINDOW_SIZE].load(std::memory_order_acquire)) {
      total +=
          packet_sizes_[seq_num % WINDOW_SIZE].load(std::memory_order_acquire);
    }
  }
  return total;
}

void AtomicBitmapPacketTrackerMultiAck::update_packet_size(uint32_t seq_num,
                                                           size_t packet_size) {
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  if (seq_num - base >= WINDOW_SIZE) return;

  packet_sizes_[seq_num % WINDOW_SIZE].store(packet_size,
                                             std::memory_order_release);
}

void AtomicBitmapPacketTrackerMultiAck::slide_window() {
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  uint32_t next = next_seq_num_.load(std::memory_order_acquire);

  while (base != next) {
    size_t pos = base % WINDOW_SIZE;

    if (!ack_bitmap_[pos].load(std::memory_order_acquire)) break;

    // Clear entry
    ack_bitmap_[pos].store(false, std::memory_order_release);
    expected_ack_count_[pos].store(1, std::memory_order_release);
    current_ack_count_[pos].store(0, std::memory_order_release);
    packet_sizes_[pos].store(0, std::memory_order_release);

    // Advance base atomically
    uint32_t new_base = base + 1;
    if (base_seq_num_.compare_exchange_weak(base, new_base,
                                            std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
      base = new_base;
    } else {
      base = base_seq_num_.load(std::memory_order_acquire);
    }

    next = next_seq_num_.load(std::memory_order_acquire);
  }
}
