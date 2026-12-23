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
    : acked_seq_(WINDOW_SIZE),
      expected_ack_count_(WINDOW_SIZE),
      current_ack_count_(WINDOW_SIZE),
      packet_sizes_(WINDOW_SIZE),
      base_seq_num_(initial_seq),
      next_seq_num_(initial_seq) {
  for (size_t i = 0; i < WINDOW_SIZE; ++i) {
    // A value that no seq_num of this slot can have.
    acked_seq_[i].store(static_cast<uint32_t>(i + 1),
                        std::memory_order_relaxed);
    expected_ack_count_[i].store(1, std::memory_order_relaxed);
    current_ack_count_[i].store(0, std::memory_order_relaxed);
    packet_sizes_[i].store(0, std::memory_order_relaxed);
  }
}

int64_t AtomicBitmapPacketTrackerMultiAck::send_packet(size_t packet_size,
                                                       uint32_t expected_ack) {
  int64_t seq_num = reserve(1);
  if (seq_num >= 0) {
    init_packet(static_cast<uint32_t>(seq_num), packet_size, expected_ack);
  }
  return seq_num;
}

int64_t AtomicBitmapPacketTrackerMultiAck::reserve(uint32_t count) {
  // The base only moves forward, so reading it first can only make the window
  // look fuller than it is.
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  uint32_t first = next_seq_num_.load(std::memory_order_acquire);
  while (uint64_t{first - base} + count <= WINDOW_SIZE) {
    if (next_seq_num_.compare_exchange_weak(first, first + count,
                                            std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
      return first;
    }
  }
  return -1;
}

void AtomicBitmapPacketTrackerMultiAck::init_packet(uint32_t seq_num,
                                                    size_t packet_size,
                                                    uint32_t expected_ack) {
  size_t pos = seq_num % WINDOW_SIZE;

  // The id comes round again after 2^32 sends; forget its old failure.
  if (any_failed_.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> lock(failed_mu_);
    failed_ids_.erase(seq_num);
  }

  expected_ack_count_[pos].store(expected_ack, std::memory_order_release);
  current_ack_count_[pos].store(0, std::memory_order_release);
  packet_sizes_[pos].store(packet_size, std::memory_order_release);
}

void AtomicBitmapPacketTrackerMultiAck::acknowledge(uint32_t seq_num,
                                                    bool failed) {
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  if (seq_num - base >= WINDOW_SIZE) return;

  // Publish the failure before the ack that may complete the seq_num.
  if (failed) {
    std::lock_guard<std::mutex> lock(failed_mu_);
    failed_ids_.insert(seq_num);
    any_failed_.store(true, std::memory_order_release);
  }

  if (count_ack(seq_num)) complete(seq_num);
}

void AtomicBitmapPacketTrackerMultiAck::acknowledge_all(
    std::vector<uint32_t> const& seq_nums) {
  if (seq_nums.empty()) return;
  std::lock_guard<std::mutex> lock(slide_mu_);
  // Only slide_window() moves the base, so it stands still until the call
  // below.
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  for (uint32_t const seq_num : seq_nums) {
    if (seq_num - base < WINDOW_SIZE && count_ack(seq_num)) {
      acked_seq_[seq_num % WINDOW_SIZE].store(seq_num,
                                              std::memory_order_release);
    }
  }
  slide_window();
}

bool AtomicBitmapPacketTrackerMultiAck::count_ack(uint32_t seq_num) {
  size_t pos = seq_num % WINDOW_SIZE;
  uint32_t cur =
      current_ack_count_[pos].fetch_add(1, std::memory_order_acq_rel) + 1;
  return cur >= expected_ack_count_[pos].load(std::memory_order_acquire);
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
    complete(seq_num);
  }

  return true;
}

bool AtomicBitmapPacketTrackerMultiAck::is_acknowledged(
    uint32_t seq_num) const {
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);

  if (seq_num - base >= WINDOW_SIZE) {
    return true;
  }

  if (acked_seq_[seq_num % WINDOW_SIZE].load(std::memory_order_acquire) ==
      seq_num) {
    return true;
  }
  // The slot may already hold a newer seq_num; the base is past ours then.
  return seq_num - base_seq_num_.load(std::memory_order_acquire) >= WINDOW_SIZE;
}

bool AtomicBitmapPacketTrackerMultiAck::is_failed(uint32_t seq_num) const {
  if (!any_failed_.load(std::memory_order_acquire)) return false;
  std::lock_guard<std::mutex> lock(failed_mu_);
  return failed_ids_.count(seq_num) != 0;
}

std::vector<uint32_t>
AtomicBitmapPacketTrackerMultiAck::get_unacknowledged_packets() const {
  std::vector<uint32_t> unacked;
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  uint32_t next = next_seq_num_.load(std::memory_order_acquire);

  for (uint32_t i = 0; i < WINDOW_SIZE; ++i) {
    uint32_t seq_num = base + i;
    if (i < next - base && acked_seq_[seq_num % WINDOW_SIZE].load(
                               std::memory_order_acquire) != seq_num) {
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
    if (i < next - base && acked_seq_[seq_num % WINDOW_SIZE].load(
                               std::memory_order_acquire) != seq_num) {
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
    if (i < next - base && acked_seq_[seq_num % WINDOW_SIZE].load(
                               std::memory_order_acquire) != seq_num) {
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

void AtomicBitmapPacketTrackerMultiAck::complete(uint32_t seq_num) {
  std::lock_guard<std::mutex> lock(slide_mu_);
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  // The last ack and the final ack count can both complete a seq_num. Once one
  // of them has retired it, the slot may belong to a newer seq_num.
  if (seq_num - base >= WINDOW_SIZE) return;
  acked_seq_[seq_num % WINDOW_SIZE].store(seq_num, std::memory_order_release);
  slide_window();
}

void AtomicBitmapPacketTrackerMultiAck::slide_window() {
  uint32_t base = base_seq_num_.load(std::memory_order_acquire);
  while (base != next_seq_num_.load(std::memory_order_acquire)) {
    size_t pos = base % WINDOW_SIZE;

    if (acked_seq_[pos].load(std::memory_order_acquire) != base) break;

    // Clear entry
    expected_ack_count_[pos].store(1, std::memory_order_release);
    current_ack_count_[pos].store(0, std::memory_order_release);
    packet_sizes_[pos].store(0, std::memory_order_release);

    // A sender may take the slot as soon as the base moves past it.
    base_seq_num_.store(++base, std::memory_order_release);
  }
}
