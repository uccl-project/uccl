#pragma once
#include <atomic>
#include <bitset>
#include <mutex>
#include <unordered_set>
#include <vector>

class BitmapPacketTracker {
 private:
  static constexpr size_t WINDOW_SIZE = 65536;
  std::vector<bool> ack_bitmap_;
  uint32_t base_seq_num_;
  uint32_t next_seq_num_;

 public:
  BitmapPacketTracker(uint32_t initial_seq = 0);

  uint32_t send_packet();

  void acknowledge(uint32_t seq_num);

  bool is_acknowledged(uint32_t seq_num) const;

  std::vector<uint32_t> get_unacknowledged_packets() const;

 private:
  void slide_window();
};

class AtomicBitmapPacketTracker {
 private:
  static constexpr size_t WINDOW_SIZE = 65536;
  std::vector<std::atomic<bool>> ack_bitmap_;
  std::vector<std::atomic<size_t>> packet_sizes_;  // Store packet sizes
  std::atomic<uint32_t> base_seq_num_;
  std::atomic<uint32_t> next_seq_num_;

 public:
  AtomicBitmapPacketTracker(uint32_t initial_seq = 0);

  uint32_t send_packet(size_t packet_size = 0);

  void acknowledge(uint32_t seq_num);

  bool is_acknowledged(uint32_t seq_num) const;

  std::vector<uint32_t> get_unacknowledged_packets() const;

  // Get the number of inflight (unacknowledged) packets
  uint32_t get_inflight_count() const;

  // Get the size of a specific packet
  size_t get_packet_size(uint32_t seq_num) const;

  // Get the total bytes of inflight (unacknowledged) packets
  size_t get_total_inflight_bytes() const;

 private:
  void slide_window();
};

class AtomicBitmapPacketTrackerMultiAck {
 private:
  static constexpr size_t WINDOW_SIZE = 65536;

  // The seq_num that last completed in each slot. A slot is never cleared, so a
  // completed seq_num cannot read as pending again while the base moves past
  // it.
  std::vector<std::atomic<uint32_t>> acked_seq_;

  // Expected ack count per seq_num
  std::vector<std::atomic<uint32_t>> expected_ack_count_;

  // Current ack count per seq_num
  std::vector<std::atomic<uint32_t>> current_ack_count_;

  // Packet sizes (for inflight bytes calculation)
  std::vector<std::atomic<size_t>> packet_sizes_;

  // Seq_nums with a failed work request. Kept apart from the window slots, so
  // that an outcome does not depend on how many sends ran before it was read.
  // Only failures add to it; any_failed_ keeps the lock off the good path.
  // An RC QP does not recover from a failed work request. An SRD QP goes on,
  // and the set grows by one ID per failed message. It is not trimmed: an ID
  // stays until it is reused after 2^32 sends, or until the endpoint is
  // destroyed.
  mutable std::mutex failed_mu_;
  std::unordered_set<uint32_t> failed_ids_;
  std::atomic<bool> any_failed_{false};

  // Held to move the base, so that no slot is cleared after its reuse, and to
  // change either ack count and compare the two. Otherwise the last ack and the
  // final expected count could each miss the other, and the seq_num would never
  // complete.
  std::mutex slide_mu_;
  std::atomic<uint32_t> base_seq_num_;
  std::atomic<uint32_t> next_seq_num_;

 public:
  AtomicBitmapPacketTrackerMultiAck(uint32_t initial_seq = 0);

  // Send a packet with expected number of ACKs required. Returns its seq_num,
  // or -1 if the window is full.
  int64_t send_packet(size_t packet_size = 0, uint32_t expected_ack = 1);

  // Take `count` consecutive seq_nums, all or none. Returns the first, or -1 if
  // the last one would be a full window ahead of the oldest pending seq_num:
  // such a seq_num would read as acknowledged before it completes. Call
  // init_packet() for each before posting it.
  int64_t reserve(uint32_t count);
  void init_packet(uint32_t seq_num, size_t packet_size,
                   uint32_t expected_ack = 1);

  // Acknowledge one “sub-ACK”. A failed sub-ACK still counts toward
  // completion, and marks the whole seq_num as failed.
  void acknowledge(uint32_t seq_num, bool failed = false);

  // Acknowledge one successful sub-ACK for each entry (a seq_num may repeat),
  // locking the window once instead of once per completed seq_num.
  void acknowledge_all(std::vector<uint32_t> const& seq_nums);

  bool update_expected_ack_count(uint32_t seq_num, uint32_t new_expected_ack);

  // Query if fully acked
  bool is_acknowledged(uint32_t seq_num) const;

  // Query if any sub-ACK of seq_num failed. Stays exact after the slot is
  // reused.
  bool is_failed(uint32_t seq_num) const;

  std::vector<uint32_t> get_unacknowledged_packets() const;

  uint32_t get_inflight_count() const;

  size_t get_packet_size(uint32_t seq_num) const;

  size_t get_total_inflight_bytes() const;

  // Update packet size for a seq_num that was registered with size 0.
  // Used when the actual size is known later (e.g. after popping from queue).
  void update_packet_size(uint32_t seq_num, size_t packet_size);

 private:
  // The caller of these holds slide_mu_ and has checked that seq_num is inside
  // the window.

  // Count one sub-ACK.
  void count_ack(uint32_t seq_num);

  // Mark seq_num as acknowledged if it has all the sub-ACKs it expects.
  void mark_if_complete(uint32_t seq_num);

  // Retire the oldest finished seq_nums.
  void slide_window();
};
