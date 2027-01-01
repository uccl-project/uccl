#pragma once
#include <cstdint>

// Send and recv WRs share one CQ, and bit 63 of a wr_id marks a recv WR. A send
// wr_id is the message seq in the low 32 bits; with congestion control the TSC
// id sits above it. Bit 62 marks a send WR that carries no message, so the TSC
// id has 30 bits.
inline constexpr uint64_t kRecvWrIdMask = 1ull << 63;
inline constexpr uint64_t kNoMessageWrIdMask = 1ull << 62;
inline constexpr uint32_t kTscIdMask = 0x3fffffffu;

// See RDMADataChannel::drain_unsignaled() and SendConnection::wait_for_peer().
inline constexpr uint64_t kDrainWrId = kNoMessageWrIdMask;
inline constexpr uint64_t kPeerProbeWrIdMask =
    kNoMessageWrIdMask | (1ull << 61);

inline uint64_t make_peer_probe_wr_id(uint32_t probe_id) {
  return kPeerProbeWrIdMask | probe_id;
}

inline bool is_peer_probe_wr_id(uint64_t wr_id) {
  return (wr_id & (kRecvWrIdMask | kPeerProbeWrIdMask)) == kPeerProbeWrIdMask;
}

inline uint64_t pack_send_wr_id(uint32_t tsc_id, uint32_t msg_seq) {
  return (static_cast<uint64_t>(tsc_id & kTscIdMask) << 32) | msg_seq;
}
inline uint32_t wr_id_msg_seq(uint64_t wr_id) {
  return static_cast<uint32_t>(wr_id);
}
inline uint32_t wr_id_tsc_id(uint64_t wr_id) {
  return static_cast<uint32_t>(wr_id >> 32);
}
