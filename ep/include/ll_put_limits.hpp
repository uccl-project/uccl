#pragma once
// Size limits of one low-latency put, shared by the dispatch kernel and the
// host test (no CUDA or verbs headers, so a plain C++ compiler can include it).
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define UCCL_LL_PUT_HOST_DEVICE __host__ __device__
#else
#define UCCL_LL_PUT_HOST_DEVICE
#endif

namespace uccl {

// TransferCmd::bytes (ring_buffer.cuh) is 24 bits wide.
static constexpr uint32_t kLLPutBytesMax = (1u << 24) - 1;
// The token count of a put travels in 13 bits of the command (ring_buffer.cuh,
// kLLNumTokensMax); put_nbi_warp checks it on every transport.
static constexpr uint32_t kLLPutTokensMax = (1u << 13) - 1;
// With the receiver barrier (EFA) the count also travels in the 12-bit
// NUM_TOKENS field of the write immediate (rdma.hpp, WriteImm).
static constexpr uint32_t kLLPutTokensMaxReceiverBarrier = (1u << 12) - 1;

// Most tokens of `bytes_per_token` bytes one put can carry: bounded by the
// byte budget and by the token count field of the transport. 0 means that not
// even one token fits.
UCCL_LL_PUT_HOST_DEVICE inline uint32_t ll_max_tokens_per_put(
    uint64_t bytes_per_token, bool receiver_barrier) {
  uint32_t const by_field =
      receiver_barrier ? kLLPutTokensMaxReceiverBarrier : kLLPutTokensMax;
  if (bytes_per_token == 0 || bytes_per_token > kLLPutBytesMax) return 0;
  uint64_t const by_bytes = kLLPutBytesMax / bytes_per_token;
  return static_cast<uint32_t>(by_bytes < by_field ? by_bytes : by_field);
}

}  // namespace uccl
