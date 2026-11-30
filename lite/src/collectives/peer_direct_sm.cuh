#pragma once
// Weak-store direct SM-push collectives for direct same-host peers (2..32
// ranks, FP32 and BF16, eager and owned CUDA graphs, arbitrary 4B/2B
// alignment, odd counts, in-place and out-of-place):
//   - Power-of-2 ranks (16 KiB..512 KiB): topology-ordered Hypercube with
//     minimum cross-socket volume:
//       * AllGather:     outermost (SYS) -> innermost (PIX/NODE), sending
//                        1/ranks per GPU across SYS and 1/2 across PIX/NODE.
//       * ReduceScatter: innermost (PIX/NODE) -> outermost (SYS), sending
//                        1/2 across PIX/NODE and 1/ranks per GPU across SYS.
//       * AllReduce:     innermost -> outermost RS, fused turnaround, then
//                        outermost -> innermost AG.
//   - Non-power-of-2 ranks (8 KiB..64 KiB AG/RS): 1-hop weak-store A2A.
//
// Uses coherent streaming loads (ld.global.cs) and weak no-allocate remote
// PCIe stores (st.global.L1::no_allocate) followed by a single release flag,
// avoiding strong-sys store serialization on pre-Blackwell PCIe GPUs (e.g.,
// Ada sm_89) while eliminating (ranks - 1) ring hops in the medium regime.
#include "uccl_lite/collective_types.hpp"
#include "uccl_lite/collectives.h"
#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace uccl_lite::peer_direct_sm {

constexpr int kA2aCtas = 8;
constexpr int kA2aThreads = 256;
constexpr int kHcCtas = 8;
constexpr int kHcThreads = 256;
constexpr int kMaxRanks = 32;
constexpr int kMaxLevels = 5;  // up to 32 ranks
constexpr size_t kMaxA2aBytes = 64UL << 10;
constexpr size_t kMaxHcBytes = 512UL << 10;
constexpr size_t kFlagStrideU64 = 16;  // 128B per flag slot

struct Layout {
  size_t offset = 0;
  size_t a2aMaxShardBytes = 0;
  size_t a2aBankBytes = 0;
  size_t a2aDataOffset = 0;
  size_t a2aFlagOffset = 0;

  // Hypercube staging: 2 banks x 3 planes (rxA, rxB, localScratch) for
  // AR/AG/RS.
  size_t hcPlaneBytes = 0;
  size_t hcBankBytes = 0;
  size_t hcDataOffset = 0;
  size_t hcFlagOffset = 0;  // shared kHcCtas * 2 * levels for AR/AG/RS

  size_t bytes = 0;
  bool powerOfTwo = false;
  int levels = 0;
};

inline Layout computeLayout(size_t capacity, int ranks, ScalarType dtype) {
  Layout l{};
  if (ranks < 2 || ranks > kMaxRanks || capacity < (8UL << 10)) return l;
  l.powerOfTwo = (ranks & (ranks - 1)) == 0;
  if (l.powerOfTwo) {
    for (int r = ranks; r > 1; r >>= 1) ++l.levels;
  }
  size_t scalar = scalarBytes(dtype);
  auto align256 = [](size_t v) { return (v + 255) & ~size_t(255); };
  size_t cursor = 0;

  // 1-hop A2A fallback for non-power-of-2 ranks (<= 64 KiB).
  if (!l.powerOfTwo) {
    size_t a2aCap = std::min(capacity, kMaxA2aBytes);
    size_t a2aMaxElemsPerRank = a2aCap / (scalar * size_t(ranks)) + 8;
    size_t a2aShardWire = align256(a2aMaxElemsPerRank * sizeof(float) + 256);
    l.a2aMaxShardBytes = a2aShardWire;
    l.a2aBankBytes = size_t(ranks) * a2aShardWire;
    l.a2aDataOffset = cursor;
    cursor = align256(cursor + 2 * l.a2aBankBytes);
    l.a2aFlagOffset = cursor;
    cursor = align256(cursor + size_t(kA2aCtas) * size_t(ranks) *
                                   kFlagStrideU64 * sizeof(uint64_t));
  }

  // Topology-ordered Hypercube staging for power-of-2 ranks (<= 512 KiB).
  if (l.powerOfTwo) {
    size_t hcCap = std::min(capacity, kMaxHcBytes);
    size_t hcMaxElems = hcCap / scalar;
    // Allow per-rank shard padding up to +8 elements per rank for arbitrary
    // odd counts in AG/RS.
    l.hcPlaneBytes =
        align256((hcMaxElems + size_t(ranks) * 8) * sizeof(float) + 256);
    l.hcBankBytes = 3 * l.hcPlaneBytes;
    l.hcDataOffset = cursor;
    cursor = align256(cursor + 2 * l.hcBankBytes);
    l.hcFlagOffset = cursor;
    cursor = align256(cursor + size_t(kHcCtas) * 2 * size_t(l.levels) *
                                   kFlagStrideU64 * sizeof(uint64_t));
  }

  l.bytes = cursor;
  return l;
}

inline bool supports(Layout const& l, NetworkOperation op, ScalarType dtype,
                     size_t count, int ranks) {
  if (!l.bytes || !count || ranks < 2 || ranks > kMaxRanks) return false;
  size_t scalar = scalarBytes(dtype);
  if (op == NetworkOperation::AllGather ||
      op == NetworkOperation::ReduceScatter) {
    size_t completeBytes = count * scalar * size_t(ranks);
    if (l.powerOfTwo && l.hcPlaneBytes) {
      size_t minBytes =
          (op == NetworkOperation::AllGather) ? (8UL << 10) : (16UL << 10);
      if (completeBytes < minBytes || completeBytes > kMaxHcBytes) return false;
      size_t shardStride = (count + 7) & ~size_t(7);
      size_t wireElem =
          (op == NetworkOperation::AllGather) ? scalar : sizeof(float);
      return size_t(ranks) * shardStride * wireElem <= l.hcPlaneBytes;
    }
    if (!l.a2aMaxShardBytes) return false;
    if (completeBytes < (8UL << 10) || completeBytes > kMaxA2aBytes)
      return false;
    size_t wireBytes =
        count * (op == NetworkOperation::AllGather ? scalar : sizeof(float));
    return wireBytes <= l.a2aMaxShardBytes;
  }
  if (op == NetworkOperation::AllReduce) {
    if (!l.powerOfTwo || !l.hcPlaneBytes) return false;
    size_t completeBytes = count * scalar;
    if (completeBytes < (16UL << 10) || completeBytes > kMaxHcBytes)
      return false;
    size_t unit = size_t(ranks) * 4;
    if (count < unit || (count % unit) != 0) return false;
    return count * sizeof(float) <= l.hcPlaneBytes;
  }
  return false;
}

__device__ __forceinline__ float4 ldStreamF4(float4 const* ptr) {
  float4 v;
  asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void stRemoteF4(float4* ptr, float4 v) {
  asm volatile("st.global.L1::no_allocate.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

__device__ __forceinline__ uint4 ldStreamU4(uint4 const* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void stRemoteU4(uint4* ptr, uint4 v) {
  asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void stReleaseSys(uint64_t* ptr, uint64_t val) {
  asm volatile("st.release.sys.global.u64 [%0], %1;"
               :
               : "l"(ptr), "l"(val)
               : "memory");
}

__device__ __forceinline__ void waitAcquireSys(uint64_t const* ptr,
                                               uint64_t target) {
  uint64_t v = 0;
  do {
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                 : "=l"(v)
                 : "l"(ptr)
                 : "memory");
  } while (v < target);
}

__device__ __forceinline__ float4 unpackBf16x4(uint2 v) {
  __nv_bfloat162 lo = *reinterpret_cast<__nv_bfloat162 const*>(&v.x);
  __nv_bfloat162 hi = *reinterpret_cast<__nv_bfloat162 const*>(&v.y);
  float2 f0 = __bfloat1622float2(lo);
  float2 f1 = __bfloat1622float2(hi);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ uint2 packBf16x4(float4 f) {
  __nv_bfloat162 lo = __floats2bfloat162_rn(f.x, f.y);
  __nv_bfloat162 hi = __floats2bfloat162_rn(f.z, f.w);
  uint2 r;
  r.x = *reinterpret_cast<unsigned int const*>(&lo);
  r.y = *reinterpret_cast<unsigned int const*>(&hi);
  return r;
}

__device__ __forceinline__ float4 addF4(float4 a, float4 b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

template <class T>
__device__ __forceinline__ void pushRemoteTyped(T* __restrict__ dst,
                                                T const* __restrict__ src,
                                                size_t len, int tid, int nth) {
  if constexpr (sizeof(T) == 4) {
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) &
         15u) == 0) {
      size_t n4 = len >> 2;
      auto* d4 = reinterpret_cast<float4*>(dst);
      auto const* s4 = reinterpret_cast<float4 const*>(src);
      for (size_t i = tid; i < n4; i += nth)
        stRemoteF4(d4 + i, ldStreamF4(s4 + i));
      for (size_t k = (n4 << 2) + tid; k < len; k += nth) dst[k] = src[k];
      return;
    }
  } else {
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) &
         15u) == 0) {
      size_t n8 = len >> 3;
      auto* d4 = reinterpret_cast<uint4*>(dst);
      auto const* s4 = reinterpret_cast<uint4 const*>(src);
      for (size_t i = tid; i < n8; i += nth)
        stRemoteU4(d4 + i, ldStreamU4(s4 + i));
      for (size_t k = (n8 << 3) + tid; k < len; k += nth) dst[k] = src[k];
      return;
    }
  }
  for (size_t k = tid; k < len; k += nth) dst[k] = src[k];
}

template <class T>
__device__ __forceinline__ void pushRemoteAsFloat(float* __restrict__ dst,
                                                  T const* __restrict__ src,
                                                  size_t len, int tid,
                                                  int nth) {
  if constexpr (sizeof(T) == 4) {
    pushRemoteTyped<float>(dst, src, len, tid, nth);
  } else {
    if (((reinterpret_cast<uintptr_t>(dst) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(src) & 7u) == 0)) {
      size_t n4 = len >> 2;
      auto* d4 = reinterpret_cast<float4*>(dst);
      auto const* s2 = reinterpret_cast<uint2 const*>(src);
      for (size_t i = tid; i < n4; i += nth)
        stRemoteF4(d4 + i, unpackBf16x4(s2[i]));
      for (size_t k = (n4 << 2) + tid; k < len; k += nth)
        dst[k] = __bfloat162float(src[k]);
      return;
    }
    for (size_t k = tid; k < len; k += nth) dst[k] = __bfloat162float(src[k]);
  }
}

template <class T>
__device__ __forceinline__ void copyLocalTyped(T* __restrict__ dst,
                                               T const* __restrict__ src,
                                               size_t len, int tid, int nth) {
  if constexpr (sizeof(T) == 4) {
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) &
         15u) == 0) {
      size_t n4 = len >> 2;
      auto* d4 = reinterpret_cast<float4*>(dst);
      auto const* s4 = reinterpret_cast<float4 const*>(src);
      for (size_t i = tid; i < n4; i += nth) d4[i] = ldStreamF4(s4 + i);
      for (size_t k = (n4 << 2) + tid; k < len; k += nth) dst[k] = src[k];
      return;
    }
  } else {
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) &
         15u) == 0) {
      size_t n8 = len >> 3;
      auto* d4 = reinterpret_cast<uint4*>(dst);
      auto const* s4 = reinterpret_cast<uint4 const*>(src);
      for (size_t i = tid; i < n8; i += nth) d4[i] = ldStreamU4(s4 + i);
      for (size_t k = (n8 << 3) + tid; k < len; k += nth) dst[k] = src[k];
      return;
    }
  }
  for (size_t k = tid; k < len; k += nth) dst[k] = src[k];
}

template <class T>
__device__ __forceinline__ void addLocalFromInputFloat(
    float* __restrict__ dst, T const* __restrict__ a,
    float const* __restrict__ b, size_t len, int tid, int nth) {
  if constexpr (sizeof(T) == 4) {
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(a) |
          reinterpret_cast<uintptr_t>(b)) &
         15u) == 0) {
      size_t n4 = len >> 2;
      auto* d4 = reinterpret_cast<float4*>(dst);
      auto const* a4 = reinterpret_cast<float4 const*>(a);
      auto const* b4 = reinterpret_cast<float4 const*>(b);
      for (size_t i = tid; i < n4; i += nth)
        d4[i] = addF4(ldStreamF4(a4 + i), ldStreamF4(b4 + i));
      for (size_t k = (n4 << 2) + tid; k < len; k += nth) dst[k] = a[k] + b[k];
      return;
    }
    for (size_t k = tid; k < len; k += nth) dst[k] = a[k] + b[k];
  } else {
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(b)) &
         15u) == 0 &&
        (reinterpret_cast<uintptr_t>(a) & 7u) == 0) {
      size_t n4 = len >> 2;
      auto* d4 = reinterpret_cast<float4*>(dst);
      auto const* a2 = reinterpret_cast<uint2 const*>(a);
      auto const* b4 = reinterpret_cast<float4 const*>(b);
      for (size_t i = tid; i < n4; i += nth)
        d4[i] = addF4(unpackBf16x4(a2[i]), ldStreamF4(b4 + i));
      for (size_t k = (n4 << 2) + tid; k < len; k += nth)
        dst[k] = __bfloat162float(a[k]) + b[k];
      return;
    }
    for (size_t k = tid; k < len; k += nth)
      dst[k] = __bfloat162float(a[k]) + b[k];
  }
}

__device__ __forceinline__ void addInPlaceFloat(float* __restrict__ dst,
                                                float const* __restrict__ b,
                                                size_t len, int tid, int nth) {
  if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(b)) &
       15u) == 0) {
    size_t n4 = len >> 2;
    auto* d4 = reinterpret_cast<float4*>(dst);
    auto const* b4 = reinterpret_cast<float4 const*>(b);
    for (size_t i = tid; i < n4; i += nth)
      d4[i] = addF4(d4[i], ldStreamF4(b4 + i));
    for (size_t k = (n4 << 2) + tid; k < len; k += nth) dst[k] += b[k];
    return;
  }
  for (size_t k = tid; k < len; k += nth) dst[k] += b[k];
}

template <class T>
__device__ __forceinline__ void storeFinalFromFloat(T* __restrict__ dst,
                                                    float const* __restrict__ a,
                                                    float const* __restrict__ b,
                                                    size_t len, int tid,
                                                    int nth) {
  if constexpr (sizeof(T) == 4) {
    addLocalFromInputFloat<float>(dst, a, b, len, tid, nth);
  } else {
    if (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) &
         15u) == 0 &&
        (reinterpret_cast<uintptr_t>(dst) & 7u) == 0) {
      size_t n4 = len >> 2;
      auto* d2 = reinterpret_cast<uint2*>(dst);
      auto const* a4 = reinterpret_cast<float4 const*>(a);
      auto const* b4 = reinterpret_cast<float4 const*>(b);
      for (size_t i = tid; i < n4; i += nth)
        d2[i] = packBf16x4(addF4(a4[i], ldStreamF4(b4 + i)));
      for (size_t k = (n4 << 2) + tid; k < len; k += nth)
        dst[k] = __float2bfloat16_rn(a[k] + b[k]);
      return;
    }
    for (size_t k = tid; k < len; k += nth)
      dst[k] = __float2bfloat16_rn(a[k] + b[k]);
  }
}

// ============================================================================
// 1. Topology-Ordered Hypercube AllGather (SYS outermost -> PIX/NODE innermost)
//    Sends only 1/ranks per GPU across SYS, 2/ranks across NODE, ..., 1/2
//    across PIX! Total hops = log2(ranks).
// ============================================================================
template <class T>
__global__ void __launch_bounds__(kHcThreads)
    directHcAllGatherKernel(void* const* __restrict__ allocations,
                            Layout layout, uint64_t* __restrict__ ctaSeqs,
                            int const* __restrict__ rankOrder, int rank,
                            int mySlot, int ranks, int levels,
                            T const* __restrict__ input, T* __restrict__ output,
                            size_t count) {
  int const b = blockIdx.x;
  int const tid = threadIdx.x;

  __shared__ uint64_t sSeq;
  __shared__ char* sLocalBase;
  __shared__ char* sPeerBases[kMaxLevels];
  __shared__ int sRankOrder[kMaxRanks];
  if (tid == 0) {
    uint64_t seq = ctaSeqs[b] + 1;
    ctaSeqs[b] = seq;
    sSeq = seq;
    sLocalBase = static_cast<char*>(allocations[rank]) + layout.offset;
  }
  if (tid < levels) {
    int peerRank = rankOrder[mySlot ^ (1 << tid)];
    sPeerBases[tid] = static_cast<char*>(allocations[peerRank]) + layout.offset;
  }
  if (tid < ranks) sRankOrder[tid] = rankOrder[tid];
  __syncthreads();

  uint64_t const seq = sSeq;
  size_t const shardStride = (count + 7) & ~size_t(7);
  size_t const bankOff =
      layout.hcDataOffset + size_t(seq & 1) * layout.hcBankBytes;
  T* const localPlane = reinterpret_cast<T*>(sLocalBase + bankOff);
  auto* const localFlags =
      reinterpret_cast<uint64_t const*>(sLocalBase + layout.hcFlagOffset);

  // Partition [0, count) across kHcCtas CTAs.
  size_t chunk = (count + size_t(kHcCtas) - 1) / size_t(kHcCtas);
  chunk = (chunk + 7) & ~size_t(7);
  size_t elemBegin = size_t(b) * chunk;
  size_t elemEnd = elemBegin + chunk;
  if (elemEnd > count) elemEnd = count;
  size_t len = (elemBegin < elemEnd) ? (elemEnd - elemBegin) : 0;

  // Step 0: outermost level (levels - 1, SYS): push our own single shard
  // directly from caller input to peer's slot [mySlot], overlap local self-copy
  // to output[rank] and localPlane[mySlot].
  {
    int const level = levels - 1;
    char* peerBase = sPeerBases[level];
    T* remotePlane = reinterpret_cast<T*>(peerBase + bankOff);
    if (len) {
      pushRemoteTyped<T>(remotePlane + size_t(mySlot) * shardStride + elemBegin,
                         input + elemBegin, len, tid, kHcThreads);
    }
    __syncthreads();
    size_t flagIdx =
        (size_t(b) * 2 * size_t(levels) + size_t(level)) * kFlagStrideU64;
    if (tid == 0) {
      auto* peerFlags =
          reinterpret_cast<uint64_t*>(peerBase + layout.hcFlagOffset);
      stReleaseSys(peerFlags + flagIdx, seq);
    }
    // Overlap local copies while SYS flag is in flight!
    if (len) {
      if (levels > 1) {
        copyLocalTyped<T>(localPlane + size_t(mySlot) * shardStride + elemBegin,
                          input + elemBegin, len, tid, kHcThreads);
      }
      T* selfOut = output + size_t(rank) * count + elemBegin;
      if (selfOut != input + elemBegin) {
        copyLocalTyped<T>(selfOut, input + elemBegin, len, tid, kHcThreads);
      }
    }
    if (tid == 0) waitAcquireSys(localFlags + flagIdx, seq);
    __syncthreads();

    int peerSlot = mySlot ^ (1 << level);
    if (len) {
      copyLocalTyped<T>(
          output + size_t(sRankOrder[peerSlot]) * count + elemBegin,
          localPlane + size_t(peerSlot) * shardStride + elemBegin, len, tid,
          kHcThreads);
    }
  }

  // Remaining levels: (levels - 2) down to 0 (NODE -> PIX).
  // After finishing level + 1, we hold all slots matching mySlot in bits
  // [0 .. level], i.e., every slot of the form (lowBits | (hi << (level + 1))).
  for (int level = levels - 2; level >= 0; --level) {
    char* peerBase = sPeerBases[level];
    T* remotePlane = reinterpret_cast<T*>(peerBase + bankOff);
    int numOwned = 1 << (levels - 1 - level);
    int lowMask = (1 << (level + 1)) - 1;
    int lowBits = mySlot & lowMask;

    if (len) {
      for (int h = 0; h < numOwned; ++h) {
        int s = lowBits | (h << (level + 1));
        size_t off = size_t(s) * shardStride + elemBegin;
        pushRemoteTyped<T>(remotePlane + off, localPlane + off, len, tid,
                           kHcThreads);
      }
    }
    __syncthreads();

    size_t flagIdx =
        (size_t(b) * 2 * size_t(levels) + size_t(level)) * kFlagStrideU64;
    if (tid == 0) {
      auto* peerFlags =
          reinterpret_cast<uint64_t*>(peerBase + layout.hcFlagOffset);
      stReleaseSys(peerFlags + flagIdx, seq);
      waitAcquireSys(localFlags + flagIdx, seq);
    }
    __syncthreads();

    int peerLow = lowBits ^ (1 << level);
    if (len) {
      for (int h = 0; h < numOwned; ++h) {
        int s = peerLow | (h << (level + 1));
        size_t off = size_t(s) * shardStride + elemBegin;
        copyLocalTyped<T>(output + size_t(sRankOrder[s]) * count + elemBegin,
                          localPlane + off, len, tid, kHcThreads);
      }
    }
    if (level > 0) __syncthreads();
  }
}

// ============================================================================
// 2. Topology-Ordered Hypercube ReduceScatter (PIX/NODE innermost -> SYS outer)
//    Sends 1/2 across PIX/NODE, ..., and only 1/ranks per GPU across SYS!
//    Full FP32 accumulation across all levels; single final BF16 rounding.
// ============================================================================
template <class T>
__global__ void __launch_bounds__(kHcThreads)
    directHcReduceScatterKernel(void* const* __restrict__ allocations,
                                Layout layout, uint64_t* __restrict__ ctaSeqs,
                                int const* __restrict__ rankOrder, int rank,
                                int mySlot, int ranks, int levels,
                                T const* __restrict__ input,
                                T* __restrict__ output, size_t count) {
  int const b = blockIdx.x;
  int const tid = threadIdx.x;

  __shared__ uint64_t sSeq;
  __shared__ char* sLocalBase;
  __shared__ char* sPeerBases[kMaxLevels];
  __shared__ int sRankOrder[kMaxRanks];
  if (tid == 0) {
    uint64_t seq = ctaSeqs[b] + 1;
    ctaSeqs[b] = seq;
    sSeq = seq;
    sLocalBase = static_cast<char*>(allocations[rank]) + layout.offset;
  }
  if (tid < levels) {
    int peerRank = rankOrder[mySlot ^ (1 << tid)];
    sPeerBases[tid] = static_cast<char*>(allocations[peerRank]) + layout.offset;
  }
  if (tid < ranks) sRankOrder[tid] = rankOrder[tid];
  __syncthreads();

  uint64_t const seq = sSeq;
  size_t const shardStride = (count + 7) & ~size_t(7);
  size_t const bankOff =
      layout.hcDataOffset + size_t(seq & 1) * layout.hcBankBytes;
  // Plane 0: remote RS receive buffer; Plane 1: local FP32 running sums.
  float* const localRx = reinterpret_cast<float*>(sLocalBase + bankOff);
  float* const localAcc =
      reinterpret_cast<float*>(sLocalBase + bankOff + layout.hcPlaneBytes);
  auto* const localFlags =
      reinterpret_cast<uint64_t const*>(sLocalBase + layout.hcFlagOffset);

  size_t chunk = (count + size_t(kHcCtas) - 1) / size_t(kHcCtas);
  chunk = (chunk + 7) & ~size_t(7);
  size_t elemBegin = size_t(b) * chunk;
  size_t elemEnd = elemBegin + chunk;
  if (elemEnd > count) elemEnd = count;
  size_t len = (elemBegin < elemEnd) ? (elemEnd - elemBegin) : 0;

  // Level 0 .. levels - 1 (bit 0 = PIX/NODE first, bit levels - 1 = SYS last).
  // At level l, we hold partial sums for all slots matching mySlot in bits
  // [0 .. l - 1]. We keep those matching bit l of mySlot and send the other
  // half (matching bit l ^ 1) to peer = mySlot ^ (1 << l).
  for (int level = 0; level < levels; ++level) {
    char* peerBase = sPeerBases[level];
    float* remoteRx = reinterpret_cast<float*>(peerBase + bankOff);
    int numSend = 1 << (levels - 1 - level);
    int prevMask = (1 << level) - 1;
    int keepLow = mySlot & ((1 << (level + 1)) - 1);
    int sendLow =
        (mySlot & prevMask) | (((mySlot ^ (1 << level)) & (1 << level)));

    int rxSlotBase = ranks - (ranks >> level);
    if (len) {
      for (int h = 0; h < numSend; ++h) {
        int s = sendLow | (h << (level + 1));
        size_t accOff = size_t(s) * shardStride + elemBegin;
        size_t rxOff = size_t(rxSlotBase + h) * shardStride + elemBegin;
        if (level == 0) {
          pushRemoteAsFloat<T>(
              remoteRx + rxOff,
              input + size_t(sRankOrder[s]) * count + elemBegin, len, tid,
              kHcThreads);
        } else {
          pushRemoteTyped<float>(remoteRx + rxOff, localAcc + accOff, len, tid,
                                 kHcThreads);
        }
      }
    }
    __syncthreads();

    size_t flagIdx =
        (size_t(b) * 2 * size_t(levels) + size_t(level)) * kFlagStrideU64;
    if (tid == 0) {
      auto* peerFlags =
          reinterpret_cast<uint64_t*>(peerBase + layout.hcFlagOffset);
      stReleaseSys(peerFlags + flagIdx, seq);
      waitAcquireSys(localFlags + flagIdx, seq);
    }
    __syncthreads();

    if (len) {
      if (level == levels - 1) {
        size_t accOff = size_t(mySlot) * shardStride + elemBegin;
        size_t rxOff = size_t(rxSlotBase) * shardStride + elemBegin;
        if (level == 0) {
          if constexpr (sizeof(T) == 4) {
            addLocalFromInputFloat<float>(
                output + elemBegin, input + size_t(rank) * count + elemBegin,
                localRx + rxOff, len, tid, kHcThreads);
          } else {
            addLocalFromInputFloat<T>(localAcc + accOff,
                                      input + size_t(rank) * count + elemBegin,
                                      localRx + rxOff, len, tid, kHcThreads);
            for (size_t k = tid; k < len; k += kHcThreads)
              output[elemBegin + k] = __float2bfloat16_rn(localAcc[accOff + k]);
          }
        } else {
          storeFinalFromFloat<T>(output + elemBegin, localAcc + accOff,
                                 localRx + rxOff, len, tid, kHcThreads);
        }
      } else {
        for (int h = 0; h < numSend; ++h) {
          int s = keepLow | (h << (level + 1));
          size_t accOff = size_t(s) * shardStride + elemBegin;
          size_t rxOff = size_t(rxSlotBase + h) * shardStride + elemBegin;
          if (level == 0) {
            addLocalFromInputFloat<T>(
                localAcc + accOff,
                input + size_t(sRankOrder[s]) * count + elemBegin,
                localRx + rxOff, len, tid, kHcThreads);
          } else {
            addInPlaceFloat(localAcc + accOff, localRx + rxOff, len, tid,
                            kHcThreads);
          }
        }
      }
    }
    if (level + 1 < levels) __syncthreads();
  }
}

// ============================================================================
// 3. Topology-Ordered Hypercube AllReduce (16K..512K, kHcCtas=8 x 256t)
//    RS: bit 0 (PIX/NODE) -> bit levels-1 (SYS), then AG: SYS -> PIX/NODE.
// ============================================================================
template <class T>
__global__ void __launch_bounds__(kHcThreads)
    directHcAllReduceKernel(void* const* __restrict__ allocations,
                            Layout layout, uint64_t* __restrict__ ctaSeqs,
                            int const* __restrict__ rankOrder, int rank,
                            int mySlot, int ranks, int levels,
                            T const* __restrict__ input, T* __restrict__ output,
                            size_t count) {
  int const b = blockIdx.x;
  int const tid = threadIdx.x;

  __shared__ uint64_t sSeq;
  __shared__ char* sLocalBase;
  __shared__ char* sPeerBases[kMaxLevels];
  if (tid == 0) {
    uint64_t seq = ctaSeqs[b] + 1;
    ctaSeqs[b] = seq;
    sSeq = seq;
    sLocalBase = static_cast<char*>(allocations[rank]) + layout.offset;
  }
  if (tid < levels) {
    int peerRank = rankOrder[mySlot ^ (1 << tid)];
    sPeerBases[tid] = static_cast<char*>(allocations[peerRank]) + layout.offset;
  }
  __syncthreads();

  uint64_t const seq = sSeq;
  size_t const bankOff =
      layout.hcDataOffset + size_t(seq & 1) * layout.hcBankBytes;
  float* const localRsPlane = reinterpret_cast<float*>(sLocalBase + bankOff);
  char* const localAgBase = sLocalBase + bankOff + layout.hcPlaneBytes;
  float* const localScratch =
      reinterpret_cast<float*>(sLocalBase + bankOff + 2 * layout.hcPlaneBytes);
  auto* const localFlags =
      reinterpret_cast<uint64_t const*>(sLocalBase + layout.hcFlagOffset);

  size_t const unit = size_t(ranks) * 4;
  size_t const totalUnits = count / unit;
  size_t const uBegin = (totalUnits * size_t(b)) / size_t(kHcCtas);
  size_t const uEnd = (totalUnits * size_t(b + 1)) / size_t(kHcCtas);
  size_t const tileElems = (uEnd - uBegin) * unit;
  size_t const tileStart = uBegin * unit;

  size_t segBase = tileStart;
  size_t segN = tileElems;

  // Phase 1: ReduceScatter (levels 0 .. levels - 1)
  for (int level = 0; level < levels; ++level) {
    char* peerBase = sPeerBases[level];
    size_t half = segN >> 1;
    size_t bit = size_t((mySlot >> level) & 1);
    size_t keepBase = segBase + bit * half;
    size_t sendBase = segBase + (bit ^ 1) * half;

    size_t planeOff = (count - (count >> level)) + (tileStart >> (level + 1));
    float* remoteTx = reinterpret_cast<float*>(peerBase + bankOff) + planeOff;
    float const* localRx = localRsPlane + planeOff;

    if (half) {
      if (level == 0) {
        pushRemoteAsFloat<T>(remoteTx, input + sendBase, half, tid, kHcThreads);
      } else if constexpr (sizeof(T) == 4) {
        pushRemoteTyped<float>(remoteTx, output + sendBase, half, tid,
                               kHcThreads);
      } else {
        pushRemoteTyped<float>(remoteTx, localScratch + sendBase, half, tid,
                               kHcThreads);
      }
    }
    __syncthreads();

    size_t flagIdx =
        (size_t(b) * 2 * size_t(levels) + size_t(level)) * kFlagStrideU64;
    if (tid == 0) {
      auto* peerFlags =
          reinterpret_cast<uint64_t*>(peerBase + layout.hcFlagOffset);
      stReleaseSys(peerFlags + flagIdx, seq);
      waitAcquireSys(localFlags + flagIdx, seq);
    }
    __syncthreads();

    if (half) {
      if (level == 0) {
        if constexpr (sizeof(T) == 4) {
          addLocalFromInputFloat<float>(output + keepBase, input + keepBase,
                                        localRx, half, tid, kHcThreads);
        } else {
          addLocalFromInputFloat<T>(localScratch + keepBase, input + keepBase,
                                    localRx, half, tid, kHcThreads);
        }
      } else {
        if constexpr (sizeof(T) == 4) {
          addInPlaceFloat(output + keepBase, localRx, half, tid, kHcThreads);
        } else {
          addInPlaceFloat(localScratch + keepBase, localRx, half, tid,
                          kHcThreads);
        }
      }
    }
    __syncthreads();

    segBase = keepBase;
    segN = half;
  }

  if constexpr (sizeof(T) == 2) {
    if (segN) {
      T* out = output + segBase;
      float const* src = localScratch + segBase;
      if ((reinterpret_cast<uintptr_t>(out) & 7u) == 0) {
        size_t n4 = segN >> 2;
        auto* out2 = reinterpret_cast<uint2*>(out);
        auto const* s4 = reinterpret_cast<float4 const*>(src);
        for (size_t i = tid; i < n4; i += kHcThreads)
          out2[i] = packBf16x4(s4[i]);
      } else {
        for (size_t k = tid; k < segN; k += kHcThreads)
          out[k] = __float2bfloat16_rn(src[k]);
      }
      __syncthreads();
    }
  }

  // Phase 2: AllGather (levels - 1 down to 0)
  for (int level = levels - 1; level >= 0; --level) {
    char* peerBase = sPeerBases[level];
    bool upper = ((mySlot >> level) & 1) != 0;
    size_t otherBase = upper ? (segBase - segN) : (segBase + segN);

    size_t planeOff = (count - (count >> level)) + (tileStart >> (level + 1));
    T* remoteAg =
        reinterpret_cast<T*>(peerBase + bankOff + layout.hcPlaneBytes) +
        planeOff;
    T const* localAg = reinterpret_cast<T const*>(localAgBase) + planeOff;

    if (segN)
      pushRemoteTyped<T>(remoteAg, output + segBase, segN, tid, kHcThreads);
    __syncthreads();

    size_t flagIdx =
        (size_t(b) * 2 * size_t(levels) + size_t(levels) + size_t(level)) *
        kFlagStrideU64;
    if (tid == 0) {
      auto* peerFlags =
          reinterpret_cast<uint64_t*>(peerBase + layout.hcFlagOffset);
      stReleaseSys(peerFlags + flagIdx, seq);
      waitAcquireSys(localFlags + flagIdx, seq);
    }
    __syncthreads();

    if (segN)
      copyLocalTyped<T>(output + otherBase, localAg, segN, tid, kHcThreads);
    if (level > 0) __syncthreads();

    if (upper) segBase = otherBase;
    segN <<= 1;
  }
}

// 1-Hop A2A fallback for non-power-of-2 ranks (<= 64 KiB AG/RS).
template <NetworkOperation Op, class T>
__global__ void __launch_bounds__(kA2aThreads)
    directA2aKernel(void* const* __restrict__ allocations, Layout layout,
                    uint64_t* __restrict__ ctaSeqs, int rank, int ranks,
                    T const* __restrict__ input, T* __restrict__ output,
                    size_t count) {
  int const b = blockIdx.x;
  int const tid = threadIdx.x;

  __shared__ uint64_t sSeq;
  __shared__ char* sPeers[kMaxRanks];
  if (tid == 0) {
    uint64_t seq = ctaSeqs[b] + 1;
    ctaSeqs[b] = seq;
    sSeq = seq;
  }
  if (tid < ranks)
    sPeers[tid] = static_cast<char*>(allocations[tid]) + layout.offset;
  __syncthreads();

  uint64_t const seq = sSeq;
  size_t const bankOff =
      layout.a2aDataOffset + size_t(seq & 1) * layout.a2aBankBytes;

  size_t chunk = (count + size_t(kA2aCtas) - 1) / size_t(kA2aCtas);
  chunk = (chunk + 7) & ~size_t(7);
  size_t elemBegin = size_t(b) * chunk;
  size_t elemEnd = elemBegin + chunk;
  if (elemEnd > count) elemEnd = count;
  size_t len = (elemBegin < elemEnd) ? (elemEnd - elemBegin) : 0;

  if (len) {
    int dst = rank;
    for (int d = 1; d < ranks; ++d) {
      if (++dst == ranks) dst = 0;
      char* remoteSlot =
          sPeers[dst] + bankOff + size_t(rank) * layout.a2aMaxShardBytes;
      if constexpr (Op == NetworkOperation::AllGather) {
        pushRemoteTyped<T>(reinterpret_cast<T*>(remoteSlot) + elemBegin,
                           input + elemBegin, len, tid, kA2aThreads);
      } else {
        pushRemoteAsFloat<T>(reinterpret_cast<float*>(remoteSlot) + elemBegin,
                             input + size_t(dst) * count + elemBegin, len, tid,
                             kA2aThreads);
      }
    }
  }
  __syncthreads();

  if (tid < ranks - 1) {
    int dst = rank + 1 + tid;
    if (dst >= ranks) dst -= ranks;
    auto* remoteFlags =
        reinterpret_cast<uint64_t*>(sPeers[dst] + layout.a2aFlagOffset);
    size_t idx = (size_t(b) * size_t(ranks) + size_t(rank)) * kFlagStrideU64;
    stReleaseSys(remoteFlags + idx, seq);
  }

  if constexpr (Op == NetworkOperation::AllGather) {
    if (len) {
      T* selfOut = output + size_t(rank) * count + elemBegin;
      if (selfOut != input + elemBegin)
        copyLocalTyped<T>(selfOut, input + elemBegin, len, tid, kA2aThreads);
    }
  }

  if (tid < ranks - 1) {
    int src = rank - 1 - tid;
    if (src < 0) src += ranks;
    auto* localFlags =
        reinterpret_cast<uint64_t const*>(sPeers[rank] + layout.a2aFlagOffset);
    size_t idx = (size_t(b) * size_t(ranks) + size_t(src)) * kFlagStrideU64;
    waitAcquireSys(localFlags + idx, seq);
  }
  __syncthreads();

  if (!len) return;
  char* localBank = sPeers[rank] + bankOff;
  if constexpr (Op == NetworkOperation::AllGather) {
    int src = rank;
    for (int d = 1; d < ranks; ++d) {
      if (--src < 0) src = ranks - 1;
      auto const* srcPtr =
          reinterpret_cast<T const*>(localBank +
                                     size_t(src) * layout.a2aMaxShardBytes) +
          elemBegin;
      copyLocalTyped<T>(output + size_t(src) * count + elemBegin, srcPtr, len,
                        tid, kA2aThreads);
    }
  } else {
    T const* selfIn = input + size_t(rank) * count + elemBegin;
    T* out = output + elemBegin;
    for (size_t k = tid; k < len; k += kA2aThreads) {
      float acc =
          (sizeof(T) == 4) ? float(selfIn[k]) : __bfloat162float(selfIn[k]);
      int src = rank;
      for (int d = 1; d < ranks; ++d) {
        if (--src < 0) src = ranks - 1;
        auto const* pf =
            reinterpret_cast<float const*>(
                localBank + size_t(src) * layout.a2aMaxShardBytes) +
            elemBegin;
        acc += pf[k];
      }
      if constexpr (sizeof(T) == 4)
        out[k] = acc;
      else
        out[k] = __float2bfloat16_rn(acc);
    }
  }
}

inline cudaError_t launch(void* const* allocations, Layout const& layout,
                          uint64_t* a2aSeqs, uint64_t* hcSeqs,
                          int const* deviceRankOrder, int rank, int mySlot,
                          int ranks, ScalarType dtype, NetworkOperation op,
                          void const* input, void* output, size_t count,
                          cudaStream_t stream) {
  auto launchTyped = [&](auto tag) {
    using T = decltype(tag);
    auto const* in = static_cast<T const*>(input);
    auto* out = static_cast<T*>(output);
    if (op == NetworkOperation::AllReduce) {
      directHcAllReduceKernel<T><<<kHcCtas, kHcThreads, 0, stream>>>(
          allocations, layout, hcSeqs, deviceRankOrder, rank, mySlot, ranks,
          layout.levels, in, out, count);
    } else if (layout.powerOfTwo && layout.hcPlaneBytes) {
      if (op == NetworkOperation::AllGather) {
        directHcAllGatherKernel<T><<<kHcCtas, kHcThreads, 0, stream>>>(
            allocations, layout, hcSeqs, deviceRankOrder, rank, mySlot, ranks,
            layout.levels, in, out, count);
      } else {
        directHcReduceScatterKernel<T><<<kHcCtas, kHcThreads, 0, stream>>>(
            allocations, layout, hcSeqs, deviceRankOrder, rank, mySlot, ranks,
            layout.levels, in, out, count);
      }
    } else if (op == NetworkOperation::AllGather) {
      directA2aKernel<NetworkOperation::AllGather, T>
          <<<kA2aCtas, kA2aThreads, 0, stream>>>(allocations, layout, a2aSeqs,
                                                 rank, ranks, in, out, count);
    } else {
      directA2aKernel<NetworkOperation::ReduceScatter, T>
          <<<kA2aCtas, kA2aThreads, 0, stream>>>(allocations, layout, a2aSeqs,
                                                 rank, ranks, in, out, count);
    }
  };
  if (dtype == ScalarType::Float32)
    launchTyped(float{});
  else
    launchTyped(__nv_bfloat16{});
  return cudaGetLastError();
}

}  // namespace uccl_lite::peer_direct_sm
