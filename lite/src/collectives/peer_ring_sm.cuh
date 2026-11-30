#pragma once
// Zero-proxy unidirectional SM Push Ring collectives for medium-size direct
// same-host peers (2..32 ranks, <=8 MiB complete tensor, FP32 and BF16,
// eager and owned CUDA graphs, arbitrary alignment, in-place and out-of-place).
//
// Design summary:
//   - Single-CTA per ring lane with 128-byte cache-line isolated IPC flags
//     and register-hoisted sequence counters.
//   - Coherent streaming PTX hints for PCIe write-combining: ld.global.cs for
//     loads, st.global.L1::no_allocate (weak) for remote PCIe stores, and
//     st.global.cs for local HBM writes.
//   - 1-step ring for <=512 KiB (overlapping remote push + signal with local
//     output copy) and 2-step sub-chunk pipelining for 1..8 MiB using a
//     disjoint flag bank so mixed-size and CUDA-graph replays stay isolated.

#include "uccl_lite/collective_types.hpp"
#include "uccl_lite/collectives.h"
#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace uccl_lite::peer_ring_sm {

constexpr int kMaxActiveLanes = 128;
constexpr int kPipeFlagBaseSlot = kMaxActiveLanes;  // 2-step bank: 2*128 slots
constexpr int kTotalFlagSlots = kMaxActiveLanes + 2 * kMaxActiveLanes;  // 384
constexpr int kFlagStrideU64 = 16;  // 128B L2 cache line per flag/seq slot
// peer_staged.cu allocates/zeroes kMaxLanes uint64_t entries for flags & seqs.
constexpr int kMaxLanes = kTotalFlagSlots * kFlagStrideU64;
constexpr int kThreads = 128;
constexpr size_t kMinCompleteBytes = 4UL << 10;
constexpr size_t kMaxCompleteBytes = 8UL << 20;

struct Layout {
  size_t planeBytes = 0;  // max bytes per plane (rs or ag)
  size_t rsOffset = 0;
  size_t agOffset = 0;
  size_t fwdFlagOffset = 0;  // kMaxLanes * uint64_t
  size_t ackFlagOffset = 0;  // kMaxLanes * uint64_t
  size_t totalBytes = 0;
};

inline Layout computeLayout(size_t capacity, int ranks) {
  Layout l{};
  if (ranks < 2 || ranks > 32 || capacity < kMinCompleteBytes) return l;
  size_t capped = std::min(capacity, kMaxCompleteBytes);
  size_t maxPerPlane =
      std::min<size_t>((16UL << 20) + 4096, capped * 2 + size_t(ranks) * 32);
  l.planeBytes = (maxPerPlane + 4095) & ~size_t(4095);
  l.rsOffset = 0;
  l.agOffset = l.planeBytes;
  l.fwdFlagOffset = 2 * l.planeBytes;
  l.ackFlagOffset = l.fwdFlagOffset + size_t(kMaxLanes) * sizeof(uint64_t);
  l.totalBytes =
      (l.ackFlagOffset + size_t(kMaxLanes) * sizeof(uint64_t) + 4095) &
      ~size_t(4095);
  return l;
}

__device__ __forceinline__ void stReleaseSys(uint64_t* ptr, uint64_t val) {
  asm volatile("st.release.sys.global.u64 [%0], %1;"
               :
               : "l"(ptr), "l"(val)
               : "memory");
}

__device__ __forceinline__ void waitAcquireSys(uint64_t const* ptr,
                                               uint64_t expected) {
  uint64_t v = 0;
  do {
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                 : "=l"(v)
                 : "l"(ptr)
                 : "memory");
  } while (v < expected);
}

// Streaming PTX load/store helpers: coherent evict-first loads and weak
// non-allocating remote PCIe stores to preserve full write-combining.
__device__ __forceinline__ float4 ldStreamF4(float4 const* ptr) {
  float4 v;
  asm("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ void stRemoteF4(float4* ptr, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("st.global.L1::no_allocate.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#else
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#endif
}

__device__ __forceinline__ void stLocalF4(float4* ptr, float4 v) { *ptr = v; }

__device__ __forceinline__ uint4 ldStreamU4(uint4 const* ptr) {
  uint4 v;
  asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ void stRemoteU4(uint4* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#endif
}

__device__ __forceinline__ void stLocalU4(uint4* ptr, uint4 v) { *ptr = v; }

__device__ __forceinline__ float decodeVal(float v) { return v; }
__device__ __forceinline__ float decodeVal(__nv_bfloat16 v) {
  return __bfloat162float(v);
}
template <class T>
__device__ __forceinline__ T encodeVal(float v);
template <>
__device__ __forceinline__ float encodeVal<float>(float v) {
  return v;
}
template <>
__device__ __forceinline__ __nv_bfloat16 encodeVal<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

__device__ __forceinline__ int decSlot(int slot, int ranks) {
  return (slot == 0) ? (ranks - 1) : (slot - 1);
}

template <class T, bool WriteLocal>
__device__ __forceinline__ void pushStream(T* __restrict__ remoteDst,
                                           T* __restrict__ localDst,
                                           T const* __restrict__ src,
                                           size_t len, int tid, int nth) {
  if constexpr (sizeof(T) == 4) {
    if ((((uintptr_t)remoteDst | (uintptr_t)src |
          (WriteLocal ? (uintptr_t)localDst : 0)) &
         15) == 0) {
      size_t n4 = len >> 2;
      auto* r4 = reinterpret_cast<float4*>(remoteDst);
      auto* l4 = reinterpret_cast<float4*>(localDst);
      auto const* s4 = reinterpret_cast<float4 const*>(src);
      size_t i = tid;
      size_t s1 = size_t(nth), s2 = s1 * 2, s3 = s1 * 3, s4step = s1 * 4;
      for (; i + s3 < n4; i += s4step) {
        float4 v0 = ldStreamF4(s4 + i);
        float4 v1 = ldStreamF4(s4 + i + s1);
        float4 v2 = ldStreamF4(s4 + i + s2);
        float4 v3 = ldStreamF4(s4 + i + s3);
        stRemoteF4(r4 + i, v0);
        stRemoteF4(r4 + i + s1, v1);
        stRemoteF4(r4 + i + s2, v2);
        stRemoteF4(r4 + i + s3, v3);
        if constexpr (WriteLocal) {
          l4[i] = v0;
          l4[i + s1] = v1;
          l4[i + s2] = v2;
          l4[i + s3] = v3;
        }
      }
      if (i + s1 < n4) {
        float4 v0 = ldStreamF4(s4 + i);
        float4 v1 = ldStreamF4(s4 + i + s1);
        stRemoteF4(r4 + i, v0);
        stRemoteF4(r4 + i + s1, v1);
        if constexpr (WriteLocal) {
          l4[i] = v0;
          l4[i + s1] = v1;
        }
        i += s2;
      }
      if (i < n4) {
        float4 v0 = ldStreamF4(s4 + i);
        stRemoteF4(r4 + i, v0);
        if constexpr (WriteLocal) l4[i] = v0;
      }
      for (size_t k = (n4 << 2) + tid; k < len; k += nth) {
        T v = src[k];
        remoteDst[k] = v;
        if constexpr (WriteLocal) localDst[k] = v;
      }
      return;
    }
  } else if constexpr (sizeof(T) == 2) {
    if ((((uintptr_t)remoteDst | (uintptr_t)src |
          (WriteLocal ? (uintptr_t)localDst : 0)) &
         15) == 0) {
      size_t n8 = len >> 3;
      auto* r4 = reinterpret_cast<uint4*>(remoteDst);
      auto* l4 = reinterpret_cast<uint4*>(localDst);
      auto const* s4 = reinterpret_cast<uint4 const*>(src);
      size_t i = tid;
      size_t stride2 = size_t(nth) * 2;
      for (; i + nth < n8; i += stride2) {
        uint4 v0 = ldStreamU4(s4 + i);
        uint4 v1 = ldStreamU4(s4 + i + nth);
        stRemoteU4(r4 + i, v0);
        stRemoteU4(r4 + i + nth, v1);
        if constexpr (WriteLocal) {
          stLocalU4(l4 + i, v0);
          stLocalU4(l4 + i + nth, v1);
        }
      }
      if (i < n8) {
        uint4 v0 = ldStreamU4(s4 + i);
        stRemoteU4(r4 + i, v0);
        if constexpr (WriteLocal) stLocalU4(l4 + i, v0);
      }
      for (size_t k = (n8 << 3) + tid; k < len; k += nth) {
        T v = src[k];
        remoteDst[k] = v;
        if constexpr (WriteLocal) localDst[k] = v;
      }
      return;
    }
  }
  for (size_t i = tid; i < len; i += nth) {
    T v = src[i];
    remoteDst[i] = v;
    if constexpr (WriteLocal) localDst[i] = v;
  }
}

template <class T>
__device__ __forceinline__ void pushStreamPartial(T* __restrict__ remoteDst,
                                                  T* __restrict__ localDst,
                                                  T const* __restrict__ src,
                                                  size_t validLen, size_t txLen,
                                                  int tid, int nth) {
  if (validLen == txLen) {
    pushStream<T, true>(remoteDst, localDst, src, txLen, tid, nth);
    return;
  }
  for (size_t i = tid; i < txLen; i += nth) {
    T v = src[i];
    remoteDst[i] = v;
    if (i < validLen) localDst[i] = v;
  }
}

template <class T>
__device__ __forceinline__ void copyLocalStream(T* __restrict__ dst,
                                                T const* __restrict__ src,
                                                size_t len, int tid, int nth) {
  if constexpr (sizeof(T) == 4) {
    if ((((uintptr_t)dst | (uintptr_t)src) & 15) == 0) {
      size_t n4 = len >> 2;
      auto* d4 = reinterpret_cast<float4*>(dst);
      auto const* s4 = reinterpret_cast<float4 const*>(src);
      size_t i = tid;
      size_t s1 = size_t(nth), s2 = s1 * 2, s3 = s1 * 3, s4step = s1 * 4;
      for (; i + s3 < n4; i += s4step) {
        float4 v0 = ldStreamF4(s4 + i);
        float4 v1 = ldStreamF4(s4 + i + s1);
        float4 v2 = ldStreamF4(s4 + i + s2);
        float4 v3 = ldStreamF4(s4 + i + s3);
        d4[i] = v0;
        d4[i + s1] = v1;
        d4[i + s2] = v2;
        d4[i + s3] = v3;
      }
      if (i + s1 < n4) {
        float4 v0 = ldStreamF4(s4 + i);
        float4 v1 = ldStreamF4(s4 + i + s1);
        d4[i] = v0;
        d4[i + s1] = v1;
        i += s2;
      }
      if (i < n4) d4[i] = ldStreamF4(s4 + i);
      for (size_t k = (n4 << 2) + tid; k < len; k += nth) dst[k] = src[k];
      return;
    }
  } else if constexpr (sizeof(T) == 2) {
    if ((((uintptr_t)dst | (uintptr_t)src) & 15) == 0) {
      size_t n8 = len >> 3;
      auto* d4 = reinterpret_cast<uint4*>(dst);
      auto const* s4 = reinterpret_cast<uint4 const*>(src);
      for (size_t i = tid; i < n8; i += nth)
        stLocalU4(d4 + i, ldStreamU4(s4 + i));
      for (size_t k = (n8 << 3) + tid; k < len; k += nth) dst[k] = src[k];
      return;
    }
  }
  for (size_t i = tid; i < len; i += nth) dst[i] = src[i];
}

template <class T>
__device__ __forceinline__ void pushInputAsFloat(float* __restrict__ remoteDst,
                                                 T const* __restrict__ src,
                                                 size_t validLen, size_t txLen,
                                                 int tid, int nth) {
  if constexpr (sizeof(T) == 4) {
    if (validLen == txLen &&
        (((uintptr_t)remoteDst | (uintptr_t)src) & 15) == 0) {
      size_t n4 = validLen >> 2;
      auto* r4 = reinterpret_cast<float4*>(remoteDst);
      auto const* s4 = reinterpret_cast<float4 const*>(src);
      size_t i = tid;
      size_t s1 = size_t(nth), s2 = s1 * 2, s3 = s1 * 3, s4step = s1 * 4;
      for (; i + s3 < n4; i += s4step) {
        float4 v0 = s4[i];
        float4 v1 = s4[i + s1];
        float4 v2 = s4[i + s2];
        float4 v3 = s4[i + s3];
        stRemoteF4(r4 + i, v0);
        stRemoteF4(r4 + i + s1, v1);
        stRemoteF4(r4 + i + s2, v2);
        stRemoteF4(r4 + i + s3, v3);
      }
      if (i + s1 < n4) {
        float4 v0 = s4[i];
        float4 v1 = s4[i + s1];
        stRemoteF4(r4 + i, v0);
        stRemoteF4(r4 + i + s1, v1);
        i += s2;
      }
      if (i < n4) stRemoteF4(r4 + i, s4[i]);
      for (size_t k = (n4 << 2) + tid; k < validLen; k += nth)
        remoteDst[k] = src[k];
      return;
    }
  } else if constexpr (sizeof(T) == 2) {
    if (validLen == txLen && (((uintptr_t)remoteDst & 15) == 0) &&
        (((uintptr_t)src & 7) == 0)) {
      size_t n4 = validLen >> 2;
      auto* r4 = reinterpret_cast<float4*>(remoteDst);
      auto const* s2 = reinterpret_cast<__nv_bfloat162 const*>(src);
      for (size_t i = tid; i < n4; i += nth) {
        float2 lo = __bfloat1622float2(s2[2 * i]);
        float2 hi = __bfloat1622float2(s2[2 * i + 1]);
        stRemoteF4(r4 + i, make_float4(lo.x, lo.y, hi.x, hi.y));
      }
      for (size_t k = (n4 << 2) + tid; k < validLen; k += nth)
        remoteDst[k] = __bfloat162float(src[k]);
      return;
    }
  }
  for (size_t i = tid; i < txLen; i += nth)
    remoteDst[i] = (i < validLen) ? decodeVal(src[i]) : 0.0f;
}

template <class T>
__device__ __forceinline__ void reduceAndPushFloat(
    float* __restrict__ remoteDst, T const* __restrict__ inSrc,
    float const* __restrict__ rxSrc, size_t validLen, size_t txLen, int tid,
    int nth) {
  if constexpr (sizeof(T) == 4) {
    if (validLen == txLen &&
        (((uintptr_t)remoteDst | (uintptr_t)inSrc | (uintptr_t)rxSrc) & 15) ==
            0) {
      size_t n4 = validLen >> 2;
      auto* r4 = reinterpret_cast<float4*>(remoteDst);
      auto const* a4 = reinterpret_cast<float4 const*>(inSrc);
      auto const* b4 = reinterpret_cast<float4 const*>(rxSrc);
      size_t i = tid;
      size_t s1 = size_t(nth), s2 = s1 * 2, s3 = s1 * 3, s4step = s1 * 4;
      for (; i + s3 < n4; i += s4step) {
        float4 x0 = a4[i], y0 = ldStreamF4(b4 + i);
        float4 x1 = a4[i + s1], y1 = ldStreamF4(b4 + i + s1);
        float4 x2 = a4[i + s2], y2 = ldStreamF4(b4 + i + s2);
        float4 x3 = a4[i + s3], y3 = ldStreamF4(b4 + i + s3);
        stRemoteF4(r4 + i, make_float4(x0.x + y0.x, x0.y + y0.y, x0.z + y0.z,
                                       x0.w + y0.w));
        stRemoteF4(r4 + i + s1, make_float4(x1.x + y1.x, x1.y + y1.y,
                                            x1.z + y1.z, x1.w + y1.w));
        stRemoteF4(r4 + i + s2, make_float4(x2.x + y2.x, x2.y + y2.y,
                                            x2.z + y2.z, x2.w + y2.w));
        stRemoteF4(r4 + i + s3, make_float4(x3.x + y3.x, x3.y + y3.y,
                                            x3.z + y3.z, x3.w + y3.w));
      }
      if (i + s1 < n4) {
        float4 x0 = a4[i], y0 = ldStreamF4(b4 + i);
        float4 x1 = a4[i + s1], y1 = ldStreamF4(b4 + i + s1);
        stRemoteF4(r4 + i, make_float4(x0.x + y0.x, x0.y + y0.y, x0.z + y0.z,
                                       x0.w + y0.w));
        stRemoteF4(r4 + i + s1, make_float4(x1.x + y1.x, x1.y + y1.y,
                                            x1.z + y1.z, x1.w + y1.w));
        i += s2;
      }
      if (i < n4) {
        float4 x0 = a4[i], y0 = ldStreamF4(b4 + i);
        stRemoteF4(r4 + i, make_float4(x0.x + y0.x, x0.y + y0.y, x0.z + y0.z,
                                       x0.w + y0.w));
      }
      for (size_t k = (n4 << 2) + tid; k < validLen; k += nth)
        remoteDst[k] = inSrc[k] + rxSrc[k];
      return;
    }
  } else if constexpr (sizeof(T) == 2) {
    if (validLen == txLen &&
        ((((uintptr_t)remoteDst | (uintptr_t)rxSrc) & 15) == 0) &&
        (((uintptr_t)inSrc & 7) == 0)) {
      size_t n4 = validLen >> 2;
      auto* r4 = reinterpret_cast<float4*>(remoteDst);
      auto const* a2 = reinterpret_cast<__nv_bfloat162 const*>(inSrc);
      auto const* b4 = reinterpret_cast<float4 const*>(rxSrc);
      for (size_t i = tid; i < n4; i += nth) {
        float2 lo = __bfloat1622float2(a2[2 * i]);
        float2 hi = __bfloat1622float2(a2[2 * i + 1]);
        float4 y = ldStreamF4(b4 + i);
        stRemoteF4(r4 + i,
                   make_float4(lo.x + y.x, lo.y + y.y, hi.x + y.z, hi.y + y.w));
      }
      for (size_t k = (n4 << 2) + tid; k < validLen; k += nth)
        remoteDst[k] = __bfloat162float(inSrc[k]) + rxSrc[k];
      return;
    }
  }
  for (size_t i = tid; i < txLen; i += nth)
    remoteDst[i] = (i < validLen) ? (decodeVal(inSrc[i]) + rxSrc[i]) : 0.0f;
}

template <class T, bool PushAg>
__device__ __forceinline__ void reduceFinal(T* __restrict__ outDst,
                                            T* __restrict__ remoteAgDst,
                                            T const* __restrict__ inSrc,
                                            float const* __restrict__ rxSrc,
                                            size_t validLen, size_t txLen,
                                            int tid, int nth) {
  if constexpr (sizeof(T) == 4) {
    if (validLen == txLen &&
        (((uintptr_t)outDst | (uintptr_t)inSrc | (uintptr_t)rxSrc |
          (PushAg ? (uintptr_t)remoteAgDst : 0)) &
         15) == 0) {
      size_t n4 = validLen >> 2;
      auto* o4 = reinterpret_cast<float4*>(outDst);
      auto* r4 = reinterpret_cast<float4*>(remoteAgDst);
      auto const* a4 = reinterpret_cast<float4 const*>(inSrc);
      auto const* b4 = reinterpret_cast<float4 const*>(rxSrc);
      size_t i = tid;
      size_t s1 = size_t(nth), s2 = s1 * 2, s3 = s1 * 3, s4step = s1 * 4;
      for (; i + s3 < n4; i += s4step) {
        float4 x0 = a4[i], y0 = ldStreamF4(b4 + i);
        float4 x1 = a4[i + s1], y1 = ldStreamF4(b4 + i + s1);
        float4 x2 = a4[i + s2], y2 = ldStreamF4(b4 + i + s2);
        float4 x3 = a4[i + s3], y3 = ldStreamF4(b4 + i + s3);
        float4 r0 =
            make_float4(x0.x + y0.x, x0.y + y0.y, x0.z + y0.z, x0.w + y0.w);
        float4 r1 =
            make_float4(x1.x + y1.x, x1.y + y1.y, x1.z + y1.z, x1.w + y1.w);
        float4 r2 =
            make_float4(x2.x + y2.x, x2.y + y2.y, x2.z + y2.z, x2.w + y2.w);
        float4 r3 =
            make_float4(x3.x + y3.x, x3.y + y3.y, x3.z + y3.z, x3.w + y3.w);
        if constexpr (PushAg) {
          stRemoteF4(r4 + i, r0);
          stRemoteF4(r4 + i + s1, r1);
          stRemoteF4(r4 + i + s2, r2);
          stRemoteF4(r4 + i + s3, r3);
        }
        o4[i] = r0;
        o4[i + s1] = r1;
        o4[i + s2] = r2;
        o4[i + s3] = r3;
      }
      if (i + s1 < n4) {
        float4 x0 = a4[i], y0 = ldStreamF4(b4 + i);
        float4 x1 = a4[i + s1], y1 = ldStreamF4(b4 + i + s1);
        float4 r0 =
            make_float4(x0.x + y0.x, x0.y + y0.y, x0.z + y0.z, x0.w + y0.w);
        float4 r1 =
            make_float4(x1.x + y1.x, x1.y + y1.y, x1.z + y1.z, x1.w + y1.w);
        if constexpr (PushAg) {
          stRemoteF4(r4 + i, r0);
          stRemoteF4(r4 + i + s1, r1);
        }
        o4[i] = r0;
        o4[i + s1] = r1;
        i += s2;
      }
      if (i < n4) {
        float4 x0 = a4[i], y0 = ldStreamF4(b4 + i);
        float4 r0 =
            make_float4(x0.x + y0.x, x0.y + y0.y, x0.z + y0.z, x0.w + y0.w);
        if constexpr (PushAg) stRemoteF4(r4 + i, r0);
        o4[i] = r0;
      }
      for (size_t k = (n4 << 2) + tid; k < validLen; k += nth) {
        float v = inSrc[k] + rxSrc[k];
        if constexpr (PushAg) remoteAgDst[k] = v;
        outDst[k] = v;
      }
      return;
    }
  } else if constexpr (sizeof(T) == 2) {
    if (validLen == txLen && (((uintptr_t)rxSrc & 15) == 0) &&
        ((((uintptr_t)outDst | (uintptr_t)inSrc |
           (PushAg ? (uintptr_t)remoteAgDst : 0)) &
          7) == 0)) {
      size_t n4 = validLen >> 2;
      auto* o2 = reinterpret_cast<__nv_bfloat162*>(outDst);
      auto* r2 = reinterpret_cast<__nv_bfloat162*>(remoteAgDst);
      auto const* a2 = reinterpret_cast<__nv_bfloat162 const*>(inSrc);
      auto const* b4 = reinterpret_cast<float4 const*>(rxSrc);
      for (size_t i = tid; i < n4; i += nth) {
        float2 lo = __bfloat1622float2(a2[2 * i]);
        float2 hi = __bfloat1622float2(a2[2 * i + 1]);
        float4 y = ldStreamF4(b4 + i);
        __nv_bfloat162 v0 =
            __float22bfloat162_rn(make_float2(lo.x + y.x, lo.y + y.y));
        __nv_bfloat162 v1 =
            __float22bfloat162_rn(make_float2(hi.x + y.z, hi.y + y.w));
        if constexpr (PushAg) {
          r2[2 * i] = v0;
          r2[2 * i + 1] = v1;
        }
        o2[2 * i] = v0;
        o2[2 * i + 1] = v1;
      }
      for (size_t k = (n4 << 2) + tid; k < validLen; k += nth) {
        T v = encodeVal<T>(decodeVal(inSrc[k]) + rxSrc[k]);
        if constexpr (PushAg) remoteAgDst[k] = v;
        outDst[k] = v;
      }
      return;
    }
  }
  for (size_t i = tid; i < txLen; i += nth) {
    if (i < validLen) {
      T v = encodeVal<T>(decodeVal(inSrc[i]) + rxSrc[i]);
      if constexpr (PushAg) remoteAgDst[i] = v;
      outDst[i] = v;
    } else if constexpr (PushAg) {
      remoteAgDst[i] = encodeVal<T>(0.0f);
    }
  }
}

// ============================================================================
// 1-Step Unidirectional Kernels (<= 512 KiB) with Overlapped Local Output Copy
// ============================================================================
template <class T, int Threads>
__global__ void __launch_bounds__(Threads) allGather1StepKernel(
    char* __restrict__ localBase, char* __restrict__ nextBase,
    char* __restrict__ prevBase, Layout layout, uint64_t* __restrict__ fwdSeqs,
    uint64_t* __restrict__ ackSeqs, int const* __restrict__ rankOrder, int rank,
    int ringPos, int ranks, T const* __restrict__ input, T* __restrict__ output,
    size_t shardElems, size_t shardStrideElems, size_t chunkElems) {
  int lane = blockIdx.x;
  int tid = threadIdx.x;
  size_t offset = size_t(lane) * chunkElems;
  if (offset >= shardElems) return;
  size_t len = min(chunkElems, shardElems - offset);

  size_t flagIdx = size_t(lane) * kFlagStrideU64;
  uint64_t* localFwdFlag =
      reinterpret_cast<uint64_t*>(localBase + layout.fwdFlagOffset) + flagIdx;
  uint64_t* nextFwdFlag =
      reinterpret_cast<uint64_t*>(nextBase + layout.fwdFlagOffset) + flagIdx;
  uint64_t* localAckFlag =
      reinterpret_cast<uint64_t*>(localBase + layout.ackFlagOffset) + flagIdx;
  uint64_t* prevAckFlag =
      reinterpret_cast<uint64_t*>(prevBase + layout.ackFlagOffset) + flagIdx;

  uint64_t fseq = (tid == 0) ? fwdSeqs[flagIdx] : 0;

  T* localAg = reinterpret_cast<T*>(localBase + layout.agOffset);
  T* nextAg = reinterpret_cast<T*>(nextBase + layout.agOffset);

  // Step 0: push remote FIRST -> signal immediately -> overlap local copy with
  // wait!
  T* outSelf = output + size_t(rank) * shardElems + offset;
  pushStream<T, false>(nextAg + size_t(ringPos) * shardStrideElems + offset,
                       nullptr, input + offset, len, tid, Threads);
  __syncthreads();
  if (tid == 0) stReleaseSys(nextFwdFlag, ++fseq);
  if (outSelf != input + offset) {
    copyLocalStream<T>(outSelf, input + offset, len, tid, Threads);
  }
  if (tid == 0) waitAcquireSys(localFwdFlag, fseq);
  __syncthreads();

  int slot = ringPos;
  for (int step = 1; step < ranks - 1; ++step) {
    slot = decSlot(slot, ranks);
    int ownerRank = rankOrder[slot];
    size_t slotElemOff = size_t(slot) * shardStrideElems + offset;
    pushStream<T, false>(nextAg + slotElemOff, nullptr, localAg + slotElemOff,
                         len, tid, Threads);
    __syncthreads();
    if (tid == 0) stReleaseSys(nextFwdFlag, ++fseq);
    copyLocalStream<T>(output + size_t(ownerRank) * shardElems + offset,
                       localAg + slotElemOff, len, tid, Threads);
    if (tid == 0) waitAcquireSys(localFwdFlag, fseq);
    __syncthreads();
  }

  int lastSlot = decSlot(slot, ranks);
  int lastRank = rankOrder[lastSlot];
  copyLocalStream<T>(output + size_t(lastRank) * shardElems + offset,
                     localAg + size_t(lastSlot) * shardStrideElems + offset,
                     len, tid, Threads);
  __syncthreads();

  if (tid == 0) {
    fwdSeqs[flagIdx] = fseq;
    uint64_t aseq = ++ackSeqs[flagIdx];
    stReleaseSys(prevAckFlag, aseq);
    waitAcquireSys(localAckFlag, aseq);
  }
}

template <class T, int Threads>
__global__ void __launch_bounds__(Threads) reduceScatter1StepKernel(
    char* __restrict__ localBase, char* __restrict__ nextBase,
    char* __restrict__ prevBase, Layout layout, uint64_t* __restrict__ fwdSeqs,
    uint64_t* __restrict__ ackSeqs, int const* __restrict__ rankOrder, int rank,
    int ringPos, int ranks, T const* __restrict__ input, T* __restrict__ output,
    size_t shardElems, size_t shardStrideElems, size_t chunkElems) {
  int lane = blockIdx.x;
  int tid = threadIdx.x;
  size_t offset = size_t(lane) * chunkElems;
  if (offset >= shardElems) return;
  size_t len = min(chunkElems, shardElems - offset);

  size_t flagIdx = size_t(lane) * kFlagStrideU64;
  uint64_t* localFwdFlag =
      reinterpret_cast<uint64_t*>(localBase + layout.fwdFlagOffset) + flagIdx;
  uint64_t* nextFwdFlag =
      reinterpret_cast<uint64_t*>(nextBase + layout.fwdFlagOffset) + flagIdx;
  uint64_t* localAckFlag =
      reinterpret_cast<uint64_t*>(localBase + layout.ackFlagOffset) + flagIdx;
  uint64_t* prevAckFlag =
      reinterpret_cast<uint64_t*>(prevBase + layout.ackFlagOffset) + flagIdx;

  uint64_t fseq = (tid == 0) ? fwdSeqs[flagIdx] : 0;

  float* localRs = reinterpret_cast<float*>(localBase + layout.rsOffset);
  float* nextRs = reinterpret_cast<float*>(nextBase + layout.rsOffset);

  int slot = decSlot(ringPos, ranks);
  int rank0 = rankOrder[slot];
  pushInputAsFloat<T>(nextRs + size_t(slot) * shardStrideElems + offset,
                      input + size_t(rank0) * shardElems + offset, len, len,
                      tid, Threads);
  __syncthreads();
  if (tid == 0) {
    ++fseq;
    stReleaseSys(nextFwdFlag, fseq);
    waitAcquireSys(localFwdFlag, fseq);
  }
  __syncthreads();

  for (int step = 1; step < ranks - 1; ++step) {
    slot = decSlot(slot, ranks);
    int ownerRank = rankOrder[slot];
    size_t slotElemOff = size_t(slot) * shardStrideElems + offset;
    reduceAndPushFloat<T>(nextRs + slotElemOff,
                          input + size_t(ownerRank) * shardElems + offset,
                          localRs + slotElemOff, len, len, tid, Threads);
    __syncthreads();
    if (tid == 0) {
      ++fseq;
      stReleaseSys(nextFwdFlag, fseq);
      waitAcquireSys(localFwdFlag, fseq);
    }
    __syncthreads();
  }

  reduceFinal<T, false>(output + offset, nullptr,
                        input + size_t(rank) * shardElems + offset,
                        localRs + size_t(ringPos) * shardStrideElems + offset,
                        len, len, tid, Threads);
  __syncthreads();

  if (tid == 0) {
    fwdSeqs[flagIdx] = fseq;
    uint64_t aseq = ++ackSeqs[flagIdx];
    stReleaseSys(prevAckFlag, aseq);
    waitAcquireSys(localAckFlag, aseq);
  }
}

template <class T, int Threads>
__global__ void __launch_bounds__(Threads) allReduce1StepKernel(
    char* __restrict__ localBase, char* __restrict__ nextBase,
    char* __restrict__ prevBase, Layout layout, uint64_t* __restrict__ fwdSeqs,
    uint64_t* __restrict__ ackSeqs, int const* __restrict__ rankOrder, int rank,
    int ringPos, int ranks, T const* __restrict__ input, T* __restrict__ output,
    size_t baseShard, uint32_t countRem, uint32_t ranksRecip,
    size_t maxShardElems, size_t shardStrideElems, size_t chunkElems) {
  int lane = blockIdx.x;
  int tid = threadIdx.x;
  size_t offset = size_t(lane) * chunkElems;
  if (offset >= maxShardElems) return;
  size_t txLen = min(chunkElems, maxShardElems - offset);

  auto shardBegin = [&](int r) -> size_t {
    return size_t(r) * baseShard +
           size_t((countRem * uint32_t(r) * ranksRecip) >> 16);
  };

  size_t flagIdx = size_t(lane) * kFlagStrideU64;
  uint64_t* localFwdFlag =
      reinterpret_cast<uint64_t*>(localBase + layout.fwdFlagOffset) + flagIdx;
  uint64_t* nextFwdFlag =
      reinterpret_cast<uint64_t*>(nextBase + layout.fwdFlagOffset) + flagIdx;
  uint64_t* localAckFlag =
      reinterpret_cast<uint64_t*>(localBase + layout.ackFlagOffset) + flagIdx;
  uint64_t* prevAckFlag =
      reinterpret_cast<uint64_t*>(prevBase + layout.ackFlagOffset) + flagIdx;

  uint64_t fseq = (tid == 0) ? fwdSeqs[flagIdx] : 0;

  float* localRs = reinterpret_cast<float*>(localBase + layout.rsOffset);
  float* nextRs = reinterpret_cast<float*>(nextBase + layout.rsOffset);
  T* localAg = reinterpret_cast<T*>(localBase + layout.agOffset);
  T* nextAg = reinterpret_cast<T*>(nextBase + layout.agOffset);

  int slot = decSlot(ringPos, ranks);
  int rank0 = rankOrder[slot];
  size_t sb0 = shardBegin(rank0);
  size_t sLen0 = shardBegin(rank0 + 1) - sb0;
  size_t valid0 = (offset < sLen0) ? min(txLen, sLen0 - offset) : 0;
  pushInputAsFloat<T>(nextRs + size_t(slot) * shardStrideElems + offset,
                      input + sb0 + offset, valid0, txLen, tid, Threads);
  __syncthreads();
  if (tid == 0) {
    ++fseq;
    stReleaseSys(nextFwdFlag, fseq);
    waitAcquireSys(localFwdFlag, fseq);
  }
  __syncthreads();

  for (int step = 1; step < ranks - 1; ++step) {
    slot = decSlot(slot, ranks);
    int ownerRank = rankOrder[slot];
    size_t sb = shardBegin(ownerRank);
    size_t sLen = shardBegin(ownerRank + 1) - sb;
    size_t valid = (offset < sLen) ? min(txLen, sLen - offset) : 0;
    size_t slotElemOff = size_t(slot) * shardStrideElems + offset;
    reduceAndPushFloat<T>(nextRs + slotElemOff, input + sb + offset,
                          localRs + slotElemOff, valid, txLen, tid, Threads);
    __syncthreads();
    if (tid == 0) {
      ++fseq;
      stReleaseSys(nextFwdFlag, fseq);
      waitAcquireSys(localFwdFlag, fseq);
    }
    __syncthreads();
  }

  size_t myBegin = shardBegin(rank);
  size_t myLen = shardBegin(rank + 1) - myBegin;
  size_t myValid = (offset < myLen) ? min(txLen, myLen - offset) : 0;
  size_t myOff = size_t(ringPos) * shardStrideElems + offset;
  reduceFinal<T, true>(output + myBegin + offset, nextAg + myOff,
                       input + myBegin + offset, localRs + myOff, myValid,
                       txLen, tid, Threads);
  __syncthreads();
  if (tid == 0) {
    ++fseq;
    stReleaseSys(nextFwdFlag, fseq);
    waitAcquireSys(localFwdFlag, fseq);
  }
  __syncthreads();

  // Phase 2 AG: push remote first -> signal -> overlap local output copy with
  // wait!
  slot = ringPos;
  for (int step = 1; step < ranks - 1; ++step) {
    slot = decSlot(slot, ranks);
    int ownerRank = rankOrder[slot];
    size_t ob = shardBegin(ownerRank);
    size_t oLen = shardBegin(ownerRank + 1) - ob;
    size_t oValid = (offset < oLen) ? min(txLen, oLen - offset) : 0;
    size_t slotElemOff = size_t(slot) * shardStrideElems + offset;
    pushStream<T, false>(nextAg + slotElemOff, nullptr, localAg + slotElemOff,
                         txLen, tid, Threads);
    __syncthreads();
    if (tid == 0) stReleaseSys(nextFwdFlag, ++fseq);
    if (oValid) {
      copyLocalStream<T>(output + ob + offset, localAg + slotElemOff, oValid,
                         tid, Threads);
    }
    if (tid == 0) waitAcquireSys(localFwdFlag, fseq);
    __syncthreads();
  }

  int lastSlot = decSlot(slot, ranks);
  int lastRank = rankOrder[lastSlot];
  size_t lb = shardBegin(lastRank);
  size_t lastLen = shardBegin(lastRank + 1) - lb;
  size_t lastValid = (offset < lastLen) ? min(txLen, lastLen - offset) : 0;
  if (lastValid) {
    copyLocalStream<T>(output + lb + offset,
                       localAg + size_t(lastSlot) * shardStrideElems + offset,
                       lastValid, tid, Threads);
  }
  __syncthreads();

  if (tid == 0) {
    fwdSeqs[flagIdx] = fseq;
    uint64_t aseq = ++ackSeqs[flagIdx];
    stReleaseSys(prevAckFlag, aseq);
    waitAcquireSys(localAckFlag, aseq);
  }
}

// ============================================================================
// 2-Step Pipelined Unidirectional AllGather SM Ring (>= 1 MiB)
// ============================================================================
template <class T, int Threads>
__global__ void __launch_bounds__(Threads) allGather2StepKernel(
    char* __restrict__ localBase, char* __restrict__ nextBase,
    char* __restrict__ prevBase, Layout layout, uint64_t* __restrict__ fwdSeqs,
    uint64_t* __restrict__ ackSeqs, int const* __restrict__ rankOrder, int rank,
    int ringPos, int ranks, T const* __restrict__ input, T* __restrict__ output,
    size_t shardElems, size_t shardStrideElems, size_t chunkElems) {
  int lane = blockIdx.x;
  int tid = threadIdx.x;
  size_t offset = size_t(lane) * chunkElems;
  if (offset >= shardElems) return;
  size_t len = min(chunkElems, shardElems - offset);

  // Split into two 16B-aligned halves (len0 multiple of 8 elems when possible).
  size_t len0 = (len >= 16) ? ((len >> 1) & ~size_t(7)) : len;
  size_t len1 = len - len0;
  size_t offA = offset;
  size_t offB = offset + len0;

  size_t idxA = size_t(kPipeFlagBaseSlot + 2 * lane) * kFlagStrideU64;
  size_t idxB = size_t(kPipeFlagBaseSlot + 2 * lane + 1) * kFlagStrideU64;
  uint64_t* locFlagA =
      reinterpret_cast<uint64_t*>(localBase + layout.fwdFlagOffset) + idxA;
  uint64_t* nxtFlagA =
      reinterpret_cast<uint64_t*>(nextBase + layout.fwdFlagOffset) + idxA;
  uint64_t* locFlagB =
      reinterpret_cast<uint64_t*>(localBase + layout.fwdFlagOffset) + idxB;
  uint64_t* nxtFlagB =
      reinterpret_cast<uint64_t*>(nextBase + layout.fwdFlagOffset) + idxB;
  uint64_t* locAck =
      reinterpret_cast<uint64_t*>(localBase + layout.ackFlagOffset) + idxA;
  uint64_t* prvAck =
      reinterpret_cast<uint64_t*>(prevBase + layout.ackFlagOffset) + idxA;

  uint64_t seqA = (tid == 0) ? fwdSeqs[idxA] : 0;
  uint64_t seqB = (tid == 0) ? fwdSeqs[idxB] : 0;

  T* localAg = reinterpret_cast<T*>(localBase + layout.agOffset);
  T* nextAg = reinterpret_cast<T*>(nextBase + layout.agOffset);

  // Step 0: push A -> signal A -> push B -> signal B + wait A.
  size_t selfBase = size_t(ringPos) * shardStrideElems;
  T* outSelf = output + size_t(rank) * shardElems;
  bool writeSelf = (outSelf + offset != input + offset);
  if (writeSelf) {
    pushStream<T, true>(nextAg + selfBase + offA, outSelf + offA, input + offA,
                        len0, tid, Threads);
  } else {
    pushStream<T, false>(nextAg + selfBase + offA, nullptr, input + offA, len0,
                         tid, Threads);
  }
  __syncthreads();
  if (tid == 0) stReleaseSys(nxtFlagA, ++seqA);
  __syncthreads();

  if (len1) {
    if (writeSelf) {
      pushStream<T, true>(nextAg + selfBase + offB, outSelf + offB,
                          input + offB, len1, tid, Threads);
    } else {
      pushStream<T, false>(nextAg + selfBase + offB, nullptr, input + offB,
                           len1, tid, Threads);
    }
  }
  __syncthreads();
  if (tid == 0) {
    stReleaseSys(nxtFlagB, ++seqB);
    waitAcquireSys(locFlagA, seqA);
  }
  __syncthreads();

  // Steps 1 .. ranks - 2: subA push hides subB RTT, subB push hides subA RTT!
  int slot = ringPos;
  for (int step = 1; step < ranks - 1; ++step) {
    slot = decSlot(slot, ranks);
    int ownerRank = rankOrder[slot];
    size_t slotBase = size_t(slot) * shardStrideElems;
    T* outOwner = output + size_t(ownerRank) * shardElems;

    pushStream<T, true>(nextAg + slotBase + offA, outOwner + offA,
                        localAg + slotBase + offA, len0, tid, Threads);
    __syncthreads();
    if (tid == 0) {
      stReleaseSys(nxtFlagA, ++seqA);
      waitAcquireSys(locFlagB, seqB);
    }
    __syncthreads();

    if (len1) {
      pushStream<T, true>(nextAg + slotBase + offB, outOwner + offB,
                          localAg + slotBase + offB, len1, tid, Threads);
    }
    __syncthreads();
    if (tid == 0) {
      stReleaseSys(nxtFlagB, ++seqB);
      waitAcquireSys(locFlagA, seqA);
    }
    __syncthreads();
  }

  // Epilogue: subA is already received; copy subA while waiting for subB!
  int lastSlot = decSlot(slot, ranks);
  int lastRank = rankOrder[lastSlot];
  size_t lastBase = size_t(lastSlot) * shardStrideElems;
  T* outLast = output + size_t(lastRank) * shardElems;
  copyLocalStream<T>(outLast + offA, localAg + lastBase + offA, len0, tid,
                     Threads);
  if (tid == 0) waitAcquireSys(locFlagB, seqB);
  __syncthreads();
  if (len1) {
    copyLocalStream<T>(outLast + offB, localAg + lastBase + offB, len1, tid,
                       Threads);
  }
  __syncthreads();

  if (tid == 0) {
    fwdSeqs[idxA] = seqA;
    fwdSeqs[idxB] = seqB;
    uint64_t aseq = ++ackSeqs[idxA];
    stReleaseSys(prvAck, aseq);
    waitAcquireSys(locAck, aseq);
  }
}

// ============================================================================
// 2-Step Pipelined Unidirectional ReduceScatter SM Ring (>= 1 MiB)
// ============================================================================
template <class T, int Threads>
__global__ void __launch_bounds__(Threads) reduceScatter2StepKernel(
    char* __restrict__ localBase, char* __restrict__ nextBase,
    char* __restrict__ prevBase, Layout layout, uint64_t* __restrict__ fwdSeqs,
    uint64_t* __restrict__ ackSeqs, int const* __restrict__ rankOrder, int rank,
    int ringPos, int ranks, T const* __restrict__ input, T* __restrict__ output,
    size_t shardElems, size_t shardStrideElems, size_t chunkElems) {
  int lane = blockIdx.x;
  int tid = threadIdx.x;
  size_t offset = size_t(lane) * chunkElems;
  if (offset >= shardElems) return;
  size_t len = min(chunkElems, shardElems - offset);

  size_t len0 = (len >= 16) ? ((len >> 1) & ~size_t(7)) : len;
  size_t len1 = len - len0;
  size_t offA = offset;
  size_t offB = offset + len0;

  size_t idxA = size_t(kPipeFlagBaseSlot + 2 * lane) * kFlagStrideU64;
  size_t idxB = size_t(kPipeFlagBaseSlot + 2 * lane + 1) * kFlagStrideU64;
  uint64_t* locFlagA =
      reinterpret_cast<uint64_t*>(localBase + layout.fwdFlagOffset) + idxA;
  uint64_t* nxtFlagA =
      reinterpret_cast<uint64_t*>(nextBase + layout.fwdFlagOffset) + idxA;
  uint64_t* locFlagB =
      reinterpret_cast<uint64_t*>(localBase + layout.fwdFlagOffset) + idxB;
  uint64_t* nxtFlagB =
      reinterpret_cast<uint64_t*>(nextBase + layout.fwdFlagOffset) + idxB;
  uint64_t* locAck =
      reinterpret_cast<uint64_t*>(localBase + layout.ackFlagOffset) + idxA;
  uint64_t* prvAck =
      reinterpret_cast<uint64_t*>(prevBase + layout.ackFlagOffset) + idxA;

  uint64_t seqA = (tid == 0) ? fwdSeqs[idxA] : 0;
  uint64_t seqB = (tid == 0) ? fwdSeqs[idxB] : 0;

  float* localRs = reinterpret_cast<float*>(localBase + layout.rsOffset);
  float* nextRs = reinterpret_cast<float*>(nextBase + layout.rsOffset);

  int slot = decSlot(ringPos, ranks);
  int rank0 = rankOrder[slot];
  size_t slotBase0 = size_t(slot) * shardStrideElems;
  T const* in0 = input + size_t(rank0) * shardElems;

  pushInputAsFloat<T>(nextRs + slotBase0 + offA, in0 + offA, len0, len0, tid,
                      Threads);
  __syncthreads();
  if (tid == 0) stReleaseSys(nxtFlagA, ++seqA);
  __syncthreads();

  if (len1) {
    pushInputAsFloat<T>(nextRs + slotBase0 + offB, in0 + offB, len1, len1, tid,
                        Threads);
  }
  __syncthreads();
  if (tid == 0) {
    stReleaseSys(nxtFlagB, ++seqB);
    waitAcquireSys(locFlagA, seqA);
  }
  __syncthreads();

  for (int step = 1; step < ranks - 1; ++step) {
    slot = decSlot(slot, ranks);
    int ownerRank = rankOrder[slot];
    size_t slotBase = size_t(slot) * shardStrideElems;
    T const* inOwner = input + size_t(ownerRank) * shardElems;

    reduceAndPushFloat<T>(nextRs + slotBase + offA, inOwner + offA,
                          localRs + slotBase + offA, len0, len0, tid, Threads);
    __syncthreads();
    if (tid == 0) {
      stReleaseSys(nxtFlagA, ++seqA);
      waitAcquireSys(locFlagB, seqB);
    }
    __syncthreads();

    if (len1) {
      reduceAndPushFloat<T>(nextRs + slotBase + offB, inOwner + offB,
                            localRs + slotBase + offB, len1, len1, tid,
                            Threads);
    }
    __syncthreads();
    if (tid == 0) {
      stReleaseSys(nxtFlagB, ++seqB);
      waitAcquireSys(locFlagA, seqA);
    }
    __syncthreads();
  }

  // Final local reduction: subA runs while waiting for subB!
  size_t myBase = size_t(ringPos) * shardStrideElems;
  T const* inSelf = input + size_t(rank) * shardElems;
  reduceFinal<T, false>(output + offA, nullptr, inSelf + offA,
                        localRs + myBase + offA, len0, len0, tid, Threads);
  if (tid == 0) waitAcquireSys(locFlagB, seqB);
  __syncthreads();
  if (len1) {
    reduceFinal<T, false>(output + offB, nullptr, inSelf + offB,
                          localRs + myBase + offB, len1, len1, tid, Threads);
  }
  __syncthreads();

  if (tid == 0) {
    fwdSeqs[idxA] = seqA;
    fwdSeqs[idxB] = seqB;
    uint64_t aseq = ++ackSeqs[idxA];
    stReleaseSys(prvAck, aseq);
    waitAcquireSys(locAck, aseq);
  }
}

// ============================================================================
// 2-Step Pipelined Unidirectional Fused AllReduce SM Ring (>= 1 MiB)
// Seamless 0-bubble RS -> AG transition across all 2*(ranks-1) hops!
// ============================================================================
template <class T, int Threads>
__global__ void __launch_bounds__(Threads) allReduce2StepKernel(
    char* __restrict__ localBase, char* __restrict__ nextBase,
    char* __restrict__ prevBase, Layout layout, uint64_t* __restrict__ fwdSeqs,
    uint64_t* __restrict__ ackSeqs, int const* __restrict__ rankOrder, int rank,
    int ringPos, int ranks, T const* __restrict__ input, T* __restrict__ output,
    size_t baseShard, uint32_t countRem, uint32_t ranksRecip,
    size_t maxShardElems, size_t shardStrideElems, size_t chunkElems) {
  int lane = blockIdx.x;
  int tid = threadIdx.x;
  size_t offset = size_t(lane) * chunkElems;
  if (offset >= maxShardElems) return;
  size_t txLen = min(chunkElems, maxShardElems - offset);

  size_t len0 = (txLen >= 16) ? ((txLen >> 1) & ~size_t(7)) : txLen;
  size_t len1 = txLen - len0;
  size_t offA = offset;
  size_t offB = offset + len0;

  auto shardBegin = [&](int r) -> size_t {
    return size_t(r) * baseShard +
           size_t((countRem * uint32_t(r) * ranksRecip) >> 16);
  };

  size_t idxA = size_t(kPipeFlagBaseSlot + 2 * lane) * kFlagStrideU64;
  size_t idxB = size_t(kPipeFlagBaseSlot + 2 * lane + 1) * kFlagStrideU64;
  uint64_t* locFlagA =
      reinterpret_cast<uint64_t*>(localBase + layout.fwdFlagOffset) + idxA;
  uint64_t* nxtFlagA =
      reinterpret_cast<uint64_t*>(nextBase + layout.fwdFlagOffset) + idxA;
  uint64_t* locFlagB =
      reinterpret_cast<uint64_t*>(localBase + layout.fwdFlagOffset) + idxB;
  uint64_t* nxtFlagB =
      reinterpret_cast<uint64_t*>(nextBase + layout.fwdFlagOffset) + idxB;
  uint64_t* locAck =
      reinterpret_cast<uint64_t*>(localBase + layout.ackFlagOffset) + idxA;
  uint64_t* prvAck =
      reinterpret_cast<uint64_t*>(prevBase + layout.ackFlagOffset) + idxA;

  uint64_t seqA = (tid == 0) ? fwdSeqs[idxA] : 0;
  uint64_t seqB = (tid == 0) ? fwdSeqs[idxB] : 0;

  float* localRs = reinterpret_cast<float*>(localBase + layout.rsOffset);
  float* nextRs = reinterpret_cast<float*>(nextBase + layout.rsOffset);
  T* localAg = reinterpret_cast<T*>(localBase + layout.agOffset);
  T* nextAg = reinterpret_cast<T*>(nextBase + layout.agOffset);

  // --- Phase 1: Fused ReduceScatter Step 0 ---
  int slot = decSlot(ringPos, ranks);
  int rank0 = rankOrder[slot];
  size_t sb0 = shardBegin(rank0);
  size_t sLen0 = shardBegin(rank0 + 1) - sb0;
  size_t vA0 = (offA < sLen0) ? min(len0, sLen0 - offA) : 0;
  size_t vB0 = (offB < sLen0) ? min(len1, sLen0 - offB) : 0;
  size_t slotBase0 = size_t(slot) * shardStrideElems;

  pushInputAsFloat<T>(nextRs + slotBase0 + offA, input + sb0 + offA, vA0, len0,
                      tid, Threads);
  __syncthreads();
  if (tid == 0) stReleaseSys(nxtFlagA, ++seqA);
  __syncthreads();

  if (len1) {
    pushInputAsFloat<T>(nextRs + slotBase0 + offB, input + sb0 + offB, vB0,
                        len1, tid, Threads);
  }
  __syncthreads();
  if (tid == 0) {
    stReleaseSys(nxtFlagB, ++seqB);
    waitAcquireSys(locFlagA, seqA);
  }
  __syncthreads();

  // --- Phase 1: ReduceScatter Steps 1 .. ranks - 2 ---
  for (int step = 1; step < ranks - 1; ++step) {
    slot = decSlot(slot, ranks);
    int ownerRank = rankOrder[slot];
    size_t sb = shardBegin(ownerRank);
    size_t sLen = shardBegin(ownerRank + 1) - sb;
    size_t vA = (offA < sLen) ? min(len0, sLen - offA) : 0;
    size_t vB = (offB < sLen) ? min(len1, sLen - offB) : 0;
    size_t slotBase = size_t(slot) * shardStrideElems;

    reduceAndPushFloat<T>(nextRs + slotBase + offA, input + sb + offA,
                          localRs + slotBase + offA, vA, len0, tid, Threads);
    __syncthreads();
    if (tid == 0) {
      stReleaseSys(nxtFlagA, ++seqA);
      waitAcquireSys(locFlagB, seqB);
    }
    __syncthreads();

    if (len1) {
      reduceAndPushFloat<T>(nextRs + slotBase + offB, input + sb + offB,
                            localRs + slotBase + offB, vB, len1, tid, Threads);
    }
    __syncthreads();
    if (tid == 0) {
      stReleaseSys(nxtFlagB, ++seqB);
      waitAcquireSys(locFlagA, seqA);
    }
    __syncthreads();
  }

  // --- Seamless Transition: Final RS Reduction FUSED with AG Step 0 ---
  size_t myBegin = shardBegin(rank);
  size_t myLen = shardBegin(rank + 1) - myBegin;
  size_t myVA = (offA < myLen) ? min(len0, myLen - offA) : 0;
  size_t myVB = (offB < myLen) ? min(len1, myLen - offB) : 0;
  size_t myBase = size_t(ringPos) * shardStrideElems;

  reduceFinal<T, true>(output + myBegin + offA, nextAg + myBase + offA,
                       input + myBegin + offA, localRs + myBase + offA, myVA,
                       len0, tid, Threads);
  __syncthreads();
  if (tid == 0) {
    stReleaseSys(nxtFlagA, ++seqA);
    waitAcquireSys(locFlagB, seqB);
  }
  __syncthreads();

  if (len1) {
    reduceFinal<T, true>(output + myBegin + offB, nextAg + myBase + offB,
                         input + myBegin + offB, localRs + myBase + offB, myVB,
                         len1, tid, Threads);
  }
  __syncthreads();
  if (tid == 0) {
    stReleaseSys(nxtFlagB, ++seqB);
    waitAcquireSys(locFlagA, seqA);
  }
  __syncthreads();

  // --- Phase 2: AllGather Steps 1 .. ranks - 2 ---
  slot = ringPos;
  for (int step = 1; step < ranks - 1; ++step) {
    slot = decSlot(slot, ranks);
    int ownerRank = rankOrder[slot];
    size_t ob = shardBegin(ownerRank);
    size_t oLen = shardBegin(ownerRank + 1) - ob;
    size_t oVA = (offA < oLen) ? min(len0, oLen - offA) : 0;
    size_t oVB = (offB < oLen) ? min(len1, oLen - offB) : 0;
    size_t slotBase = size_t(slot) * shardStrideElems;

    pushStreamPartial<T>(nextAg + slotBase + offA, output + ob + offA,
                         localAg + slotBase + offA, oVA, len0, tid, Threads);
    __syncthreads();
    if (tid == 0) {
      stReleaseSys(nxtFlagA, ++seqA);
      waitAcquireSys(locFlagB, seqB);
    }
    __syncthreads();

    if (len1) {
      pushStreamPartial<T>(nextAg + slotBase + offB, output + ob + offB,
                           localAg + slotBase + offB, oVB, len1, tid, Threads);
    }
    __syncthreads();
    if (tid == 0) {
      stReleaseSys(nxtFlagB, ++seqB);
      waitAcquireSys(locFlagA, seqA);
    }
    __syncthreads();
  }

  // --- Epilogue: copy final AG shard A while waiting for B ---
  int lastSlot = decSlot(slot, ranks);
  int lastRank = rankOrder[lastSlot];
  size_t lb = shardBegin(lastRank);
  size_t lastLen = shardBegin(lastRank + 1) - lb;
  size_t lastVA = (offA < lastLen) ? min(len0, lastLen - offA) : 0;
  size_t lastVB = (offB < lastLen) ? min(len1, lastLen - offB) : 0;
  size_t lastBase = size_t(lastSlot) * shardStrideElems;

  if (lastVA) {
    copyLocalStream<T>(output + lb + offA, localAg + lastBase + offA, lastVA,
                       tid, Threads);
  }
  if (tid == 0) waitAcquireSys(locFlagB, seqB);
  __syncthreads();
  if (lastVB) {
    copyLocalStream<T>(output + lb + offB, localAg + lastBase + offB, lastVB,
                       tid, Threads);
  }
  __syncthreads();

  if (tid == 0) {
    fwdSeqs[idxA] = seqA;
    fwdSeqs[idxB] = seqB;
    uint64_t aseq = ++ackSeqs[idxA];
    stReleaseSys(prvAck, aseq);
    waitAcquireSys(locAck, aseq);
  }
}

template <class T, int Threads>
inline void launch1StepTyped(int lanes, char* localBase, char* nextBase,
                             char* prevBase, Layout const& layout,
                             uint64_t* fwdSeqs, uint64_t* ackSeqs,
                             int const* deviceRankOrder, int rank, int ringPos,
                             int ranks, NetworkOperation op, void const* input,
                             void* output, size_t baseShard, uint32_t countRem,
                             uint32_t ranksRecip, size_t maxShardElems,
                             size_t shardStrideElems, size_t chunkElems,
                             cudaStream_t stream) {
  if (op == NetworkOperation::AllGather) {
    allGather1StepKernel<T, Threads><<<lanes, Threads, 0, stream>>>(
        localBase, nextBase, prevBase, layout, fwdSeqs, ackSeqs,
        deviceRankOrder, rank, ringPos, ranks, static_cast<T const*>(input),
        static_cast<T*>(output), maxShardElems, shardStrideElems, chunkElems);
  } else if (op == NetworkOperation::ReduceScatter) {
    reduceScatter1StepKernel<T, Threads><<<lanes, Threads, 0, stream>>>(
        localBase, nextBase, prevBase, layout, fwdSeqs, ackSeqs,
        deviceRankOrder, rank, ringPos, ranks, static_cast<T const*>(input),
        static_cast<T*>(output), maxShardElems, shardStrideElems, chunkElems);
  } else {
    allReduce1StepKernel<T, Threads><<<lanes, Threads, 0, stream>>>(
        localBase, nextBase, prevBase, layout, fwdSeqs, ackSeqs,
        deviceRankOrder, rank, ringPos, ranks, static_cast<T const*>(input),
        static_cast<T*>(output), baseShard, countRem, ranksRecip, maxShardElems,
        shardStrideElems, chunkElems);
  }
}

template <class T, int Threads>
inline void launch2StepTyped(int lanes, char* localBase, char* nextBase,
                             char* prevBase, Layout const& layout,
                             uint64_t* fwdSeqs, uint64_t* ackSeqs,
                             int const* deviceRankOrder, int rank, int ringPos,
                             int ranks, NetworkOperation op, void const* input,
                             void* output, size_t baseShard, uint32_t countRem,
                             uint32_t ranksRecip, size_t maxShardElems,
                             size_t shardStrideElems, size_t chunkElems,
                             cudaStream_t stream) {
  if (op == NetworkOperation::AllGather) {
    allGather2StepKernel<T, Threads><<<lanes, Threads, 0, stream>>>(
        localBase, nextBase, prevBase, layout, fwdSeqs, ackSeqs,
        deviceRankOrder, rank, ringPos, ranks, static_cast<T const*>(input),
        static_cast<T*>(output), maxShardElems, shardStrideElems, chunkElems);
  } else if (op == NetworkOperation::ReduceScatter) {
    reduceScatter2StepKernel<T, Threads><<<lanes, Threads, 0, stream>>>(
        localBase, nextBase, prevBase, layout, fwdSeqs, ackSeqs,
        deviceRankOrder, rank, ringPos, ranks, static_cast<T const*>(input),
        static_cast<T*>(output), maxShardElems, shardStrideElems, chunkElems);
  } else {
    allReduce2StepKernel<T, Threads><<<lanes, Threads, 0, stream>>>(
        localBase, nextBase, prevBase, layout, fwdSeqs, ackSeqs,
        deviceRankOrder, rank, ringPos, ranks, static_cast<T const*>(input),
        static_cast<T*>(output), baseShard, countRem, ranksRecip, maxShardElems,
        shardStrideElems, chunkElems);
  }
}

inline bool supports(Layout const& layout, size_t totalCallBytes) {
  return layout.totalBytes > 0 && totalCallBytes >= kMinCompleteBytes &&
         totalCallBytes <= kMaxCompleteBytes;
}

inline cudaError_t launch(char* localBase, char* cwNextBase, char* ccwNextBase,
                          Layout const& layout, uint64_t* fwdSeqs,
                          uint64_t* ackSeqs, int const* deviceRankOrder,
                          int rank, int ringPos, int ranks, int smCount,
                          ScalarType dtype, NetworkOperation op,
                          void const* input, void* output, size_t count,
                          cudaStream_t stream) {
  size_t maxShardElems = (op == NetworkOperation::AllReduce)
                             ? (count + size_t(ranks) - 1) / size_t(ranks)
                             : count;
  if (!maxShardElems) return cudaErrorInvalidValue;
  size_t shardStrideElems = (maxShardElems + 7) & ~size_t(7);
  size_t elemWireBytes =
      (op == NetworkOperation::AllGather) ? scalarBytes(dtype) : sizeof(float);
  if (size_t(ranks) * shardStrideElems * elemWireBytes > layout.planeBytes)
    return cudaErrorInvalidValue;

  size_t shardWireBytes = maxShardElems * elemWireBytes;
  bool use2Step = false;
  int targetLanes = 32;
  int threads = 64;
  if (shardWireBytes <= (4UL << 10)) {
    use2Step = false;
    targetLanes = 4;
    threads = 64;
  } else if (shardWireBytes <= (16UL << 10)) {
    use2Step = false;
    targetLanes = 16;
    threads = 64;
  } else if (shardWireBytes <= (32UL << 10)) {
    use2Step = false;
    targetLanes = 32;
    threads = 64;
  } else if (shardWireBytes <= (64UL << 10)) {
    use2Step = false;
    targetLanes = 64;
    threads = 64;
  } else if (shardWireBytes <= (128UL << 10)) {
    use2Step = true;
    targetLanes = 32;
    threads = 64;
  } else if (shardWireBytes <= (256UL << 10)) {
    use2Step = true;
    targetLanes = 16;
    threads = 128;
  } else if (shardWireBytes <= (512UL << 10)) {
    use2Step = true;
    targetLanes = (op == NetworkOperation::AllReduce) ? 8 : 16;
    threads = 256;
  } else {
    use2Step = true;
    targetLanes = 8;
    threads = 256;
  }

  int maxConcurrentLanes = kMaxActiveLanes;
  if (smCount > 0) {
    int p2 = 1;
    while ((p2 << 1) <= smCount && (p2 << 1) <= kMaxActiveLanes) p2 <<= 1;
    maxConcurrentLanes = p2;
  }
  targetLanes = std::min(targetLanes, maxConcurrentLanes);

  size_t minChunkElems = (shardWireBytes <= (16UL << 10)) ? 16 : 64;
  size_t chunkElems =
      (maxShardElems + size_t(targetLanes) - 1) / size_t(targetLanes);
  chunkElems = std::max<size_t>(chunkElems, minChunkElems);
  chunkElems = (chunkElems + 7) & ~size_t(7);
  int lanes =
      int(std::min<size_t>(size_t(maxConcurrentLanes),
                           (maxShardElems + chunkElems - 1) / chunkElems));
  if (lanes < 1) lanes = 1;
  if (chunkElems < 128) use2Step = false;

  size_t baseShard = count / size_t(ranks);
  uint32_t countRem = uint32_t(count % size_t(ranks));
  uint32_t ranksRecip = ((1u << 16) + uint32_t(ranks) - 1u) / uint32_t(ranks);

  auto dispatch = [&](auto tag) {
    using T = decltype(tag);
    if (use2Step) {
      if (threads <= 64) {
        launch2StepTyped<T, 64>(lanes, localBase, cwNextBase, ccwNextBase,
                                layout, fwdSeqs, ackSeqs, deviceRankOrder, rank,
                                ringPos, ranks, op, input, output, baseShard,
                                countRem, ranksRecip, maxShardElems,
                                shardStrideElems, chunkElems, stream);
      } else if (threads <= 128) {
        launch2StepTyped<T, 128>(lanes, localBase, cwNextBase, ccwNextBase,
                                 layout, fwdSeqs, ackSeqs, deviceRankOrder,
                                 rank, ringPos, ranks, op, input, output,
                                 baseShard, countRem, ranksRecip, maxShardElems,
                                 shardStrideElems, chunkElems, stream);
      } else {
        launch2StepTyped<T, 256>(lanes, localBase, cwNextBase, ccwNextBase,
                                 layout, fwdSeqs, ackSeqs, deviceRankOrder,
                                 rank, ringPos, ranks, op, input, output,
                                 baseShard, countRem, ranksRecip, maxShardElems,
                                 shardStrideElems, chunkElems, stream);
      }
    } else {
      if (threads <= 64) {
        launch1StepTyped<T, 64>(lanes, localBase, cwNextBase, ccwNextBase,
                                layout, fwdSeqs, ackSeqs, deviceRankOrder, rank,
                                ringPos, ranks, op, input, output, baseShard,
                                countRem, ranksRecip, maxShardElems,
                                shardStrideElems, chunkElems, stream);
      } else if (threads <= 128) {
        launch1StepTyped<T, 128>(lanes, localBase, cwNextBase, ccwNextBase,
                                 layout, fwdSeqs, ackSeqs, deviceRankOrder,
                                 rank, ringPos, ranks, op, input, output,
                                 baseShard, countRem, ranksRecip, maxShardElems,
                                 shardStrideElems, chunkElems, stream);
      } else {
        launch1StepTyped<T, 256>(lanes, localBase, cwNextBase, ccwNextBase,
                                 layout, fwdSeqs, ackSeqs, deviceRankOrder,
                                 rank, ringPos, ranks, op, input, output,
                                 baseShard, countRem, ranksRecip, maxShardElems,
                                 shardStrideElems, chunkElems, stream);
      }
    }
  };

  if (dtype == ScalarType::Float32)
    dispatch(float{});
  else
    dispatch(__nv_bfloat16{});
  return cudaGetLastError();
}

}  // namespace uccl_lite::peer_ring_sm
