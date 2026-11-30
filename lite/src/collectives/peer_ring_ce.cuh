#pragma once
// Double-bank ping-pong Copy-Engine (CE) Push Ring collectives over MSCCL++
// ProxyService/PortChannel for bulk direct same-host peers (2..32 ranks,
// >=8 MiB complete tensor, FP32 and BF16, arbitrary 4B/2B alignment,
// odd/non-divisible counts, in-place and out-of-place, eager and owned CUDA
// graphs).
//
// Uses two copy contexts per rank, up to 4 lanes (2 lanes x up to 8 MiB tile
// for AllReduce; 4 lanes for AllGather/ReduceScatter), streaming loads/stores
// (__ldcs/__stcs) at >=128 MiB, and overlapped step-0 AG and RS->AG copies.
#include "uccl_lite/collective_types.hpp"
#include "uccl_lite/collectives.h"
#include <mscclpp/concurrency_device.hpp>
#include <mscclpp/core.hpp>
#include <mscclpp/memory_channel.hpp>
#include <mscclpp/port_channel.hpp>
#include <mscclpp/port_channel_device.hpp>
#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace uccl_lite::peer_ring_ce {

constexpr int kMaxLanes = 4;
constexpr int kCopyContexts = 2;
constexpr int kThreads = 512;
constexpr int kMaxWorkersPerLane = 16;
constexpr size_t kMinCompleteBytes = 8UL << 20;
constexpr size_t kStreamHintMinBytes = 128UL << 20;

using PortChan = mscclpp::PortChannelDeviceHandle;
using MemChan = mscclpp::BaseMemoryChannelDeviceHandle;

struct LaneChannels {
  PortChan out;
  PortChan in;
  MemChan ackToPrev;
  MemChan ackFromNext;
  uint64_t* ackSent;
};

struct Layout {
  size_t tileBytes = 0;   // bytes per single shard slot
  size_t planeBytes = 0;  // ranks * tileBytes (one plane per bank)
  size_t bankStride = 0;  // 3 * planeBytes (tx, rx, ag for one bank)
  size_t laneStride = 0;  // 2 * bankStride (double-buffered ping-pong banks)
  size_t totalBytes = 0;  // lanes * laneStride
  int lanes = 0;
  int workers = 1;
};

inline Layout computeLayout(size_t capacity, int ranks,
                            int maxLanes = kMaxLanes) {
  Layout l{};
  if (ranks < 2 || ranks > 32 || capacity < kMinCompleteBytes) return l;
  l.lanes = std::max(1, std::min(maxLanes, kMaxLanes));
  // 2 ping-pong banks x 3 planes x ranks slots x lanes <= 768 MiB.
  // For 8 GPUs and 1 GiB capacity: 4 lanes x 2 banks x 3 planes x 8 ranks x 4
  // MiB = 768 MiB.
  size_t shardMax =
      ((capacity + size_t(ranks) - 1) / size_t(ranks) + 255) & ~size_t(255);
  size_t maxTotal = 768UL << 20;
  size_t perSlotCap = maxTotal / (size_t(l.lanes) * 2 * 3 * size_t(ranks));
  perSlotCap &= ~size_t(255);
  size_t preferred = 4UL << 20;
  size_t tile = std::min({shardMax, preferred, perSlotCap});
  tile &= ~size_t(255);
  if (tile < 4096) tile = std::min(shardMax, perSlotCap) & ~size_t(255);
  if (tile < 256) return Layout{};
  l.tileBytes = tile;
  l.planeBytes = size_t(ranks) * l.tileBytes;
  l.bankStride = 3 * l.planeBytes;
  l.laneStride = 2 * l.bankStride;
  l.totalBytes = size_t(l.lanes) * l.laneStride;
  return l;
}

__device__ __forceinline__ void syncLane(mscclpp::DeviceSyncer* syncers,
                                         int lane, int workers) {
  if (workers > 1) {
    syncers[lane].sync(workers, -1);
  } else {
    __syncthreads();
  }
}

__device__ __forceinline__ void postedSignal(MemChan const& ch,
                                             uint64_t* sent) {
  uint64_t seq = ++(*sent);
  asm volatile("st.release.sys.global.u64 [%0], %1;"
               :
               : "l"(ch.semaphore_.remoteInboundToken), "l"(seq)
               : "memory");
}

// Pipelined double-bank drain protocol (non-const LaneChannels& because
// mscclpp::BaseMemoryChannelDeviceHandle::wait is non-const).
__device__ __forceinline__ void waveDrain(LaneChannels& ch, size_t w,
                                          size_t myWaves, int tid,
                                          mscclpp::DeviceSyncer* syncers,
                                          int lane, int workers) {
  bool isLast = (w + 1 == myWaves);
  if (tid == 0) {
    if (w == 0) {
      postedSignal(ch.ackToPrev, ch.ackSent);
      if (isLast) {
        ch.ackFromNext.wait(-1);
        postedSignal(ch.ackToPrev, ch.ackSent);
        ch.ackFromNext.wait(-1);
      }
    } else {
      if (w == 1) {
        ch.ackFromNext.wait(-1);
      }
      postedSignal(ch.ackToPrev, ch.ackSent);
      ch.ackFromNext.wait(-1);
      if (isLast) {
        postedSignal(ch.ackToPrev, ch.ackSent);
        ch.ackFromNext.wait(-1);
      }
    }
  }
  syncLane(syncers, lane, workers);
}

struct __align__(8) Bf16x4 {
  __nv_bfloat162 lo;
  __nv_bfloat162 hi;
};
static_assert(sizeof(Bf16x4) == 8, "Bf16x4 must be 8 bytes");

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

__device__ __forceinline__ float4 addFloat4(float4 a, float4 b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ float4 unpackBf16x4(Bf16x4 v) {
  float2 f0 = __bfloat1622float2(v.lo);
  float2 f1 = __bfloat1622float2(v.hi);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ Bf16x4 packBf16x4(float4 v) {
  Bf16x4 out;
  out.lo = __float22bfloat162_rn(make_float2(v.x, v.y));
  out.hi = __float22bfloat162_rn(make_float2(v.z, v.w));
  return out;
}

template <bool Streaming>
__device__ __forceinline__ float4 ldFloat4(float4 const* p) {
  if constexpr (Streaming) {
    return __ldcs(p);
  } else {
    return *p;
  }
}

template <bool Streaming>
__device__ __forceinline__ void stFloat4(float4* p, float4 v) {
  if constexpr (Streaming) {
    __stcs(p, v);
  } else {
    *p = v;
  }
}

template <bool Streaming>
__device__ __forceinline__ uint4 ldUint4(uint4 const* p) {
  if constexpr (Streaming) {
    return __ldcs(p);
  } else {
    return *p;
  }
}

template <bool Streaming>
__device__ __forceinline__ void stUint4(uint4* p, uint4 v) {
  if constexpr (Streaming) {
    __stcs(p, v);
  } else {
    *p = v;
  }
}

template <bool Streaming>
__device__ __forceinline__ Bf16x4 ldBf16x4(Bf16x4 const* p) {
  if constexpr (Streaming) {
    uint2 raw = __ldcs(reinterpret_cast<uint2 const*>(p));
    Bf16x4 out;
    out.lo = *reinterpret_cast<__nv_bfloat162 const*>(&raw.x);
    out.hi = *reinterpret_cast<__nv_bfloat162 const*>(&raw.y);
    return out;
  } else {
    return *p;
  }
}

template <bool Streaming>
__device__ __forceinline__ void stBf16x4(Bf16x4* p, Bf16x4 v) {
  if constexpr (Streaming) {
    uint2 raw;
    raw.x = *reinterpret_cast<uint32_t const*>(&v.lo);
    raw.y = *reinterpret_cast<uint32_t const*>(&v.hi);
    __stcs(reinterpret_cast<uint2*>(p), raw);
  } else {
    *p = v;
  }
}

// 4-way unrolled float4 local copy for FP32 with optional streaming hints.
template <bool StreamSrc, bool StreamDst>
__device__ __forceinline__ void copyLocalF32(float* __restrict__ dst,
                                             float const* __restrict__ src,
                                             size_t n, int tid, int nth) {
  if ((((uintptr_t)dst | (uintptr_t)src) & 15) == 0) {
    size_t n4 = n >> 2;
    auto* d4 = reinterpret_cast<float4*>(dst);
    auto const* s4 = reinterpret_cast<float4 const*>(src);
    size_t step4 = size_t(nth) * 4;
    size_t limit = (n4 >= 3 * size_t(nth)) ? (n4 - 3 * size_t(nth)) : 0;
    size_t i = tid;
    for (; i < limit; i += step4) {
      float4 v0 = ldFloat4<StreamSrc>(s4 + i);
      float4 v1 = ldFloat4<StreamSrc>(s4 + i + nth);
      float4 v2 = ldFloat4<StreamSrc>(s4 + i + 2 * nth);
      float4 v3 = ldFloat4<StreamSrc>(s4 + i + 3 * nth);
      stFloat4<StreamDst>(d4 + i, v0);
      stFloat4<StreamDst>(d4 + i + nth, v1);
      stFloat4<StreamDst>(d4 + i + 2 * nth, v2);
      stFloat4<StreamDst>(d4 + i + 3 * nth, v3);
    }
    for (; i < n4; i += nth)
      stFloat4<StreamDst>(d4 + i, ldFloat4<StreamSrc>(s4 + i));
    for (size_t j = (n4 << 2) + tid; j < n; j += nth) dst[j] = src[j];
  } else {
    for (size_t i = tid; i < n; i += nth) dst[i] = src[i];
  }
}

// 4-way unrolled uint4 local copy for BF16 with optional streaming hints.
template <bool StreamSrc, bool StreamDst>
__device__ __forceinline__ void copyLocalBf16(
    __nv_bfloat16* __restrict__ dst, __nv_bfloat16 const* __restrict__ src,
    size_t n, int tid, int nth) {
  if ((((uintptr_t)dst | (uintptr_t)src) & 15) == 0) {
    size_t n8 = n >> 3;
    auto* d4 = reinterpret_cast<uint4*>(dst);
    auto const* s4 = reinterpret_cast<uint4 const*>(src);
    size_t step4 = size_t(nth) * 4;
    size_t limit = (n8 >= 3 * size_t(nth)) ? (n8 - 3 * size_t(nth)) : 0;
    size_t i = tid;
    for (; i < limit; i += step4) {
      uint4 v0 = ldUint4<StreamSrc>(s4 + i);
      uint4 v1 = ldUint4<StreamSrc>(s4 + i + nth);
      uint4 v2 = ldUint4<StreamSrc>(s4 + i + 2 * nth);
      uint4 v3 = ldUint4<StreamSrc>(s4 + i + 3 * nth);
      stUint4<StreamDst>(d4 + i, v0);
      stUint4<StreamDst>(d4 + i + nth, v1);
      stUint4<StreamDst>(d4 + i + 2 * nth, v2);
      stUint4<StreamDst>(d4 + i + 3 * nth, v3);
    }
    for (; i < n8; i += nth)
      stUint4<StreamDst>(d4 + i, ldUint4<StreamSrc>(s4 + i));
    for (size_t j = (n8 << 3) + tid; j < n; j += nth) dst[j] = src[j];
  } else {
    for (size_t i = tid; i < n; i += nth) dst[i] = src[i];
  }
}

template <class T, bool StreamSrc, bool StreamDst>
__device__ __forceinline__ void copyLocal(T* dst, T const* src, size_t n,
                                          int tid, int nth) {
  if constexpr (sizeof(T) == 4) {
    copyLocalF32<StreamSrc, StreamDst>(dst, src, n, tid, nth);
  } else {
    copyLocalBf16<StreamSrc, StreamDst>(dst, src, n, tid, nth);
  }
}

// Decode caller input[0..validLen) into L2-warm float txBuf[0..txLen).
template <class T, bool StreamIn>
__device__ __forceinline__ void packInputToFloat(float* __restrict__ dst,
                                                 T const* __restrict__ src,
                                                 size_t validLen, size_t txLen,
                                                 int tid, int nth) {
  if constexpr (sizeof(T) == 4) {
    if (validLen == txLen) {
      copyLocalF32<StreamIn, false>(dst, src, validLen, tid, nth);
      return;
    }
  } else if constexpr (sizeof(T) == 2) {
    if (validLen == txLen && (((uintptr_t)dst & 15) == 0) &&
        (((uintptr_t)src & 7) == 0)) {
      size_t n4 = validLen >> 2;
      auto* d4 = reinterpret_cast<float4*>(dst);
      auto const* s4 = reinterpret_cast<Bf16x4 const*>(src);
      size_t step4 = size_t(nth) * 4;
      size_t limit = (n4 >= 3 * size_t(nth)) ? (n4 - 3 * size_t(nth)) : 0;
      size_t i = tid;
      for (; i < limit; i += step4) {
        Bf16x4 b0 = ldBf16x4<StreamIn>(s4 + i);
        Bf16x4 b1 = ldBf16x4<StreamIn>(s4 + i + nth);
        Bf16x4 b2 = ldBf16x4<StreamIn>(s4 + i + 2 * nth);
        Bf16x4 b3 = ldBf16x4<StreamIn>(s4 + i + 3 * nth);
        d4[i] = unpackBf16x4(b0);
        d4[i + nth] = unpackBf16x4(b1);
        d4[i + 2 * nth] = unpackBf16x4(b2);
        d4[i + 3 * nth] = unpackBf16x4(b3);
      }
      for (; i < n4; i += nth) d4[i] = unpackBf16x4(ldBf16x4<StreamIn>(s4 + i));
      for (size_t j = (n4 << 2) + tid; j < validLen; j += nth)
        dst[j] = decodeVal(src[j]);
      return;
    }
  }
  for (size_t i = tid; i < txLen; i += nth)
    dst[i] = (i < validLen) ? decodeVal(src[i]) : 0.0f;
}

// 4-way unrolled add: caller input + rxBuf -> L2-warm float txBuf.
// Streaming reads on input and dead rxBuf avoid evicting active txBuf from L2.
template <class T, bool StreamReads>
__device__ __forceinline__ void addInputAndRecvToFloat(
    float* __restrict__ dst, T const* __restrict__ inSrc,
    float const* __restrict__ rxSrc, size_t validLen, size_t txLen, int tid,
    int nth) {
  if constexpr (sizeof(T) == 4) {
    if (validLen == txLen &&
        (((uintptr_t)dst | (uintptr_t)inSrc | (uintptr_t)rxSrc) & 15) == 0) {
      size_t n4 = validLen >> 2;
      auto* d4 = reinterpret_cast<float4*>(dst);
      auto const* a4 = reinterpret_cast<float4 const*>(inSrc);
      auto const* b4 = reinterpret_cast<float4 const*>(rxSrc);
      size_t step4 = size_t(nth) * 4;
      size_t limit = (n4 >= 3 * size_t(nth)) ? (n4 - 3 * size_t(nth)) : 0;
      size_t i = tid;
      for (; i < limit; i += step4) {
        float4 x0 = ldFloat4<StreamReads>(a4 + i);
        float4 y0 = ldFloat4<StreamReads>(b4 + i);
        float4 x1 = ldFloat4<StreamReads>(a4 + i + nth);
        float4 y1 = ldFloat4<StreamReads>(b4 + i + nth);
        float4 x2 = ldFloat4<StreamReads>(a4 + i + 2 * nth);
        float4 y2 = ldFloat4<StreamReads>(b4 + i + 2 * nth);
        float4 x3 = ldFloat4<StreamReads>(a4 + i + 3 * nth);
        float4 y3 = ldFloat4<StreamReads>(b4 + i + 3 * nth);
        d4[i] = addFloat4(x0, y0);
        d4[i + nth] = addFloat4(x1, y1);
        d4[i + 2 * nth] = addFloat4(x2, y2);
        d4[i + 3 * nth] = addFloat4(x3, y3);
      }
      for (; i < n4; i += nth)
        d4[i] = addFloat4(ldFloat4<StreamReads>(a4 + i),
                          ldFloat4<StreamReads>(b4 + i));
      for (size_t j = (n4 << 2) + tid; j < validLen; j += nth)
        dst[j] = inSrc[j] + rxSrc[j];
      return;
    }
  } else if constexpr (sizeof(T) == 2) {
    if (validLen == txLen &&
        ((((uintptr_t)dst | (uintptr_t)rxSrc) & 15) == 0) &&
        (((uintptr_t)inSrc & 7) == 0)) {
      size_t n4 = validLen >> 2;
      auto* d4 = reinterpret_cast<float4*>(dst);
      auto const* a4 = reinterpret_cast<Bf16x4 const*>(inSrc);
      auto const* b4 = reinterpret_cast<float4 const*>(rxSrc);
      size_t step4 = size_t(nth) * 4;
      size_t limit = (n4 >= 3 * size_t(nth)) ? (n4 - 3 * size_t(nth)) : 0;
      size_t i = tid;
      for (; i < limit; i += step4) {
        Bf16x4 a0 = ldBf16x4<StreamReads>(a4 + i);
        float4 y0 = ldFloat4<StreamReads>(b4 + i);
        Bf16x4 a1 = ldBf16x4<StreamReads>(a4 + i + nth);
        float4 y1 = ldFloat4<StreamReads>(b4 + i + nth);
        Bf16x4 a2 = ldBf16x4<StreamReads>(a4 + i + 2 * nth);
        float4 y2 = ldFloat4<StreamReads>(b4 + i + 2 * nth);
        Bf16x4 a3 = ldBf16x4<StreamReads>(a4 + i + 3 * nth);
        float4 y3 = ldFloat4<StreamReads>(b4 + i + 3 * nth);
        d4[i] = addFloat4(unpackBf16x4(a0), y0);
        d4[i + nth] = addFloat4(unpackBf16x4(a1), y1);
        d4[i + 2 * nth] = addFloat4(unpackBf16x4(a2), y2);
        d4[i + 3 * nth] = addFloat4(unpackBf16x4(a3), y3);
      }
      for (; i < n4; i += nth)
        d4[i] = addFloat4(unpackBf16x4(ldBf16x4<StreamReads>(a4 + i)),
                          ldFloat4<StreamReads>(b4 + i));
      for (size_t j = (n4 << 2) + tid; j < validLen; j += nth)
        dst[j] = decodeVal(inSrc[j]) + rxSrc[j];
      return;
    }
  }
  for (size_t i = tid; i < txLen; i += nth)
    dst[i] = (i < validLen) ? (decodeVal(inSrc[i]) + rxSrc[i]) : 0.0f;
}

// 4-way unrolled final RS step: writes a single typed destination (caller
// output with StreamDst for RS, or L2-warm agStaging[ringPos] with
// StreamDst=false for AR).
template <class T, bool ZeroPadTail, bool StreamReads, bool StreamDst>
__device__ __forceinline__ void addFinalSingle(T* __restrict__ dst,
                                               T const* __restrict__ inSrc,
                                               float const* __restrict__ rxSrc,
                                               size_t validLen, size_t txLen,
                                               int tid, int nth) {
  if constexpr (sizeof(T) == 4) {
    if (validLen == txLen &&
        (((uintptr_t)dst | (uintptr_t)inSrc | (uintptr_t)rxSrc) & 15) == 0) {
      size_t n4 = validLen >> 2;
      auto* d4 = reinterpret_cast<float4*>(dst);
      auto const* a4 = reinterpret_cast<float4 const*>(inSrc);
      auto const* b4 = reinterpret_cast<float4 const*>(rxSrc);
      size_t step4 = size_t(nth) * 4;
      size_t limit = (n4 >= 3 * size_t(nth)) ? (n4 - 3 * size_t(nth)) : 0;
      size_t i = tid;
      for (; i < limit; i += step4) {
        float4 x0 = ldFloat4<StreamReads>(a4 + i);
        float4 y0 = ldFloat4<StreamReads>(b4 + i);
        float4 x1 = ldFloat4<StreamReads>(a4 + i + nth);
        float4 y1 = ldFloat4<StreamReads>(b4 + i + nth);
        float4 x2 = ldFloat4<StreamReads>(a4 + i + 2 * nth);
        float4 y2 = ldFloat4<StreamReads>(b4 + i + 2 * nth);
        float4 x3 = ldFloat4<StreamReads>(a4 + i + 3 * nth);
        float4 y3 = ldFloat4<StreamReads>(b4 + i + 3 * nth);
        stFloat4<StreamDst>(d4 + i, addFloat4(x0, y0));
        stFloat4<StreamDst>(d4 + i + nth, addFloat4(x1, y1));
        stFloat4<StreamDst>(d4 + i + 2 * nth, addFloat4(x2, y2));
        stFloat4<StreamDst>(d4 + i + 3 * nth, addFloat4(x3, y3));
      }
      for (; i < n4; i += nth)
        stFloat4<StreamDst>(d4 + i, addFloat4(ldFloat4<StreamReads>(a4 + i),
                                              ldFloat4<StreamReads>(b4 + i)));
      for (size_t j = (n4 << 2) + tid; j < validLen; j += nth)
        dst[j] = inSrc[j] + rxSrc[j];
      return;
    }
  } else if constexpr (sizeof(T) == 2) {
    if (validLen == txLen && (((uintptr_t)rxSrc & 15) == 0) &&
        ((((uintptr_t)dst | (uintptr_t)inSrc) & 7) == 0)) {
      size_t n4 = validLen >> 2;
      auto* d4 = reinterpret_cast<Bf16x4*>(dst);
      auto const* a4 = reinterpret_cast<Bf16x4 const*>(inSrc);
      auto const* b4 = reinterpret_cast<float4 const*>(rxSrc);
      size_t step4 = size_t(nth) * 4;
      size_t limit = (n4 >= 3 * size_t(nth)) ? (n4 - 3 * size_t(nth)) : 0;
      size_t i = tid;
      for (; i < limit; i += step4) {
        Bf16x4 a0 = ldBf16x4<StreamReads>(a4 + i);
        float4 y0 = ldFloat4<StreamReads>(b4 + i);
        Bf16x4 a1 = ldBf16x4<StreamReads>(a4 + i + nth);
        float4 y1 = ldFloat4<StreamReads>(b4 + i + nth);
        Bf16x4 a2 = ldBf16x4<StreamReads>(a4 + i + 2 * nth);
        float4 y2 = ldFloat4<StreamReads>(b4 + i + 2 * nth);
        Bf16x4 a3 = ldBf16x4<StreamReads>(a4 + i + 3 * nth);
        float4 y3 = ldFloat4<StreamReads>(b4 + i + 3 * nth);
        stBf16x4<StreamDst>(d4 + i,
                            packBf16x4(addFloat4(unpackBf16x4(a0), y0)));
        stBf16x4<StreamDst>(d4 + i + nth,
                            packBf16x4(addFloat4(unpackBf16x4(a1), y1)));
        stBf16x4<StreamDst>(d4 + i + 2 * nth,
                            packBf16x4(addFloat4(unpackBf16x4(a2), y2)));
        stBf16x4<StreamDst>(d4 + i + 3 * nth,
                            packBf16x4(addFloat4(unpackBf16x4(a3), y3)));
      }
      for (; i < n4; i += nth)
        stBf16x4<StreamDst>(
            d4 + i,
            packBf16x4(addFloat4(unpackBf16x4(ldBf16x4<StreamReads>(a4 + i)),
                                 ldFloat4<StreamReads>(b4 + i))));
      for (size_t j = (n4 << 2) + tid; j < validLen; j += nth)
        dst[j] = encodeVal<T>(decodeVal(inSrc[j]) + rxSrc[j]);
      return;
    }
  }
  size_t end = ZeroPadTail ? txLen : validLen;
  for (size_t i = tid; i < end; i += nth) {
    if (i < validLen) {
      dst[i] = encodeVal<T>(decodeVal(inSrc[i]) + rxSrc[i]);
    } else if constexpr (ZeroPadTail) {
      dst[i] = encodeVal<T>(0.0f);
    }
  }
}

// ============================================================================
// AllGather CE Push Ring Kernel (Double-Bank + Step-0 Overlap + t512/CS)
// ============================================================================
template <class T, bool StreamCaller>
__global__ void __launch_bounds__(kThreads, 1)
    allGatherRingCeKernel(LaneChannels const* __restrict__ channels,
                          char* __restrict__ ringBase, Layout layout,
                          int const* __restrict__ rankOrder, int rank,
                          int ringPos, int ranks, T const* __restrict__ input,
                          T* __restrict__ output, size_t shardElems,
                          size_t tileElems, int workers,
                          mscclpp::DeviceSyncer* __restrict__ syncers) {
  int lane = blockIdx.x / workers;
  int activeLanes = gridDim.x / workers;
  int tid = (blockIdx.x % workers) * blockDim.x + threadIdx.x;
  int nth = workers * blockDim.x;
  LaneChannels ch = channels[lane];
  size_t laneBase = size_t(lane) * layout.laneStride;
  size_t waveStride = size_t(activeLanes) * tileElems;
  size_t laneStart = size_t(lane) * tileElems;
  size_t myWaves =
      (laneStart < shardElems)
          ? ((shardElems - laneStart + waveStride - 1) / waveStride)
          : 0;

  for (size_t w = 0; w < myWaves; ++w) {
    size_t offset = laneStart + w * waveStride;
    size_t len = min(tileElems, shardElems - offset);
    size_t bytes = len * sizeof(T);
    size_t bankBase = laneBase + (w & 1) * layout.bankStride;
    size_t agBase = bankBase + 2 * layout.planeBytes;

    T* mySlotPtr = reinterpret_cast<T*>(ringBase + agBase +
                                        size_t(ringPos) * layout.tileBytes);
    copyLocal<T, StreamCaller, false>(mySlotPtr, input + offset, len, tid, nth);
    __threadfence_system();
    syncLane(syncers, lane, workers);

    for (int step = 0; step < ranks - 1; ++step) {
      int sendSlot = (ringPos - step + ranks) % ranks;
      size_t slotOff = agBase + size_t(sendSlot) * layout.tileBytes;
      if (tid == 0) {
        ch.out.putWithSignal(slotOff, slotOff, bytes);
      }
      int ownerRank = rankOrder[sendSlot];
      T* dstPtr = output + size_t(ownerRank) * shardElems + offset;
      if (step > 0 || dstPtr != input + offset) {
        T const* srcPtr = reinterpret_cast<T const*>(ringBase + slotOff);
        copyLocal<T, false, StreamCaller>(dstPtr, srcPtr, len, tid, nth);
      }
      if (tid == 0) {
        ch.in.wait(-1);
      }
      syncLane(syncers, lane, workers);
    }

    int lastSlot = (ringPos + 1) % ranks;
    int lastRank = rankOrder[lastSlot];
    T const* lastPtr = reinterpret_cast<T const*>(
        ringBase + agBase + size_t(lastSlot) * layout.tileBytes);
    copyLocal<T, StreamCaller, StreamCaller>(
        output + size_t(lastRank) * shardElems + offset, lastPtr, len, tid,
        nth);
    syncLane(syncers, lane, workers);

    waveDrain(ch, w, myWaves, tid, syncers, lane, workers);
  }
}

// ============================================================================
// ReduceScatter CE Push Ring Kernel (Double-Bank + t512/CS + No Final Fence)
// ============================================================================
template <class T, bool StreamCaller>
__global__ void __launch_bounds__(kThreads, 1)
    reduceScatterRingCeKernel(LaneChannels const* __restrict__ channels,
                              char* __restrict__ ringBase, Layout layout,
                              int const* __restrict__ rankOrder, int rank,
                              int ringPos, int ranks,
                              T const* __restrict__ input,
                              T* __restrict__ output, size_t shardElems,
                              size_t tileElems, int workers,
                              mscclpp::DeviceSyncer* __restrict__ syncers) {
  int lane = blockIdx.x / workers;
  int activeLanes = gridDim.x / workers;
  int tid = (blockIdx.x % workers) * blockDim.x + threadIdx.x;
  int nth = workers * blockDim.x;
  LaneChannels ch = channels[lane];
  size_t laneBase = size_t(lane) * layout.laneStride;
  size_t waveStride = size_t(activeLanes) * tileElems;
  size_t laneStart = size_t(lane) * tileElems;
  size_t myWaves =
      (laneStart < shardElems)
          ? ((shardElems - laneStart + waveStride - 1) / waveStride)
          : 0;

  for (size_t w = 0; w < myWaves; ++w) {
    size_t offset = laneStart + w * waveStride;
    size_t len = min(tileElems, shardElems - offset);
    size_t bytes = len * sizeof(float);
    size_t bankBase = laneBase + (w & 1) * layout.bankStride;
    size_t txBase = bankBase;
    size_t rxBase = bankBase + layout.planeBytes;

    int sendSlot0 = (ringPos - 1 + ranks) % ranks;
    int sendRank0 = rankOrder[sendSlot0];
    size_t txOff0 = txBase + size_t(sendSlot0) * layout.tileBytes;
    size_t rxOff0 = rxBase + size_t(sendSlot0) * layout.tileBytes;
    packInputToFloat<T, StreamCaller>(
        reinterpret_cast<float*>(ringBase + txOff0),
        input + size_t(sendRank0) * shardElems + offset, len, len, tid, nth);
    __threadfence_system();
    syncLane(syncers, lane, workers);
    if (tid == 0) {
      ch.out.putWithSignal(rxOff0, txOff0, bytes);
      ch.in.wait(-1);
    }
    syncLane(syncers, lane, workers);

    for (int step = 1; step < ranks - 1; ++step) {
      int slot = (ringPos - 1 - step + ranks) % ranks;
      int ownerRank = rankOrder[slot];
      size_t txOff = txBase + size_t(slot) * layout.tileBytes;
      size_t rxOff = rxBase + size_t(slot) * layout.tileBytes;
      addInputAndRecvToFloat<T, StreamCaller>(
          reinterpret_cast<float*>(ringBase + txOff),
          input + size_t(ownerRank) * shardElems + offset,
          reinterpret_cast<float const*>(ringBase + rxOff), len, len, tid, nth);
      __threadfence_system();
      syncLane(syncers, lane, workers);
      if (tid == 0) {
        ch.out.putWithSignal(rxOff, txOff, bytes);
        ch.in.wait(-1);
      }
      syncLane(syncers, lane, workers);
    }

    // Final reduction writes only local caller output (never peer-read).
    // syncLane orders all workers' reads of myRxOff before waveDrain's
    // st.release.sys ack; no system fence is required on local output stores.
    size_t myRxOff = rxBase + size_t(ringPos) * layout.tileBytes;
    addFinalSingle<T, false, StreamCaller, StreamCaller>(
        output + offset, input + size_t(rank) * shardElems + offset,
        reinterpret_cast<float const*>(ringBase + myRxOff), len, len, tid, nth);
    syncLane(syncers, lane, workers);

    waveDrain(ch, w, myWaves, tid, syncers, lane, workers);
  }
}

// ============================================================================
// AllReduce CE Push Ring Kernel (Double-Bank + RS->AG Overlap + t512/CS)
// ============================================================================
template <class T, bool StreamCaller>
__global__ void __launch_bounds__(kThreads, 1)
    allReduceRingCeKernel(LaneChannels const* __restrict__ channels,
                          char* __restrict__ ringBase, Layout layout,
                          int const* __restrict__ rankOrder, int rank,
                          int ringPos, int ranks, T const* __restrict__ input,
                          T* __restrict__ output, size_t totalCount,
                          size_t maxShardElems, size_t tileElems, int workers,
                          mscclpp::DeviceSyncer* __restrict__ syncers) {
  int lane = blockIdx.x / workers;
  int activeLanes = gridDim.x / workers;
  int tid = (blockIdx.x % workers) * blockDim.x + threadIdx.x;
  int nth = workers * blockDim.x;
  LaneChannels ch = channels[lane];
  size_t laneBase = size_t(lane) * layout.laneStride;
  size_t waveStride = size_t(activeLanes) * tileElems;
  size_t laneStart = size_t(lane) * tileElems;
  size_t myWaves =
      (laneStart < maxShardElems)
          ? ((maxShardElems - laneStart + waveStride - 1) / waveStride)
          : 0;

  auto shardBegin = [&](int r) -> size_t {
    return totalCount * size_t(r) / size_t(ranks);
  };
  auto shardLen = [&](int r) -> size_t {
    return totalCount * size_t(r + 1) / size_t(ranks) - shardBegin(r);
  };

  for (size_t w = 0; w < myWaves; ++w) {
    size_t offset = laneStart + w * waveStride;
    size_t txLen = min(tileElems, maxShardElems - offset);
    size_t rsBytes = txLen * sizeof(float);
    size_t agBytes = txLen * sizeof(T);
    size_t bankBase = laneBase + (w & 1) * layout.bankStride;
    size_t txBase = bankBase;
    size_t rxBase = bankBase + layout.planeBytes;
    size_t agBase = bankBase + 2 * layout.planeBytes;

    // --- Phase 1: ReduceScatter ---
    int sendSlot0 = (ringPos - 1 + ranks) % ranks;
    int sendRank0 = rankOrder[sendSlot0];
    size_t sLen0 = shardLen(sendRank0);
    size_t valid0 = (offset < sLen0) ? min(txLen, sLen0 - offset) : 0;
    size_t txOff0 = txBase + size_t(sendSlot0) * layout.tileBytes;
    size_t rxOff0 = rxBase + size_t(sendSlot0) * layout.tileBytes;
    packInputToFloat<T, StreamCaller>(
        reinterpret_cast<float*>(ringBase + txOff0),
        input + shardBegin(sendRank0) + offset, valid0, txLen, tid, nth);
    __threadfence_system();
    syncLane(syncers, lane, workers);
    if (tid == 0) {
      ch.out.putWithSignal(rxOff0, txOff0, rsBytes);
      ch.in.wait(-1);
    }
    syncLane(syncers, lane, workers);

    for (int step = 1; step < ranks - 1; ++step) {
      int slot = (ringPos - 1 - step + ranks) % ranks;
      int ownerRank = rankOrder[slot];
      size_t sLen = shardLen(ownerRank);
      size_t valid = (offset < sLen) ? min(txLen, sLen - offset) : 0;
      size_t txOff = txBase + size_t(slot) * layout.tileBytes;
      size_t rxOff = rxBase + size_t(slot) * layout.tileBytes;
      addInputAndRecvToFloat<T, StreamCaller>(
          reinterpret_cast<float*>(ringBase + txOff),
          input + shardBegin(ownerRank) + offset,
          reinterpret_cast<float const*>(ringBase + rxOff), valid, txLen, tid,
          nth);
      __threadfence_system();
      syncLane(syncers, lane, workers);
      if (tid == 0) {
        ch.out.putWithSignal(rxOff, txOff, rsBytes);
        ch.in.wait(-1);
      }
      syncLane(syncers, lane, workers);
    }

    size_t myLen = shardLen(rank);
    size_t myValid = (offset < myLen) ? min(txLen, myLen - offset) : 0;
    size_t myRxOff = rxBase + size_t(ringPos) * layout.tileBytes;
    size_t myAgOff = agBase + size_t(ringPos) * layout.tileBytes;
    addFinalSingle<T, true, StreamCaller, false>(
        reinterpret_cast<T*>(ringBase + myAgOff),
        input + shardBegin(rank) + offset,
        reinterpret_cast<float const*>(ringBase + myRxOff), myValid, txLen, tid,
        nth);
    __threadfence_system();
    syncLane(syncers, lane, workers);

    // --- Phase 2: AllGather (overlaps agBuf -> output for ALL steps incl. 0)
    // ---
    for (int step = 0; step < ranks - 1; ++step) {
      int sendSlot = (ringPos - step + ranks) % ranks;
      size_t slotOff = agBase + size_t(sendSlot) * layout.tileBytes;
      if (tid == 0) {
        ch.out.putWithSignal(slotOff, slotOff, agBytes);
      }
      int ownerRank = rankOrder[sendSlot];
      size_t oLen = shardLen(ownerRank);
      size_t oValid = (offset < oLen) ? min(txLen, oLen - offset) : 0;
      if (oValid) {
        T const* srcPtr = reinterpret_cast<T const*>(ringBase + slotOff);
        copyLocal<T, false, StreamCaller>(
            output + shardBegin(ownerRank) + offset, srcPtr, oValid, tid, nth);
      }
      if (tid == 0) {
        ch.in.wait(-1);
      }
      syncLane(syncers, lane, workers);
    }

    int lastSlot = (ringPos + 1) % ranks;
    int lastRank = rankOrder[lastSlot];
    size_t lastLen = shardLen(lastRank);
    size_t lastValid = (offset < lastLen) ? min(txLen, lastLen - offset) : 0;
    if (lastValid) {
      T const* lastPtr = reinterpret_cast<T const*>(
          ringBase + agBase + size_t(lastSlot) * layout.tileBytes);
      copyLocal<T, StreamCaller, StreamCaller>(
          output + shardBegin(lastRank) + offset, lastPtr, lastValid, tid, nth);
    }
    syncLane(syncers, lane, workers);

    waveDrain(ch, w, myWaves, tid, syncers, lane, workers);
  }
}

inline int selectWorkers(int device, int lanes) {
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return 1;
  int activeAr0 = 0, activeAr1 = 0, activeAg0 = 0, activeAg1 = 0, activeRs0 = 0,
      activeRs1 = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &activeAr0, allReduceRingCeKernel<float, false>, kThreads, 0) !=
          cudaSuccess ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &activeAr1, allReduceRingCeKernel<float, true>, kThreads, 0) !=
          cudaSuccess ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &activeAg0, allGatherRingCeKernel<float, false>, kThreads, 0) !=
          cudaSuccess ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &activeAg1, allGatherRingCeKernel<float, true>, kThreads, 0) !=
          cudaSuccess ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &activeRs0, reduceScatterRingCeKernel<float, false>, kThreads, 0) !=
          cudaSuccess ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &activeRs1, reduceScatterRingCeKernel<float, true>, kThreads, 0) !=
          cudaSuccess)
    return 1;
  int active = std::min(
      {activeAr0, activeAr1, activeAg0, activeAg1, activeRs0, activeRs1});
  int maxTotalBlocks = std::max(1, active * prop.multiProcessorCount);
  int perLane = std::max(1, (maxTotalBlocks / 2) / std::max(1, lanes));
  return std::min(kMaxWorkersPerLane, perLane);
}

template <class T, bool StreamCaller>
inline cudaError_t dispatchTyped(LaneChannels const* channels, char* ringBase,
                                 Layout const& effLayout,
                                 int const* deviceRankOrder, int rank,
                                 int ringPos, int ranks, NetworkOperation op,
                                 void const* input, void* output, size_t count,
                                 size_t maxShardElems, size_t tileElems,
                                 mscclpp::DeviceSyncer* syncers,
                                 cudaStream_t stream) {
  int grid = effLayout.lanes * effLayout.workers;
  if (op == NetworkOperation::AllGather) {
    allGatherRingCeKernel<T, StreamCaller><<<grid, kThreads, 0, stream>>>(
        channels, ringBase, effLayout, deviceRankOrder, rank, ringPos, ranks,
        static_cast<T const*>(input), static_cast<T*>(output), maxShardElems,
        tileElems, effLayout.workers, syncers);
  } else if (op == NetworkOperation::ReduceScatter) {
    reduceScatterRingCeKernel<T, StreamCaller><<<grid, kThreads, 0, stream>>>(
        channels, ringBase, effLayout, deviceRankOrder, rank, ringPos, ranks,
        static_cast<T const*>(input), static_cast<T*>(output), maxShardElems,
        tileElems, effLayout.workers, syncers);
  } else {
    allReduceRingCeKernel<T, StreamCaller><<<grid, kThreads, 0, stream>>>(
        channels, ringBase, effLayout, deviceRankOrder, rank, ringPos, ranks,
        static_cast<T const*>(input), static_cast<T*>(output), count,
        maxShardElems, tileElems, effLayout.workers, syncers);
  }
  return cudaGetLastError();
}

inline cudaError_t launch(LaneChannels const* channels, char* ringBase,
                          Layout const& layout, int const* deviceRankOrder,
                          int rank, int ringPos, int ranks, ScalarType dtype,
                          NetworkOperation op, void const* input, void* output,
                          size_t count, mscclpp::DeviceSyncer* syncers,
                          cudaStream_t stream) {
  size_t maxShardElems = (op == NetworkOperation::AllReduce)
                             ? (count + size_t(ranks) - 1) / size_t(ranks)
                             : count;
  size_t wireElemBytes =
      (op == NetworkOperation::AllGather) ? scalarBytes(dtype) : sizeof(float);
  if (!maxShardElems || !layout.totalBytes || layout.lanes < 1)
    return cudaErrorInvalidValue;

  size_t totalCallBytes =
      count * scalarBytes(dtype) *
      (op == NetworkOperation::AllReduce ? 1 : size_t(ranks));
  size_t shardBytes = maxShardElems * wireElemBytes;
  constexpr size_t kMinTileBytes = 256UL << 10;
  size_t minTileElems = std::max<size_t>(1, kMinTileBytes / wireElemBytes);
  // AllReduce uses 2 lanes (1 dedicated lane per copy context with s2) and
  // reclaims the full 768 MiB double-bank budget for up to 8 MiB per-shard
  // tiles (matching ring-ce-2-*-t512-s2), halving proxy FIFO commands and
  // doubling DMA chunk size at 16M-1G. AllGather and ReduceScatter keep 4 lanes
  // (2 lanes at <=1 MiB shard) with up to 4 MiB ping-pong tiles.
  bool isAr = (op == NetworkOperation::AllReduce);
  int activeLanes = (isAr || shardBytes <= (1UL << 20))
                        ? std::min(2, layout.lanes)
                        : layout.lanes;
  if (maxShardElems < size_t(activeLanes) * minTileElems) {
    activeLanes = int(
        std::max<size_t>(1, (maxShardElems + minTileElems - 1) / minTileElems));
    activeLanes = std::min(activeLanes, layout.lanes);
  }

  // Max per-slot bytes for 2 ping-pong banks x 3 planes x ranks x activeLanes.
  // For 8 GPUs and 768 MiB alloc: activeLanes=2 -> 8 MiB; activeLanes=4 -> 4
  // MiB.
  size_t effCapTileBytes =
      (layout.totalBytes / (size_t(activeLanes) * 2 * 3 * size_t(ranks))) &
      ~size_t(255);
  if (effCapTileBytes < 256) return cudaErrorInvalidValue;

  size_t targetMaxTileBytes = isAr ? (8UL << 20) : (4UL << 20);
  size_t effMaxTileBytes = std::max<size_t>(
      256, std::min(effCapTileBytes, targetMaxTileBytes) & ~size_t(255));
  size_t maxTileElems = effMaxTileBytes / wireElemBytes;
  if (!maxTileElems) return cudaErrorInvalidValue;

  size_t tileElems =
      (maxShardElems + size_t(activeLanes) - 1) / size_t(activeLanes);
  if (tileElems > maxTileElems) {
    size_t waves = (maxShardElems + size_t(activeLanes) * maxTileElems - 1) /
                   (size_t(activeLanes) * maxTileElems);
    tileElems = (maxShardElems + size_t(activeLanes) * waves - 1) /
                (size_t(activeLanes) * waves);
    tileElems = std::min(tileElems, maxTileElems);
  }
  if (tileElems < maxTileElems) {
    size_t alignElems = (wireElemBytes == 2) ? 8 : 4;
    tileElems = std::min(maxTileElems,
                         (tileElems + alignElems - 1) & ~(alignElems - 1));
  }
  activeLanes = int(std::min<size_t>(
      size_t(activeLanes), (maxShardElems + tileElems - 1) / tileElems));

  size_t compactTileBytes = ((tileElems * wireElemBytes + 255) & ~size_t(255));
  compactTileBytes =
      std::max<size_t>(256, std::min(compactTileBytes, effCapTileBytes));

  Layout effLayout{};
  effLayout.tileBytes = compactTileBytes;
  effLayout.planeBytes = size_t(ranks) * compactTileBytes;
  effLayout.bankStride = 3 * effLayout.planeBytes;
  effLayout.laneStride = 2 * effLayout.bankStride;
  effLayout.totalBytes = size_t(activeLanes) * effLayout.laneStride;
  effLayout.lanes = activeLanes;
  effLayout.workers = layout.workers;

  bool streamCaller = (totalCallBytes >= kStreamHintMinBytes);
  if (dtype == ScalarType::Float32) {
    if (streamCaller)
      return dispatchTyped<float, true>(
          channels, ringBase, effLayout, deviceRankOrder, rank, ringPos, ranks,
          op, input, output, count, maxShardElems, tileElems, syncers, stream);
    return dispatchTyped<float, false>(
        channels, ringBase, effLayout, deviceRankOrder, rank, ringPos, ranks,
        op, input, output, count, maxShardElems, tileElems, syncers, stream);
  } else {
    if (streamCaller)
      return dispatchTyped<__nv_bfloat16, true>(
          channels, ringBase, effLayout, deviceRankOrder, rank, ringPos, ranks,
          op, input, output, count, maxShardElems, tileElems, syncers, stream);
    return dispatchTyped<__nv_bfloat16, false>(
        channels, ringBase, effLayout, deviceRankOrder, rank, ringPos, ranks,
        op, input, output, count, maxShardElems, tileElems, syncers, stream);
  }
}

}  // namespace uccl_lite::peer_ring_ce
