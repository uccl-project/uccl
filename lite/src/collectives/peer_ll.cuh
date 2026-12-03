#pragma once
// Topology-aware multi-CTA LL16 packet collectives for direct same-host FP32
// peers (2..32 ranks, 1 KiB..256 KiB, eager and owned CUDA graphs, arbitrary
// 4-byte alignment, odd/non-divisible counts, in-place and out-of-place).
//
// Regime dispatch across disjoint double-buffered packet buckets with
// 128-byte padded per-CTA epoch counters:
//   - 1-hop all-to-all (A2A): 1..8 KiB AllReduce (1 CTA <=4 KiB, 4 CTAs at
//     8 KiB) and 1..256 KiB AllGather/ReduceScatter (1 CTA <=16 KiB on the
//     scalar path; 8 CTAs with 64-bit uint2 vectorization at 32..256 KiB).
//   - Topology-ordered log2(ranks)-hop Hypercube AllReduce (16..256 KiB)
//     across fixed 32-CTA buckets with adaptive warp counts (32t..512t).
#include "uccl_lite/collectives.h"
#include <mscclpp/memory_channel.hpp>
#include <mscclpp/packet_device.hpp>
#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <cuda_runtime.h>

namespace uccl_lite::peer_ll {

constexpr size_t kMaximumCompleteBytes = 256UL
                                         << 10;  // 256 KiB complete tensor
constexpr int kThreads = 256;
constexpr int kMaxCtas = 32;
constexpr size_t kEpochStrideWords =
    32;  // 128B per CTA: zero cross-SM false sharing
using Channel = mscclpp::BaseMemoryChannelDeviceHandle;
using Packet = mscclpp::LL16Packet;

struct BucketSpec {
  size_t packetOffset = 0;  // byte offset relative to ll.offset
  size_t rowPackets = 0;    // packets per rank row (a2a) or maxPairs (hc)
  size_t bankPackets = 0;   // total packets in one bank
  size_t epochOffset =
      0;  // byte offset relative to ll.offset for padded epochs
  int ctas = 0;
  int threads = kThreads;
};

struct StorageLayout {
  size_t offset = 0;
  size_t bytes = 0;
  size_t maximumCompleteBytes = 0;
  bool powerOfTwo = false;
  int levels = 0;
  BucketSpec a2a[4]{};  // [0]=1CTA <=16K AG/RS & <=4K AR, [1]=8CTA 32..128K,
                        // [2]=8CTA 256K, [3]=4CTA 8K AR
  BucketSpec hc[3]{};   // [0]=32CTA 16K, [1]=32CTA 32..128K, [2]=32CTA 256K
  size_t totalPacketBytes = 0;
};

inline StorageLayout storageLayout(size_t capacity, int ranks) {
  StorageLayout layout{};
  if (ranks < 2 || ranks > 32 || capacity < sizeof(float) ||
      capacity > (1UL << 30))
    return layout;
  layout.maximumCompleteBytes =
      std::min(capacity, kMaximumCompleteBytes) / sizeof(float) * sizeof(float);
  layout.powerOfTwo = (ranks & (ranks - 1)) == 0;
  layout.levels = 0;
  if (layout.powerOfTwo) {
    for (int r = ranks; r > 1; r >>= 1) ++layout.levels;
  }

  auto align256 = [](size_t v) { return (v + 255) & ~size_t(255); };
  size_t cursor = 0;

  auto addA2a = [&](int idx, int ctas, int threads, size_t maxRowFloats) {
    size_t rp = (maxRowFloats + 1) / 2;
    if (!rp) rp = 1;
    layout.a2a[idx].ctas = ctas;
    layout.a2a[idx].threads = threads;
    layout.a2a[idx].packetOffset = cursor;
    layout.a2a[idx].rowPackets = rp;
    layout.a2a[idx].bankPackets = size_t(ranks) * rp;
    cursor =
        align256(cursor + 2 * layout.a2a[idx].bankPackets * sizeof(Packet));
  };

  size_t capFloats = layout.maximumCompleteBytes / sizeof(float);
  size_t b0MaxFloats = std::min<size_t>(capFloats, 1024);  // <= 4 KiB AR
  size_t b1MaxFloats = std::min<size_t>(
      capFloats / ranks, (128UL << 10) / (sizeof(float) * ranks));
  size_t b2MaxFloats = std::min<size_t>(
      capFloats / ranks, (256UL << 10) / (sizeof(float) * ranks));
  addA2a(0, 1, 256,
         std::max<size_t>(
             b0MaxFloats,
             std::min<size_t>(capFloats / ranks,
                              (16UL << 10) / (sizeof(float) * ranks))));
  if (layout.maximumCompleteBytes > (16UL << 10) && b1MaxFloats > 0)
    addA2a(1, 8, 256, b1MaxFloats);
  if (layout.maximumCompleteBytes > (128UL << 10) && b2MaxFloats > 0)
    addA2a(2, 8, 256, b2MaxFloats);
  // Dedicated 4-CTA x 256t A2A bucket for >4 KiB .. 8 KiB AR (1024 pairs -> 1
  // iter/thread, 1 RTT!).
  if (layout.maximumCompleteBytes > (4UL << 10))
    addA2a(3, 4, 256, std::min<size_t>(capFloats, 2048));

  auto addHc = [&](int idx, int ctas, int threads, size_t maxCompleteBytes) {
    size_t maxFloats =
        std::min(layout.maximumCompleteBytes, maxCompleteBytes) / sizeof(float);
    size_t maxPairs = (((maxFloats + 1) / 2) + size_t(ranks) - 1) /
                      size_t(ranks) * size_t(ranks);
    if (!layout.powerOfTwo || maxFloats < size_t(2 * ranks)) return;
    layout.hc[idx].ctas = ctas;
    layout.hc[idx].threads = threads;
    layout.hc[idx].packetOffset = cursor;
    layout.hc[idx].rowPackets = maxPairs;
    layout.hc[idx].bankPackets = 2 * maxPairs;
    cursor = align256(cursor + 2 * layout.hc[idx].bankPackets * sizeof(Packet));
  };
  if (layout.maximumCompleteBytes >= (4UL << 10)) addHc(0, 32, 256, 16UL << 10);
  if (layout.maximumCompleteBytes > (16UL << 10))
    addHc(1, 32, 256, 128UL << 10);
  if (layout.maximumCompleteBytes > (128UL << 10))
    addHc(2, 32, 512, 256UL << 10);

  layout.totalPacketBytes = cursor;

  auto addEpoch = [&](BucketSpec& b) {
    if (!b.ctas) return;
    b.epochOffset = cursor;
    cursor = align256(cursor +
                      size_t(b.ctas) * kEpochStrideWords * sizeof(uint32_t));
  };
  for (int i = 0; i < 4; ++i) addEpoch(layout.a2a[i]);
  for (int i = 0; i < 3; ++i) addEpoch(layout.hc[i]);

  layout.bytes = cursor;
  return layout;
}

inline size_t maxBytesForArch(NetworkOperation op, int ccMajor) {
  if (ccMajor >= 12) return kMaximumCompleteBytes;
  if (op == NetworkOperation::AllGather) return 8UL << 10;
  return 16UL << 10;
}

inline int selectA2aBucket(StorageLayout const& layout, NetworkOperation op,
                           size_t count, int ranks) {
  size_t completeBytes =
      count * sizeof(float) * (op == NetworkOperation::AllReduce ? 1 : ranks);
  size_t pairs = (count + 1) / 2;
  if (op == NetworkOperation::AllReduce) {
    if (ranks <= 4 && layout.powerOfTwo && completeBytes >= (4UL << 10) &&
        (count % size_t(2 * ranks)) == 0)
      return -1;
    if (completeBytes <= (4UL << 10) && layout.a2a[0].ctas &&
        pairs <= layout.a2a[0].rowPackets)
      return 0;
    if (completeBytes <= (8UL << 10) && layout.a2a[3].ctas &&
        pairs <= layout.a2a[3].rowPackets)
      return 3;
    return -1;
  }
  if (completeBytes <= (16UL << 10) && layout.a2a[0].ctas &&
      pairs <= layout.a2a[0].rowPackets)
    return 0;
  if (completeBytes <= (128UL << 10) && layout.a2a[1].ctas &&
      pairs <= layout.a2a[1].rowPackets)
    return 1;
  if (completeBytes <= (256UL << 10) && layout.a2a[2].ctas &&
      pairs <= layout.a2a[2].rowPackets)
    return 2;
  return -1;
}

inline int selectHcBucket(StorageLayout const& layout, NetworkOperation op,
                          size_t count, int ranks) {
  if (op != NetworkOperation::AllReduce || !layout.powerOfTwo) return -1;
  size_t completeBytes = count * sizeof(float);
  size_t minHcBytes = (ranks <= 4) ? (4UL << 10) : (16UL << 10);
  if (completeBytes < minHcBytes || completeBytes > layout.maximumCompleteBytes)
    return -1;
  size_t unit = size_t(2 * ranks);
  if (count < unit || (count % unit) != 0) return -1;
  size_t pairs = count / 2;
  if (completeBytes <= (16UL << 10) && layout.hc[0].ctas &&
      pairs <= layout.hc[0].rowPackets)
    return 0;
  if (completeBytes <= (128UL << 10) && layout.hc[1].ctas &&
      pairs <= layout.hc[1].rowPackets)
    return 1;
  if (completeBytes <= (256UL << 10) && layout.hc[2].ctas &&
      pairs <= layout.hc[2].rowPackets)
    return 2;
  return -1;
}

inline bool supports(StorageLayout const& layout, NetworkOperation operation,
                     size_t count, int ranks, int ccMajor = 12) {
  if (!layout.bytes || !count || ranks < 2 || ranks > 32 ||
      (operation != NetworkOperation::AllReduce &&
       operation != NetworkOperation::AllGather &&
       operation != NetworkOperation::ReduceScatter))
    return false;
  size_t scale =
      sizeof(float) * (operation == NetworkOperation::AllReduce ? 1 : ranks);
  size_t maxBytes = std::min(layout.maximumCompleteBytes,
                             maxBytesForArch(operation, ccMajor));
  if (count > maxBytes / scale) return false;
  if (selectHcBucket(layout, operation, count, ranks) >= 0) return true;
  if (selectA2aBucket(layout, operation, count, ranks) >= 0) return true;
  return false;
}

static __global__ void initializeStorage(void* allocation, StorageLayout layout,
                                         uint32_t initialGeneration) {
  auto* base = static_cast<unsigned char*>(allocation) + layout.offset;
  auto* words = reinterpret_cast<uint32_t*>(base);
  size_t totalWords = layout.bytes / sizeof(uint32_t);
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < totalWords;
       i += size_t(gridDim.x) * blockDim.x) {
    words[i] = 0;
  }
  if (initialGeneration != 0 && blockIdx.x == 0) {
    auto setEpochs = [&](BucketSpec const& b) {
      if (!b.ctas) return;
      auto* ep = reinterpret_cast<uint32_t*>(base + b.epochOffset);
      for (int i = threadIdx.x; i < b.ctas; i += blockDim.x)
        ep[size_t(i) * kEpochStrideWords] = initialGeneration;
    };
    for (int i = 0; i < 4; ++i) setEpochs(layout.a2a[i]);
    for (int i = 0; i < 3; ++i) setEpochs(layout.hc[i]);
  }
}

__device__ __forceinline__ uint2 addFloatPairs(uint2 a, uint2 b) {
  return make_uint2(
      __float_as_uint(__uint_as_float(a.x) + __uint_as_float(b.x)),
      __float_as_uint(__uint_as_float(a.y) + __uint_as_float(b.y)));
}

template <bool Aligned8>
__device__ __forceinline__ uint2 loadPairExact(uint32_t const* ptr,
                                               size_t elem) {
  if constexpr (Aligned8) {
    return reinterpret_cast<uint2 const*>(ptr)[elem >> 1];
  } else {
    return make_uint2(ptr[elem], ptr[elem + 1]);
  }
}

template <bool Aligned8>
__device__ __forceinline__ void storePairExact(uint32_t* ptr, size_t elem,
                                               uint2 v) {
  if constexpr (Aligned8) {
    reinterpret_cast<uint2*>(ptr)[elem >> 1] = v;
  } else {
    ptr[elem] = v.x;
    ptr[elem + 1] = v.y;
  }
}

template <bool Aligned8>
__device__ __forceinline__ uint2 loadPairGuarded(uint32_t const* ptr,
                                                 size_t baseElem, size_t elem,
                                                 size_t count) {
  if constexpr (Aligned8) {
    return reinterpret_cast<uint2 const*>(ptr + baseElem)[elem >> 1];
  } else {
    size_t idx = baseElem + elem;
    return make_uint2(ptr[idx], elem + 1 < count ? ptr[idx + 1] : 0u);
  }
}

template <bool Aligned8>
__device__ __forceinline__ void storePairGuarded(uint32_t* ptr, size_t baseElem,
                                                 size_t elem, size_t count,
                                                 uint2 v) {
  if constexpr (Aligned8) {
    reinterpret_cast<uint2*>(ptr + baseElem)[elem >> 1] = v;
  } else {
    size_t idx = baseElem + elem;
    ptr[idx] = v.x;
    if (elem + 1 < count) ptr[idx + 1] = v.y;
  }
}

// ============================================================================
// Multi-CTA All-to-All LL16 Kernel (AG/RS <= 256 KiB, AR <= 8 KiB)
// Skip-self, zero software modulo, 128B-padded epochs, #pragma unroll 1 to
// eliminate code bloat on RS/AG/AR, scoped Aligned8 for multi-CTA & AR.
// ============================================================================
template <NetworkOperation Operation, int Threads, bool Aligned8>
__global__ void __launch_bounds__(Threads)
    exchangeA2a(void* const* __restrict__ allocations, size_t llOffset,
                BucketSpec bucket, int rank, int ranks, uint32_t const* input,
                uint32_t* output, size_t count) {
  __shared__ uint32_t generation;
  __shared__ unsigned char* sPktBase[32];
  if (threadIdx.x == 0) {
    auto* localBase = static_cast<unsigned char*>(allocations[rank]) + llOffset;
    auto* epochs = reinterpret_cast<uint32_t*>(localBase + bucket.epochOffset);
    uint32_t g = epochs[size_t(blockIdx.x) * kEpochStrideWords] + 1;
    if (g == 0) g = 2;
    epochs[size_t(blockIdx.x) * kEpochStrideWords] = g;
    generation = g;
  }
  if (threadIdx.x < ranks) {
    sPktBase[threadIdx.x] =
        static_cast<unsigned char*>(allocations[threadIdx.x]) + llOffset +
        bucket.packetOffset;
  }
  __syncthreads();

  size_t bank = size_t(generation & 1) * bucket.bankPackets;
  auto* localPkts = reinterpret_cast<Packet*>(sPktBase[rank]) + bank;
  size_t pairs = (count + 1) / 2;
  bool copyLocalAg =
      (Operation == NetworkOperation::AllGather) &&
      (reinterpret_cast<uintptr_t>(input) !=
       reinterpret_cast<uintptr_t>(output + size_t(rank) * count));

  size_t stride = size_t(gridDim.x) * Threads;
  for (size_t pair = size_t(blockIdx.x) * Threads + threadIdx.x; pair < pairs;
       pair += stride) {
    size_t element = 2 * pair;
    if constexpr (Operation != NetworkOperation::ReduceScatter) {
      uint2 localVal = loadPairGuarded<Aligned8>(input, 0, element, count);
      int destination = rank;
#pragma unroll 1
      for (int delta = 1; delta < ranks; ++delta) {
        if (++destination == ranks) destination = 0;
        auto* remote = reinterpret_cast<Packet*>(sPktBase[destination]);
        remote[bank + size_t(rank) * bucket.rowPackets + pair].write(
            localVal, generation);
      }
      if constexpr (Operation == NetworkOperation::AllGather) {
        if (copyLocalAg) {
          storePairGuarded<Aligned8>(output, size_t(rank) * count, element,
                                     count, localVal);
        }
      }
    } else {
      int destination = rank;
#pragma unroll 1
      for (int delta = 1; delta < ranks; ++delta) {
        if (++destination == ranks) destination = 0;
        uint2 value = loadPairGuarded<Aligned8>(
            input, size_t(destination) * count, element, count);
        auto* remote = reinterpret_cast<Packet*>(sPktBase[destination]);
        remote[bank + size_t(rank) * bucket.rowPackets + pair].write(
            value, generation);
      }
    }
  }
  for (size_t pair = size_t(blockIdx.x) * Threads + threadIdx.x; pair < pairs;
       pair += stride) {
    size_t element = 2 * pair;
    if constexpr (Operation == NetworkOperation::AllGather) {
      int source = rank;
#pragma unroll 1
      for (int delta = 1; delta < ranks; ++delta) {
        if (--source < 0) source = ranks - 1;
        uint2 value = localPkts[size_t(source) * bucket.rowPackets + pair].read(
            generation, -1);
        storePairGuarded<Aligned8>(output, size_t(source) * count, element,
                                   count, value);
      }
    } else {
      size_t localBaseOff = (Operation == NetworkOperation::ReduceScatter)
                                ? size_t(rank) * count
                                : 0;
      uint2 localVal =
          loadPairGuarded<Aligned8>(input, localBaseOff, element, count);
      float sum0 = 0.0f, sum1 = 0.0f;
      if constexpr (Operation == NetworkOperation::AllReduce) {
        // Every replica must use the same floating-point reduction order.
        // Starting from the local rank produces different answers on inputs
        // with cancellation, even though all ranks receive the same values.
#pragma unroll 1
        for (int source = 0; source < ranks; ++source) {
          uint2 value =
              source == rank
                  ? localVal
                  : localPkts[size_t(source) * bucket.rowPackets + pair].read(
                        generation, -1);
          sum0 += __uint_as_float(value.x);
          sum1 += __uint_as_float(value.y);
        }
      } else {
        sum0 = __uint_as_float(localVal.x);
        sum1 = __uint_as_float(localVal.y);
        int source = rank;
#pragma unroll 1
        for (int delta = 1; delta < ranks; ++delta) {
          if (--source < 0) source = ranks - 1;
          uint2 value =
              localPkts[size_t(source) * bucket.rowPackets + pair].read(
                  generation, -1);
          sum0 += __uint_as_float(value.x);
          sum1 += __uint_as_float(value.y);
        }
      }
      storePairGuarded<Aligned8>(
          output, 0, element, count,
          make_uint2(__float_as_uint(sum0), __float_as_uint(sum1)));
    }
  }
}

// ============================================================================
// Tight-Warp Multi-CTA Topology-Ordered Hypercube LL16 (16 KiB .. 256 KiB AR)
// Threads in {32, 64, 128, 256, 512}: when Threads==32 uses warp shuffles and
// 0 bytes smem; 0 divs; 128B-padded epochs; fused RS->AG turnaround; uint2 I/O.
// ============================================================================
template <int Threads, bool Aligned8>
__global__ void __launch_bounds__(Threads, 1)
    allReduceHypercubeLL(void* const* __restrict__ allocations, size_t llOffset,
                         BucketSpec bucket, int const* __restrict__ rankOrder,
                         int rank, int mySlot, int ranks, int levels,
                         uint32_t const* input, uint32_t* output,
                         size_t count) {
  uint32_t generation = 0;
  unsigned char* localPktBase = nullptr;
  unsigned long long lanePeerPtr = 0;

  __shared__ uint32_t sGeneration;
  __shared__ unsigned char* sLocalPktBase;
  __shared__ unsigned char* sPeerPktBase[5];

  if constexpr (Threads == 32) {
    unsigned long long localBaseU64 = 0;
    if (threadIdx.x == 0) {
      auto* localBase =
          static_cast<unsigned char*>(allocations[rank]) + llOffset;
      auto* epochs =
          reinterpret_cast<uint32_t*>(localBase + bucket.epochOffset);
      uint32_t g = epochs[size_t(blockIdx.x) * kEpochStrideWords] + 1;
      if (g == 0) g = 2;
      epochs[size_t(blockIdx.x) * kEpochStrideWords] = g;
      generation = g;
      localBaseU64 = static_cast<unsigned long long>(
          reinterpret_cast<uintptr_t>(localBase + bucket.packetOffset));
    }
    if (threadIdx.x < levels) {
      int peerRank = rankOrder[mySlot ^ (1 << threadIdx.x)];
      lanePeerPtr = static_cast<unsigned long long>(
          reinterpret_cast<uintptr_t>(allocations[peerRank]) + llOffset +
          bucket.packetOffset);
    }
    generation = __shfl_sync(0xffffffffu, generation, 0);
    localPktBase = reinterpret_cast<unsigned char*>(
        static_cast<uintptr_t>(__shfl_sync(0xffffffffu, localBaseU64, 0)));
  } else {
    if (threadIdx.x == 0) {
      auto* localBase =
          static_cast<unsigned char*>(allocations[rank]) + llOffset;
      auto* epochs =
          reinterpret_cast<uint32_t*>(localBase + bucket.epochOffset);
      uint32_t g = epochs[size_t(blockIdx.x) * kEpochStrideWords] + 1;
      if (g == 0) g = 2;
      epochs[size_t(blockIdx.x) * kEpochStrideWords] = g;
      sGeneration = g;
      sLocalPktBase = localBase + bucket.packetOffset;
    }
    if (threadIdx.x < levels) {
      int peerRank = rankOrder[mySlot ^ (1 << threadIdx.x)];
      sPeerPktBase[threadIdx.x] =
          static_cast<unsigned char*>(allocations[peerRank]) + llOffset +
          bucket.packetOffset;
    }
    __syncthreads();
    generation = sGeneration;
    localPktBase = sLocalPktBase;
  }

  size_t totalUnits = count >> (levels + 1);
  unsigned int gridShift = static_cast<unsigned int>(__ffs(gridDim.x) - 1);
  size_t uBegin = (totalUnits * size_t(blockIdx.x)) >> gridShift;
  size_t uEnd = (totalUnits * size_t(blockIdx.x + 1)) >> gridShift;
  if (uBegin >= uEnd) return;

  size_t tileElemStart = uBegin << (levels + 1);
  size_t tilePairStart = tileElemStart >> 1;
  size_t tileElems = (uEnd - uBegin) << (levels + 1);

  size_t bank = size_t(generation & 1) * bucket.bankPackets;
  auto* localBank = reinterpret_cast<Packet*>(localPktBase) + bank;
  size_t maxPairs = bucket.rowPackets;

  auto getPeerBank = [&](int level) -> Packet* {
    if constexpr (Threads == 32) {
      unsigned long long p = __shfl_sync(0xffffffffu, lanePeerPtr, level);
      return reinterpret_cast<Packet*>(static_cast<uintptr_t>(p)) + bank;
    } else {
      return reinterpret_cast<Packet*>(sPeerPktBase[level]) + bank;
    }
  };

  size_t segBase = tileElemStart;
  size_t segN = tileElems;

  // Phase 1a: RS levels 0 .. levels - 2.
  for (int level = 0; level < levels - 1; ++level) {
    Packet* peerBank = getPeerBank(level);
    size_t half = segN >> 1;
    size_t halfPairs = half >> 1;
    size_t bit = size_t((mySlot >> level) & 1);
    size_t keepBase = segBase + bit * half;
    size_t sendBase = segBase + (bit ^ 1) * half;

    size_t pktOff =
        (maxPairs - (maxPairs >> level)) + (tilePairStart >> (level + 1));
    Packet* tx = peerBank + pktOff;
    Packet* rx = localBank + pktOff;
    uint32_t const* srcBuf = (level == 0) ? input : output;

#pragma unroll 1
    for (size_t i = threadIdx.x; i < halfPairs; i += Threads) {
      tx[i].write(loadPairExact<Aligned8>(srcBuf, sendBase + 2 * i),
                  generation);
      uint2 a = loadPairExact<Aligned8>(srcBuf, keepBase + 2 * i);
      uint2 b = rx[i].read(generation, -1);
      storePairExact<Aligned8>(output, keepBase + 2 * i, addFloatPairs(a, b));
    }
    __syncthreads();

    segBase = keepBase;
    segN = half;
  }

  // Fused RS->AG turnaround at level = levels - 1 (SYS hop).
  {
    int level = levels - 1;
    Packet* peerBank = getPeerBank(level);
    size_t half = segN >> 1;
    size_t halfPairs = half >> 1;
    size_t bit = size_t((mySlot >> level) & 1);
    size_t keepBase = segBase + bit * half;
    size_t sendBase = segBase + (bit ^ 1) * half;

    size_t rsPktOff =
        (maxPairs - (maxPairs >> level)) + (tilePairStart >> (level + 1));
    size_t agPktOff = maxPairs + rsPktOff;
    Packet* txRs = peerBank + rsPktOff;
    Packet* rxRs = localBank + rsPktOff;
    Packet* txAg = peerBank + agPktOff;
    Packet* rxAg = localBank + agPktOff;
    uint32_t const* srcBuf = (level == 0) ? input : output;

#pragma unroll 1
    for (size_t i = threadIdx.x; i < halfPairs; i += Threads) {
      size_t sIdx = sendBase + 2 * i;
      size_t kIdx = keepBase + 2 * i;
      txRs[i].write(loadPairExact<Aligned8>(srcBuf, sIdx), generation);
      uint2 a = loadPairExact<Aligned8>(srcBuf, kIdx);
      uint2 b = rxRs[i].read(generation, -1);
      uint2 res = addFloatPairs(a, b);
      txAg[i].write(res, generation);
      storePairExact<Aligned8>(output, kIdx, res);
      storePairExact<Aligned8>(output, sIdx, rxAg[i].read(generation, -1));
    }
    if (levels > 1) __syncthreads();
  }

  // Phase 2b: AG levels (levels - 2) down to 0.
  for (int level = levels - 2; level >= 0; --level) {
    Packet* peerBank = getPeerBank(level);
    size_t segPairs = segN >> 1;
    bool upper = ((mySlot >> level) & 1) != 0;
    size_t otherBase = upper ? (segBase - segN) : (segBase + segN);

    size_t pktOff = maxPairs + (maxPairs - (maxPairs >> level)) +
                    (tilePairStart >> (level + 1));
    Packet* tx = peerBank + pktOff;
    Packet* rx = localBank + pktOff;

#pragma unroll 1
    for (size_t i = threadIdx.x; i < segPairs; i += Threads) {
      tx[i].write(loadPairExact<Aligned8>(output, segBase + 2 * i), generation);
      storePairExact<Aligned8>(output, otherBase + 2 * i,
                               rx[i].read(generation, -1));
    }

    if (level > 0) __syncthreads();
    segBase = upper ? otherBase : segBase;
    segN <<= 1;
  }
}

inline cudaError_t launch(void* const* allocations, StorageLayout const& layout,
                          int const* deviceRankOrder, int rank, int mySlot,
                          int ranks, NetworkOperation operation,
                          void const* input, void* output, size_t count,
                          cudaStream_t stream) {
  auto* source = static_cast<uint32_t const*>(input);
  auto* destination = static_cast<uint32_t*>(output);
  bool ptrAligned8 = (((reinterpret_cast<uintptr_t>(input) |
                        reinterpret_cast<uintptr_t>(output)) &
                       7) == 0);

  int hcIdx = selectHcBucket(layout, operation, count, ranks);
  if (hcIdx >= 0) {
    auto const& b = layout.hc[hcIdx];
    size_t totalUnits = count >> (layout.levels + 1);
    size_t maxUnitsPerCta = (totalUnits + size_t(b.ctas) - 1) / size_t(b.ctas);
    size_t maxHalfPairs = (maxUnitsPerCta * size_t(ranks)) >> 1;

    auto dispatchHc = [&](auto alignedTag) {
      constexpr bool kAligned = decltype(alignedTag)::value;
      if (maxHalfPairs <= 32) {
        allReduceHypercubeLL<32, kAligned><<<b.ctas, 32, 0, stream>>>(
            allocations, layout.offset, b, deviceRankOrder, rank, mySlot, ranks,
            layout.levels, source, destination, count);
      } else if (maxHalfPairs <= 64) {
        allReduceHypercubeLL<64, kAligned><<<b.ctas, 64, 0, stream>>>(
            allocations, layout.offset, b, deviceRankOrder, rank, mySlot, ranks,
            layout.levels, source, destination, count);
      } else if (maxHalfPairs <= 128) {
        allReduceHypercubeLL<128, kAligned><<<b.ctas, 128, 0, stream>>>(
            allocations, layout.offset, b, deviceRankOrder, rank, mySlot, ranks,
            layout.levels, source, destination, count);
      } else if (maxHalfPairs <= 256) {
        allReduceHypercubeLL<256, kAligned><<<b.ctas, 256, 0, stream>>>(
            allocations, layout.offset, b, deviceRankOrder, rank, mySlot, ranks,
            layout.levels, source, destination, count);
      } else {
        allReduceHypercubeLL<512, kAligned><<<b.ctas, 512, 0, stream>>>(
            allocations, layout.offset, b, deviceRankOrder, rank, mySlot, ranks,
            layout.levels, source, destination, count);
      }
    };
    if (ptrAligned8)
      dispatchHc(std::true_type{});
    else
      dispatchHc(std::false_type{});
    return cudaGetLastError();
  }

  int a2aIdx = selectA2aBucket(layout, operation, count, ranks);
  if (a2aIdx < 0) return cudaErrorInvalidValue;
  auto const& b = layout.a2a[a2aIdx];
  size_t pairs = (count + 1) / 2;
  bool use512 = (a2aIdx == 0 && b.ctas == 1 && pairs > 256);
  // Scope Aligned8 strictly to multi-CTA AG/RS (32..256 KiB) and AR A2A;
  // keep 1..16 KiB AG/RS on the lean scalar kernel (zero regression on 8/16K
  // RS).
  bool useVec = (a2aIdx != 0 || operation == NetworkOperation::AllReduce) &&
                ptrAligned8 && ((count & 1) == 0);

  auto dispatchA2a = [&](auto opTag) {
    constexpr NetworkOperation kOp = decltype(opTag)::value;
    if (use512) {
      if (useVec) {
        exchangeA2a<kOp, 512, true>
            <<<b.ctas, 512, 0, stream>>>(allocations, layout.offset, b, rank,
                                         ranks, source, destination, count);
      } else {
        exchangeA2a<kOp, 512, false>
            <<<b.ctas, 512, 0, stream>>>(allocations, layout.offset, b, rank,
                                         ranks, source, destination, count);
      }
    } else {
      if (useVec) {
        exchangeA2a<kOp, 256, true>
            <<<b.ctas, 256, 0, stream>>>(allocations, layout.offset, b, rank,
                                         ranks, source, destination, count);
      } else {
        exchangeA2a<kOp, 256, false>
            <<<b.ctas, 256, 0, stream>>>(allocations, layout.offset, b, rank,
                                         ranks, source, destination, count);
      }
    }
  };

  switch (operation) {
    case NetworkOperation::AllReduce:
      dispatchA2a(std::integral_constant<NetworkOperation,
                                         NetworkOperation::AllReduce>{});
      break;
    case NetworkOperation::AllGather:
      dispatchA2a(std::integral_constant<NetworkOperation,
                                         NetworkOperation::AllGather>{});
      break;
    case NetworkOperation::ReduceScatter:
      dispatchA2a(std::integral_constant<NetworkOperation,
                                         NetworkOperation::ReduceScatter>{});
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

}  // namespace uccl_lite::peer_ll
