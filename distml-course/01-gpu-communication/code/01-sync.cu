// GB300, NV18 peer path: nvcc -O3 -std=c++17 -arch=sm_103a 01-sync.cu -o
// sync-bench Run: timeout 60 ./sync-bench  (uses CUDA devices 0 and 1)
#include <cuda/atomic>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CHECK(call)                                                     \
  do {                                                                  \
    auto err = (call);                                                  \
    if (err != cudaSuccess) {                                           \
      std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

using u64 = unsigned long long;
template <class T>
using SysAtomic = cuda::atomic_ref<T, cuda::thread_scope_system>;
enum Mode { Counter, LL8, LL128, Sentinel };
constexpr unsigned words = 30;  // 120 payload bytes = one LL128 line
constexpr int warmup = 256, rounds = 8192, trials = 5;
struct alignas(128) Inbox {
  unsigned data[words];
  alignas(128) u64 epoch;
  alignas(128) u64 packets[words];
  alignas(128)
      uint4 line[8];  // eight contiguous 16-byte operations from lanes 0..7
};
struct Result {
  u64 elapsed;
  unsigned badLanes;
};

__device__ unsigned value(unsigned epoch, unsigned rank, unsigned word) {
  return 1 + (epoch * 2 + rank) * 32 +
         word;  // changes each exchange; zero is reserved
}
__device__ uint4 loadVector(uint4 const* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}
__device__ void storeVector(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

template <Mode M>
__device__ void send(Inbox* peer, unsigned epoch, unsigned rank) {
  unsigned const lane = threadIdx.x;
  unsigned const word = value(epoch, rank, lane);
  if constexpr (M == Counter) {
    if (lane < words) peer->data[lane] = word;
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.sys.global.add.u64 [%0], 1;" ::"l"(&peer->epoch)
                   : "memory");
    }
  } else if constexpr (M == LL8) {
    if (lane < words)
      SysAtomic<u64>(peer->packets[lane])
          .store((u64(epoch) << 32) | word, cuda::memory_order_relaxed);
  } else if constexpr (M == LL128) {
    if (lane < 8) {
      unsigned x = value(epoch, rank, lane * 4);
      storeVector(peer->line + lane,
                  make_uint4(x, x + 1, lane == 7 ? epoch : x + 2,
                             lane == 7 ? 0 : x + 3));
    }
  } else if (lane < words) {
    // Publish after resetting our own slot in the preceding receive.
    SysAtomic<unsigned>(peer->data[lane])
        .store(word, cuda::memory_order_release);
  }
}

template <Mode M>
__device__ bool receive(Inbox* local, unsigned epoch, unsigned sender) {
  unsigned const lane = threadIdx.x;
  unsigned const expected = value(epoch, sender, lane);
  bool good = true;
  if constexpr (M == Counter) {
    if (lane == 0)
      while (SysAtomic<u64>(local->epoch).load(cuda::memory_order_acquire) <
             epoch) {
      }
    __syncwarp();
    if (lane < words) good = local->data[lane] == expected;
  } else if constexpr (M == LL8) {
    if (lane < words) {
      u64 packet;
      do {
        packet = SysAtomic<u64>(local->packets[lane])
                     .load(cuda::memory_order_relaxed);
      } while ((packet >> 32) != epoch);
      good = unsigned(packet) == expected;
    }
  } else if constexpr (M == LL128) {
    if (lane < 8) {
      uint4 v;
      do {
        v = loadVector(local->line + lane);
      } while (__any_sync(0xff, lane == 7 && (v.z != epoch || v.w != 0)));
      v = loadVector(local->line + lane);  // reload after the flag, as in NCCL
      unsigned x = value(epoch, sender, lane * 4);
      good = v.x == x && v.y == x + 1 &&
             (lane == 7 || (v.z == x + 2 && v.w == x + 3));
    }
  } else if (lane < words) {
    SysAtomic<unsigned> slot(local->data[lane]);
    unsigned word;
    do {
      word = slot.load(cuda::memory_order_acquire);
    } while (word == 0);
    good = word == expected;
    slot.store(0, cuda::memory_order_relaxed);
  }
  __syncwarp();  // consume the whole message before replying or reusing a slot
  return good;
}

__device__ u64 nowNs() {
  u64 t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
  return t;
}
template <Mode M>
__global__ void exchange(Inbox* local, Inbox* peer, Result* result,
                         unsigned rank) {
  bool good = true;
  u64 start = 0;
  for (unsigned e = 1; e <= warmup + rounds; ++e) {
    if (rank == 0) {
      if (e == warmup + 1) start = nowNs();
      send<M>(peer, e, rank);
      good &= receive<M>(local, e, 1);
    } else {
      good &= receive<M>(local, e, 0);
      send<M>(peer, e, rank);
    }
  }
  u64 elapsed = nowNs() - start;
  unsigned bad = __ballot_sync(0xffffffffu, !good);
  if (threadIdx.x == 0) *result = {elapsed, bad};
}

int main() {
  Inbox* inbox[2];
  Result* result[2];
  for (int rank : {0, 1}) {
    CHECK(cudaSetDevice(rank));
    int atomics;
    CHECK(cudaDeviceGetP2PAttribute(
        &atomics, cudaDevP2PAttrNativeAtomicSupported, rank, 1 - rank));
    if (!atomics) {
      std::fprintf(stderr, "Native peer atomics required\n");
      return 1;
    }
    CHECK(cudaDeviceEnablePeerAccess(1 - rank, 0));
    CHECK(cudaMalloc(&inbox[rank], sizeof(Inbox)));
    CHECK(cudaMalloc(&result[rank], sizeof(Result)));
  }
  char const* names[] = {"Counter", "LL8", "LL128", "Sentinel"};
  std::array<double, trials> times[4];
  for (int trial = 0; trial < trials; ++trial) {
    for (int offset = 0; offset < 4; ++offset) {
      int mode = (trial + offset) % 4;
      for (int rank : {0, 1}) {
        CHECK(cudaSetDevice(rank));
        CHECK(cudaMemset(inbox[rank], 0, sizeof(Inbox)));
        CHECK(cudaDeviceSynchronize());
      }
      for (int rank : {1, 0}) {
        CHECK(cudaSetDevice(rank));
        auto kernel = std::array{exchange<Counter>, exchange<LL8>,
                                 exchange<LL128>, exchange<Sentinel>}[mode];
        kernel<<<1, 32>>>(inbox[rank], inbox[1 - rank], result[rank], rank);
        CHECK(cudaGetLastError());
      }
      for (int rank : {0, 1}) {
        CHECK(cudaSetDevice(rank));
        Result out;
        CHECK(cudaMemcpy(&out, result[rank], sizeof(out),
                         cudaMemcpyDeviceToHost));
        if (out.badLanes) {
          std::fprintf(stderr, "%s rank %d payload mismatch: %x\n", names[mode],
                       rank, out.badLanes);
          return 1;
        }
        if (rank == 0) times[mode][trial] = double(out.elapsed) / rounds / 1000;
      }
    }
  }
  std::puts("protocol,payload_bytes,median_rtt_us,source");
  for (int mode = 0; mode < 4; ++mode) {
    auto& samples = times[mode];
    std::sort(samples.begin(), samples.end());
    std::printf("%s,%zu,%.4f,measured\n", names[mode], words * sizeof(unsigned),
                samples[trials / 2]);
  }
}
