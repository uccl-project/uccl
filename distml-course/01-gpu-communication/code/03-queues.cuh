// DistML queue microbenchmarks. The MSCCL++ and NCCL device posting paths
// come from their upstream headers; see 03-experiments.md for pinned versions.
// The KIWI-style queue below is a small CUDA adaptation of its LL8 SPSC design,
// not the AMD KIWI implementation. It carries the same two 32-bit arguments.
#pragma once
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <mscclpp/fifo_device.hpp>
#define NCCL_GIN_GDAKI_ENABLE 0
#define NCCL_GIN_GPI_ENABLE 0
#define NCCL_GIN_EFA_GDA_ENABLE 0
#include <nccl_device.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <sched.h>

inline void check(cudaError_t e) {
  if (e != cudaSuccess) { fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(1); }
}
template<class T> T* host_alloc(size_t n) {
  T* p; check(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocMapped));
  std::memset(p, 0, n * sizeof(T)); return p;
}
template<class T> T* device_alloc(size_t n) {
  T* p; check(cudaMalloc(&p, n * sizeof(T))); check(cudaMemset(p, 0, n * sizeof(T))); return p;
}
inline void pin(int core) {
  cpu_set_t set; CPU_ZERO(&set); CPU_SET(core, &set);
  if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set)) { perror("affinity"); std::exit(1); }
}
enum QueueKind { Msccl = 0, Nccl = 1, Kiwi = 2, Nvshmem = 3 };
constexpr int capacity = 1024;
struct alignas(64) LLLine { uint64_t words[8]; };
struct QueueView {
  mscclpp::FifoDeviceHandle m{};
  ncclGinProxyGpuCtx_t n{};
  LLLine* ll = nullptr;
  uint64_t* nv = nullptr;
  uint64_t* tail = nullptr;
};
struct Queue {
  QueueKind kind;
  QueueView view{};
  uint64_t consumed = 0;
  Queue(QueueKind k): kind(k) {
    if (k == Msccl) {
      view.m.triggers = host_alloc<mscclpp::ProxyTrigger>(capacity);
      view.m.head = device_alloc<uint64_t>(1);
      view.m.tail = host_alloc<uint64_t>(8);
      view.m.tailCache = device_alloc<uint64_t>(1);
      view.m.size = capacity; view.m.sizeMask = capacity - 1; view.m.sizeShift = 10;
      view.tail = view.m.tail;
    } else if (k == Nccl) {
      view.n.nranks = 1; view.n.queueSize = capacity;
      view.n.queues = host_alloc<ncclGinProxyGfd_t>(capacity);
      view.n.pis = device_alloc<uint32_t>(1);
      view.n.cis = host_alloc<uint32_t>(16);
    } else if (k == Nvshmem) {
      view.nv = host_alloc<uint64_t>(4 * capacity);
      view.m.head = device_alloc<uint64_t>(1);
      view.m.tailCache = device_alloc<uint64_t>(1);
      view.tail = host_alloc<uint64_t>(8);
    } else {
      view.ll = host_alloc<LLLine>(capacity);
      view.tail = host_alloc<uint64_t>(8);
    }
  }
  Queue(const Queue&) = delete;
  ~Queue() {
    if (kind == Msccl) {
      cudaFreeHost(view.m.triggers); cudaFree(view.m.head);
      cudaFreeHost(view.m.tail); cudaFree(view.m.tailCache);
    } else if (kind == Nccl) {
      cudaFreeHost(view.n.queues); cudaFree(view.n.pis); cudaFreeHost(view.n.cis);
    } else if (kind == Nvshmem) {
      cudaFreeHost(view.nv); cudaFree(view.m.head); cudaFree(view.m.tailCache); cudaFreeHost(view.tail);
    } else { cudaFreeHost(view.ll); cudaFreeHost(view.tail); }
  }
  // One CPU consumer per queue. peek() never releases a slot.
  bool peek(uint32_t& producer, uint32_t& sequence, uint64_t at) {
    if (kind == Msccl) {
      auto* p = view.m.triggers + (at & (capacity - 1));
      mscclpp::ProxyTrigger v;
      v.snd = __atomic_load_n(&p->snd, __ATOMIC_ACQUIRE);
      if (v.fields.reserved != (((at >> 10) & 1) ^ 1)) return false;
      uint64_t x = __atomic_load_n(&p->fst, __ATOMIC_RELAXED);
      producer = x >> 32; sequence = uint32_t(x); return true;
    }
    if (kind == Nccl) {
      auto* p = view.n.queues + (at & (capacity - 1));
      uint64_t x = 0;
      for (int j = 0; j < 16; ++j) {
        uint64_t w = __atomic_load_n(&p->qword[j].raw, __ATOMIC_ACQUIRE);
        if (!(w & 1)) return false;
        if (j == 1) x = w >> 1;
      }
      producer = x >> 32; sequence = uint32_t(x); return true;
    }
    if (kind == Nvshmem) {
      auto* p = view.nv + 4 * (at & (capacity - 1));
      uint8_t flag = ((at>>10)&1)^1;
      bool ready = ((*reinterpret_cast<volatile uint8_t*>(p))&1)==flag;
      // NVSHMEM cffd2a5 progress_channels / process_channel_dma use full
      // barriers on AArch64. The earlier lightweight consumer omitted them.
      __sync_synchronize();
      if(!ready) return false;
      for(int i=1;i<4;++i)
        while(*reinterpret_cast<volatile uint8_t*>(p+i)!=flag) {}
      __sync_synchronize();
      auto* words = reinterpret_cast<volatile uint64_t*>(p);
      uint64_t address = (words[1] & ~uint64_t(255)) | ((words[2]>>8)&255);
      // These fields carry fixed synthetic arguments in this queue test.
      if((words[0]>>8)!=257 || (words[2]>>16)!=8 || (words[3]>>8)!=0) {
        fprintf(stderr,"Invalid synthetic NVSHMEM descriptor\n"); std::exit(2);
      }
      producer=address>>32; sequence=uint32_t(address); return true;
    }
    auto* p = &view.ll[at & (capacity - 1)];
    uint64_t a = __atomic_load_n(p->words, __ATOMIC_ACQUIRE);
    uint64_t b = __atomic_load_n(p->words + 1, __ATOMIC_ACQUIRE);
    uint32_t epoch = uint32_t(at + 1);
    if (uint32_t(a >> 32) != epoch || uint32_t(b >> 32) != epoch) return false;
    producer = uint32_t(a); sequence = uint32_t(b); return true;
  }
  void release(uint64_t next) {
    if (kind == Nccl) {
      for (uint64_t i = consumed; i < next; ++i) {
        auto* p = view.n.queues + (i & (capacity - 1));
        for (int j = 0; j < 16; ++j) __atomic_store_n(&p->qword[j].raw, 0, __ATOMIC_RELAXED);
      }
      __atomic_store_n(view.n.cis, uint32_t(next), __ATOMIC_RELEASE);
    } else if (kind == Nvshmem) {
      __sync_synchronize(); // upstream AArch64 fence before processed credits
      // NVSHMEM proxy_update_processed publishes credits every 1024 bytes.
      if (!(next & 31)) __atomic_store_n(view.tail, next*32, __ATOMIC_RELEASE);
    } else __atomic_store_n(view.tail, next, __ATOMIC_RELEASE);
    consumed = next;
  }
};
template<int K> __device__ inline void enqueue(QueueView& q, uint32_t producer, uint32_t sequence,
                                              uint64_t& head, uint64_t& cached_tail) {
  if constexpr (K == Msccl) {
    mscclpp::ProxyTrigger t{};
    t.fst = (uint64_t(producer) << 32) | sequence;
    head = q.m.push(t, -1) + 1;
  } else if constexpr (K == Nccl) {
    ncclGinProxyGfd_t g{};
    for (int j = 0; j < 16; ++j) g.qword[j].raw = 1;
    g.qword[1].raw = (((uint64_t(producer) << 32) | sequence) << 1) | 1;
    nccl::gin::proxy::postGfd(ncclCoopThread(), &q.n, &g, 0);
  } else if constexpr (K == Nvshmem) {
    // Protocol reproduction of NVSHMEM cffd2a5 transfer_dma<false, NONE>:
    // device fence, byte reservation, cached credit, four tagged 8-byte stores.
    // Harness arguments occupy laddr; transport dispatch is not measured.
    __threadfence();
    auto index=atomicAdd((unsigned long long*)q.m.head,32ULL);
    auto cached=*(volatile uint64_t*)q.m.tailCache;
    if(cached+capacity*32-1 < index+31) {
      uint64_t complete;
      do { complete=*(volatile uint64_t*)q.tail; } while(complete+capacity*32-1 < index+31);
      atomicMax((unsigned long long*)q.m.tailCache,(unsigned long long)*(volatile uint64_t*)q.tail);
      __threadfence_system();
    }
    uint64_t flag=((index>>15)&1)^1;
    auto* p=(volatile uint64_t*)(q.nv+((index/8)&(capacity*4-1)));
    uint64_t address=(uint64_t(producer)<<32)|sequence;
    p[1]=(address&~uint64_t(255))|flag;
    p[2]=(8ULL<<16)|((address&255)<<8)|flag;
    p[3]=flag;
    p[0]=(1ULL<<16)|(1ULL<<8)|flag;
    head=index+32;
  } else {
    if (head >= cached_tail + capacity) {
      cuda::atomic_ref<uint64_t, cuda::thread_scope_system> tail(*q.tail);
      do { cached_tail = tail.load(cuda::memory_order_acquire); }
      while (head >= cached_tail + capacity);
    }
    uint64_t flag = uint64_t(uint32_t(head + 1)) << 32;
    uint64_t a = flag | producer, b = flag | sequence;
    // Each 64-bit word carries its own validity tag; no 128-bit atomicity assumption.
    asm volatile("st.global.relaxed.sys.v2.u64 [%0], {%1,%2};" ::
                 "l"(q.ll[head & (capacity-1)].words), "l"(a), "l"(b) : "memory");
    ++head;
  }
}
template<int K> __device__ inline void drain(QueueView& q, uint64_t head) {
  if constexpr (K == Msccl) { if (head) q.m.sync(head - 1, -1); }
  else if constexpr (K == Nccl) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system> pi(*q.n.pis), ci(*q.n.cis);
    uint32_t end = pi.load(cuda::memory_order_relaxed);
    while (ci.load(cuda::memory_order_acquire) < end) {}
  } else {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system> tail(*q.tail);
    while (tail.load(cuda::memory_order_acquire) < head) {}
  }
}
