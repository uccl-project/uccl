// Queue-only throughput, one active lane per warp, completed and validated on
// CPU.
#include "03-queues.cuh"
#include <chrono>
#include <memory>
#include <set>

template <int K>
__global__ __launch_bounds__(1024, 1) void produce(QueueView* queues,
                                                   uint64_t* heads,
                                                   unsigned* sm_ids, int warps,
                                                   int proxies, int iterations,
                                                   uint32_t sequence_base) {
  if (threadIdx.x % 32 != 0) return;
  unsigned w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (w >= unsigned(warps)) return;
  unsigned sm;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  if (threadIdx.x == 0) sm_ids[blockIdx.x] = sm;
  QueueView q = queues[K == Kiwi ? w : w % proxies];
  uint64_t head = heads[w], cached_tail = 0;
  for (int i = 0; i < iterations; ++i)
    enqueue<K>(q, w, sequence_base + i, head, cached_tail);
  drain<K>(q, head);
  heads[w] = head;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  if (threadIdx.x == 0) sm_ids[gridDim.x + blockIdx.x] = sm;
}
template <int K>
void configure(int threads, int shared_bytes) {
  check(cudaFuncSetAttribute(
      produce<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
  int active;
  check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, produce<K>,
                                                      threads, shared_bytes));
  if (active != 1) {
    fprintf(stderr, "Expected one resident CTA per SM, got %d\n", active);
    std::exit(1);
  }
}
int main(int argc, char** argv) {
  if (argc < 5 || argc > 7) {
    fprintf(stderr,
            "Usage: fifo-bench msccl|nccl|kiwi proxies warps iterations "
            "[repetitions] [warps_per_cta]\n");
    return 1;
  }
  int k = !strcmp(argv[1], "msccl")  ? Msccl
          : !strcmp(argv[1], "nccl") ? Nccl
          : !strcmp(argv[1], "kiwi") ? Kiwi
                                     : -1;
  int proxies = atoi(argv[2]), warps = atoi(argv[3]), iters = atoi(argv[4]);
  int repetitions = argc >= 6 ? atoi(argv[5]) : 1;
  int warps_per_cta = argc == 7 ? atoi(argv[6]) : 1;
  if (k < 0 || proxies < 1 || warps < proxies || iters < 1 || warps > 4096)
    return 1;
  if (warps_per_cta < 1 || warps_per_cta > 32 || warps % warps_per_cta)
    return 1;
  if (repetitions < 1 || repetitions > 10 ||
      uint64_t(iters) * (repetitions + 1) > UINT32_MAX)
    return 1;
  pin(0);
  check(cudaSetDevice(0));
  int blocks = warps / warps_per_cta, block_threads = 32 * warps_per_cta;
  cudaDeviceProp prop;
  check(cudaGetDeviceProperties(&prop, 0));
  if (blocks > prop.multiProcessorCount) {
    fprintf(stderr, "Not enough SMs for one CTA per SM\n");
    return 1;
  }
  // Reserve over half of each SM's shared memory to prevent two CTAs from
  // sharing an SM. Validate the placement in every warmup and timed launch.
  int shared_bytes =
      (int(prop.sharedMemPerMultiprocessor) / 2 + 255) / 256 * 256 + 256;
  if (k == Msccl) configure<Msccl>(block_threads, shared_bytes);
  if (k == Nccl) configure<Nccl>(block_threads, shared_bytes);
  if (k == Kiwi) configure<Kiwi>(block_threads, shared_bytes);
  int nq = k == Kiwi ? warps : proxies;
  std::vector<std::unique_ptr<Queue>> qs;
  std::vector<QueueView> views;
  for (int i = 0; i < nq; ++i) {
    qs.emplace_back(new Queue(QueueKind(k)));
    views.push_back(qs.back()->view);
  }
  auto* dv = device_alloc<QueueView>(nq);
  auto* heads = device_alloc<uint64_t>(warps);
  auto* sm_ids = device_alloc<unsigned>(2 * blocks);
  check(cudaMemcpy(dv, views.data(), nq * sizeof(QueueView),
                   cudaMemcpyHostToDevice));
  // Different proxy threads must not bounce the validator's cache lines.
  struct alignas(64) Expected {
    uint32_t next = 0;
  };
  std::vector<Expected> expected(warps);
  std::atomic<int> ready{0};
  std::vector<std::thread> threads;
  for (int p = 0; p < proxies; ++p)
    threads.emplace_back([&, p] {
      pin(p + 1);
      ++ready;
      uint64_t received = 0,
               goal = uint64_t((warps + proxies - 1 - p) / proxies) * iters *
                      (repetitions + 1);
      auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(180);
      uint64_t polls = 0;
      while (received < goal) {
        for (int q = p; q < nq; q += proxies) {
          uint32_t w, seq;
          auto& queue = *qs[q];
          if (queue.peek(w, seq, queue.consumed)) {
            if (w >= unsigned(warps) || w % proxies != unsigned(p) ||
                seq != expected[w].next++) {
              fprintf(stderr,
                      "Invalid FIFO request: worker=%d producer=%u seq=%u\n", p,
                      w, seq);
              std::exit(2);
            }
            queue.release(queue.consumed + 1);
            ++received;
          }
        }
        if (!(++polls & 65535) && std::chrono::steady_clock::now() > deadline) {
          fprintf(stderr, "FIFO timeout\n");
          std::exit(3);
        }
      }
    });
  while (ready.load() < proxies) std::this_thread::yield();
  cudaEvent_t a, b;
  check(cudaEventCreate(&a));
  check(cudaEventCreate(&b));
  std::vector<float> durations;
  // Warm up in this process, reusing the allocations, threads, and queue
  // indices. A warmup in a separate process does not warm the timed process's
  // context.
  for (int rep = 0; rep <= repetitions; ++rep) {
    check(cudaEventRecord(a));
    uint32_t base = uint32_t(rep) * iters;
    if (k == Msccl)
      produce<Msccl><<<blocks, block_threads, shared_bytes>>>(
          dv, heads, sm_ids, warps, proxies, iters, base);
    if (k == Nccl)
      produce<Nccl><<<blocks, block_threads, shared_bytes>>>(
          dv, heads, sm_ids, warps, proxies, iters, base);
    if (k == Kiwi)
      produce<Kiwi><<<blocks, block_threads, shared_bytes>>>(
          dv, heads, sm_ids, warps, proxies, iters, base);
    check(cudaGetLastError());
    check(cudaEventRecord(b));
    check(cudaEventSynchronize(b));
    float ms;
    check(cudaEventElapsedTime(&ms, a, b));
    std::vector<unsigned> placement(2 * blocks);
    check(cudaMemcpy(placement.data(), sm_ids, 2 * blocks * sizeof(unsigned),
                     cudaMemcpyDeviceToHost));
    std::set<unsigned> unique(placement.begin(), placement.begin() + blocks);
    if (int(unique.size()) != blocks ||
        !std::equal(placement.begin(), placement.begin() + blocks,
                    placement.begin() + blocks)) {
      fprintf(stderr, "CTA-to-SM placement check failed\n");
      return 6;
    }
    if (rep) durations.push_back(ms);
  }
  for (auto& t : threads) t.join();
  for (auto x : expected)
    if (x.next != unsigned(iters) * (repetitions + 1)) return 4;
  uint64_t consumed = 0;
  for (auto& q : qs) consumed += q->consumed;
  if (consumed != uint64_t(warps) * iters * (repetitions + 1)) return 5;
  fprintf(stderr,
          "FIFO blocks=%d warps_per_cta=%d unique_sms=%d shared_bytes=%d "
          "consumed=%llu\n",
          blocks, warps_per_cta, blocks, shared_bytes,
          (unsigned long long)consumed);
  for (float ms : durations)
    printf("%s,%d,%d,%d,%.6f,%.6f,verified\n", argv[1], proxies, warps, iters,
           ms, double(warps) * iters / ms / 1000.0);
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  cudaFree(dv);
  cudaFree(heads);
  cudaFree(sm_ids);
}
