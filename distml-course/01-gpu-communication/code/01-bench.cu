// On a GB300 host: nvcc -O3 -std=c++17 -arch=sm_103a 01-bench.cu -o bench &&
// ./bench
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>
#include <cuda_runtime.h>

#define CHECK(call)                                                   \
  do {                                                                \
    auto e = (call);                                                  \
    if (e != cudaSuccess) {                                           \
      std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

constexpr int bytes = 256 << 20;
constexpr int threads = 512;
constexpr int lanesPerCopy = 16;  // Independent TMA issuers per CTA.
constexpr int tile = 8192;
constexpr int sharedBytes = lanesPerCopy * tile + 1024;

__global__ void regCopy(uint4* dst, uint4 const* src) {
  constexpr int depth = 8;
  for (int base = blockIdx.x * threads * depth; base < bytes / sizeof(uint4);
       base += gridDim.x * threads * depth) {
    uint4 value[depth];
#pragma unroll
    for (int j = 0; j < depth; ++j)
      value[j] = src[base + j * threads + threadIdx.x];
#pragma unroll
    for (int j = 0; j < depth; ++j)
      dst[base + j * threads + threadIdx.x] = value[j];
  }
}

// Each warp stages an independent tile. One lane submits both bulk operations.
__global__ void tmaCopy(char* dst, char const* src) {
  extern __shared__ __align__(128) char scratch[];
  if (threadIdx.x % 32) return;
  int warp = threadIdx.x / 32;
  unsigned buf = __cvta_generic_to_shared(scratch + warp * tile);
  unsigned bar =
      __cvta_generic_to_shared(scratch + lanesPerCopy * tile + warp * 8);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  int phase = 0;
  for (int offset = (blockIdx.x * lanesPerCopy + warp) * tile; offset < bytes;
       offset += gridDim.x * lanesPerCopy * tile) {
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar),
        "r"(tile)
        : "memory");
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];" ::"r"(buf),
        "l"(src + offset), "r"(tile), "r"(bar)
        : "memory");
    asm volatile(
        "{ .reg .pred done; wait_tile: "
        "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;"
        " @!done bra wait_tile; }" ::"r"(bar),
        "r"(phase)
        : "memory");
    asm volatile(
        "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(
            dst + offset),
        "r"(buf), "r"(tile)
        : "memory");
    asm volatile("cp.async.bulk.commit_group; cp.async.bulk.wait_group 0;" ::
                     : "memory");
    phase ^= 1;
  }
}

int main() {
  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, 0));
  char *src, *dst;
  for (int gpu : {0, 1}) {
    CHECK(cudaSetDevice(gpu));
    CHECK(cudaDeviceEnablePeerAccess(1 - gpu, 0));
  }
  CHECK(cudaMalloc(&dst, bytes));
  CHECK(cudaSetDevice(0));
  CHECK(cudaMalloc(&src, bytes));
  std::vector<unsigned> input(bytes / 4), output(bytes / 4);
  std::iota(input.begin(), input.end(), 1u);
  CHECK(cudaMemcpy(src, input.data(), bytes, cudaMemcpyHostToDevice));
  CHECK(cudaFuncSetAttribute(
      regCopy, cudaFuncAttributeMaxDynamicSharedMemorySize, sharedBytes));
  CHECK(cudaFuncSetAttribute(
      tmaCopy, cudaFuncAttributeMaxDynamicSharedMemorySize, sharedBytes));
  int regOccupancy, tmaOccupancy;
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&regOccupancy, regCopy,
                                                      threads, sharedBytes));
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&tmaOccupancy, tmaCopy,
                                                      threads, sharedBytes));
  if (regOccupancy != 1 || tmaOccupancy != 1) return 2;
  cudaStream_t stream;
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cudaEvent_t begin, end;
  CHECK(cudaEventCreate(&begin));
  CHECK(cudaEventCreate(&end));
  std::fprintf(stderr,
               "%s, %d SMs, %d bytes; median of 5 batches of 8 copies\n",
               prop.name, prop.multiProcessorCount, bytes);
  std::puts("method,sms,median_gb_per_s,source");
  for (int mode = 0; mode < 3; ++mode) {
    std::vector<int> counts = {1,  2,  4,  8,
                               16, 32, 64, prop.multiProcessorCount};
    if (mode == 2) counts = {0};
    for (int blocks : counts) {
      CHECK(cudaSetDevice(1));
      CHECK(cudaMemset(dst, 0, bytes));
      CHECK(cudaDeviceSynchronize());
      CHECK(cudaSetDevice(0));
      auto copy = [&] {
        if (mode == 0)
          regCopy<<<blocks, threads, sharedBytes, stream>>>((uint4*)dst,
                                                            (uint4 const*)src);
        else if (mode == 1)
          tmaCopy<<<blocks, threads, sharedBytes, stream>>>(dst, src);
        else
          CHECK(cudaMemcpyPeerAsync(dst, 1, src, 0, bytes, stream));
      };
      copy();
      CHECK(cudaGetLastError());
      CHECK(cudaStreamSynchronize(stream));
      std::vector<double> rates;
      for (int batch = 0; batch < 5; ++batch) {
        CHECK(cudaEventRecord(begin, stream));
        for (int i = 0; i < 8; ++i) copy();
        CHECK(cudaEventRecord(end, stream));
        CHECK(cudaEventSynchronize(end));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, begin, end));
        rates.push_back(8.0 * bytes / (ms * 1e6));
      }
      CHECK(cudaSetDevice(1));
      CHECK(cudaMemcpy(output.data(), dst, bytes, cudaMemcpyDeviceToHost));
      if (input != output) {
        std::fprintf(stderr, "copy mismatch\n");
        return 3;
      }
      std::sort(rates.begin(), rates.end());
      std::printf("%s,%d,%.2f,measured\n",
                  mode == 0   ? "register"
                  : mode == 1 ? "TMA"
                              : "DMA",
                  blocks, rates[2]);
      std::fflush(stdout);
    }
  }
}
