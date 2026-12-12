#include "native_fallback.hpp"
#include "uccl_lite/collectives/peer_staged.hpp"
#include "uccl_lite/runtime/prepared.hpp"
#include "uccl_lite/runtime/prepared_local.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#include <mpi.h>

using namespace uccl_lite;
using namespace uccl_lite::runtime;
void check(cudaError_t r) {
  if (r != cudaSuccess) throw std::runtime_error(cudaGetErrorString(r));
}
void nccl(ncclResult_t r) {
  if (r != ncclSuccess) throw std::runtime_error(ncclGetErrorString(r));
}
__global__ void holdProducer(unsigned const volatile* gate) {
  while (!*gate) __nanosleep(100);
}
// Also releases the producer if a CUDA call unexpectedly blocks the host or
// throws. The timeout is a failure, not a substitute for the tested ordering.
class GateRelease {
  unsigned* flag_;
  std::mutex mutex_;
  std::condition_variable ready_;
  bool release_ = false;
  std::thread worker_;

 public:
  std::atomic<bool> timedOut{false};
  explicit GateRelease(unsigned* flag) : flag_(flag) {
    worker_ = std::thread([this] {
      std::unique_lock<std::mutex> lock(mutex_);
      if (!ready_.wait_for(lock, std::chrono::seconds(5),
                           [&] { return release_; }))
        timedOut = true;
      __atomic_store_n(flag_, 1u, __ATOMIC_RELEASE);
    });
  }
  void open() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      release_ = true;
    }
    ready_.notify_one();
    if (worker_.joinable()) worker_.join();
  }
  ~GateRelease() { open(); }
};
class Engine {
  std::unique_ptr<PeerStagedCollectives> peer_;
  std::unique_ptr<PreparedLocalRuntime> local_;
  std::unique_ptr<PreparedRuntime> runtime_;
  std::shared_ptr<CollectiveBackend> native_;
  std::array<size_t, 2> plans_{};
  size_t count_;

 public:
  Engine(std::string const& mode, RuntimeContext context, ncclComm_t comm,
         char const* library, size_t count)
      : count_(count) {
    if (mode == "peer") {
      peer_ = std::make_unique<PeerStagedCollectives>(
          context.id, context.rank, context.device, context.ranks,
          context.capacity, ScalarType::Float32);
      peer_->prepare();
      return;
    }
    auto fallback = integration::makeNativeNcclFallback(
        context, comm, library, "stream-lifetime-correctness-fixture",
        ScalarType::Float32);
    if (mode == "native") {
      native_ = fallback.backend;
      native_->prepare();
      return;
    }
    CollectiveRequest request{
        NetworkOperation::AllReduce, count,
        std::vector<RankBufferLayout>(context.ranks, {false, 4})};
    if (mode == "local") {
      auto c = context.backendContext();
      for (int r = 0; r < c.ranks; ++r) c.localDevices.push_back(r);
      LocalPreparationOptions options;
      options.dtype = ScalarType::Float32;
      options.fallback = fallback;
      options.probeResources = options.allowHost = options.allowPeerPacket =
          options.allowPeerTree = false;
      local_ = std::make_unique<PreparedLocalRuntime>(c, options);
      plans_[0] = local_->prepare(request);
      request.fallbackOnly = true;
      plans_[1] = local_->prepare(request);
      if (local_->selection(plans_[0]).backend != LocalBackend::Peer ||
          local_->selection(plans_[1]).backend != LocalBackend::Fallback)
        throw std::runtime_error(
            "local fixture requires admitted peer/native plans");
    } else if (mode == "runtime") {
      PreparationOptions options;
      options.dtype = ScalarType::Float32;
      options.fallback = fallback;
      options.probeResources = options.allowHost = options.allowPeerPacket =
          options.allowPeerTree = false;
      runtime_ = std::make_unique<PreparedRuntime>(context, options);
      plans_[0] = runtime_->prepare(request);
      request.fallbackOnly = true;
      plans_[1] = runtime_->prepare(request);
      if (runtime_->selection(plans_[0]).backend != RuntimeBackend::Peer ||
          runtime_->selection(plans_[1]).backend != RuntimeBackend::Caller)
        throw std::runtime_error(
            "runtime fixture requires admitted peer/native plans");
    } else
      throw std::invalid_argument("unknown engine");
  }
  void enqueue(bool caller, float* input, float* output, cudaStream_t stream) {
    if (peer_)
      peer_->enqueue(NetworkOperation::AllReduce, input, output, count_,
                     stream);
    else if (native_)
      native_->enqueue(NetworkOperation::AllReduce, input, output, count_,
                       stream);
    else if (local_)
      local_->enqueue(plans_[caller], input, output, stream);
    else
      runtime_->enqueue(plans_[caller], input, output, stream);
  }
};
bool pending(cudaEvent_t event) {
  auto r = cudaEventQuery(event);
  if (r == cudaErrorNotReady) return true;
  check(r);
  return false;
}
unsigned long long streamId(cudaStream_t stream) {
  unsigned long long value = 0;
#if CUDART_VERSION >= 12000
  check(cudaStreamGetId(stream, &value));
#endif
  return value;
}
unsigned exercise(Engine& engine, int rank, int ranks, int iterations) {
  constexpr size_t count = 257, guard = 17, extent = count + 2 * guard;
  std::array<float*, 4> buffers{};
  for (auto& p : buffers) check(cudaMalloc(&p, extent * sizeof(float)));
  auto initialize = [&](int generation) {
    std::vector<float> input(extent, -99), empty(extent, -99);
    for (size_t i = 0; i < count; ++i)
      input[guard + i] = (int(i % 7) - 3) * (rank + 1) + generation;
    check(cudaMemcpy(buffers[0], input.data(), extent * 4,
                     cudaMemcpyHostToDevice));
    for (int b = 1; b < 4; ++b)
      check(cudaMemcpy(buffers[b], empty.data(), extent * 4,
                       cudaMemcpyHostToDevice));
  };
  unsigned *hostGate, *deviceGate;
  check(cudaHostAlloc(reinterpret_cast<void**>(&hostGate), sizeof(unsigned),
                      cudaHostAllocMapped));
  check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&deviceGate),
                                 hostGate, 0));
  cudaFuncAttributes attributes;
  check(cudaFuncGetAttributes(&attributes, holdProducer));
  cudaStream_t warm;
  check(cudaStreamCreateWithFlags(&warm, cudaStreamNonBlocking));
  initialize(0);
  // Load all kernels/native paths before deliberately blocking a CUDA stream.
  for (int step = 0; step < 3; ++step)
    engine.enqueue(step == 1, buffers[step] + guard, buffers[step + 1] + guard,
                   warm);
  check(cudaStreamSynchronize(warm));
  check(cudaStreamDestroy(warm));
  unsigned reused = 0;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    initialize(iteration + 1);
    __atomic_store_n(hostGate, 0u, __ATOMIC_RELEASE);
    cudaStream_t old, next = nullptr;
    cudaEvent_t produced, consumed;
    check(cudaStreamCreateWithFlags(&old, cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&produced, cudaEventDisableTiming));
    check(cudaEventCreateWithFlags(&consumed, cudaEventDisableTiming));
    auto oldHandle = reinterpret_cast<uintptr_t>(old);
    auto oldId = streamId(old);
    GateRelease release(hostGate);
    holdProducer<<<1, 32, 0, old>>>(deviceGate);
    check(cudaGetLastError());
    engine.enqueue(false, buffers[0] + guard, buffers[1] + guard, old);
    check(cudaEventRecord(produced, old));
    bool wasPending = pending(produced);
    check(cudaStreamDestroy(old));
    int attempts = 0;
    for (; attempts < 64; ++attempts) {
      check(cudaStreamCreateWithFlags(&next, cudaStreamNonBlocking));
      if (reinterpret_cast<uintptr_t>(next) == oldHandle || attempts == 63)
        break;
      check(cudaStreamDestroy(next));
    }
    bool sameHandle = reinterpret_cast<uintptr_t>(next) == oldHandle;
    auto newId = streamId(next);
    reused += sameHandle;
    bool stillPending = pending(produced);
    engine.enqueue(true, buffers[1] + guard, buffers[2] + guard, next);
    engine.enqueue(false, buffers[2] + guard, buffers[3] + guard, next);
    check(cudaEventRecord(consumed, next));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    bool consumerWaited = pending(consumed);
    release.open();
    check(cudaStreamSynchronize(next));
    if (release.timedOut || !wasPending || !stillPending || !consumerWaited)
      throw std::runtime_error(
          "destroyed-stream dependency was not held while producer was "
          "pending");
#if CUDART_VERSION >= 12000
    if (oldId == newId)
      throw std::runtime_error(
          "new stream reused the supposedly unique CUDA stream ID");
#endif
    std::vector<float> actual(extent);
    for (int b = 0; b < 4; ++b) {
      check(cudaMemcpy(actual.data(), buffers[b], extent * 4,
                       cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < extent; ++i) {
        float expected = -99;
        if (i >= guard && i - guard < count) {
          int index = int((i - guard) % 7) - 3;
          expected = b == 0 ? index * (rank + 1) + iteration + 1
                            : index * ranks * (ranks + 1) / 2 +
                                  ranks * (iteration + 1);
          for (int reduction = 1; reduction < b; ++reduction) expected *= ranks;
        }
        if (actual[i] != expected)
          throw std::runtime_error(
              "destroyed-stream dependent collective or full guard mismatch");
      }
    }
    std::cout << "STREAM_REUSE rank=" << rank << " iteration=" << iteration
              << " pointer_reused=" << sameHandle << " old_id=" << oldId
              << " new_id=" << newId << " attempts=" << attempts + 1
              << " producer_pending=1 consumer_waited=1\n";
    check(cudaEventDestroy(produced));
    check(cudaEventDestroy(consumed));
    check(cudaStreamDestroy(next));
  }
  for (auto p : buffers) check(cudaFree(p));
  check(cudaFreeHost(hostGate));
  return reused;
}
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  try {
    if (argc != 4 || ranks < 2 || ranks > 32)
      throw std::invalid_argument(
          "NATIVE_LIBRARY peer|local|runtime|native ITERATIONS");
    std::string mode = argv[2];
    if (mode != "peer" && mode != "local" && mode != "runtime" &&
        mode != "native")
      throw std::invalid_argument("invalid engine");
    int iterations = std::stoi(argv[3]);
    if (iterations < 1 || iterations > 32)
      throw std::invalid_argument("invalid iterations");
    check(cudaSetDevice(rank));
    ncclUniqueId id;
    if (!rank) nccl(ncclGetUniqueId(&id));
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclComm_t comm;
    nccl(ncclCommInitRank(&comm, ranks, id, rank));
    unsigned reuse = 0;
    for (int lifetime = 0; lifetime < 2; ++lifetime) {
      RuntimeContext context;
      context.rank = context.device = rank;
      context.ranks = ranks;
      context.capacity = 4UL << 20;
      if (!rank) context.id = PreparedRuntime::createUniqueId();
      MPI_Bcast(context.id.data(), context.id.size(), MPI_BYTE, 0,
                MPI_COMM_WORLD);
      Engine engine(mode, context, comm, argv[1], 257);
      reuse += exercise(engine, rank, ranks, iterations);
    }
    unsigned total;
    MPI_Reduce(&reuse, &total, 1, MPI_UNSIGNED, MPI_SUM, 0, MPI_COMM_WORLD);
    nccl(ncclCommDestroy(comm));
    if (!rank)
      std::cout << "PASS: destroyed in-flight stream ordering engine=" << mode
                << " ranks=" << ranks
                << " lifetimes=2 iterations=" << iterations
                << " pointer_reuse_hits=" << total
                << "; gated producers, dependent collectives, full guards"
                << (total ? "\n" : "; pointer recycling not observed\n");
  } catch (std::exception const& e) {
    std::cerr << "rank=" << rank << ": " << e.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Finalize();
}
