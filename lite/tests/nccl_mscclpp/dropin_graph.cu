#include "prepared_abi.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <cuda_runtime.h>
#include <mpi.h>
namespace {
void require(bool ok, char const* message) {
  if (!ok) throw std::runtime_error(message);
}
void check(cudaError_t result) {
  if (result != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(result));
}
void check(ncclResult_t result) {
  if (result != ncclSuccess)
    throw std::runtime_error(std::string(ncclGetErrorString(result)) + ": " +
                             ncclGetLastError(nullptr));
}
__global__ void delay(unsigned long long ticks) {
  auto begin = clock64();
  while (clock64() - begin < ticks) {
  }
}
constexpr size_t count = 1024, guard = 17, extent = count + 64;
struct Buffer {
  float* storage = nullptr;
  Buffer() { check(cudaMalloc(&storage, extent * sizeof(float))); }
  ~Buffer() { cudaFree(storage); }
  float* data() { return storage + guard; }
  void fill(float value, size_t n = count) {
    std::vector<float> host(extent, -99.f);
    std::fill(host.begin() + guard, host.begin() + guard + n, value);
    check(cudaMemcpy(storage, host.data(), extent * sizeof(float),
                     cudaMemcpyHostToDevice));
  }
  void verify(float value, size_t n = count) {
    std::vector<float> host(extent);
    check(cudaMemcpy(host.data(), storage, extent * sizeof(float),
                     cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < extent; ++i)
      require(host[i] == (i >= guard && i < guard + n ? value : -99.f),
              "graph dependency/result/guard mismatch");
  }
};
std::string report(ncclComm_t comm) {
  size_t bytes = 0;
  check(ucclLiteNcclReport(comm, nullptr, &bytes));
  std::vector<char> text(bytes);
  check(ucclLiteNcclReport(comm, text.data(), &bytes));
  return text.data();
}
}  // namespace
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  try {
    require(argc == 2,
            "mixed|two|concurrent|group|group-single|lifetime|exit|early|"
            "reclaim|ag-rs");
    std::string mode = argv[1];
    bool nativeOnly = std::getenv("UCCL_LITE_TEST_NATIVE");
    if (nativeOnly)
      unsetenv("UCCL_LITE_DROPIN");
    else
      setenv("UCCL_LITE_DROPIN", "1", 1);
    auto trace = [&](char const* msg) {
      if (std::getenv("UCCL_LITE_TEST_TRACE")) {
        std::cerr << "rank " << rank << " " << msg << '\n';
      }
    };
    setenv("UCCL_LITE_DROPIN_CAPACITY", "8388608", 1);
    check(cudaSetDevice(rank));
    ncclUniqueId id;
    if (!rank) check(ncclGetUniqueId(&id));
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclComm_t comm;
    check(ncclCommInitRank(&comm, ranks, id, rank));
    cudaStream_t x, y;
    check(cudaStreamCreateWithFlags(&x, cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&y, cudaStreamNonBlocking));
    Buffer a, b, c, d;
    a.fill(rank + 1.f);
    b.fill(0);
    c.fill(0);
    d.fill(0);
    float sum = ranks * (ranks + 1.f) / 2;
    auto ar = [&](float const* in, float* out, cudaStream_t stream,
                  ncclRedOp_t op = ncclSum, size_t n = count) {
      check(ncclAllReduce(in, out, n, ncclFloat32, op, comm, stream));
    };
    if (mode != "early") {
      ar(a.data(), d.data(), x);
      check(cudaStreamSynchronize(x));
      d.verify(sum);
    }
    cudaDeviceProp property{};
    check(cudaGetDeviceProperties(&property, rank));
    auto ticks = static_cast<unsigned long long>(property.clockRate) * 50;
    cudaGraph_t graph = nullptr, other = nullptr;
    cudaGraphExec_t executable = nullptr, second = nullptr;
    if (mode == "mixed" || mode == "ag-rs") {
      cudaEvent_t fork, join;
      check(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
      check(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
      size_t n = mode == "ag-rs" ? count / ranks : count;
      if (mode == "ag-rs") {
        c.fill(0, n);
        d.fill(0, n);
      }
      check(cudaStreamBeginCapture(x, cudaStreamCaptureModeGlobal));
      if (!rank) delay<<<1, 32, 0, x>>>(ticks);
      if (mode == "mixed")
        ar(a.data(), b.data(), x);
      else
        check(ncclAllGather(a.data(), b.data(), n, ncclFloat32, comm, x));
      check(cudaEventRecord(fork, x));
      check(cudaStreamWaitEvent(y, fork, 0));
      if (mode == "mixed")
        ar(b.data(), c.data(), y, ncclProd);
      else
        check(ncclReduceScatter(b.data(), c.data(), n, ncclFloat32, ncclSum,
                                comm, y));
      ar(c.data(), d.data(), y, ncclSum, n);
      check(cudaEventRecord(join, y));
      check(cudaStreamWaitEvent(x, join, 0));
      check(cudaStreamEndCapture(x, &graph));
      check(cudaGraphInstantiate(&executable, graph, 0));
      for (int repeat = 0; repeat < 5; ++repeat) {
        check(cudaGraphLaunch(executable, repeat & 1 ? y : x));
        check(cudaDeviceSynchronize());
        d.verify(mode == "mixed" ? ranks * std::pow(sum, ranks) : ranks * sum,
                 n);
      }
      require(report(comm).find("\"captured_calls\":2") != std::string::npos,
              "mixed graph did not exercise peer/native/peer routing");
      check(cudaEventDestroy(fork));
      check(cudaEventDestroy(join));
    } else if (mode == "two" || mode == "concurrent") {
      check(cudaStreamBeginCapture(x, cudaStreamCaptureModeGlobal));
      if (!rank) delay<<<1, 32, 0, x>>>(ticks);
      ar(a.data(), b.data(), x);
      if (mode == "two") check(cudaStreamEndCapture(x, &graph));
      check(cudaStreamBeginCapture(y, cudaStreamCaptureModeGlobal));
      ar(b.data(), c.data(), y);
      check(cudaStreamEndCapture(y, &other));
      if (mode == "concurrent") check(cudaStreamEndCapture(x, &graph));
      cudaGraph_t clone;
      check(cudaGraphClone(&clone, graph));
      check(cudaGraphDestroy(graph));
      graph = clone;
      check(cudaGraphInstantiate(&executable, graph, 0));
      check(cudaGraphInstantiate(&second, other, 0));
      check(cudaGraphDestroy(graph));
      graph = nullptr;
      check(cudaGraphDestroy(other));
      other = nullptr;
      for (int repeat = 0; repeat < 5; ++repeat) {
        auto firstStream = repeat & 1 ? x : y;
        auto nextStream = repeat & 1 ? y : x;
        check(cudaGraphLaunch(executable, firstStream));
        check(cudaGraphLaunch(second, nextStream));
        ar(c.data(), d.data(), firstStream);
        check(cudaStreamSynchronize(firstStream));
        d.verify(ranks * ranks * sum);
      }
    } else if (mode == "group" || mode == "group-single") {
      c.fill(rank + 1.f);
      check(cudaStreamBeginCapture(y, cudaStreamCaptureModeGlobal));
      ar(c.data(), b.data(), y);
      check(cudaStreamEndCapture(y, &graph));
      check(cudaGraphInstantiate(&executable, graph, 0));
      check(cudaGraphLaunch(executable, y));
      trace("graph launched");
      if (mode == "group" || !rank) {
        check(ncclGroupStart());
        check(ncclGroupStart());
      }
      delay<<<1, 32, 0, x>>>(ticks);
      ar(a.data(), c.data(), x, ncclProd);
      trace("prod enqueued");
      if (mode != "group-single") ar(a.data(), d.data(), y);
      trace("sum enqueued");
      if (mode == "group" || !rank) {
        check(ncclGroupEnd());
        check(ncclGroupEnd());
      }
      trace("group ended");
      // A graph built before the native handoff still shares its ordering.
      check(cudaGraphLaunch(executable, y));
      trace("graph replayed");
      ar(b.data(), d.data(), x);
      trace("consumer enqueued");
      check(cudaStreamSynchronize(x));
      trace("consumer complete");
      float product = 1;
      for (int r = 1; r <= ranks; ++r) product *= r;
      d.verify(ranks * ranks * product);
      require(nativeOnly || report(comm).find("\"native_owned\":true") !=
                                std::string::npos,
              "group did not preserve coordinated native handoff");
    } else if (mode == "reclaim") {
      check(cudaStreamBeginCapture(x, cudaStreamCaptureModeGlobal));
      ar(a.data(), b.data(), x);
      check(cudaStreamEndCapture(x, &graph));
      check(cudaGraphInstantiate(&executable, graph, 0));
      check(cudaGraphDestroy(graph));
      graph = nullptr;
      check(ncclCommDestroy(comm));
      if (!rank) check(ncclGetUniqueId(&id));
      MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
      check(ncclCommInitRank(&comm, ranks, id, rank));
      ar(a.data(), d.data(), x);
      check(cudaStreamSynchronize(x));
      check(cudaGraphExecDestroy(executable));
      executable = nullptr;
      // Allow the CUDA user-object callback to queue the old communicator's
      // resource lease. Its reclamation must not invalidate this new capture.
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      check(cudaStreamBeginCapture(y, cudaStreamCaptureModeGlobal));
      ar(a.data(), b.data(), y);
      check(cudaStreamEndCapture(y, &graph));
      check(cudaGraphInstantiate(&executable, graph, 0));
      check(cudaGraphLaunch(executable, x));
      check(cudaStreamSynchronize(x));
      b.verify(sum);
    } else if (mode == "lifetime" || mode == "exit" || mode == "early") {
      check(cudaStreamBeginCapture(x, cudaStreamCaptureModeGlobal));
      if (!rank) delay<<<1, 32, 0, x>>>(ticks);
      ar(a.data(), b.data(), x);
      check(cudaStreamEndCapture(x, &graph));
      if (mode == "lifetime") {
        cudaGraph_t clone;
        check(cudaGraphClone(&clone, graph));
        check(cudaGraphDestroy(graph));
        graph = clone;
      }
      check(cudaGraphInstantiate(&executable, graph, 0));
      if (mode == "lifetime") {
        check(cudaGraphDestroy(graph));
        graph = nullptr;
        check(ncclCommDestroy(comm));
        comm = nullptr;
      }
      check(cudaGraphLaunch(executable, y));
      check(cudaStreamSynchronize(y));
      b.verify(sum);
      if (mode == "early")
        require(report(comm).find("\"accelerated_resources\":false") !=
                    std::string::npos,
                "capture-before-warmup allocated peer resources");
    } else
      throw std::invalid_argument("unknown mode");
    // Native NCCL graphs retain their communicator until graph destruction.
    // The lifetime case above separately exercises a pure-peer graph lease.
    if (mode != "exit") {
      if (executable) check(cudaGraphExecDestroy(executable));
      if (second) check(cudaGraphExecDestroy(second));
      if (graph) check(cudaGraphDestroy(graph));
      if (other) check(cudaGraphDestroy(other));
    }
    if (comm) check(ncclCommDestroy(comm));
    check(cudaStreamDestroy(x));
    check(cudaStreamDestroy(y));
    if (!rank)
      std::cout << "PASS: FP32 dropin graph " << mode
                << "; results, guards, order and resource lifetime\n";
  } catch (std::exception const& error) {
    std::cerr << "rank " << rank << ": " << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
}
