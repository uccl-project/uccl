#include "prepared_abi.h"
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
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
void ready(ncclComm_t comm) {
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  ncclResult_t status;
  do {
    check(ncclCommGetAsyncError(comm, &status));
    if (status != ncclInProgress) break;
    require(std::chrono::steady_clock::now() < deadline,
            "native initialization timed out");
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  } while (true);
  check(status);
}
void unprepared(ncclComm_t comm) {
  size_t bytes = 0;
  require(ucclLiteNcclReport(comm, nullptr, &bytes) == ncclInvalidArgument,
          "native communicator unexpectedly acquired UCCL state");
}
}  // namespace
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  try {
    require(argc == 2,
            "native|removed-option|group|nonblocking|env-nonblocking");
    std::string mode = argv[1];
    bool async = mode == "nonblocking" || mode == "env-nonblocking";
    require(async || mode == "native" || mode == "removed-option" ||
                mode == "group",
            "unknown mode");
    unsetenv("UCCL_LITE_DROPIN");
    unsetenv("UCCL_LITE_AUTO_INIT");
    unsetenv("UCCL_LITE_AUTO_MANIFEST");
    unsetenv("NCCL_COMM_BLOCKING");
    if (mode == "removed-option" && !rank) {
      // Stale settings, including an unreadable manifest on just one rank,
      // must not introduce a bootstrap or preparation rendezvous.
      setenv("UCCL_LITE_AUTO_INIT", "1", 1);
      setenv("UCCL_LITE_AUTO_MANIFEST", "/nonexistent/removed-auto-manifest",
             1);
    }
    if (async) setenv("UCCL_LITE_DROPIN", "1", 1);
    if (mode == "env-nonblocking") setenv("NCCL_COMM_BLOCKING", "0", 1);
    check(cudaSetDevice(rank));
    for (int lifetime = 0; lifetime < 2; ++lifetime) {
      ncclUniqueId id;
      if (!rank) check(ncclGetUniqueId(&id));
      MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
      bool grouped = mode == "group" && !rank;
      if (grouped) {
        check(ncclGroupStart());
        check(ncclGroupStart());
      }
      ncclComm_t comm;
      ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
      if (mode == "nonblocking") config.blocking = 0;
      ncclResult_t status;
      if (async)
        status = ncclCommInitRankConfig(&comm, ranks, id, rank, &config);
      else
        status = ncclCommInitRank(&comm, ranks, id, rank);
      require(status == ncclSuccess || (async && status == ncclInProgress),
              "native initialization failed");
      if (grouped) {
        check(ncclGroupEnd());
        check(ncclGroupEnd());
      }
      ready(comm);
      unprepared(comm);
      constexpr size_t guard = 64, count = 1024, extent = count + 2 * guard;
      float* buffer;
      check(cudaMalloc(&buffer, extent * sizeof(float)));
      std::vector<float> input(extent, -99.f), output(extent);
      for (size_t i = 0; i < count; ++i)
        input[guard + i] = rank + 1.f + lifetime;
      check(cudaMemcpy(buffer, input.data(), extent * sizeof(float),
                       cudaMemcpyHostToDevice));
      cudaStream_t stream;
      check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      status = ncclAllReduce(buffer + guard, buffer + guard, count, ncclFloat32,
                             ncclSum, comm, stream);
      require(status == ncclSuccess || (async && status == ncclInProgress),
              "native collective enqueue failed");
      ready(comm);
      check(cudaStreamSynchronize(stream));
      check(cudaMemcpy(output.data(), buffer, extent * sizeof(float),
                       cudaMemcpyDeviceToHost));
      float sum = ranks * (ranks + 1.f) / 2 + ranks * lifetime;
      for (size_t i = 0; i < extent; ++i)
        require(output[i] == (i >= guard && i < guard + count ? sum : -99.f),
                "native result/guard mismatch");
      unprepared(comm);
      check(ncclCommDestroy(comm));
      check(cudaStreamDestroy(stream));
      check(cudaFree(buffer));
    }
    if (!rank)
      std::cout << "PASS: native initialization " << mode
                << "; no UCCL state, native results/guards, two lifetimes\n";
  } catch (std::exception const& error) {
    std::cerr << "rank " << rank << ": " << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
}
