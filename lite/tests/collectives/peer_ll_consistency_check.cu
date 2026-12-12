#include "uccl_lite/collectives/peer_staged.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <cuda_runtime.h>
#include <mpi.h>
using namespace uccl_lite;
namespace {
void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}
float value(int rank, int ranks, int generation, size_t i) {
  int source = (rank + generation) % ranks;
  return source == 0 ? 1e20f : source == 1 ? -1e20f : float(1 + i % 3);
}
}  // namespace
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  try {
    check(cudaSetDevice(rank));
    NetworkId id;
    if (!rank) id = PeerStagedCollectives::createUniqueId();
    MPI_Bcast(id.data(), id.size(), MPI_BYTE, 0, MPI_COMM_WORLD);
    PeerStagedCollectives peer(id, rank, rank, ranks, 8192,
                               ScalarType::Float32);
    peer.prepare();
    float *a, *b;
    constexpr size_t extent = 2047 + 128;
    check(cudaMalloc(&a, extent * sizeof(float)));
    check(cudaMalloc(&b, extent * sizeof(float)));
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (size_t count : {1, 257, 1025, 2047}) {
      for (size_t offset : {16, 17}) {
        for (bool alias : {false, true}) {
          auto output = alias ? a : b;
          auto graph =
              peer.prepareGraph({{NetworkOperation::AllReduce, a + offset,
                                  output + offset, count}});
          for (int generation = 0; generation < 4; ++generation) {
            std::vector<float> input(extent, -99.f), expected(extent, -99.f);
            for (size_t i = 0; i < count; ++i) {
              input[offset + i] = value(rank, ranks, generation, i);
              float sum = 0;
              for (int r = 0; r < ranks; ++r)
                sum += value(r, ranks, generation, i);
              expected[offset + i] = sum;
            }
            check(cudaMemcpy(b, std::vector<float>(extent, -99.f).data(),
                             extent * sizeof(float), cudaMemcpyHostToDevice));
            check(cudaMemcpy(a, input.data(), extent * sizeof(float),
                             cudaMemcpyHostToDevice));
            if (generation & 1)
              peer.launchGraph(graph, stream);
            else
              peer.enqueue(NetworkOperation::AllReduce, a + offset,
                           output + offset, count, stream);
            peer.synchronize();
            std::vector<float> actual(extent);
            check(cudaMemcpy(actual.data(), output, extent * sizeof(float),
                             cudaMemcpyDeviceToHost));
            if (actual != expected)
              throw std::runtime_error(
                  "AllReduce cancellation/result/guard mismatch");
            if (!alias) {
              check(cudaMemcpy(actual.data(), a, extent * sizeof(float),
                               cudaMemcpyDeviceToHost));
              if (actual != input)
                throw std::runtime_error("AllReduce modified input");
            }
          }
          peer.releaseGraph(graph);
        }
      }
    }
    check(cudaStreamDestroy(stream));
    check(cudaFree(a));
    check(cudaFree(b));
    if (!rank)
      std::cout << "PASS: FP32 cancellation, identical rank-order sums, "
                   "scalar/vector alignment, tails, aliases, eager/graph and "
                   "guards\n";
  } catch (std::exception const& error) {
    std::cerr << "rank " << rank << ": " << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
}
