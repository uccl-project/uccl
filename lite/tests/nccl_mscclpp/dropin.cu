#include "prepared_abi.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mpi.h>
namespace {
void require(bool ok, char const* message) {
  if (!ok) throw std::runtime_error(message);
}
void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}
void check(ncclResult_t status) {
  if (status != ncclSuccess)
    throw std::runtime_error(std::string(ncclGetErrorString(status)) + ": " +
                             ncclGetLastError(nullptr));
}
__global__ void delay(unsigned long long ticks) {
  auto begin = clock64();
  while (clock64() - begin < ticks) {
  }
}
template <class T>
T encode(float value) {
  return T(value);
}
template <>
__nv_bfloat16 encode(float value) {
  return __float2bfloat16_rn(value);
}
template <class T>
float decode(T value) {
  return float(value);
}
template <>
float decode(__nv_bfloat16 value) {
  return __bfloat162float(value);
}
std::string report(ncclComm_t comm) {
  size_t bytes = 0;
  check(ucclLiteNcclReport(comm, nullptr, &bytes));
  std::vector<char> buffer(bytes);
  check(ucclLiteNcclReport(comm, buffer.data(), &bytes));
  return buffer.data();
}
uint64_t statistic(std::string const& text, char const* key) {
  auto field = std::string("\"") + key + "\":";
  auto pos = text.find(field);
  require(pos != std::string::npos, "missing dropin statistic");
  return std::stoull(text.substr(pos + field.size()));
}
template <class T>
void run(int rank, int ranks, std::string const& mode) {
  constexpr size_t offset = 17, count = 4096 / sizeof(T), extent = count + 64;
  ncclDataType_t dtype = sizeof(T) == 4 ? ncclFloat32 : ncclBfloat16;
  int localComms = mode == "multi-local" ? 2 : 1;
  int total = ranks * localComms;
  bool groupedInit = mode == "multi-local" || (mode == "mixed-init" && !rank);
  bool nativeOnly =
      mode == "multi-local" || mode == "mixed-init" || mode == "policy";
  require(total <= 4, "test needs at most four GPUs");
  ncclUniqueId id;
  if (!rank) check(ncclGetUniqueId(&id));
  MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
  std::vector<ncclComm_t> comms(localComms);
  std::vector<cudaStream_t> x(localComms), y(localComms);
  std::vector<T*> a(localComms), b(localComms), c(localComms),
      scratch(localComms);
  if (groupedInit) {
    check(ncclGroupStart());
    check(ncclGroupStart());
  }
  for (int i = 0; i < localComms; ++i) {
    check(cudaSetDevice(rank * localComms + i));
    check(ncclCommInitRank(&comms[i], total, id, rank * localComms + i));
  }
  if (groupedInit) {
    check(ncclGroupEnd());
    check(ncclGroupEnd());
  }
  auto fill = [&](T* ptr, float value) {
    std::vector<T> host(extent, encode<T>(-99));
    std::fill(host.begin() + offset, host.begin() + offset + count,
              encode<T>(value));
    check(cudaMemcpy(ptr, host.data(), extent * sizeof(T),
                     cudaMemcpyHostToDevice));
  };
  auto verify = [&](T* ptr, float value) {
    std::vector<T> host(extent);
    check(cudaMemcpy(host.data(), ptr, extent * sizeof(T),
                     cudaMemcpyDeviceToHost));
    for (size_t j = 0; j < extent; ++j)
      require(
          decode(host[j]) == (j >= offset && j < offset + count ? value : -99),
          "dropin result/guard mismatch");
  };
  for (int i = 0; i < localComms; ++i) {
    check(cudaSetDevice(rank * localComms + i));
    check(cudaStreamCreateWithFlags(&x[i], cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&y[i], cudaStreamNonBlocking));
    for (auto vec : {&a, &b, &c, &scratch})
      check(cudaMalloc(&(*vec)[i], extent * sizeof(T)));
    fill(a[i], float(rank * localComms + i + 1));
    fill(b[i], 0);
    fill(c[i], 0);
    fill(scratch[i], 0);
  }
  float sum = float(total * (total + 1) / 2);
  if (nativeOnly) {
    check(ncclGroupStart());
    for (int i = 0; i < localComms; ++i) {
      check(cudaSetDevice(rank * localComms + i));
      check(ncclAllReduce(a[i] + offset, c[i] + offset, count, dtype, ncclSum,
                          comms[i], x[i]));
    }
    check(ncclGroupEnd());
    for (int i = 0; i < localComms; ++i) {
      check(cudaSetDevice(rank * localComms + i));
      check(cudaStreamSynchronize(x[i]));
      verify(c[i], sum);
      auto text = report(comms[i]);
      require(statistic(text, "accelerated_calls") == 0 &&
                  text.find("\"accelerated_resources\":false") !=
                      std::string::npos &&
                  text.find("\"native_owned\":true") != std::string::npos,
              "ineligible initialization allocated peer resources");
    }
  } else {
    auto comm = comms[0];
    if (mode != "group-first") {
      check(ncclAllReduce(a[0] + offset, scratch[0] + offset, count, dtype,
                          ncclSum, comm, x[0]));
      check(cudaStreamSynchronize(x[0]));
      verify(scratch[0], sum);
      require(statistic(report(comm), "accelerated_calls") == 1,
              "warmup did not accelerate");
    }
    cudaDeviceProp property{};
    check(cudaGetDeviceProperties(&property, rank));
    auto ticks = static_cast<unsigned long long>(property.clockRate) * 100;
    if (mode == "streams") {
      float product = 1;
      for (int r = 1; r <= ranks; ++r) product *= r;
      for (int repeat = 0; repeat < 3; ++repeat) {
        fill(b[0], 0);
        fill(c[0], 0);
        delay<<<1, 32, 0, x[0]>>>(ticks);
        check(cudaGetLastError());
        check(ncclAllReduce(a[0] + offset, b[0] + offset, count, dtype,
                            ncclProd, comm, x[0]));
        check(ncclAllReduce(b[0] + offset, c[0] + offset, count, dtype, ncclSum,
                            comm, y[0]));
        check(cudaStreamSynchronize(y[0]));
        verify(c[0], ranks * product);
      }
      auto text = report(comm);
      require(statistic(text, "accelerated_calls") == 4 &&
                  statistic(text, "native_calls") == 3,
              "transient native calls retired eager acceleration");
    } else if (mode == "capture") {
      // There is outstanding peer work when capture begins on another stream.
      delay<<<1, 32, 0, x[0]>>>(ticks);
      check(cudaGetLastError());
      check(ncclAllReduce(a[0] + offset, b[0] + offset, count, dtype, ncclSum,
                          comm, x[0]));
      cudaGraph_t graph;
      cudaGraphExec_t executable;
      check(cudaStreamBeginCapture(y[0], cudaStreamCaptureModeGlobal));
      delay<<<1, 32, 0, y[0]>>>(ticks);
      check(cudaGetLastError());
      check(ncclAllReduce(b[0] + offset, c[0] + offset, count, dtype, ncclSum,
                          comm, y[0]));
      check(cudaStreamEndCapture(y[0], &graph));
      check(cudaGraphInstantiate(&executable, graph, 0));
      for (int replay = 0; replay < 3; ++replay) {
        check(cudaGraphLaunch(executable, y[0]));
        check(ncclAllReduce(c[0] + offset, scratch[0] + offset, count, dtype,
                            ncclSum, comm, x[0]));
        check(cudaStreamSynchronize(x[0]));
        verify(scratch[0], ranks * ranks * sum);
      }
      auto text = report(comm);
      if constexpr (sizeof(T) == 4) {
        require(statistic(text, "accelerated_calls") == 5 &&
                    statistic(text, "captured_calls") == 1 &&
                    text.find("\"native_owned\":false") != std::string::npos,
                "FP32 graph/eager calls did not retain ordered acceleration");
      } else {
        require(statistic(text, "accelerated_calls") == 2 &&
                    statistic(text, "captured_calls") == 0 &&
                    text.find("\"native_owned\":true") != std::string::npos,
                "BF16 capture did not retain native handoff");
      }
      check(cudaGraphExecDestroy(executable));
      check(cudaGraphDestroy(graph));
    } else if (mode == "groups" || mode == "group-first") {
      if (!rank) {
        check(ncclGroupStart());
        check(ncclGroupStart());
      }
      check(ncclAllReduce(a[0] + offset, b[0] + offset, count, dtype, ncclSum,
                          comm, x[0]));
      if (!rank) {
        check(ncclGroupEnd());
        check(ncclGroupEnd());
      }
      check(ncclAllReduce(b[0] + offset, c[0] + offset, count, dtype, ncclSum,
                          comm, y[0]));
      check(cudaStreamSynchronize(y[0]));
      verify(c[0], ranks * sum);
      auto text = report(comm);
      require(
          statistic(text, "accelerated_calls") == (mode == "groups" ? 1 : 0) &&
              text.find("\"native_owned\":true") != std::string::npos,
          "asymmetric group did not hand off every rank");
    } else if (mode == "p2p") {
      check(ncclGroupStart());
      check(ncclSend(a[0] + offset, count, dtype, (rank + 1) % ranks, comm,
                     x[0]));
      check(ncclRecv(b[0] + offset, count, dtype, (rank + ranks - 1) % ranks,
                     comm, x[0]));
      check(ncclGroupEnd());
      check(ncclAllReduce(b[0] + offset, c[0] + offset, count, dtype, ncclSum,
                          comm, y[0]));
      check(cudaStreamSynchronize(y[0]));
      verify(c[0], sum);
      require(report(comm).find("\"native_owned\":true") != std::string::npos,
              "P2P handoff did not propagate");
    } else
      throw std::invalid_argument("unknown test mode");
  }
  for (int i = 0; i < localComms; ++i) {
    check(cudaSetDevice(rank * localComms + i));
    check(ncclCommDestroy(comms[i]));
    check(cudaStreamDestroy(x[i]));
    check(cudaStreamDestroy(y[i]));
    for (auto vec : {&a, &b, &c, &scratch}) check(cudaFree((*vec)[i]));
  }
}
}  // namespace
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  try {
    require(argc == 3, "MODE fp32|bf16");
    setenv("UCCL_LITE_DROPIN", "1", 1);
    setenv("UCCL_LITE_DROPIN_CAPACITY", "8388608", 1);
    // Registration must collectively reject locally different routing policy.
    if (std::string(argv[1]) == "policy" && !rank)
      setenv("UCCL_LITE_DROPIN_MIN_BYTES", "8192", 1);
    if (std::string(argv[2]) == "fp32")
      run<float>(rank, ranks, argv[1]);
    else if (std::string(argv[2]) == "bf16")
      run<__nv_bfloat16>(rank, ranks, argv[1]);
    else
      throw std::invalid_argument("invalid dtype");
    if (!rank)
      std::cout << "PASS: dropin " << argv[1] << " " << argv[2]
                << " results, guards and routing\n";
  } catch (std::exception const& error) {
    std::cerr << "rank " << rank << ": " << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
}
