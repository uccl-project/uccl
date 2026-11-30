#include "uccl_lite/collectives/peer_staged.hpp"
#include "uccl_lite/peer_gather_plan.hpp"
#include "uccl_lite/topology.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <mpi.h>
#include <nccl.h>

namespace {

using uccl_lite::NetworkOperation;
using uccl_lite::PeerStagedCollectives;
using uccl_lite::ScalarType;

constexpr size_t kGuardBytes = 256;
constexpr uint32_t kGuardFp32 = 0x5a5a5a5au;
constexpr uint16_t kGuardBf16 = 0x5a5au;

void cudaCheck(cudaError_t err, char const* what) {
  if (err != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " +
                             cudaGetErrorString(err));
}

void ncclCheck(ncclResult_t err, char const* what) {
  if (err != ncclSuccess) {
    char const* detail = ncclGetLastError(nullptr);
    std::string msg = std::string(what) + ": " + ncclGetErrorString(err);
    if (detail && *detail) msg += std::string(" (") + detail + ")";
    throw std::runtime_error(msg);
  }
}

__host__ __device__ inline float inputValue(int rank, size_t idx) {
  return float((rank % 8) + 1 + int(idx % 5));
}

__host__ __device__ inline float expectedSum(int ranks, size_t idx) {
  float s = 0.0f;
  for (int r = 0; r < ranks; ++r) s += inputValue(r, idx);
  return s;
}

template <typename T>
__device__ inline T encodeScalar(float v);

template <>
__device__ inline float encodeScalar<float>(float v) {
  return v;
}

template <>
__device__ inline __nv_bfloat16 encodeScalar<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

template <typename T>
__device__ inline float decodeScalar(T v);

template <>
__device__ inline float decodeScalar<float>(float v) {
  return v;
}

template <>
__device__ inline float decodeScalar<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename T, typename Bits>
__global__ void fillBufferKernel(T* buf, size_t guardElems, size_t count,
                                 int rank, Bits guardVal, bool fillPayload) {
  size_t total = count + 2 * guardElems;
  auto* raw = reinterpret_cast<Bits*>(buf);
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += size_t(gridDim.x) * blockDim.x) {
    if (i < guardElems || i >= guardElems + count) {
      raw[i] = guardVal;
    } else if (fillPayload) {
      buf[i] = encodeScalar<T>(inputValue(rank, i - guardElems));
    }
  }
}

template <typename T, typename Bits>
__global__ void verifyBufferKernel(T const* buf, size_t guardElems,
                                   size_t count, int op, int rank, int ranks,
                                   Bits guardVal, unsigned long long* errors) {
  size_t outElems = (op == 1) ? count * size_t(ranks) : count;
  size_t total = outElems + 2 * guardElems;
  auto const* raw = reinterpret_cast<Bits const*>(buf);
  float tol = (sizeof(T) == 4) ? 1e-3f : 5e-2f;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += size_t(gridDim.x) * blockDim.x) {
    if (i < guardElems || i >= guardElems + outElems) {
      if (raw[i] != guardVal) atomicAdd(errors, 1ULL);
    } else {
      size_t p = i - guardElems;
      float got = decodeScalar(buf[i]);
      float exp = 0.0f;
      if (op == 1) {
        int srcRank = int(p / count);
        size_t elem = p % count;
        exp = decodeScalar(encodeScalar<T>(inputValue(srcRank, elem)));
      } else {
        size_t elem = (op == 2) ? (size_t(rank) * count + p) : p;
        exp = expectedSum(ranks, elem);
      }
      if (fabsf(got - exp) > tol * (1.0f + fabsf(exp))) {
        atomicAdd(errors, 1ULL);
      }
    }
  }
}

struct Options {
  std::string mode = "nccl";
  std::string op = "all";
  std::string dtype = "fp32";
  std::string writeManifest;
  size_t minBytes = 1024;
  size_t maxBytes = 256UL << 20;
  int warmup = 10;
  int iters = 20;
  int manifestRanks = 4;
  unsigned manifestFlags = 31;
  bool verify = true;
  bool csv = false;
  bool report = false;
};

char const* opName(NetworkOperation op) {
  switch (op) {
    case NetworkOperation::AllReduce:
      return "allreduce";
    case NetworkOperation::AllGather:
      return "allgather";
    case NetworkOperation::ReduceScatter:
      return "reducescatter";
    default:
      return "unknown";
  }
}

std::vector<NetworkOperation> parseOps(std::string const& op) {
  if (op == "ar" || op == "allreduce") return {NetworkOperation::AllReduce};
  if (op == "ag" || op == "allgather") return {NetworkOperation::AllGather};
  if (op == "rs" || op == "reducescatter")
    return {NetworkOperation::ReduceScatter};
  if (op == "all")
    return {NetworkOperation::AllReduce, NetworkOperation::AllGather,
            NetworkOperation::ReduceScatter};
  throw std::invalid_argument("unknown --op: " + op);
}

Options parseArgs(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&](char const* flag) -> std::string {
      if (i + 1 >= argc)
        throw std::invalid_argument(std::string("missing value for ") + flag);
      return argv[++i];
    };
    if (a == "--mode")
      opt.mode = next("--mode");
    else if (a == "--op")
      opt.op = next("--op");
    else if (a == "--dtype")
      opt.dtype = next("--dtype");
    else if (a == "--min-bytes")
      opt.minBytes = std::stoull(next("--min-bytes"));
    else if (a == "--max-bytes")
      opt.maxBytes = std::stoull(next("--max-bytes"));
    else if (a == "--warmup")
      opt.warmup = std::stoi(next("--warmup"));
    else if (a == "--iters")
      opt.iters = std::stoi(next("--iters"));
    else if (a == "--ranks")
      opt.manifestRanks = std::stoi(next("--ranks"));
    else if (a == "--flags")
      opt.manifestFlags = static_cast<unsigned>(std::stoul(next("--flags")));
    else if (a == "--write-manifest")
      opt.writeManifest = next("--write-manifest");
    else if (a == "--verify")
      opt.verify = true;
    else if (a == "--no-verify")
      opt.verify = false;
    else if (a == "--csv")
      opt.csv = true;
    else if (a == "--report")
      opt.report = true;
    else if (a == "--help" || a == "-h") {
      std::cout
          << "Usage: uccl_lite_bench [options]\n"
          << "  --mode nccl|core        Benchmark native/LD_PRELOAD NCCL or "
             "PeerStagedCollectives (default: nccl)\n"
          << "  --op ar|ag|rs|all       Collectives to run (default: all)\n"
          << "  --dtype fp32|bf16       Scalar type (default: fp32)\n"
          << "  --min-bytes N           Minimum complete message bytes "
             "(default: 1024)\n"
          << "  --max-bytes N           Maximum complete message bytes "
             "(default: 268435456)\n"
          << "  --warmup N              Warmup calls per size (default: 10)\n"
          << "  --iters N               Timed calls per size (default: 20)\n"
          << "  --verify / --no-verify  Enable/disable output+guard check "
             "(default: verify)\n"
          << "  --csv                   Print CSV rows\n"
          << "  --report                Print ucclLiteNcclReport JSON when "
             "interposed\n"
          << "  --write-manifest PATH   Write UCCL_LITE_AUTO_MANIFEST file and "
             "exit\n"
          << "  --ranks N               Rank count for --write-manifest "
             "(default: 4)\n"
          << "  --flags N               Flags for --write-manifest (default: "
             "31)\n";
      std::exit(0);
    } else {
      throw std::invalid_argument("unknown argument: " + a);
    }
  }
  if (opt.mode != "nccl" && opt.mode != "core")
    throw std::invalid_argument("--mode must be nccl or core");
  if (opt.dtype != "fp32" && opt.dtype != "bf16")
    throw std::invalid_argument("--dtype must be fp32 or bf16");
  if (opt.minBytes == 0 || opt.maxBytes < opt.minBytes ||
      opt.maxBytes > (1UL << 30))
    throw std::invalid_argument("invalid byte range (1..1073741824)");
  return opt;
}

void writeAutoManifest(Options const& opt) {
  auto ops = parseOps(opt.op);
  size_t elemBytes = opt.dtype == "fp32" ? 4 : 2;
  struct Entry {
    NetworkOperation op;
    size_t count;
    char const* layout;
  };
  std::vector<Entry> entries;
  for (auto op : ops) {
    size_t scale =
        elemBytes * (op == NetworkOperation::AllReduce ? 1 : opt.manifestRanks);
    for (size_t bytes = opt.minBytes; bytes <= opt.maxBytes; bytes *= 2) {
      if (bytes % scale != 0) continue;
      entries.push_back({op, bytes / scale,
                         op == NetworkOperation::AllReduce ? "in" : "out"});
      if (bytes > opt.maxBytes / 2) break;
    }
  }
  std::ofstream out(opt.writeManifest);
  if (!out)
    throw std::runtime_error("cannot open manifest: " + opt.writeManifest);
  out << "uccl-lite-auto-prepare-v1\n"
      << "dtype " << (opt.dtype == "fp32" ? "float32" : "bfloat16") << "\n"
      << "capacity " << opt.maxBytes << "\n"
      << "flags " << opt.manifestFlags << "\n"
      << "requests " << entries.size() << "\n";
  for (auto const& e : entries)
    out << opName(e.op) << ' ' << e.count << ' ' << e.layout << " 256\n";
}

template <typename T, typename Bits>
void runSuite(Options const& opt, int rank, int ranks, int device,
              std::vector<int> const& localDevices, Bits guardVal) {
  auto ops = parseOps(opt.op);
  size_t elemBytes = sizeof(T);
  size_t guardElems = kGuardBytes / elemBytes;
  size_t maxElems = opt.maxBytes / elemBytes;
  ScalarType scalar =
      (sizeof(T) == 4) ? ScalarType::Float32 : ScalarType::BFloat16;
  ncclDataType_t ncclType = (sizeof(T) == 4) ? ncclFloat32 : ncclBfloat16;

  T* sendAlloc = nullptr;
  T* recvAlloc = nullptr;
  unsigned long long* dErrors = nullptr;
  cudaStream_t stream = nullptr;
  cudaCheck(cudaMalloc(&sendAlloc, (maxElems + 2 * guardElems) * elemBytes),
            "cudaMalloc send");
  cudaCheck(cudaMalloc(&recvAlloc, (maxElems + 2 * guardElems) * elemBytes),
            "cudaMalloc recv");
  cudaCheck(cudaMalloc(&dErrors, sizeof(unsigned long long)), "cudaMalloc err");
  cudaCheck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            "cudaStreamCreate");

  T* sendPtr = sendAlloc + guardElems;
  T* recvPtr = recvAlloc + guardElems;

  ncclComm_t comm = nullptr;
  std::unique_ptr<PeerStagedCollectives> peer;

  if (opt.mode == "nccl") {
    ncclUniqueId id{};
    if (rank == 0) ncclCheck(ncclGetUniqueId(&id), "ncclGetUniqueId");
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclCheck(ncclCommInitRank(&comm, ranks, id, rank), "ncclCommInitRank");
  } else {
    auto topo = uccl_lite::inspectTopology(localDevices);
    auto plan = uccl_lite::selectPeerGatherPlan(topo, opt.maxBytes);
    uccl_lite::NetworkId id{};
    if (rank == 0) id = PeerStagedCollectives::createUniqueId();
    MPI_Bcast(id.data(), int(id.size()), MPI_BYTE, 0, MPI_COMM_WORLD);
    peer = std::make_unique<PeerStagedCollectives>(id, rank, device, ranks,
                                                   opt.maxBytes, scalar, plan);
    peer->prepare();
  }

  auto enqueueOne = [&](NetworkOperation op, void const* in, void* out,
                        size_t count) {
    if (opt.mode == "nccl") {
      if (op == NetworkOperation::AllReduce) {
        ncclCheck(
            ncclAllReduce(in, out, count, ncclType, ncclSum, comm, stream),
            "ncclAllReduce");
      } else if (op == NetworkOperation::AllGather) {
        ncclCheck(ncclAllGather(in, out, count, ncclType, comm, stream),
                  "ncclAllGather");
      } else {
        ncclCheck(
            ncclReduceScatter(in, out, count, ncclType, ncclSum, comm, stream),
            "ncclReduceScatter");
      }
    } else {
      peer->enqueue(op, in, out, count, stream);
    }
  };

  if (rank == 0) {
    if (opt.csv) {
      std::printf("mode,op,dtype,ranks,bytes,us,alg_gbps,bus_gbps\n");
    } else {
      std::printf("%-6s %-13s %-4s %5s %12s %10s %10s %10s\n", "mode", "op",
                  "dtype", "ranks", "bytes", "us", "alg_GB/s", "bus_GB/s");
    }
  }

  for (auto op : ops) {
    size_t scale =
        elemBytes * (op == NetworkOperation::AllReduce ? 1 : size_t(ranks));
    int opCode = (op == NetworkOperation::AllGather)
                     ? 1
                     : (op == NetworkOperation::ReduceScatter ? 2 : 3);
    for (size_t bytes = opt.minBytes; bytes <= opt.maxBytes; bytes *= 2) {
      if (bytes % scale != 0) {
        if (bytes > opt.maxBytes / 2) break;
        continue;
      }
      size_t count = bytes / scale;
      size_t inElems = (op == NetworkOperation::ReduceScatter)
                           ? count * size_t(ranks)
                           : count;
      size_t outElems =
          (op == NetworkOperation::AllGather) ? count * size_t(ranks) : count;
      bool inPlace = (op == NetworkOperation::AllReduce);
      T const* inBuf = inPlace ? recvPtr : sendPtr;
      T* outBuf = recvPtr;

      if (opt.verify) {
        int inBlocks =
            int(std::min<size_t>((inElems + 2 * guardElems + 255) / 256, 512));
        int outBlocks =
            int(std::min<size_t>((outElems + 2 * guardElems + 255) / 256, 512));
        if (inPlace) {
          fillBufferKernel<T, Bits><<<inBlocks, 256, 0, stream>>>(
              recvAlloc, guardElems, inElems, rank, guardVal, true);
        } else {
          fillBufferKernel<T, Bits><<<inBlocks, 256, 0, stream>>>(
              sendAlloc, guardElems, inElems, rank, guardVal, true);
          fillBufferKernel<T, Bits><<<outBlocks, 256, 0, stream>>>(
              recvAlloc, guardElems, outElems, rank, guardVal, false);
        }
        cudaCheck(cudaGetLastError(), "fillBufferKernel");
        enqueueOne(op, inBuf, outBuf, count);
        cudaCheck(
            cudaMemsetAsync(dErrors, 0, sizeof(unsigned long long), stream),
            "cudaMemsetAsync err");
        verifyBufferKernel<T, Bits><<<outBlocks, 256, 0, stream>>>(
            recvAlloc, guardElems, count, opCode, rank, ranks, guardVal,
            dErrors);
        cudaCheck(cudaGetLastError(), "verifyBufferKernel");
        cudaCheck(cudaStreamSynchronize(stream), "verify sync");
        unsigned long long localErr = 0, totalErr = 0;
        cudaCheck(cudaMemcpy(&localErr, dErrors, sizeof(unsigned long long),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy err");
        MPI_Allreduce(&localErr, &totalErr, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                      MPI_COMM_WORLD);
        if (totalErr != 0) {
          throw std::runtime_error(std::string("verification failed for ") +
                                   opName(op) +
                                   " bytes=" + std::to_string(bytes) +
                                   " errors=" + std::to_string(totalErr));
        }
      }

      for (int w = 0; w < opt.warmup; ++w) enqueueOne(op, inBuf, outBuf, count);
      cudaCheck(cudaStreamSynchronize(stream), "warmup sync");
      MPI_Barrier(MPI_COMM_WORLD);

      auto t0 = std::chrono::steady_clock::now();
      for (int it = 0; it < opt.iters; ++it)
        enqueueOne(op, inBuf, outBuf, count);
      cudaCheck(cudaStreamSynchronize(stream), "timed sync");
      auto t1 = std::chrono::steady_clock::now();

      double localUs =
          std::chrono::duration<double, std::micro>(t1 - t0).count() /
          double(opt.iters);
      double maxUs = 0.0;
      MPI_Allreduce(&localUs, &maxUs, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      double algGbps = double(bytes) / (maxUs * 1e3);
      double factor = (op == NetworkOperation::AllReduce)
                          ? (2.0 * double(ranks - 1) / double(ranks))
                          : (double(ranks - 1) / double(ranks));
      double busGbps = algGbps * factor;

      if (rank == 0) {
        if (opt.csv) {
          std::printf("%s,%s,%s,%d,%zu,%.3f,%.3f,%.3f\n", opt.mode.c_str(),
                      opName(op), opt.dtype.c_str(), ranks, bytes, maxUs,
                      algGbps, busGbps);
        } else {
          std::printf("%-6s %-13s %-4s %5d %12zu %10.2f %10.3f %10.3f\n",
                      opt.mode.c_str(), opName(op), opt.dtype.c_str(), ranks,
                      bytes, maxUs, algGbps, busGbps);
        }
        std::fflush(stdout);
      }

      if (bytes > opt.maxBytes / 2) break;
    }
  }

  if (opt.mode == "nccl" && opt.report && rank == 0) {
    using ReportFn = ncclResult_t (*)(ncclComm_t, char*, size_t*);
    auto reportFn =
        reinterpret_cast<ReportFn>(dlsym(RTLD_DEFAULT, "ucclLiteNcclReport"));
    if (reportFn) {
      size_t len = 0;
      if (reportFn(comm, nullptr, &len) == ncclSuccess && len > 0) {
        std::vector<char> buf(len);
        if (reportFn(comm, buf.data(), &len) == ncclSuccess)
          std::fprintf(stderr, "REPORT %s\n", buf.data());
      }
    }
  }

  if (comm) ncclCheck(ncclCommDestroy(comm), "ncclCommDestroy");
  peer.reset();
  cudaCheck(cudaStreamDestroy(stream), "cudaStreamDestroy");
  cudaCheck(cudaFree(dErrors), "cudaFree err");
  cudaCheck(cudaFree(recvAlloc), "cudaFree recv");
  cudaCheck(cudaFree(sendAlloc), "cudaFree send");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Options opt = parseArgs(argc, argv);
    if (!opt.writeManifest.empty()) {
      writeAutoManifest(opt);
      return 0;
    }
    MPI_Init(&argc, &argv);
    int rank = 0, ranks = 1, localRank = 0, localRanks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    MPI_Comm localComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &localComm);
    MPI_Comm_rank(localComm, &localRank);
    MPI_Comm_size(localComm, &localRanks);

    int deviceCount = 0;
    cudaCheck(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount");
    if (deviceCount <= 0) throw std::runtime_error("no CUDA devices visible");
    int device = localRank % deviceCount;
    cudaCheck(cudaSetDevice(device), "cudaSetDevice");

    std::vector<int> localDevices(localRanks);
    MPI_Allgather(&device, 1, MPI_INT, localDevices.data(), 1, MPI_INT,
                  localComm);
    if (opt.mode == "core" && localRanks != ranks)
      throw std::runtime_error(
          "--mode core is single-node only; use --mode nccl with LD_PRELOAD");

    if (opt.dtype == "fp32") {
      runSuite<float, uint32_t>(opt, rank, ranks, device, localDevices,
                                kGuardFp32);
    } else {
      runSuite<__nv_bfloat16, uint16_t>(opt, rank, ranks, device, localDevices,
                                        kGuardBf16);
    }
    MPI_Comm_free(&localComm);
    MPI_Finalize();
    return 0;
  } catch (std::exception const& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized) MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
}
