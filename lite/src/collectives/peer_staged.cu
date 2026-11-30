#include "peer_direct_sm.cuh"
#include "peer_ll.cuh"
#include "peer_ring_ce.cuh"
#include "peer_ring_sm.cuh"
#include "uccl_lite/collectives/peer_staged.hpp"
#include "uccl_lite/peer_tree.hpp"
#include "uccl_lite/stream_order.hpp"
#include <mscclpp/core.hpp>
#include <mscclpp/memory_channel.hpp>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <set>
#include <stdexcept>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dirent.h>
#include <sched.h>
#include <unistd.h>

namespace uccl_lite {
namespace {
using Channel = mscclpp::BaseMemoryChannelDeviceHandle;
// A transport crossover inside the candidate, not admission evidence. Runtime
// preparation still validates and times every exact operation/size/layout.
constexpr size_t kBulkBytes = 1UL << 20;
void check(cudaError_t result) {
  if (result != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(result));
}
// Distinct kernel boundaries make publication follow completion of every
// block. Each peer has a separate MSCCL++ semaphore with exactly one writer.
// MSCCL++ signal() uses a remote system atomic in the installed API, which
// PCIe peer access alone does not guarantee. Publish a monotonically increasing
// sequence with a release store instead. Each outbound counter is local and
// owned by one thread; stream chaining serializes successive barriers. The
// paired MSCCL++ wait increments its expected sequence and loads with acquire.
__global__ void barrier(Channel* channels, uint64_t* sent, int peers) {
  if (threadIdx.x < peers) {
    auto sequence = ++sent[threadIdx.x];
    asm volatile("st.release.sys.global.u64 [%0], %1;"
                 :
                 : "l"(channels[threadIdx.x].semaphore_.remoteInboundToken),
                   "l"(sequence)
                 : "memory");
  }
  __syncthreads();
  if (threadIdx.x < peers) channels[threadIdx.x].wait(-1);
}
template <class Bits>
__global__ void gather(void const* const* sources, Bits* output, size_t count,
                       int ranks) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count * ranks; i += size_t(gridDim.x) * blockDim.x)
    output[i] = static_cast<Bits const*>(sources[i / count])[i % count];
}
template <class Bits>
__global__ void restoreGather(Bits const* input, Bits* output,
                              int const* rankOrder, size_t count) {
  size_t slot = blockIdx.y;
  size_t source = slot * count;
  size_t destination = size_t(rankOrder[slot]) * count;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x)
    output[destination + i] = input[source + i];
}
template <class T>
__device__ float decode(T value) {
  return value;
}
template <>
__device__ float decode(__nv_bfloat16 value) {
  return __bfloat162float(value);
}
template <class T>
__device__ T encode(float value) {
  return value;
}
template <>
__device__ __nv_bfloat16 encode(float value) {
  return __float2bfloat16_rn(value);
}
template <class T>
__global__ void reduce(void const* const* sources, T* output, size_t count,
                       size_t offset, int ranks) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x) {
    float sum = 0;
    for (int source = 0; source < ranks; ++source)
      sum += decode(static_cast<T const*>(sources[source])[offset + i]);
    output[i] = encode<T>(sum);
  }
}
// All operands are local after CE fetches. Preserve logical source order and
// FP32 accumulation, including a single final rounding for BF16. AllReduce's
// destination is peer-readable, so each writer publishes at system scope.
template <class T>
__global__ void reduceFetched(T const* input, T* output, size_t count,
                              size_t stride, int ranks) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x) {
    float sum = 0;
    for (int source = 0; source < ranks; ++source)
      sum += decode(input[size_t(source) * stride + i]);
    output[i] = encode<T>(sum);
  }
  __threadfence_system();
}
template <class Bits>
__global__ void treeCopy(Bits const* input, Bits* output, size_t count) {
  // A later semaphore kernel is not the producer of these stores. Each data
  // writer publishes its own writes at system scope before kernel completion;
  // volatile peer accesses avoid retaining payloads across forwarding rounds.
  Bits const volatile* source = input;
  Bits volatile* destination = output;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x)
    destination[i] = source[i];
  __threadfence_system();
}
template <class T>
__global__ void treeAccumulate(T const* input, float* sum, size_t count) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x)
    sum[i] += decode(input[i]);
}
template <class T>
__global__ void treeFinish(float const* sum, T* output, size_t count) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x)
    output[i] = encode<T>(sum[i]);
}
}  // namespace

class PeerStagedCollectives::Impl {
 public:
  NetworkId id;
  int rank, device, ranks, ccMajor = 0, smCount = 0;
  size_t capacity;
  ScalarType dtype;
  void* staging = nullptr;
  void* fetched = nullptr;
  size_t reducedOffset = 0, shardCapacity = 0;
  size_t stagingBytes = 0;
  peer_ll::StorageLayout ll;
  peer_direct_sm::Layout directSm;
  uint64_t* directSmA2aSeqs = nullptr;
  uint64_t* directSmHcSeqs = nullptr;
  std::vector<void*> sources;
  PeerGatherPlan gatherPlan;
  std::vector<int> gatherSlots;
  int* deviceGatherOrder = nullptr;
  float* accumulator = nullptr;
  size_t relayOffset = 0;
  std::vector<int> parents, neighbors;
  std::vector<PeerTreeRoute> routes;
  void** deviceSources = nullptr;
  Channel* deviceChannels = nullptr;
  uint64_t* sent = nullptr;
  cudaEvent_t done = nullptr;
  StreamOrder streamOrder;
  bool ready = false, recorded = false, failed = false;
  std::vector<cudaGraphExec_t> graphs;
  std::shared_ptr<mscclpp::TcpBootstrap> bootstrap;
  std::unique_ptr<mscclpp::Communicator> comm;
  std::vector<mscclpp::RegisteredMemory> memories;
  std::vector<mscclpp::Connection> connections;
  std::vector<mscclpp::BaseMemoryChannel> channels;
  peer_ring_ce::Layout ringCe;
  void* ringCeBuf = nullptr;
  mscclpp::DeviceSyncer* ringCeSyncers = nullptr;
  peer_ring_ce::LaneChannels* ringCeDeviceChannels = nullptr;
  uint64_t* ringCeAckSent = nullptr;
  std::shared_ptr<mscclpp::ProxyService> ringCeProxy;
  std::vector<std::unique_ptr<mscclpp::Communicator>> ringCeCopyComms;
  std::vector<mscclpp::Connection> ringCeCopyConnsNext, ringCeCopyConnsPrev;
  mscclpp::RegisteredMemory ringCeLocalMem, ringCeRemoteNextMem;
  std::vector<std::unique_ptr<mscclpp::PortChannel>> ringCePorts;
  std::vector<mscclpp::BaseMemoryChannel> ringCeAckChannels;
  peer_ring_sm::Layout smRing;
  void* smRingBuf = nullptr;
  uint64_t* smRingFwdSeqs = nullptr;
  uint64_t* smRingAckSeqs = nullptr;
  mscclpp::RegisteredMemory smRingLocalMem, smRingCwNextMem, smRingCcwNextMem;
  char* smRingCwNextPtr = nullptr;
  char* smRingCcwNextPtr = nullptr;

  Impl(NetworkId id, int rank, int device, int ranks, size_t capacity,
       ScalarType dtype, std::vector<int> tree = {}, PeerGatherPlan plan = {})
      : id(id),
        rank(rank),
        device(device),
        ranks(ranks),
        capacity(capacity),
        dtype(dtype),
        gatherPlan(std::move(plan)),
        parents(std::move(tree)) {
    if (ranks < 2 || ranks > 32 || rank < 0 || rank >= ranks || !capacity ||
        capacity > (1UL << 30) ||
        (dtype != ScalarType::BFloat16 && dtype != ScalarType::Float32))
      throw std::invalid_argument("invalid peer-staged configuration");
    if (!parents.empty()) {
      if (parents.size() != size_t(ranks))
        throw std::invalid_argument("peer tree rank extent mismatch");
      for (int source = 0; source < ranks; ++source)
        routes.push_back(peerTreeRoute(parents, source));
      relayOffset = (capacity + 255) & ~size_t(255);
    }
    if (parents.empty()) {
      if (gatherPlan.rankOrder.empty() && gatherPlan.sources.empty() &&
          gatherPlan.algorithm == PeerGatherAlgorithm::Recursive)
        gatherPlan = identityPeerGatherPlan(ranks);
      validatePeerGatherPlan(gatherPlan, ranks);
      gatherSlots.resize(ranks);
      for (int slot = 0; slot < ranks; ++slot)
        gatherSlots[gatherPlan.rankOrder[slot]] = slot;
    }
    if (parents.empty() && capacity >= kBulkBytes) {
      reducedOffset = (capacity + 255) & ~size_t(255);
      size_t elements = capacity / scalarBytes(dtype);
      shardCapacity = (elements + ranks - 1) / ranks;
    }
    stagingBytes = reducedOffset
                       ? reducedOffset + shardCapacity * scalarBytes(dtype)
                       : capacity + relayOffset;
    if (parents.empty() && capacity >= peer_ring_ce::kMinCompleteBytes) {
      ringCe = peer_ring_ce::computeLayout(capacity, ranks);
    }
    if (parents.empty() && capacity >= peer_ring_sm::kMinCompleteBytes) {
      smRing = peer_ring_sm::computeLayout(capacity, ranks);
    }
    if (parents.empty() && dtype == ScalarType::Float32) {
      ll = peer_ll::storageLayout(capacity, ranks);
      // LL packets follow every bulk scratch region, not only client input.
      ll.offset = (stagingBytes + 255) & ~size_t(255);
      if (ll.bytes) stagingBytes = ll.offset + ll.bytes;
    }
    if (parents.empty()) {
      directSm = peer_direct_sm::computeLayout(capacity, ranks, dtype);
      if (directSm.bytes) {
        directSm.offset = (stagingBytes + 255) & ~size_t(255);
        stagingBytes = directSm.offset + directSm.bytes;
      }
    }
    for (int peer = 0; peer < ranks; ++peer)
      if (peer != rank &&
          (parents.empty() || parents[peer] == rank || parents[rank] == peer))
        neighbors.push_back(peer);
  }
  ~Impl() {
    int previous = -1;
    cudaGetDevice(&previous);
    cudaSetDevice(device);
    if (recorded) cudaEventSynchronize(done);
    for (auto graph : graphs)
      if (graph) cudaGraphExecDestroy(graph);
    // Bulk completion retires peer readers. LL completion consumes all local
    // incoming packets, and LL never reads another rank's staging allocation.
    if (ringCeProxy) ringCeProxy->stopProxy();
    if (ringCeDeviceChannels) cudaFree(ringCeDeviceChannels);
    if (ringCeSyncers) cudaFree(ringCeSyncers);
    if (ringCeAckSent) cudaFree(ringCeAckSent);
    ringCePorts.clear();
    ringCeAckChannels.clear();
    ringCeProxy.reset();
    ringCeCopyConnsNext.clear();
    ringCeCopyConnsPrev.clear();
    ringCeCopyComms.clear();
    ringCeRemoteNextMem = mscclpp::RegisteredMemory{};
    ringCeLocalMem = mscclpp::RegisteredMemory{};
    if (smRingFwdSeqs) cudaFree(smRingFwdSeqs);
    if (smRingAckSeqs) cudaFree(smRingAckSeqs);
    if (directSmA2aSeqs) cudaFree(directSmA2aSeqs);
    if (directSmHcSeqs) cudaFree(directSmHcSeqs);
    smRingCwNextMem = mscclpp::RegisteredMemory{};
    smRingCcwNextMem = mscclpp::RegisteredMemory{};
    smRingLocalMem = mscclpp::RegisteredMemory{};
    if (deviceChannels) cudaFree(deviceChannels);
    if (sent) cudaFree(sent);
    if (deviceSources) cudaFree(deviceSources);
    if (deviceGatherOrder) cudaFree(deviceGatherOrder);
    channels.clear();
    connections.clear();
    memories.clear();
    comm.reset();
    bootstrap.reset();
    if (ringCeBuf) cudaFree(ringCeBuf);
    if (smRingBuf) cudaFree(smRingBuf);
    if (staging) cudaFree(staging);
    if (fetched) cudaFree(fetched);
    if (accumulator) cudaFree(accumulator);
    if (done) cudaEventDestroy(done);
    if (previous >= 0 && previous != device) cudaSetDevice(previous);
  }
};
NetworkId PeerStagedCollectives::createUniqueId() {
  return mscclpp::TcpBootstrap::createUniqueId();
}
PeerStagedCollectives::PeerStagedCollectives(NetworkId id, int rank, int device,
                                             int ranks, size_t capacity)
    : PeerStagedCollectives(id, rank, device, ranks, capacity,
                            ScalarType::BFloat16) {}
PeerStagedCollectives::PeerStagedCollectives(NetworkId id, int rank, int device,
                                             int ranks, size_t capacity,
                                             ScalarType dtype)
    : impl_(std::make_unique<Impl>(id, rank, device, ranks, capacity, dtype)) {}
PeerStagedCollectives::PeerStagedCollectives(NetworkId id, int rank, int device,
                                             int ranks, size_t capacity,
                                             ScalarType dtype,
                                             PeerGatherPlan plan)
    : impl_(std::make_unique<Impl>(id, rank, device, ranks, capacity, dtype,
                                   std::vector<int>{}, std::move(plan))) {}
PeerStagedCollectives::~PeerStagedCollectives() = default;
PeerStagedCollectives::PeerStagedCollectives(NetworkId id, int rank, int device,
                                             int ranks, size_t capacity,
                                             ScalarType dtype,
                                             std::vector<int> parents)
    : impl_(std::make_unique<Impl>(id, rank, device, ranks, capacity, dtype,
                                   std::move(parents))) {}
void PeerStagedCollectives::prepare() {
  auto& s = *impl_;
  if (s.ready) return;
  if (s.failed)
    throw std::logic_error("failed peer preparation requires a new executor");
  s.failed = true;
  s.bootstrap = std::make_shared<mscclpp::TcpBootstrap>(s.rank, s.ranks);
  s.bootstrap->initialize(s.id, 120);
  struct Metadata {
    size_t capacity = 0;
    int dtype = 0, tree = 0, device = -1, ready = 1;
    int gatherAlgorithm = int(PeerGatherAlgorithm::Recursive);
    std::array<int, 32> parents, gatherOrder;
    std::array<int, 160> gatherSources;
    char host[256]{}, uuid[16]{};
  } local;
  local.capacity = s.capacity;
  local.dtype = int(s.dtype);
  local.gatherAlgorithm = int(s.gatherPlan.algorithm);
  local.tree = !s.parents.empty();
  local.device = s.device;
  local.parents.fill(-1);
  std::copy(s.parents.begin(), s.parents.end(), local.parents.begin());
  local.gatherOrder.fill(-1);
  local.gatherSources.fill(-1);
  std::copy(s.gatherPlan.rankOrder.begin(), s.gatherPlan.rankOrder.end(),
            local.gatherOrder.begin());
  for (size_t level = 0; level < s.gatherPlan.sources.size(); ++level)
    std::copy(s.gatherPlan.sources[level].begin(),
              s.gatherPlan.sources[level].end(),
              local.gatherSources.begin() + 32 * level);
  try {
    check(cudaSetDevice(s.device));
    cudaDeviceProp property{};
    check(cudaGetDeviceProperties(&property, s.device));
    std::memcpy(local.uuid, property.uuid.bytes, sizeof(local.uuid));
    if (gethostname(local.host, sizeof(local.host) - 1))
      throw std::runtime_error("peer host identity unavailable");
  } catch (...) {
    local.ready = 0;
  }
  std::vector<Metadata> metadata(s.ranks);
  metadata[s.rank] = local;
  s.bootstrap->allGather(metadata.data(), sizeof(Metadata));
  for (auto const& m : metadata)
    if (!m.ready || m.capacity != local.capacity || m.dtype != local.dtype ||
        m.tree != local.tree || m.parents != local.parents ||
        m.gatherAlgorithm != local.gatherAlgorithm ||
        m.gatherOrder != local.gatherOrder ||
        m.gatherSources != local.gatherSources ||
        std::strcmp(m.host, local.host))
      throw std::invalid_argument(
          "peer configuration/route/host consensus failed");
  int ready = 1;
  try {
    if (!s.parents.empty())
      for (int peer : s.neighbors) {
        auto const& m = metadata[peer];
        cudaDeviceProp property{};
        int access = 0;
        check(cudaGetDeviceProperties(&property, m.device));
        check(cudaDeviceCanAccessPeer(&access, s.device, m.device));
        if (!access || std::memcmp(property.uuid.bytes, m.uuid, sizeof(m.uuid)))
          throw std::invalid_argument(
              "required tree edge or CUDA view unavailable");
      }
  } catch (...) {
    ready = 0;
  }
  auto agreed = [&](int value, char const* message) {
    std::vector<int> votes(s.ranks);
    votes[s.rank] = value;
    s.bootstrap->allGather(votes.data(), sizeof(int));
    if (std::find(votes.begin(), votes.end(), 0) != votes.end())
      throw std::runtime_error(message);
  };
  agreed(ready, "peer tree edge capability consensus failed");
  {
    int localProps[2] = {0, 0};
    check(cudaDeviceGetAttribute(&localProps[0],
                                 cudaDevAttrComputeCapabilityMajor, s.device));
    check(cudaDeviceGetAttribute(&localProps[1], cudaDevAttrMultiProcessorCount,
                                 s.device));
    std::vector<int> allProps(size_t(s.ranks) * 2, 0);
    allProps[size_t(s.rank) * 2] = localProps[0];
    allProps[size_t(s.rank) * 2 + 1] = localProps[1];
    s.bootstrap->allGather(allProps.data(), 2 * sizeof(int));
    s.ccMajor = localProps[0];
    s.smCount = localProps[1];
    for (int r = 0; r < s.ranks; ++r) {
      s.ccMajor = std::min(s.ccMajor, allProps[size_t(r) * 2]);
      s.smCount = std::min(s.smCount, allProps[size_t(r) * 2 + 1]);
    }
  }
  try {
    check(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming));
    check(cudaMalloc(&s.staging, s.stagingBytes));
    if (s.ll.bytes) {
      peer_ll::initializeStorage<<<32, peer_ll::kThreads>>>(s.staging, s.ll, 0);
      check(cudaGetLastError());
    }
    if (s.directSm.bytes) {
      if (s.directSm.a2aMaxShardBytes) {
        check(cudaMemset(static_cast<char*>(s.staging) + s.directSm.offset +
                             s.directSm.a2aFlagOffset,
                         0,
                         size_t(peer_direct_sm::kA2aCtas) * size_t(s.ranks) *
                             peer_direct_sm::kFlagStrideU64 *
                             sizeof(uint64_t)));
        check(cudaMalloc(&s.directSmA2aSeqs,
                         size_t(peer_direct_sm::kA2aCtas) * sizeof(uint64_t)));
        check(cudaMemset(s.directSmA2aSeqs, 0,
                         size_t(peer_direct_sm::kA2aCtas) * sizeof(uint64_t)));
      }
      if (s.directSm.hcPlaneBytes) {
        size_t flagBytes = size_t(peer_direct_sm::kHcCtas) * 2 *
                           size_t(s.directSm.levels) *
                           peer_direct_sm::kFlagStrideU64 * sizeof(uint64_t);
        check(cudaMemset(static_cast<char*>(s.staging) + s.directSm.offset +
                             s.directSm.hcFlagOffset,
                         0, flagBytes));
        size_t seqBytes = size_t(peer_direct_sm::kHcCtas) * sizeof(uint64_t);
        check(cudaMalloc(&s.directSmHcSeqs, seqBytes));
        check(cudaMemset(s.directSmHcSeqs, 0, seqBytes));
      }
    }
    if (!s.gatherPlan.rankOrder.empty()) {
      check(cudaMalloc(&s.deviceGatherOrder, s.ranks * sizeof(int)));
      check(cudaMemcpy(s.deviceGatherOrder, s.gatherPlan.rankOrder.data(),
                       s.ranks * sizeof(int), cudaMemcpyHostToDevice));
    }
    if (s.reducedOffset)
      check(cudaMalloc(&s.fetched,
                       s.shardCapacity * s.ranks * scalarBytes(s.dtype)));
    if (!s.parents.empty())
      check(cudaMalloc(&s.accumulator,
                       s.capacity / scalarBytes(s.dtype) * sizeof(float)));
    if (s.ringCe.totalBytes) {
      check(cudaMalloc(&s.ringCeBuf, s.ringCe.totalBytes));
      check(cudaMalloc(&s.ringCeSyncers,
                       size_t(s.ringCe.lanes) * sizeof(mscclpp::DeviceSyncer)));
      check(cudaMemset(s.ringCeSyncers, 0,
                       size_t(s.ringCe.lanes) * sizeof(mscclpp::DeviceSyncer)));
      check(cudaMalloc(&s.ringCeAckSent,
                       size_t(s.ringCe.lanes) * sizeof(uint64_t)));
      check(cudaMemset(s.ringCeAckSent, 0,
                       size_t(s.ringCe.lanes) * sizeof(uint64_t)));
      check(cudaMalloc(
          &s.ringCeDeviceChannels,
          size_t(s.ringCe.lanes) * sizeof(peer_ring_ce::LaneChannels)));
    }
    if (s.smRing.totalBytes) {
      check(cudaMalloc(&s.smRingBuf, s.smRing.totalBytes));
      check(cudaMemset(static_cast<char*>(s.smRingBuf) + s.smRing.fwdFlagOffset,
                       0,
                       2 * size_t(peer_ring_sm::kMaxLanes) * sizeof(uint64_t)));
      check(cudaMalloc(&s.smRingFwdSeqs,
                       size_t(peer_ring_sm::kMaxLanes) * sizeof(uint64_t)));
      check(cudaMemset(s.smRingFwdSeqs, 0,
                       size_t(peer_ring_sm::kMaxLanes) * sizeof(uint64_t)));
      check(cudaMalloc(&s.smRingAckSeqs,
                       size_t(peer_ring_sm::kMaxLanes) * sizeof(uint64_t)));
      check(cudaMemset(s.smRingAckSeqs, 0,
                       size_t(peer_ring_sm::kMaxLanes) * sizeof(uint64_t)));
    }
  } catch (...) {
    ready = 0;
  }
  agreed(ready, "peer staging allocation failed collectively");
  s.comm = std::make_unique<mscclpp::Communicator>(s.bootstrap);
  s.memories.resize(s.ranks);
  s.connections.resize(s.ranks);
  s.memories[s.rank] = s.comm->registerMemory(s.staging, s.stagingBytes,
                                              mscclpp::Transport::CudaIpc);
  std::vector<std::shared_future<mscclpp::Connection>> connections(s.ranks);
  std::vector<std::shared_future<mscclpp::RegisteredMemory>> memories(s.ranks);
  for (int peer : s.neighbors) {
    connections[peer] = s.comm->connect(mscclpp::Transport::CudaIpc, peer);
    s.comm->sendMemory(s.memories[s.rank], peer);
    memories[peer] = s.comm->recvMemory(peer);
  }
  std::vector<std::shared_future<mscclpp::Semaphore>> semaphores(s.ranks);
  for (int peer : s.neighbors) {
    s.connections[peer] = connections[peer].get();
    s.memories[peer] = memories[peer].get();
    semaphores[peer] = s.comm->buildSemaphore(s.connections[peer], peer);
  }
  s.sources.resize(s.ranks);
  auto& sources = s.sources;
  sources[s.rank] = s.staging;
  std::vector<Channel> handles;
  for (int peer : s.neighbors) {
    sources[peer] = s.memories[peer].data();
    s.channels.emplace_back(semaphores[peer].get());
    handles.push_back(s.channels.back().deviceHandle());
  }
  check(cudaMalloc(&s.deviceSources, sources.size() * sizeof(void*)));
  check(cudaMalloc(&s.deviceChannels, handles.size() * sizeof(Channel)));
  check(cudaMalloc(&s.sent, handles.size() * sizeof(uint64_t)));
  check(cudaMemset(s.sent, 0, handles.size() * sizeof(uint64_t)));
  check(cudaMemcpy(s.deviceSources, sources.data(),
                   sources.size() * sizeof(void*), cudaMemcpyHostToDevice));
  check(cudaMemcpy(s.deviceChannels, handles.data(),
                   handles.size() * sizeof(Channel), cudaMemcpyHostToDevice));
  if (s.smRing.totalBytes) {
    int ringPos = s.gatherSlots[s.rank];
    int ringNext = s.gatherPlan.rankOrder[(ringPos + 1) % s.ranks];
    int ringPrev = s.gatherPlan.rankOrder[(ringPos + s.ranks - 1) % s.ranks];
    s.smRingLocalMem = s.comm->registerMemory(s.smRingBuf, s.smRing.totalBytes,
                                              mscclpp::Transport::CudaIpc);
    s.comm->sendMemory(s.smRingLocalMem, ringPrev, 302);
    auto cwFut = s.comm->recvMemory(ringNext, 302);
    s.comm->sendMemory(s.smRingLocalMem, ringNext, 303);
    auto ccwFut = s.comm->recvMemory(ringPrev, 303);
    s.smRingCwNextMem = cwFut.get();
    s.smRingCcwNextMem = ccwFut.get();
    s.smRingCwNextPtr = static_cast<char*>(s.smRingCwNextMem.data());
    s.smRingCcwNextPtr = static_cast<char*>(s.smRingCcwNextMem.data());
  }
  if (s.ringCe.totalBytes) {
    int ringPos = s.gatherSlots[s.rank];
    int ringNext = s.gatherPlan.rankOrder[(ringPos + 1) % s.ranks];
    int ringPrev = s.gatherPlan.rankOrder[(ringPos + s.ranks - 1) % s.ranks];
    int localWorkers = peer_ring_ce::selectWorkers(s.device, s.ringCe.lanes);
    std::vector<int> allWorkers(s.ranks);
    allWorkers[s.rank] = localWorkers;
    s.bootstrap->allGather(allWorkers.data(), sizeof(int));
    s.ringCe.workers = *std::min_element(allWorkers.begin(), allWorkers.end());

    s.ringCeLocalMem = s.comm->registerMemory(s.ringCeBuf, s.ringCe.totalBytes,
                                              mscclpp::Transport::CudaIpc);
    s.comm->sendMemory(s.ringCeLocalMem, ringPrev, 301);
    auto nextMemFut = s.comm->recvMemory(ringNext, 301);
    s.ringCeRemoteNextMem = nextMemFut.get();

    s.ringCeCopyComms.resize(peer_ring_ce::kCopyContexts);
    s.ringCeCopyConnsNext.resize(peer_ring_ce::kCopyContexts);
    s.ringCeCopyConnsPrev.resize(peer_ring_ce::kCopyContexts);
    for (int c = 0; c < peer_ring_ce::kCopyContexts; ++c) {
      s.ringCeCopyComms[c] =
          std::make_unique<mscclpp::Communicator>(s.bootstrap);
      auto fNext = s.ringCeCopyComms[c]->connect(
          mscclpp::EndpointConfig(mscclpp::Transport::CudaIpc), ringNext,
          400 + c);
      std::shared_future<mscclpp::Connection> fPrev;
      if (ringPrev != ringNext) {
        fPrev = s.ringCeCopyComms[c]->connect(
            mscclpp::EndpointConfig(mscclpp::Transport::CudaIpc), ringPrev,
            400 + c);
      }
      s.ringCeCopyConnsNext[c] = fNext.get();
      s.ringCeCopyConnsPrev[c] =
          (ringPrev != ringNext) ? fPrev.get() : s.ringCeCopyConnsNext[c];
    }

    cpu_set_t savedAffinity;
    CPU_ZERO(&savedAffinity);
    bool hasAffinity =
        (sched_getaffinity(0, sizeof(savedAffinity), &savedAffinity) == 0);
    std::set<int> existingTids;
    if (hasAffinity) {
      if (DIR* d = opendir("/proc/self/task")) {
        while (dirent* e = readdir(d)) {
          int tid = std::atoi(e->d_name);
          if (tid > 0) existingTids.insert(tid);
        }
        closedir(d);
      }
    }
    s.ringCeProxy = std::make_shared<mscclpp::ProxyService>();
    auto localId = s.ringCeProxy->addMemory(s.ringCeLocalMem);
    auto remoteNextId = s.ringCeProxy->addMemory(s.ringCeRemoteNextMem);

    std::vector<peer_ring_ce::LaneChannels> laneHandles(s.ringCe.lanes);
    // Phase A: build all Host2Device proxy semaphores (64B bootstrap exchange).
    for (int lane = 0; lane < s.ringCe.lanes; ++lane) {
      int c = lane % peer_ring_ce::kCopyContexts;
      mscclpp::SemaphoreId sidOut = 0, sidIn = 0;
      if (s.ranks == 2) {
        sidOut = s.ringCeProxy->buildAndAddSemaphore(*s.ringCeCopyComms[c],
                                                     s.ringCeCopyConnsNext[c]);
        sidIn = sidOut;
      } else {
        for (int slot = 0; slot < s.ranks; ++slot) {
          int u = s.gatherPlan.rankOrder[slot];
          int v = s.gatherPlan.rankOrder[(slot + 1) % s.ranks];
          if (s.rank == u) {
            sidOut = s.ringCeProxy->buildAndAddSemaphore(
                *s.ringCeCopyComms[c], s.ringCeCopyConnsNext[c]);
          } else if (s.rank == v) {
            sidIn = s.ringCeProxy->buildAndAddSemaphore(
                *s.ringCeCopyComms[c], s.ringCeCopyConnsPrev[c]);
          }
        }
      }
      s.ringCePorts.push_back(std::make_unique<mscclpp::PortChannel>(
          s.ringCeProxy->portChannel(sidOut, remoteNextId, localId)));
      laneHandles[lane].out = s.ringCePorts.back()->deviceHandle();
      s.ringCePorts.push_back(std::make_unique<mscclpp::PortChannel>(
          s.ringCeProxy->portChannel(sidIn, remoteNextId, localId)));
      laneHandles[lane].in = s.ringCePorts.back()->deviceHandle();
      laneHandles[lane].ackSent = s.ringCeAckSent + lane;
      s.bootstrap->barrier();
    }
    // Phase B: build all MemoryDevice2Device ack semaphores (28B exchange),
    // strictly separated by barrier from Phase A to prevent tag-0 collision.
    for (int lane = 0; lane < s.ringCe.lanes; ++lane) {
      if (s.ranks == 2) {
        auto ackSem =
            s.comm->buildSemaphore(s.connections[ringNext], ringNext).get();
        s.ringCeAckChannels.emplace_back(ackSem);
        laneHandles[lane].ackToPrev = s.ringCeAckChannels.back().deviceHandle();
        laneHandles[lane].ackFromNext =
            s.ringCeAckChannels.back().deviceHandle();
      } else {
        for (int slot = 0; slot < s.ranks; ++slot) {
          int u = s.gatherPlan.rankOrder[slot];
          int v = s.gatherPlan.rankOrder[(slot + 1) % s.ranks];
          if (s.rank == u) {
            auto ackSem = s.comm->buildSemaphore(s.connections[v], v).get();
            s.ringCeAckChannels.emplace_back(ackSem);
            laneHandles[lane].ackFromNext =
                s.ringCeAckChannels.back().deviceHandle();
          } else if (s.rank == v) {
            auto ackSem = s.comm->buildSemaphore(s.connections[u], u).get();
            s.ringCeAckChannels.emplace_back(ackSem);
            laneHandles[lane].ackToPrev =
                s.ringCeAckChannels.back().deviceHandle();
          }
        }
      }
      s.bootstrap->barrier();
    }
    check(cudaMemcpy(s.ringCeDeviceChannels, laneHandles.data(),
                     laneHandles.size() * sizeof(peer_ring_ce::LaneChannels),
                     cudaMemcpyHostToDevice));
    s.ringCeProxy->startProxy(true);
    if (hasAffinity) {
      sched_setaffinity(0, sizeof(savedAffinity), &savedAffinity);
      if (DIR* d = opendir("/proc/self/task")) {
        while (dirent* e = readdir(d)) {
          int tid = std::atoi(e->d_name);
          if (tid > 0 && !existingTids.count(tid)) {
            sched_setaffinity(tid, sizeof(savedAffinity), &savedAffinity);
          }
        }
        closedir(d);
      }
    }
  }
  check(cudaDeviceSynchronize());
  s.bootstrap->barrier();
  s.ready = true;
  s.failed = false;
}
void PeerStagedCollectives::enqueue(NetworkOperation op, void const* input,
                                    void* output, size_t count,
                                    cudaStream_t stream) {
  PeerGraphCall call{op, input, output, count};
  validate(call);
  chain(stream);
  submit(call, stream);
  record(stream);
}
void PeerStagedCollectives::validate(PeerGraphCall const& call) const {
  auto [op, input, output, count] = call;
  auto& s = *impl_;
  if (!s.ready) throw std::logic_error("peer-staged is not prepared");
  if (op != NetworkOperation::AllGather &&
      op != NetworkOperation::ReduceScatter &&
      op != NetworkOperation::AllReduce)
    throw std::invalid_argument("invalid peer-staged collective");
  size_t scalar = scalarBytes(s.dtype);
  size_t scale = scalar * (op == NetworkOperation::AllReduce ? 1 : s.ranks);
  if (!input || !output || !count || count > s.capacity / scale ||
      (reinterpret_cast<uintptr_t>(input) % scalar) ||
      (reinterpret_cast<uintptr_t>(output) % scalar))
    throw std::invalid_argument("invalid peer-staged extent or alignment");
  int device;
  check(cudaGetDevice(&device));
  if (device != s.device)
    throw std::invalid_argument("peer-staged current device mismatch");
}
void PeerStagedCollectives::chain(cudaStream_t stream) {
  auto& s = *impl_;
  cudaStreamCaptureStatus capture;
  check(cudaStreamIsCapturing(stream, &capture));
  if (capture != cudaStreamCaptureStatusNone)
    throw std::invalid_argument(
        "use collective prepareGraph; external peer-staged capture is "
        "unsupported");
  check(s.streamOrder.wait(stream, s.done, s.recorded));
}
void PeerStagedCollectives::submit(PeerGraphCall const& call,
                                   cudaStream_t stream) {
  auto [op, input, output, count] = call;
  auto& s = *impl_;
  if (peer_ll::supports(s.ll, op, count, s.ranks, s.ccMajor)) {
    check(peer_ll::launch(s.deviceSources, s.ll, s.deviceGatherOrder, s.rank,
                          s.gatherSlots[s.rank], s.ranks, op, input, output,
                          count, stream));
    return;
  }
  if (s.parents.empty() && s.ccMajor < 12 &&
      peer_direct_sm::supports(s.directSm, op, s.dtype, count, s.ranks)) {
    check(peer_direct_sm::launch(s.deviceSources, s.directSm, s.directSmA2aSeqs,
                                 s.directSmHcSeqs, s.deviceGatherOrder, s.rank,
                                 s.gatherSlots[s.rank], s.ranks, s.dtype, op,
                                 input, output, count, stream));
    return;
  }
  size_t scalar = scalarBytes(s.dtype);
  size_t totalCallBytes =
      count * scalar * (op == NetworkOperation::AllReduce ? 1 : s.ranks);
  if (s.parents.empty() && peer_ring_sm::supports(s.smRing, totalCallBytes)) {
    check(peer_ring_sm::launch(
        static_cast<char*>(s.smRingBuf), s.smRingCwNextPtr, s.smRingCcwNextPtr,
        s.smRing, s.smRingFwdSeqs, s.smRingAckSeqs, s.deviceGatherOrder, s.rank,
        s.gatherSlots[s.rank], s.ranks, s.smCount, s.dtype, op, input, output,
        count, stream));
    return;
  }
  if (s.parents.empty() && s.ringCe.totalBytes &&
      totalCallBytes >= peer_ring_ce::kMinCompleteBytes) {
    check(peer_ring_ce::launch(
        s.ringCeDeviceChannels, static_cast<char*>(s.ringCeBuf), s.ringCe,
        s.deviceGatherOrder, s.rank, s.gatherSlots[s.rank], s.ranks, s.dtype,
        op, input, output, count, s.ringCeSyncers, stream));
    return;
  }
  size_t inputBytes =
      count * scalar * (op == NetworkOperation::ReduceScatter ? s.ranks : 1);
  // Bulk gather assembles the full result in prepared storage.
  // Publish each input at its planned staging slot before any peer reads.
  // Other operations and the small/tree paths retain their snapshot layout.
  void* snapshot = s.staging;
  if (s.parents.empty() && op == NetworkOperation::AllGather &&
      inputBytes * s.ranks >= kBulkBytes)
    snapshot = static_cast<unsigned char*>(s.staging) +
               size_t(s.gatherSlots[s.rank]) * inputBytes;
  check(cudaMemcpyAsync(snapshot, input, inputBytes, cudaMemcpyDeviceToDevice,
                        stream));
  if (!s.parents.empty()) {
    auto* relay = static_cast<unsigned char*>(s.staging) + s.relayOffset;
    auto copy = [&](void const* source, void* destination, size_t bytes) {
      size_t elements = bytes / scalar;
      int blocks = int(std::min<size_t>((elements + 255) / 256, 256));
      if (s.dtype == ScalarType::Float32)
        treeCopy<<<blocks, 256, 0, stream>>>(
            static_cast<uint32_t const*>(source),
            static_cast<uint32_t*>(destination), elements);
      else
        treeCopy<<<blocks, 256, 0, stream>>>(
            static_cast<unsigned short const*>(source),
            static_cast<unsigned short*>(destination), elements);
      check(cudaGetLastError());
    };
    auto sync = [&] {
      barrier<<<1, 32, 0, stream>>>(s.deviceChannels, s.sent,
                                    int(s.neighbors.size()));
      check(cudaGetLastError());
    };
    if (op != NetworkOperation::AllGather)
      check(cudaMemsetAsync(s.accumulator, 0, count * sizeof(float), stream));
    sync();
    int blocks = int(std::min<size_t>((count + 255) / 256, 256));
    for (int source = 0; source < s.ranks; ++source) {
      auto const& route = s.routes[source];
      for (int depth = 1; depth <= route.height; ++depth) {
        if (route.depth[s.rank] == depth) {
          int parent = route.parent[s.rank];
          auto* address =
              static_cast<unsigned char const*>(s.memories[parent].data());
          copy(address + (parent == source ? 0 : s.relayOffset), relay,
               inputBytes);
        }
        // A child copies its parent's completed prior level before publishing
        // retirement. Only neighboring ranks share memory/semaphore edges.
        sync();
      }
      auto* data =
          source == s.rank ? static_cast<unsigned char*>(s.staging) : relay;
      if (op == NetworkOperation::AllGather) {
        copy(data,
             static_cast<unsigned char*>(output) +
                 size_t(source) * count * scalar,
             count * scalar);
      } else {
        size_t offset = op == NetworkOperation::ReduceScatter
                            ? size_t(s.rank) * count * scalar
                            : 0;
        if (s.dtype == ScalarType::Float32)
          treeAccumulate<<<blocks, 256, 0, stream>>>(
              reinterpret_cast<float const*>(data + offset), s.accumulator,
              count);
        else
          treeAccumulate<<<blocks, 256, 0, stream>>>(
              reinterpret_cast<__nv_bfloat16 const*>(data + offset),
              s.accumulator, count);
        check(cudaGetLastError());
      }
      // Protect relay reuse by the next source, and input reuse by the next
      // operation. Accumulation follows logical source order, independent of
      // the physical tree, and BF16 is rounded only after the final source.
      sync();
    }
    if (op != NetworkOperation::AllGather) {
      if (s.dtype == ScalarType::Float32)
        treeFinish<<<blocks, 256, 0, stream>>>(
            s.accumulator, static_cast<float*>(output), count);
      else
        treeFinish<<<blocks, 256, 0, stream>>>(
            s.accumulator, static_cast<__nv_bfloat16*>(output), count);
      check(cudaGetLastError());
    }
    return;
  }
  barrier<<<1, 32, 0, stream>>>(s.deviceChannels, s.sent, s.ranks - 1);
  check(cudaGetLastError());
  size_t completeBytes =
      count * scalar * (op == NetworkOperation::AllReduce ? 1 : s.ranks);
  if (completeBytes >= kBulkBytes && op != NetworkOperation::ReduceScatter) {
    // Fetch peers in cyclic order, so ranks visit distinct source GPUs at
    // each step. Only prepared IPC pointers are used; caller storage is never
    // registered or shared. All accesses run on the caller's stream, which
    // preserves stream chaining and owned graph capture without auxiliary
    // streams or per-call host synchronization.
    auto copy = [&](void const* source, void* destination, size_t bytes) {
      if (bytes)
        check(cudaMemcpyAsync(destination, source, bytes,
                              cudaMemcpyDeviceToDevice, stream));
    };
    auto sync = [&] {
      barrier<<<1, 32, 0, stream>>>(s.deviceChannels, s.sent, s.ranks - 1);
      check(cudaGetLastError());
    };
    auto* out = static_cast<unsigned char*>(output);
    size_t shard = count, offset = size_t(s.rank) * count;
    if (op == NetworkOperation::AllGather) {
      int slot = s.gatherSlots[s.rank];
      if (s.gatherPlan.algorithm == PeerGatherAlgorithm::Ring) {
        int source = s.gatherPlan.sources[0][s.rank];
        auto* address = static_cast<unsigned char const*>(s.sources[source]);
        auto* assembled = static_cast<unsigned char*>(s.staging);
        for (int step = 0; step + 1 < s.ranks; ++step) {
          // The predecessor acquired this shard in the preceding round (its
          // own input in round zero). Every round writes a new local slot.
          int owner = (slot + s.ranks - step - 1) % s.ranks;
          size_t begin = size_t(owner) * count * scalar;
          copy(address + begin, assembled + begin, count * scalar);
          // Publish forwarded data and retire the preceding readers before
          // any rank advances to the next ring round.
          sync();
        }
      } else {
        // Each recursive member owns its whole staging-slot group. Source
        // choices were fixed collectively before qualification.
        for (int level = 0, width = 1; width < s.ranks; width *= 2, ++level) {
          int first = slot / (2 * width) * (2 * width);
          int middle = std::min(first + width, s.ranks);
          int last = std::min(first + 2 * width, s.ranks);
          int remoteFirst = slot < middle ? middle : first;
          int remoteLast = slot < middle ? last : middle;
          int source = s.gatherPlan.sources[level][s.rank];
          if (source >= 0) {
            size_t begin = size_t(remoteFirst) * count * scalar;
            auto* address =
                static_cast<unsigned char const*>(s.sources[source]);
            auto* assembled = static_cast<unsigned char*>(s.staging);
            copy(address + begin, assembled + begin,
                 size_t(remoteLast - remoteFirst) * count * scalar);
          }
          // Source intervals are immutable during the level. This both retires
          // their CE readers and publishes the new group, including ragged
          // tails.
          sync();
        }
      }
      // One local bitwise kernel restores public logical-rank order. A grid
      // row owns one shard, so no per-element division or host copy loop is
      // required, and caller buffers remain unregistered.
      dim3 grid(unsigned(std::min<size_t>((count + 255) / 256, 256)), s.ranks);
      if (s.dtype == ScalarType::Float32)
        restoreGather<<<grid, 256, 0, stream>>>(
            static_cast<uint32_t const*>(s.staging),
            static_cast<uint32_t*>(output), s.deviceGatherOrder, count);
      else
        restoreGather<<<grid, 256, 0, stream>>>(
            static_cast<unsigned short const*>(s.staging),
            static_cast<unsigned short*>(output), s.deviceGatherOrder, count);
      check(cudaGetLastError());
    } else {
      // Balanced contiguous shards also cover nondivisible AllReduce counts.
      // Counts may be smaller than rank count in the general implementation;
      // empty shards never launch a kernel or issue a zero-byte copy.
      if (op == NetworkOperation::AllReduce) {
        offset = count * s.rank / s.ranks;
        shard = count * (s.rank + 1) / s.ranks - offset;
      }
      auto* local = static_cast<unsigned char*>(s.fetched);
      for (int step = 0; step < s.ranks; ++step) {
        int source = (s.rank + step) % s.ranks;
        auto* address = static_cast<unsigned char const*>(s.sources[source]);
        copy(address + offset * scalar,
             local + size_t(source) * s.shardCapacity * scalar, shard * scalar);
      }
      void* reduced =
          op == NetworkOperation::AllReduce
              ? static_cast<unsigned char*>(s.staging) + s.reducedOffset
              : output;
      if (shard) {
        int blocks = int(std::min<size_t>((shard + 255) / 256, 256));
        if (s.dtype == ScalarType::Float32)
          reduceFetched<<<blocks, 256, 0, stream>>>(
              static_cast<float const*>(s.fetched),
              static_cast<float*>(reduced), shard, s.shardCapacity, s.ranks);
        else
          reduceFetched<<<blocks, 256, 0, stream>>>(
              static_cast<__nv_bfloat16 const*>(s.fetched),
              static_cast<__nv_bfloat16*>(reduced), shard, s.shardCapacity,
              s.ranks);
        check(cudaGetLastError());
      }
      if (op == NetworkOperation::AllReduce) {
        // Publish completed reductions while leaving the immutable input
        // snapshots intact. The reduced area is distinct from every source
        // snapshot, so ranks may finish CE fetches at different times.
        sync();
        for (int step = 0; step < s.ranks; ++step) {
          int source = (s.rank + step) % s.ranks;
          size_t begin = count * source / s.ranks;
          size_t elements = count * (source + 1) / s.ranks - begin;
          auto* address = static_cast<unsigned char const*>(s.sources[source]);
          copy(address + s.reducedOffset, out + begin * scalar,
               elements * scalar);
        }
      }
    }
    // Retire all CE readers before snapshots or reduced shards can be reused
    // by the next enqueue/graph replay, or released at teardown.
    sync();
    return;
  }
  size_t outputCount =
      count * (op == NetworkOperation::AllGather ? s.ranks : 1);
  int blocks = int(std::min<size_t>((outputCount + 255) / 256, 256));
  size_t offset =
      op == NetworkOperation::ReduceScatter ? size_t(s.rank) * count : 0;
  if (op == NetworkOperation::AllGather) {
    if (s.dtype == ScalarType::Float32)
      gather<<<blocks, 256, 0, stream>>>(
          s.deviceSources, static_cast<uint32_t*>(output), count, s.ranks);
    else
      gather<<<blocks, 256, 0, stream>>>(s.deviceSources,
                                         static_cast<unsigned short*>(output),
                                         count, s.ranks);
  } else {
    if (s.dtype == ScalarType::Float32)
      reduce<<<blocks, 256, 0, stream>>>(
          s.deviceSources, static_cast<float*>(output), count, offset, s.ranks);
    else
      reduce<<<blocks, 256, 0, stream>>>(s.deviceSources,
                                         static_cast<__nv_bfloat16*>(output),
                                         count, offset, s.ranks);
  }
  check(cudaGetLastError());
  // Retire all readers before any rank overwrites staging or destroys the
  // communicator. The next local copy is ordered after this barrier.
  barrier<<<1, 32, 0, stream>>>(s.deviceChannels, s.sent, s.ranks - 1);
  check(cudaGetLastError());
}
void PeerStagedCollectives::record(cudaStream_t stream) {
  auto& s = *impl_;
  check(cudaEventRecord(s.done, stream));
  s.recorded = true;
  s.streamOrder.commit();
}
size_t PeerStagedCollectives::prepareGraph(
    std::vector<PeerGraphCall> const& calls) {
  auto& s = *impl_;
  if (!s.ready) throw std::logic_error("peer-staged is not prepared");
  struct Metadata {
    size_t calls, index;
    int dtype, ready;
  } local{calls.size(), s.graphs.size(), int(s.dtype), 1};
  try {
    if (calls.empty() || calls.size() > 1024 || !idle())
      throw std::invalid_argument("invalid graph extent or active peer work");
    for (auto const& call : calls) validate(call);
    check(cudaDeviceSynchronize());
    s.graphs.reserve(s.graphs.size() + 1);
  } catch (std::exception const& error) {
    local.ready = 0;
    std::fprintf(stderr, "peer graph prepare rank=%d: %s\n", s.rank,
                 error.what());
  }
  std::vector<Metadata> metadata(s.ranks);
  metadata[s.rank] = local;
  s.bootstrap->allGather(metadata.data(), sizeof(Metadata));
  for (auto const& entry : metadata)
    if (!entry.ready || entry.calls != local.calls ||
        entry.index != local.index || entry.dtype != local.dtype)
      throw std::invalid_argument("peer graph preparation consensus failed");
  std::vector<uint64_t> operations(size_t(s.ranks) * calls.size() * 2);
  size_t stride = calls.size() * 2;
  for (size_t i = 0; i < calls.size(); ++i) {
    operations[size_t(s.rank) * stride + 2 * i] = uint64_t(calls[i].operation);
    operations[size_t(s.rank) * stride + 2 * i + 1] = calls[i].count;
  }
  s.bootstrap->allGather(operations.data(), int(stride * sizeof(uint64_t)));
  for (int rank = 1; rank < s.ranks; ++rank)
    if (!std::equal(operations.begin(), operations.begin() + stride,
                    operations.begin() + size_t(rank) * stride))
      throw std::invalid_argument(
          "peer graph operation/count sequence mismatch");
  cudaStream_t builder = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  int ready = 1;
  try {
    check(cudaStreamCreateWithFlags(&builder, cudaStreamNonBlocking));
    check(cudaStreamBeginCapture(builder, cudaStreamCaptureModeThreadLocal));
    for (auto const& call : calls) submit(call, builder);
    check(cudaStreamEndCapture(builder, &graph));
    check(cudaGraphInstantiateWithFlags(&executable, graph, 0));
  } catch (std::exception const& error) {
    ready = 0;
    std::fprintf(stderr, "peer graph capture rank=%d: %s\n", s.rank,
                 error.what());
  }
  if (builder) {
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(builder, &capture) == cudaSuccess &&
        capture != cudaStreamCaptureStatusNone) {
      cudaGraph_t abandoned = nullptr;
      cudaStreamEndCapture(builder, &abandoned);
      if (abandoned) cudaGraphDestroy(abandoned);
    }
    cudaStreamDestroy(builder);
  }
  if (graph) cudaGraphDestroy(graph);
  std::vector<int> votes(s.ranks);
  votes[s.rank] = ready;
  s.bootstrap->allGather(votes.data(), sizeof(int));
  if (std::find(votes.begin(), votes.end(), 0) != votes.end()) {
    if (executable) cudaGraphExecDestroy(executable);
    throw std::runtime_error("peer graph construction failed collectively");
  }
  s.graphs.push_back(executable);
  return s.graphs.size() - 1;
}
void PeerStagedCollectives::launchGraph(size_t graph, cudaStream_t stream) {
  auto& s = *impl_;
  if (graph >= s.graphs.size() || !s.graphs[graph])
    throw std::invalid_argument("peer graph handle is absent or released");
  int device;
  check(cudaGetDevice(&device));
  if (device != s.device)
    throw std::invalid_argument("peer graph current device mismatch");
  chain(stream);
  check(cudaGraphLaunch(s.graphs[graph], stream));
  record(stream);
}
void PeerStagedCollectives::releaseGraph(size_t graph) {
  auto& s = *impl_;
  if (graph >= s.graphs.size() || !s.graphs[graph])
    throw std::invalid_argument("peer graph handle is absent or released");
  if (!idle())
    throw std::logic_error("peer graph release requires idle execution");
  check(cudaGraphExecDestroy(s.graphs[graph]));
  s.graphs[graph] = nullptr;
}
void PeerStagedCollectives::synchronize() {
  if (impl_->recorded) check(cudaEventSynchronize(impl_->done));
}
bool PeerStagedCollectives::initialized() const { return impl_->ready; }
bool PeerStagedCollectives::idle() const {
  return !impl_->recorded || cudaEventQuery(impl_->done) == cudaSuccess;
}
}  // namespace uccl_lite
