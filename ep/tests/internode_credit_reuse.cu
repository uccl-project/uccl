// Run with one CUDA device. Only the remote peer and CQ progress are modeled.
#include "d2h_queue_device.cuh"
#include "d2h_queue_host.hpp"
#include "exception.cuh"
#include "internode.cuh"
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {
constexpr int kRanks = 2;
constexpr int kChannels = 10;
constexpr int kQueues = kNumProxyThs * kChannelPerProxy;
constexpr int kCapacity = 140;

struct State {
  d2hq::D2HHandle handles[kNumProxyThs];
  uint64_t queues[kQueues];
  int signals[NUM_BARRIER_SIGNAL_INTS];
  int* signal_ptrs[1];
  void* buffers[1];
  int zeros[kRanks], received[3];
  int rdma_prefix[kRanks * kChannels], rank_prefix[kRanks * kChannels];
  int rdma_sum[kRanks], rank_sum[kRanks];
  uint64_t counters[2 * kRanks * kChannels];
};

enum class Call { Dispatch, CachedDispatch, Combine };
}  // namespace

int main() {
  using mscclpp::detail::gpuCallocHostUnique;
  using mscclpp::detail::gpuCallocUnique;
  auto state = gpuCallocHostUnique<State>();
  constexpr int bytes = 256 * 1024;
  auto rdma = gpuCallocUnique<char>(bytes);
  auto nvl = gpuCallocUnique<char>(bytes);
  state->buffers[0] = nvl.get();
  state->signals[BARRIER_MODE_SLOT] = BARRIER_MODE_EPOCH;
  state->signal_ptrs[0] = state->signals;

  // The notify kernels only use ring zero on each proxy.
  mscclpp::Fifo fifos[kNumProxyThs];
  for (int i = 0; i < kNumProxyThs; ++i) {
    state->handles[i].init_from_host_value(fifos[i].deviceHandle());
    state->queues[i * kChannelPerProxy] =
        reinterpret_cast<uint64_t>(&state->handles[i]);
  }

  int failures = 0;
  for (auto call : {Call::Dispatch, Call::CachedDispatch, Call::Combine}) {
    for (bool delayed : {false, true}) {
      // An old head release for channel 5 arrives on proxy 3. Delay that
      // proxy until it next runs after the first inter-node barrier.
      constexpr int channel = 5;
      constexpr int owner = (channel + kChannels) % kNumProxyThs;
      auto& head = state->counters[channel * kRanks + 1];
      head = delayed ? 0 : 12;
      bool pending = delayed;
      int barriers = 0;
      if (call == Call::Dispatch) {
        for (int& n : state->received) n = -1;
        uccl::internode::notify_dispatch(
            state->zeros, state->received, kRanks, state->zeros,
            state->received + 1, state->zeros, state->received + 2, kRanks,
            nullptr, 0, 0, kChannels, 1, 0, 0, 1, state->rdma_prefix,
            state->rdma_sum, state->rank_prefix, state->rank_sum, rdma.get(),
            kCapacity, state->buffers, kCapacity, state->signal_ptrs, 0,
            nullptr, bytes, bytes, false, state->queues, kQueues,
            state->counters);
      } else {
        uccl::internode::cached_notify(
            1, 0, 0, 0, kRanks, kChannels, 0, nullptr, state->rdma_prefix,
            state->rdma_sum, nullptr, rdma.get(), kCapacity, state->buffers,
            kCapacity, state->signal_ptrs, 0, nullptr, bytes, bytes,
            call == Call::CachedDispatch, false, state->queues, kQueues,
            state->counters);
      }
      auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(10);
      while (cudaStreamQuery(nullptr) == cudaErrorNotReady) {
        for (int i = 0; i < kNumProxyThs; ++i) {
          auto trigger = fifos[i].poll();
          if (!trigger.fst) continue;
          auto cmd = get_base_cmd(d2hq::decode_from_trigger(trigger).cmd_type);
          if (cmd == CmdType::BARRIER) ++barriers;
          if (pending && barriers && i == owner) {
            head += 12;
            pending = false;
          }
          // The simulated peer has no tokens, so the zeroed count buffer
          // already contains its reply.
          fifos[i].pop();
        }
        if (std::chrono::steady_clock::now() > deadline) {
          std::fprintf(stderr, "Timed out waiting for notify\n");
          std::abort();
        }
      }
      CUDA_CHECK(cudaDeviceSynchronize());
      if (pending) head += 12;
      if (head != 0) {
        std::fprintf(stderr, "call=%d delayed=%d stale head=%llu\n",
                     static_cast<int>(call), delayed, (unsigned long long)head);
        ++failures;
      }
    }
  }
  return failures != 0;
}
