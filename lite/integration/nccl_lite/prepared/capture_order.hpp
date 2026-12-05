#pragma once
#include <algorithm>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <vector>
#include <cuda_runtime.h>

namespace uccl_lite::integration {
// CUDA user-object destructors may not call CUDA. Queue their resource leases
// for destruction on a later application-thread ABI entry instead.
struct CapturedResources {
  std::shared_ptr<void> owner;
  std::shared_ptr<std::atomic<bool>> expired;
  CapturedResources* next = nullptr;
  int device = 0;
  cudaEvent_t completion = nullptr;
};
struct CaptureResourcePool {
  std::mutex mutex;
  std::set<CapturedResources*> live;
};
inline CaptureResourcePool& captureResourcePool() {
  static auto* pool = new CaptureResourcePool;
  return *pool;
}
inline std::atomic<CapturedResources*>& retiredCaptures() {
  static auto* queue = new std::atomic<CapturedResources*>{nullptr};
  return *queue;
}
inline void CUDART_CB retireCapturedResources(void* ptr) {
  auto* node = static_cast<CapturedResources*>(ptr);
  node->expired->store(true, std::memory_order_release);
  auto& queue = retiredCaptures();
  node->next = queue.load(std::memory_order_relaxed);
  while (!queue.compare_exchange_weak(
      node->next, node, std::memory_order_release, std::memory_order_relaxed)) {
  }
}
// These leases are already retired by CUDA and belong to graphs whose final
// reference is gone. Freeing them is independent of any capture on this thread;
// temporarily relax the guard against unrelated synchronous CUDA allocation
// APIs.
class CaptureCleanupScope {
  cudaStreamCaptureMode previous_ = cudaStreamCaptureModeRelaxed;
  bool changed_ = false;

 public:
  CaptureCleanupScope() {
    changed_ = cudaThreadExchangeStreamCaptureMode(&previous_) == cudaSuccess;
  }
  ~CaptureCleanupScope() {
    if (changed_) cudaThreadExchangeStreamCaptureMode(&previous_);
  }
};
inline void releaseCapturedResources() {
  auto* node = retiredCaptures().exchange(nullptr, std::memory_order_acquire);
  if (!node) return;
  CaptureCleanupScope scope;
  while (node) {
    auto* next = node->next;
    {
      auto& pool = captureResourcePool();
      std::lock_guard<std::mutex> lock(pool.mutex);
      pool.live.erase(node);
    }
    delete node;
    node = next;
  }
}

// The process may exit with live CUDA graphs or deferred callbacks after a
// communicator was destroyed. Drain their last submitted work before MSCCL++
// static destructors, then drop GPU leases. Callback nodes stay valid for CUDA.
inline void releaseCapturedResourcesAtExit() {
  CaptureCleanupScope scope;
  releaseCapturedResources();
  auto& pool = captureResourcePool();
  std::lock_guard<std::mutex> lock(pool.mutex);
  int previous = -1;
  cudaGetDevice(&previous);
  for (auto* lease : pool.live) {
    if (!lease->owner) continue;
    cudaSetDevice(lease->device);
    cudaEventSynchronize(lease->completion);
    lease->owner.reset();
  }
  if (previous >= 0) cudaSetDevice(previous);
}

// Host-serialized ordering of one communicator across arbitrary caller streams
// and externally launched graphs. A graph has one root external wait and one
// completion publication leaf. Collective work is ordered by graph edges;
// extending the private leaf avoids a device event operation per collective.
// Publication happens on each replay, including launches on another stream.
class CaptureOrder {
  static void check(cudaError_t status) {
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
  }
  struct Info {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    unsigned long long id = 0;
    cudaGraph_t graph = nullptr;
    std::vector<cudaGraphNode_t> dependencies;
#if CUDART_VERSION >= 12030
    std::vector<cudaGraphEdgeData> edges;
#endif
  };
  static Info info(cudaStream_t stream) {
    Info i;
    cudaGraphNode_t const* nodes = nullptr;
    size_t count = 0;
#if CUDART_VERSION >= 12030
    cudaGraphEdgeData const* edges = nullptr;
#if CUDART_VERSION >= 13000
    check(cudaStreamGetCaptureInfo(stream, &i.status, &i.id, &i.graph, &nodes,
                                   &edges, &count));
#else
    check(cudaStreamGetCaptureInfo_v3(stream, &i.status, &i.id, &i.graph,
                                      &nodes, &edges, &count));
#endif
    i.edges.resize(count);
    if (edges && count) std::copy(edges, edges + count, i.edges.begin());
#else
    check(cudaStreamGetCaptureInfo_v2(stream, &i.status, &i.id, &i.graph,
                                      &nodes, &count));
#endif
    if (count) i.dependencies.assign(nodes, nodes + count);
    if (i.status == cudaStreamCaptureStatusInvalidated)
      throw std::invalid_argument("invalidated collective capture");
    return i;
  }
  static void depend(cudaStream_t stream, cudaGraphNode_t node,
                     unsigned flags) {
#if CUDART_VERSION >= 13000
    check(
        cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1, flags));
#else
    check(cudaStreamUpdateCaptureDependencies(stream, &node, 1, flags));
#endif
  }
  struct Capture {
    std::vector<cudaGraphNode_t> tail, published;
    cudaGraphNode_t publication = nullptr;
    std::shared_ptr<std::atomic<bool>> expired;
  };
  std::map<unsigned long long, Capture> captures_;

 public:
  void before(cudaStream_t stream, cudaEvent_t completion, bool recorded,
              std::shared_ptr<void> resources) {
    auto i = info(stream);
    if (i.status == cudaStreamCaptureStatusNone) {
      if (recorded) check(cudaStreamWaitEvent(stream, completion, 0));
      return;
    }
    for (auto it = captures_.begin(); it != captures_.end();) {
      if (it->second.expired->load(std::memory_order_acquire))
        it = captures_.erase(it);
      else
        ++it;
    }
    auto found = captures_.find(i.id);
    if (found == captures_.end()) {
      Capture capture;
      capture.expired = std::make_shared<std::atomic<bool>>(false);
      auto* lease =
          new CapturedResources{std::move(resources), capture.expired};
      lease->completion = completion;
      auto status = cudaGetDevice(&lease->device);
      if (status != cudaSuccess) {
        delete lease;
        check(status);
      }
      cudaUserObject_t object;
      status = cudaUserObjectCreate(&object, lease, retireCapturedResources, 1,
                                    cudaUserObjectNoDestructorSync);
      if (status != cudaSuccess) {
        delete lease;
        check(status);
      }
      {
        auto& pool = captureResourcePool();
        std::lock_guard<std::mutex> lock(pool.mutex);
        pool.live.insert(lease);
      }
      status = cudaGraphRetainUserObject(i.graph, object, 1,
                                         cudaGraphUserObjectMove);
      if (status != cudaSuccess) {
        cudaUserObjectRelease(object);
        check(status);
      }
      // The wait must be a graph root: unrelated user work preceding the first
      // collective must not delay acquisition of the previous launch's event.
      cudaGraphNode_t wait;
      check(cudaGraphAddEventWaitNode(&wait, i.graph, nullptr, 0, completion));
      capture.tail.push_back(wait);
      found = captures_.emplace(i.id, std::move(capture)).first;
    }
    for (auto tail : found->second.tail)
      if (std::find(i.dependencies.begin(), i.dependencies.end(), tail) ==
          i.dependencies.end())
        depend(stream, tail, cudaStreamAddCaptureDependencies);
  }
  void after(cudaStream_t stream, cudaEvent_t completion) {
    auto i = info(stream);
    if (i.status == cudaStreamCaptureStatusNone) {
      check(cudaEventRecord(completion, stream));
      return;
    }
    auto found = captures_.find(i.id);
    if (found == captures_.end())
      throw std::logic_error(
          "collective capture completion without acquisition");
    auto& capture = found->second;
    size_t users = 0;
    if (capture.publication) {
#if CUDART_VERSION >= 13000
      check(cudaGraphNodeGetDependentNodes(capture.publication, nullptr,
                                           nullptr, &users));
#elif CUDART_VERSION >= 12030
      check(cudaGraphNodeGetDependentNodes_v2(capture.publication, nullptr,
                                              nullptr, &users));
#else
      check(
          cudaGraphNodeGetDependentNodes(capture.publication, nullptr, &users));
#endif
    }
    bool privateLeaf = capture.publication && !users &&
                       std::find(i.dependencies.begin(), i.dependencies.end(),
                                 capture.publication) == i.dependencies.end();
    if (privateLeaf) {
      std::vector<cudaGraphNode_t> targets(capture.published.size(),
                                           capture.publication);
#if CUDART_VERSION >= 13000
      check(cudaGraphRemoveDependencies(i.graph, capture.published.data(),
                                        targets.data(), nullptr,
                                        targets.size()));
#elif CUDART_VERSION >= 12030
      check(cudaGraphRemoveDependencies_v2(i.graph, capture.published.data(),
                                           targets.data(), nullptr,
                                           targets.size()));
#else
      check(cudaGraphRemoveDependencies(i.graph, capture.published.data(),
                                        targets.data(), targets.size()));
#endif
    } else {
      // If user graph construction attached a consumer to our publication,
      // retain that node's meaning and start a new completion leaf instead.
      check(cudaGraphAddEventRecordNode(&capture.publication, i.graph, nullptr,
                                        0, completion));
    }
    std::vector<cudaGraphNode_t> destinations(i.dependencies.size(),
                                              capture.publication);
#if CUDART_VERSION >= 13000
    check(cudaGraphAddDependencies(i.graph, i.dependencies.data(),
                                   destinations.data(), nullptr,
                                   i.dependencies.size()));
#elif CUDART_VERSION >= 12030
    check(cudaGraphAddDependencies_v2(i.graph, i.dependencies.data(),
                                      destinations.data(), nullptr,
                                      i.dependencies.size()));
#else
    check(cudaGraphAddDependencies(i.graph, i.dependencies.data(),
                                   destinations.data(), i.dependencies.size()));
#endif
    // The publication is deliberately not a user-stream dependency. The next
    // collective instead waits on this work frontier, which also dominates all
    // previous communicator work. Publishing always waits for full completion,
    // even if the caller uses programmatic edges elsewhere in its graph.
    capture.tail = i.dependencies;
    capture.published = std::move(i.dependencies);
  }
};
}  // namespace uccl_lite::integration
