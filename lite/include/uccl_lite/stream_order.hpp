#pragma once
#include <cuda_runtime.h>

namespace uccl_lite {
// A CUDA stream handle may be recycled while its destroyed stream still has
// queued work. CUDA 12+ stream IDs are unique for the life of the program.
// The owner supplies its completion event and commits only after recording it.
// Calls remain host-serialized; this helper owns no CUDA resource.
class StreamOrder {
#if CUDART_VERSION >= 12000
  unsigned long long last_ = 0, pending_ = 0;
#endif

 public:
  cudaError_t wait(cudaStream_t stream, cudaEvent_t completion, bool recorded) {
#if CUDART_VERSION >= 12000
    auto status = cudaStreamGetId(stream, &pending_);
    if (status != cudaSuccess) return status;
    if (recorded && pending_ == last_) return cudaSuccess;
#endif
    return recorded ? cudaStreamWaitEvent(stream, completion, 0) : cudaSuccess;
  }
  void commit() {
#if CUDART_VERSION >= 12000
    last_ = pending_;
#endif
  }
};
}  // namespace uccl_lite
