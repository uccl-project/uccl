// Device-side example for NVIDIA-DOCA/gpunetio d30aa937 (BSD-3-Clause).
// Host setup: allocate/register payload, counter, and atomic-result memory;
// connect an RC QP and obtain its GPU handle with doca_gpu_verbs_get_qp_dev().
// Fill the addr.key members on the host with htobe32(mr->lkey/rkey).
// Launch each kernel with <<<1, 1>>> on its respective GPU.
#include <cuda_runtime.h>
#include <doca_gpunetio_dev_verbs_onesided.cuh>

__global__ void send_value(doca_gpu_dev_verbs_qp* qp,
                           doca_gpu_dev_verbs_addr local_payload,
                           doca_gpu_dev_verbs_addr remote_payload,
                           doca_gpu_dev_verbs_addr remote_counter,
                           doca_gpu_dev_verbs_addr atomic_result) {
    if (blockIdx.x || threadIdx.x) return;
    *reinterpret_cast<uint64_t*>(local_payload.addr) = 123;
    __threadfence_system();
    doca_gpu_dev_verbs_put_signal<
        DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD,
        DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE,
        DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB>(
        qp, remote_payload, local_payload, sizeof(uint64_t),
        remote_counter, atomic_result, uint64_t{1});
    doca_gpu_dev_verbs_wait<
        DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(qp);
}

__global__ void receive_value(const uint64_t* payload, const uint64_t* counter,
                              uint64_t target, uint64_t* observed, int* timed_out) {
    if (blockIdx.x || threadIdx.x) return;
    uint64_t start = doca_gpu_dev_verbs_query_globaltimer();
    while (DOCA_GPUNETIO_VOLATILE(*counter) < target) {
        if (doca_gpu_dev_verbs_query_globaltimer() - start > 10000000000ULL) {
            *timed_out = 1;
            return;
        }
    }
    doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
    *observed = *payload;
}
