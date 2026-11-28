---
slug: gpu-communication/ibgda
title: "IBGDA"
author: "Yang Zhou and the UCCL community"
description: ""
part: 1
order: 3
---

## Introduction

IBGDA stands for InfiniBand GPUDirect Async, a ground-breaking technique by Mellanox/NVIDIA that allows a GPU thread to directly operate the RDMA NICs to do read/write/signal over GPU memory and bypass the host CPU even in the control path.
It was originally integrated into the NVSHMEM product to build a global shared memory programming abstraction for GPU programming, but later (Feb 2025) got used in the famous DeepEP library by DeepSeek for efficient expert communication.
Since then, IBGDA, as well as the GPU-initiated communication enabled by it, has been going viral because of its great flexibility and high performance in handling irregular non-collective workloads.

For example, in EP, only after the GPU kernel finishes the router computation will you know which token gets dispatched to which set of GPU ranks. This routing information is dynamic and resides in GPU memory, while NCCL requires static on-host input; with IBGDA, you can just let the GPU kernel RDMA write the tokens based on the dynamic on-GPU routing information.
This chapter will cover IBGDA's mechanism, then talk about a variant of IBGDA through a host proxy thread, measure their performance, and briefly talk about EFAGDA from AWS.

## IBGDA mechanism

In the [RDMA chapter](/distml/gpu-communication/rdma/), the CPU prepares a WQE, rings the NIC doorbell, and polls the CQ. IBGDA moves these operations into the GPU kernel. Let's use NVIDIA's open-source [GPUNetIO](https://github.com/NVIDIA-DOCA/gpunetio) implementation to see how. The CPU still opens the NIC, allocates a PD, registers memory, creates the QP and CQ, and exchanges connection information with the peer. What changes is where the queues live and who can access them. GPUNetIO can place the WQ and CQ in GPU memory, register those allocations with the NIC, and map the NIC's UAR (User Access Region), which contains its doorbell registers, into the GPU address space. The kernel gets a `doca_gpu_dev_verbs_qp` handle containing the pointers and queue state. It can then write WQEs, publish them with the required fences, ring the mapped doorbell, and inspect CQEs without asking the CPU to make progress. The GPU is operating a hardware queue; it is not calling the host's `ibv_post_send`. [^setup]

What can we do with this handle? The open-source GPUNetIO library provides one-sided `put`, `get`, atomic operations, and combinations such as `put_signal`. It also exposes lower-level functions for preparing WQEs, submitting doorbells, and polling completions. Suppose we want to repeat our earlier example: write 123 into the peer's GPU memory, then increment its counter. `doca_gpu_dev_verbs_put_signal` builds the RDMA write and the atomic on the same RC QP. In the following kernel, `local_payload`, `remote_payload`, `remote_counter`, and `atomic_result` each contain an address and a registered memory key. The counter and atomic-result buffer are eight-byte aligned, and the receiver initializes its counter to zero before the peers start. GPUNetIO's device address objects take keys in big-endian format, so the host constructs them with `htobe32(mr->lkey)` or `htobe32(mr->rkey)`. [^put]

```cpp
// Sender: launch with one GPU thread.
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
```

Here `atomic_result` is a registered local buffer for the old counter value returned by `fetch-add`. The sender's `wait` tells us that its outstanding operations have completed. On the receiving GPU, a running kernel can wait for the counter and then acquire the data:

```cpp
// Receiver: counter and payload are in this GPU's memory.
while (DOCA_GPUNETIO_VOLATILE(*counter) < 1) {}
doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
uint64_t value = *payload;  // 123
```

The volatile polling prevents the compiler from reusing an old counter value. The acquire is still necessary before consuming the payload. This follows GPUNetIO's own put-with-signal example and relies on the ordered ConnectX RC path; an ordinary flag load alone is not a general GPU-memory visibility protocol. The [CUDA example](/distml/01-gpu-communication/03-ibgda/write-then-atomic.cu) includes both kernels and a receiver timeout. Its QP setup follows NVIDIA's [complete two-process example](https://github.com/NVIDIA-DOCA/gpunetio/tree/d30aa937093e702c0942b1733a867d5b8d47b697/examples/gpunetio_verbs_put_signal_lat). For repeated transfers, we also need a consumption acknowledgment before overwriting data the receiver is still using, just as in the NVLink chapter.

Of course, a real kernel has many more than one GPU thread. We usually cannot give every thread its own QP, so GPUNetIO lets threads share one. **Exclusive** mode assumes a single owner, **CTA** mode permits sharing within a CUDA block, and **GPU** mode permits sharing across blocks. These are resource-sharing scopes; thread-versus-warp execution scope is a separate choice. The shared path reserves WQE slots with atomics, publishes a contiguous ready range, and coordinates doorbell updates. A thread can skip a redundant doorbell if another thread has already submitted a later ready index. Explicit `SKIP_DB_RINGING` can also defer submission for batching, but some later submission must cover those WQEs before anyone waits for them. A hole in the ready range cannot be skipped. More sharing saves QPs but adds contention and fences, so splitting work over several QPs or assigning one QP per CTA can help. ConnectX-8's option to skip the doorbell **record** update is a different optimization from skipping a doorbell ring. [^sharing]

## Proxy-based IBGDA

We can keep the GPU initiating communication while letting the CPU operate the NIC. The GPU writes a small command into a GPU-to-CPU FIFO in mapped host memory. A CPU proxy polls the FIFO, decodes the peer, buffer offsets, and length, then posts the corresponding RDMA operation. The payload still moves directly between GPU memories through GPUDirect RDMA. Only the command goes through the CPU. Strictly speaking, this is proxy-based GPU-initiated communication rather than a GPU directly driving the NIC. It also differs from GPUNetIO's CPU-assisted doorbell mode, in which the GPU still builds WQEs and the CPU only rings doorbells. [^setup]

How expensive is that FIFO? First, let's distinguish the formats. NCCL 2.31.2's GIN proxy descriptor is **128 bytes**. An NVSHMEM IBRC nonblocking put uses a **32-byte** proxy request made of four tagged eight-byte entries. UCCL-EP uses a **16-byte** FIFO command based on MSCCL++. The sizes are version-specific: NCCL's current development branch also has a short descriptor and cached credits. Descriptor size alone therefore cannot tell us which implementation will be faster. [^ncclfifo] [^ibrcfifo] [^msccfifo]

The useful trick in UCCL-EP's FIFO is to keep the producer index and a cached copy of the consumer index on the GPU. Multiple GPU producers claim slots with an atomic increment, but they only need to reload the host's consumer index when cached credits run out. The CPU consumes commands in order and releases slots for reuse. In the version we measured, a lap-parity bit distinguishes a new command from the previous use of the same slot. Lock-free does not mean contention-free: a shared producer index can still be expensive. [^msccfifo] UCCL-EP spreads this work across several FIFO channels and CPU proxy threads, as illustrated below. The data path stays separate from these commands. [^ucclcode]

<a href="/distml/01-gpu-communication/03-ibgda/proxy.png" aria-label="Open the CPU proxy diagram at full resolution">
  <img class="course-diagram" src="/distml/01-gpu-communication/03-ibgda/proxy.png" width="3520" height="1376" loading="lazy" decoding="async" alt="GPU warps enqueue 16-byte commands in FIFO channels. CPU proxies consume the commands and post RDMA. A separate data path transfers GPU buffers through the local and remote NICs." />
</a>

The diagram follows the CPU–GPU channel design in Figure 6 of the UCCL-EP paper. Credits describe reusable FIFO slots; whether releasing a slot also means its RDMA operation has completed depends on the proxy protocol. Our network benchmark below releases credits after completion, while the following FIFO-only test releases them after consuming the command. [^uccl]

We measured the queues on `gh200_0` with **32 SMs and 32 producer warps per SM**, for **1,024 warps** in total. Only lane 0 of each warp posts, with 65,536 commands per warp. We use this many producers to put pressure on the CPU proxies and measure how the queues scale with more consumers. Each row is the median of three timed launches after a warmup in the same process, reusing the queues and CPU threads. The benchmark checks that the 32 CTAs occupy 32 distinct SMs, pins the CPU threads, and validates every producer's sequence numbers. The NCCL and UCCL-EP rows use upstream device posting code in a common harness; the KIWI rows use our CUDA adaptation of its SPSC design. These tests exercise the queue designs, not the full communication libraries. **These rates count FIFO commands consumed by the CPU. They do not measure RDMA writes completed across the network.**

| Queue | Command size | CPU threads | Throughput (Mops/s) |
| --- | ---: | ---: | ---: |
| NCCL GIN | 128 B | 1 | 11.52 |
| KIWI | 16 B | 1 | 17.70 |
| KIWI | 16 B | 2 | 42.65 |
| KIWI | 16 B | 4 | 78.27 |
| UCCL-EP | 16 B | 1 | 50.77 |
| UCCL-EP | 16 B | 2 | 180.18 |
| UCCL-EP | 16 B | 4 | 231.91 |

With 1,024 producer warps, increasing from one to four CPU proxies raises UCCL-EP's rate from **50.77 to 231.91 Mops/s** and KIWI's rate from **17.70 to 78.27 Mops/s**. Each additional UCCL-EP consumer also gets its own FIFO, while KIWI keeps one FIFO per producer warp. The comparison therefore includes queue sharding and polling costs as well as CPU parallelism. A [control with the same 1,024 warps spread over 64 SMs](/distml/01-gpu-communication/03-ibgda/experiments.md#fifo-bottleneck-control) does not give a consistent throughput increase. This setup exposes host-proxy scaling, but the measurement still includes GPU publication and credit traffic.

The [CSV](/distml/01-gpu-communication/03-ibgda/fifo.csv) and [benchmark](/distml/01-gpu-communication/03-ibgda/fifo-bench.cu) include the per-run results. All queues have 1,024 slots. NCCL's consumer index is in mapped host memory. A high FIFO rate does not mean that a proxy can issue RDMA at that rate: the actual proxy also decodes transport state, posts verbs, and progresses the NIC. The common harness does not execute those operations.

Is the proxy still useful when direct IBGDA is available? I think so. A CPU proxy can pace outstanding requests, react to completions, and enforce delivery ordering on NICs with different semantics. For example, UCCL-EP uses write-with-immediate notifications and sequence tracking to delay a completion signal until the required writes have arrived. Its implementation also exposes limits on inflight requests and bytes. This gives us a place to implement congestion control, though a proxy alone does not make congestion disappear. It also lets the GPU-facing interface stay the same across NVIDIA, AMD, and EFA networking backends. [^uccl] [^ucclcode]

KIWI makes another useful observation: preparing descriptors and ringing doorbells involve dependent scalar operations, which a CPU core can execute efficiently. Its default design gives each GPU wave its own SPSC queue, so the producer can keep its indices in registers and avoid a shared atomic reservation. Each eight-byte word carries four data bytes and four validity bytes, similar to LL8 in the NVLink chapter. The CPU checks the tags before using the command. A small number of proxy threads can poll many such queues and invoke host communication functions. This reduces GPU control work, but the total cost still depends on queue polling, the number of active producers, and the host transport. KIWI's published network results use AMD GPUs; our GH200 experiment below evaluates a CUDA implementation of this queue idea. [^kiwi] [^kiwisource]

## Practical performance numbers

Let's now put the network back in. We used one GH200 on each machine, a 400 Gb/s ConnectX-7 InfiniBand link, MTU 4096, CUDA 13.2, and GPU buffers at both ends. The direct path uses GPUNetIO's GPU doorbell mode. The KIWI proxy IBGDA path gives each producer warp a private SPSC queue, and the UCCL-EP proxy IBGDA path uses shared FIFOs. Both proxy paths use the same host `libibverbs` posting and completion code. These small benchmarks isolate the designs; they do not run the full UCCL-EP or KIWI communication libraries. GH200's Grace CPU accesses the GPU over coherent NVLink-C2C, so its GPU–CPU control path is different from an ordinary x86 server with PCIe GPUs.

**Single-message bandwidth:** One GPU thread repeatedly writes a message and waits for completion before issuing the next one. Each proxy uses one CPU thread and one RC QP. The x-axis is therefore both the message size and the number of payload bytes in flight. Each size gets a warmup followed by three measured runs, and the receiver checks every byte after completion.

<a href="/distml/01-gpu-communication/03-ibgda/bandwidth.png" aria-label="Open the bandwidth figure at full resolution">
  <img class="course-diagram" src="/distml/01-gpu-communication/03-ibgda/bandwidth.png" width="3200" height="1472" loading="lazy" decoding="async" alt="Measured GPU-to-GPU bandwidth versus message size with one outstanding write, comparing direct IBGDA and two CPU proxy designs." />
</a>

At 4 KiB, direct IBGDA delivers **4.31 Gb/s**, the UCCL-EP proxy IBGDA delivers **5.35 Gb/s**, and the KIWI proxy IBGDA delivers **6.72 Gb/s**. With only one write in flight, the time to issue and complete each operation matters a lot. As the message grows, these control costs become smaller relative to the transfer time. At 16 MiB, the three paths reach **382.27**, **383.68**, and **384.58 Gb/s**, respectively, close to the link's 400 Gb/s rate.

**Small-message issuing rate:** We then sent eight-byte writes while increasing the number of producer warps. Only lane 0 of each warp posts, and we pack up to eight warps into each CTA for every path. We measure three direct IBGDA configurations:

* **GPU mode:** All producer warps share one QP, using GPUNetIO's GPU-sharing scope.
* **CTA mode:** Warps in the same CTA share one QP, using CTA-sharing scope. With 256 warps, there are 32 CTAs and 32 QPs.
* **Warp mode:** Each warp has a dedicated QP. Since only lane 0 posts, it uses exclusive ownership; this is not GPUNetIO's cooperative warp execution scope. With 256 warps, there are 256 QPs.

Each proxy design uses four pinned CPU threads and one QP per thread. The proxies can chain up to 32 writes per `ibv_post_send`, signal the last write of each batch, and keep up to 256 writes outstanding per QP. All three direct paths use the same GPUNetIO write primitive and GPU doorbell mode. The curves compare these QP assignments and sharing scopes; the number of QPs is intentionally different.

<a href="/distml/01-gpu-communication/03-ibgda/message-rate.png" aria-label="Open the message-rate figure at full resolution">
  <img class="course-diagram" src="/distml/01-gpu-communication/03-ibgda/message-rate.png" width="3200" height="1472" loading="lazy" decoding="async" alt="Completed eight-byte RDMA writes per second versus producer warps, comparing GPU-wide, CTA-shared, and dedicated-warp QPs with two four-thread CPU proxy designs. Every path uses up to eight warps per CTA and one posting lane per warp." />
</a>

At 256 warps, GPU mode completes **1.08 million writes/s**, CTA mode completes **20.22 million**, and warp mode completes **2.94 million**. KIWI proxy IBGDA and UCCL-EP proxy IBGDA reach **7.56 million** and **12.71 million writes/s**, respectively. Giving each CTA its own QP makes a large difference: this direct path is faster than either proxy in the test. Giving every warp its own QP does not improve it further. QP sharing changes contention, submission, and doorbell costs, so the number of QPs alone does not predict performance. These are results for the stated GPUNetIO primitives and launch shape; they do not establish the maximum performance of each design.

Both figures show medians with the range of three runs shaded. The [measurements](/distml/01-gpu-communication/03-ibgda/network.csv), [CUDA benchmark](/distml/01-gpu-communication/03-ibgda/network-kernel.cu), and [experiment notes](/distml/01-gpu-communication/03-ibgda/experiments.md) record the exact configurations. Timings include draining the writes to completion. Initialization and connection setup are excluded.

## EFAGDA

As we mentioned above, driving the NIC from a GPU requires both the GPU-side memory operations and the NIC's queue format to work together. AWS EFA therefore has its own implementation, called EFA-GDA. The AWS OFI NCCL plugin exposes it through NCCL GIN, with `NCCL_GIN_TYPE=5` selecting the EFA-GDA backend. The CPU sets up the resources, then the GPU can post EFA requests directly. This requires supported EFA hardware, drivers, and the `efa-direct` provider; enabling GPUDirect RDMA alone is not enough. AWS's [getting-started guide](https://github.com/aws/aws-ofi-nccl/blob/master/doc/gin-getting-started.md) lists the supported configurations. [^efaguide]

At the application level, we still use NCCL's device communication interface: registered memory windows, `put`, local completion counters, and remote signals. Underneath, [`nccl_ofi_gin_gdaki.cpp`](https://github.com/aws/aws-ofi-nccl/blob/5313515727264a1a1019a52b5e915222100ebd19/src/rdma/gin/nccl_ofi_gin_gdaki.cpp) implements plugin setup, and [`nccl_ofi_gin_gdaki_resources.cpp`](https://github.com/aws/aws-ofi-nccl/blob/5313515727264a1a1019a52b5e915222100ebd19/src/rdma/gin/nccl_ofi_gin_gdaki_resources.cpp) obtains and maps the EFA queues and doorbells through libfabric's `FI_EFA_GDA_OPS`. The actual GPU posting code is in NCCL's [`gin_efa_gda.h`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/nccl_device/gin/efa_gda/gin_efa_gda.h), backed by Amazon's `efa-dp-direct` library. Those are useful starting points if you want to inspect the WQE construction and GPU MMIO stores. [^efaimpl]

The most important difference is ordering. EFA's SRD transport does not provide the same between-write ordering as the RC path above, so we cannot assume that a separate signal write arrives after earlier payload writes. EFA-GDA instead uses NIC hardware completion counters. A signaled payload write targets an endpoint whose `FI_REMOTE_WRITE` counter advances when that write completes; the local `FI_WRITE` counter tracks local completions. A standalone signal can be implemented with a zero-byte write. This is not a native RDMA `fetch-add` on an arbitrary GPU address. The backend supports indexed signals but reports no support for strong signals or virtual-address signals. In particular, observing an unrelated signal does not flush all earlier puts. To notify a peer that a group of unsignaled writes is done, we must explicitly complete the required writes before issuing the final notification, using the GIN completion/flush contract. Reusing the same QP is not a substitute for that ordering. [^efaorder]

## Remark

IBGDA is a fascinating technique. But to use it stably and across heterogeneous devices, I believe proxy-based IBGDA is the right choice.
Another interesting direction is to explore if ASIC-based accelerators like Google TPU and AWS Trainium can achieve a similar technique to speed up EP communication.
However, I think the key issue is that the TPU and Trainium software ecosystems are too closed; for example, as far as I know, the Trainium collective communication lib is still closed-source to date; this will heavily discourage open-source developers from improving their software ecosystems.

## References

[^setup]: NVIDIA, [GPUNetIO open-source architecture and control/data paths](https://github.com/NVIDIA-DOCA/gpunetio/blob/d30aa937093e702c0942b1733a867d5b8d47b697/README.md), and [GPUNetIO architecture and design](https://networking-docs.nvidia.com/doca/archive/3-6-0/gpunetio-architecture-and-design).
[^put]: NVIDIA, [GPUNetIO one-sided device functions](https://github.com/NVIDIA-DOCA/gpunetio/blob/d30aa937093e702c0942b1733a867d5b8d47b697/include/device/doca_gpunetio_dev_verbs_onesided.cuh) and [put-with-signal kernel](https://github.com/NVIDIA-DOCA/gpunetio/blob/d30aa937093e702c0942b1733a867d5b8d47b697/examples/gpunetio_verbs_put_signal_lat/gpunetio_verbs_put_signal_lat_kernel.cu).
[^sharing]: NVIDIA, [QP reservation, publication, and doorbell submission](https://github.com/NVIDIA-DOCA/gpunetio/blob/d30aa937093e702c0942b1733a867d5b8d47b697/include/device/doca_gpunetio_dev_verbs_qp.cuh), and [GPUNetIO API reference](https://networking-docs.nvidia.com/doca/archive/3-6-0/gpunetio-api-reference).
[^ncclfifo]: NVIDIA, NCCL 2.31.2, [GIN proxy descriptor layout](https://github.com/NVIDIA/nccl/blob/7b83616df3ae082a1f32bb74c27458bfe8153a13/src/include/nccl_device/gin/proxy/gin_proxy_device_host_common.h) and [device posting path](https://github.com/NVIDIA/nccl/blob/7b83616df3ae082a1f32bb74c27458bfe8153a13/src/include/nccl_device/gin/proxy/gin_proxy.h). See also the [newer short-descriptor path](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/nccl_device/gin/proxy/gin_proxy.h).
[^ibrcfifo]: NVIDIA, NVSHMEM `cffd2a5`, [proxy `transfer_dma` request publication](https://github.com/NVIDIA/nvshmem/blob/cffd2a5/src/include/non_abi/device/pt-to-pt/proxy_device.cuh) and [host proxy progress](https://github.com/NVIDIA/nvshmem/blob/cffd2a5/src/host/proxy/proxy.cpp).
[^msccfifo]: Microsoft, MSCCL++ `215f073f`, [FIFO device implementation](https://github.com/microsoft/mscclpp/blob/215f073f755b454047a6cd550c8a13e013447895/include/mscclpp/fifo_device.hpp) and [host FIFO implementation](https://github.com/microsoft/mscclpp/blob/215f073f755b454047a6cd550c8a13e013447895/src/core/fifo.cc).
[^uccl]: *UCCL-EP: Portable Expert-Parallel Communication*, §§3.1–3.3 and §6, [arXiv:2512.19849](https://arxiv.org/pdf/2512.19849).
[^ucclcode]: UCCL, [EP implementation and inflight controls](https://github.com/uccl-project/uccl/tree/004d4ce32c03dc1f56b4e803a8fbfb623dc3a0ce/ep).
[^kiwi]: Jiakun Yan et al., *A Fast, Programmable GPU-to-CPU Invocation Layer for GPU-Initiated Communication*, §§III–IV and VI, [arXiv:2611.23848](https://arxiv.org/pdf/2611.23848).
[^kiwisource]: AMD Research, [KIWI source](https://github.com/AMDResearch/kiwi/tree/2b54dea2827612d758180fe63ce97e207bd07a99) and [queue-baseline methodology](https://github.com/AMDResearch/kiwi/blob/2b54dea2827612d758180fe63ce97e207bd07a99/benchmarks/queue_baselines/README.md).
[^efaguide]: AWS, [AWS OFI NCCL GIN getting started](https://github.com/aws/aws-ofi-nccl/blob/5313515727264a1a1019a52b5e915222100ebd19/doc/gin-getting-started.md).
[^efaimpl]: AWS, [GDAKI context resources](https://github.com/aws/aws-ofi-nccl/blob/5313515727264a1a1019a52b5e915222100ebd19/src/rdma/gin/nccl_ofi_gin_gdaki_resources.cpp), and Amazon, [EFA direct CUDA data path](https://github.com/amzn/efa-dp-direct/tree/5b50aab8fa0c81957cfe85461adc2e1201c8016f/CUDA).
[^efaorder]: NVIDIA/AWS, [NCCL EFA-GDA Put, Flush, and signal capabilities](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/nccl_device/gin/efa_gda/gin_efa_gda.h) and [plugin signal capabilities](https://github.com/aws/aws-ofi-nccl/blob/5313515727264a1a1019a52b5e915222100ebd19/src/rdma/gin/nccl_ofi_gin_gdaki.cpp).
