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

IBGDA moves RDMA posting and completion handling from the CPU into the GPU kernel. Once the kernel knows the destination and data, it can issue communication without handing the request to a CPU thread. Let's compare NVIDIA's open-source [GPUNetIO](https://github.com/NVIDIA-DOCA/gpunetio) with the CPU-driven path in the [RDMA chapter](/distml/gpu-communication/rdma/). [^setup]

The CPU still sets up the resources, but it makes the queues and doorbell accessible to the GPU:

* **Connection setup:** The CPU registers memory, creates the QP and CQ, and exchanges connection information with the peer.
* **GPU access:** GPUNetIO can place the WQ and CQ in GPU memory, register them with the NIC, and map the NIC's doorbell registers into the GPU address space.
* **GPU operation:** The kernel gets a `doca_gpu_dev_verbs_qp` handle. It writes WQEs, publishes them with the required fences, rings the doorbell, and checks completions. [^setup]

GPUNetIO's `put_signal` combines a data transfer with a notification to the receiver. A running receiver kernel needs to know when the incoming payload is ready, so let's repeat our RDMA example: write 123 into the peer's GPU memory, then increment its counter on the same RC QP. Each address object below contains a registered address and key, and the receiver starts with its counter at zero. GPUNetIO also provides separate `put`, `get`, and atomic operations. [^put]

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

* `atomic_result` holds the old counter value returned by `fetch-add`.
* `wait` confirms completion of the sender's operations, but not that the receiving kernel has consumed the data.

The receiver must observe the counter and acquire the data before reading the payload. This example relies on the ordered ConnectX RC path:

```cpp
// Receiver: counter and payload are in this GPU's memory.
while (DOCA_GPUNETIO_VOLATILE(*counter) < 1) {}
doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
uint64_t value = *payload;  // 123
```

* **Visibility:** Volatile polling prevents the compiler from reusing an old counter value. It does not replace the acquire fence, which orders the subsequent payload read after observing the signal.
* **Buffer reuse:** Repeated transfers need a consumption acknowledgment before the sender overwrites data the receiver is still using.

NVIDIA's [two-process example](https://github.com/NVIDIA-DOCA/gpunetio/tree/d30aa937093e702c0942b1733a867d5b8d47b697/examples/gpunetio_verbs_put_signal_lat) provides the host connection setup.

Sharing QPs avoids allocating one QP per GPU thread, but it adds contention. The practical question is how widely to share each QP. GPUNetIO provides three sharing modes, separate from whether one thread or a whole warp posts an operation: [^sharing]

* **Exclusive:** One owner uses the QP.
* **CTA:** Threads within a CUDA block share the QP.
* **GPU:** Threads across CUDA blocks share the QP.

Shared QPs need coordination because GPU threads can finish preparing WQEs out of order. GPUNetIO handles two main problems: [^sharing]

* **Slot reservation and publication:** Threads use atomics to claim WQE slots. Since a later slot may become ready first, the library submits only a contiguous ready range to avoid exposing unfinished work.
* **Doorbell updates:** A thread can skip a ring if another has already submitted its WQEs. Batching can defer rings, but pending WQEs must be submitted before waiting for completion.

Using more QPs can reduce the contention and fencing costs of sharing. For example, one QP per CTA lets threads within each block share while reducing contention across blocks. We will compare these choices in the performance section.

## Proxy-based IBGDA

A CPU proxy lets the GPU initiate communication while moving NIC control work to the CPU. The GPU decides what to transfer, and the proxy posts the RDMA operation. There are two separate paths: [^setup]

* **Control path:** The GPU writes a command into a FIFO in mapped host memory. The CPU proxy reads the peer, buffer offsets, and length, then posts the request to the NIC.
* **Data path:** The NIC transfers the payload directly between GPU memories through GPUDirect RDMA. The payload does not pass through the CPU.

The FIFO design determines how much work the GPU and CPU spend exchanging commands. Command size is one factor, but reservation, polling, and credit updates also matter. The formats we discuss are version-specific:

* **NCCL GIN:** NCCL 2.31.2 uses a 128-byte descriptor and defaults to one CPU proxy thread. It also supports multiple proxy threads through `NCCL_GIN_PROXY_NTHREADS`. [^ncclfifo]
* **KIWI proxy:** KIWI improves on MSCCL++'s shared-FIFO approach with one queue per producer and register-cached indices, avoiding shared-index atomics. Our benchmark uses 16-byte commands. [^kiwi] [^kiwisource]
* **UCCL-EP proxy:** Its FIFO uses 16-byte commands based on MSCCL++. [^msccfifo]

UCCL-EP reduces GPU–CPU traffic by keeping the producer index and cached consumer credits on the GPU. Producers reserve slots with an atomic increment and reload the host's consumer index only when cached credits run out. The CPU consumes commands in order and releases slots for reuse. A shared producer index can still become a contention point, so UCCL-EP spreads requests across several FIFO channels and CPU proxies. [^msccfifo] [^ucclcode]

<a href="/distml/01-gpu-communication/images/03-proxy.png" aria-label="Open the CPU proxy diagram at full resolution">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/03-proxy.png" width="3520" height="1376" loading="lazy" decoding="async" alt="GPU warps enqueue 16-byte commands in FIFO channels. CPU proxies consume the commands and post RDMA. A separate data path transfers GPU buffers through the local and remote NICs." />
</a>

The diagram separates FIFO commands and credits from the RDMA data path, following Figure 6 of the UCCL-EP paper. Releasing a FIFO slot does not necessarily mean the RDMA operation has completed; that depends on the proxy protocol. [^uccl]

The FIFO-only benchmark measures how quickly CPU proxies can consume GPU commands. We use many producers to keep the proxies supplied and expose their scaling:

* **GPU producers:** On `gh200_1`, 32 SMs each run 32 producer warps, for 1,024 warps total. Only lane 0 posts, with 65,536 commands per warp.
* **Queues and consumers:** Each queue has 1,024 slots. All three designs use one, two, or four CPU proxies. NCCL and UCCL-EP have one FIFO per proxy, while KIWI has one per producer warp.
* **Timing and validation:** The figure shows the median and min–max range of three timed launches after an in-process warmup. We pin CPU threads, check placement on 32 distinct SMs, and validate every producer's sequence numbers.

<a href="/distml/01-gpu-communication/images/03-fifo.png" aria-label="Open the FIFO throughput figure at full resolution">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/03-fifo.png" width="3200" height="1472" loading="lazy" decoding="async" alt="FIFO command throughput versus one, two, and four CPU proxy threads on gh200_1, using 32 SMs with 32 producer warps each. NCCL GIN uses 128-byte commands; KIWI and UCCL-EP use 16-byte commands. Grouped bars show medians and error bars show the three-run range." />
</a>

Adding CPU proxies substantially increases throughput in this setup. From one to four proxies, NCCL rises from **12.08 to 46.78 Mops/s**, KIWI from **17.39 to 78.54 Mops/s**, and UCCL-EP from **44.42 to 223.21 Mops/s**. NCCL and UCCL-EP also gain more independent FIFOs, so the comparison changes both CPU capacity and queue sharding.

These rates measure FIFO commands consumed, not completed RDMA writes. The test releases credits after consuming a command; our network benchmark waits for RDMA completion. It exercises upstream NCCL and MSCCL++ posting code and our CUDA adaptation of KIWI's AMD queue in a common harness, rather than the full libraries. The [CSV](/distml/01-gpu-communication/code/03-fifo.csv) and [benchmark](/distml/01-gpu-communication/code/03-fifo-bench.cu) provide the per-run results and validation code.

I think a CPU proxy remains useful even when direct IBGDA is available. Preparing descriptors and ringing doorbells involve dependent scalar operations that a CPU can handle efficiently, as KIWI observes. A proxy also gives us a place to handle transport concerns: [^kiwi]

* **Ordering:** UCCL-EP uses write-with-immediate notifications and sequence tracking to delay a completion signal until the required writes have arrived.
* **Pacing:** Limits on inflight requests and bytes provide a place to implement congestion control.
* **Portability:** The GPU-facing interface can stay the same across NVIDIA, AMD, and EFA backends. [^uccl] [^ucclcode]

## Practical performance numbers

Network performance depends on both the command path and how much data is in flight. We compare direct GPUNetIO IBGDA with KIWI proxy IBGDA and UCCL-EP proxy IBGDA, using one GH200 per host and a 400 Gb/s ConnectX-7 InfiniBand link. Both endpoints use GPU buffers; both proxy designs use the same host `libibverbs` posting and completion code. These benchmarks isolate the designs rather than run the full communication libraries.

GH200's coherent NVLink-C2C connection makes its GPU–CPU control path different from that of an x86 server with PCIe GPUs. Keep this hardware difference in mind when applying the results elsewhere. We used CUDA 13.2 and an MTU of 4096 bytes.

**Single-message bandwidth measures the cost of issuing and completing one write at a time.** One GPU thread writes a message and waits for completion before issuing the next. Each proxy uses one CPU thread and one RC QP, so message size also equals the number of payload bytes in flight. We warm up each size, take three measurements, and validate every byte at the receiver.

<a href="/distml/01-gpu-communication/images/03-bandwidth.png" aria-label="Open the bandwidth figure at full resolution">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/03-bandwidth.png" width="3200" height="1472" loading="lazy" decoding="async" alt="Measured GPU-to-GPU bandwidth versus message size with one outstanding write, comparing direct IBGDA and two CPU proxy designs." />
</a>

All three paths approach link bandwidth for large messages, while their control costs matter more for small messages. With only one write in flight, each issue-and-completion delay directly limits throughput:

* **At 4 KiB:** GPUNetIO IBGDA reaches **4.31 Gb/s**, KIWI proxy IBGDA **6.72 Gb/s**, and UCCL-EP proxy IBGDA **5.35 Gb/s**.
* **At 16 MiB:** The same paths reach **382.27**, **384.58**, and **383.68 Gb/s**, respectively. The transfer takes long enough that control overhead becomes a small part of the total time.

**The small-message test measures how QP sharing affects the rate of completed eight-byte writes.** We increase producer warps from 1 to 256, with only lane 0 posting and up to eight warps per CTA. All direct paths use the same GPUNetIO write primitive and GPU doorbell mode, with three QP assignments:

* **GPU mode:** All producer warps share one QP.
* **CTA mode:** Warps within each CTA share a QP. At 256 warps, there are 32 CTAs and 32 QPs.
* **Warp mode:** Each warp has a dedicated QP, giving 256 QPs at 256 warps. Only lane 0 posts, so this uses exclusive ownership, not cooperative warp execution.

The proxy paths use batching to spread posting and completion costs across writes. Each has four pinned CPU threads and four QPs, with up to 32 writes per `ibv_post_send` and 256 outstanding writes per QP. The last write in each batch is signaled. QP counts intentionally differ across the curves; this compares configurations rather than equal resource budgets.

<a href="/distml/01-gpu-communication/images/03-message-rate.png" aria-label="Open the message-rate figure at full resolution">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/03-message-rate.png" width="3200" height="1472" loading="lazy" decoding="async" alt="Completed eight-byte RDMA writes per second versus producer warps, comparing GPU-wide, CTA-shared, and dedicated-warp QPs with two four-thread CPU proxy designs. Every path uses up to eight warps per CTA and one posting lane per warp." />
</a>

One QP per CTA gives the highest message rate in this test; assigning still more QPs does not improve it. At 256 producer warps:

* **GPUNetIO IBGDA:** GPU mode reaches **1.08 million writes/s**, CTA mode **20.22 million**, and warp mode **2.94 million**.
* **Proxy IBGDA:** KIWI reaches **7.56 million writes/s**, and UCCL-EP **12.71 million**.

QP count alone does not predict performance because sharing changes contention, submission, and doorbell costs. These results show the effect of our chosen configurations, not the maximum throughput of each design. Both plots show medians with the three-run range shaded, and timings include draining writes to completion. The [CSV](/distml/01-gpu-communication/code/03-network.csv) and [CUDA benchmark](/distml/01-gpu-communication/code/03-network-kernel.cu) contain the measurements and implementation.

## EFAGDA

EFA-GDA brings GPU-driven communication to AWS EFA using its own NIC interface. GPU-side posting must match the NIC's queue format, so EFA needs a different implementation from ConnectX IBGDA. The CPU still sets up the resources, after which GPU kernels can post requests directly.

NCCL GIN exposes EFA-GDA through its device communication interface. Applications use registered memory windows, `put`, local completion counters, and remote signals, while the AWS OFI NCCL plugin handles the EFA backend:

* **Enablement:** `NCCL_GIN_TYPE=5` selects EFA-GDA. It requires supported hardware, drivers, and the `efa-direct` provider; GPUDirect RDMA alone is insufficient. AWS's [getting-started guide](https://github.com/aws/aws-ofi-nccl/blob/master/doc/gin-getting-started.md) lists the supported configurations. [^efaguide]
* **Host setup:** [`nccl_ofi_gin_gdaki.cpp`](https://github.com/aws/aws-ofi-nccl/blob/5313515727264a1a1019a52b5e915222100ebd19/src/rdma/gin/nccl_ofi_gin_gdaki.cpp) sets up the plugin, and [`nccl_ofi_gin_gdaki_resources.cpp`](https://github.com/aws/aws-ofi-nccl/blob/5313515727264a1a1019a52b5e915222100ebd19/src/rdma/gin/nccl_ofi_gin_gdaki_resources.cpp) maps EFA queues and doorbells through libfabric.
* **GPU posting:** NCCL's [`gin_efa_gda.h`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/nccl_device/gin/efa_gda/gin_efa_gda.h) implements the device path using Amazon's `efa-dp-direct` library. [^efaimpl]

EFA's ordering rules require a different signaling protocol from the ConnectX RC example. SRD does not provide the same ordering between writes, so a separate signal write could arrive before an earlier payload write. EFA-GDA uses NIC hardware completion counters to tie a signal to a write's completion: [^efaorder]

* **Remote completion:** A signaled payload write advances the destination endpoint's `FI_REMOTE_WRITE` counter when that write completes.
* **Local completion:** The sender's `FI_WRITE` counter tracks local completions.
* **Standalone signals:** A zero-byte write can carry a signal. This is not a native `fetch-add` on an arbitrary GPU address; the backend supports indexed signals rather than virtual-address or strong signals.

A notification for several unsignaled writes must follow explicit completion of those writes. Use GIN's completion/flush contract before issuing the final notification. Observing an unrelated signal does not flush earlier puts, and reusing the same QP does not supply the missing ordering. [^efaorder]

## Remark

IBGDA is a fascinating technique. But to use it stably and across heterogeneous devices, I believe proxy-based IBGDA is the right choice.
Another interesting direction is to explore if ASIC-based accelerators like Google TPU and AWS Trainium can achieve a similar technique to speed up EP communication.
However, I think the key issue is that the TPU and Trainium software ecosystems are too closed; for example, as far as I know, the Trainium collective communication lib is still closed-source to date; this will heavily discourage open-source developers from improving their software ecosystems.

## References

[^setup]: NVIDIA, [GPUNetIO open-source architecture and control/data paths](https://github.com/NVIDIA-DOCA/gpunetio/blob/d30aa937093e702c0942b1733a867d5b8d47b697/README.md), and [GPUNetIO architecture and design](https://networking-docs.nvidia.com/doca/archive/3-6-0/gpunetio-architecture-and-design).
[^put]: NVIDIA, [GPUNetIO one-sided device functions](https://github.com/NVIDIA-DOCA/gpunetio/blob/d30aa937093e702c0942b1733a867d5b8d47b697/include/device/doca_gpunetio_dev_verbs_onesided.cuh) and [put-with-signal kernel](https://github.com/NVIDIA-DOCA/gpunetio/blob/d30aa937093e702c0942b1733a867d5b8d47b697/examples/gpunetio_verbs_put_signal_lat/gpunetio_verbs_put_signal_lat_kernel.cu).
[^sharing]: NVIDIA, [QP reservation, publication, and doorbell submission](https://github.com/NVIDIA-DOCA/gpunetio/blob/d30aa937093e702c0942b1733a867d5b8d47b697/include/device/doca_gpunetio_dev_verbs_qp.cuh), and [GPUNetIO API reference](https://networking-docs.nvidia.com/doca/archive/3-6-0/gpunetio-api-reference).
[^ncclfifo]: NVIDIA, NCCL 2.31.2, [GIN proxy descriptor layout](https://github.com/NVIDIA/nccl/blob/7b83616df3ae082a1f32bb74c27458bfe8153a13/src/include/nccl_device/gin/proxy/gin_proxy_device_host_common.h) and [device posting path](https://github.com/NVIDIA/nccl/blob/7b83616df3ae082a1f32bb74c27458bfe8153a13/src/include/nccl_device/gin/proxy/gin_proxy.h), and [proxy-thread configuration](https://github.com/NVIDIA/nccl/blob/7b83616df3ae082a1f32bb74c27458bfe8153a13/src/gin/gin_host.cc#L90). See also the [newer short-descriptor path](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/nccl_device/gin/proxy/gin_proxy.h).
[^msccfifo]: Microsoft, MSCCL++ `215f073f`, [FIFO device implementation](https://github.com/microsoft/mscclpp/blob/215f073f755b454047a6cd550c8a13e013447895/include/mscclpp/fifo_device.hpp) and [host FIFO implementation](https://github.com/microsoft/mscclpp/blob/215f073f755b454047a6cd550c8a13e013447895/src/core/fifo.cc).
[^uccl]: *UCCL-EP: Portable Expert-Parallel Communication*, §§3.1–3.3 and §6, [arXiv:2512.19849](https://arxiv.org/pdf/2512.19849).
[^ucclcode]: UCCL, [EP implementation and inflight controls](https://github.com/uccl-project/uccl/tree/004d4ce32c03dc1f56b4e803a8fbfb623dc3a0ce/ep).
[^kiwi]: Jiakun Yan et al., *A Fast, Programmable GPU-to-CPU Invocation Layer for GPU-Initiated Communication*, §§III–IV and VI, [arXiv:2611.23848](https://arxiv.org/pdf/2611.23848).
[^kiwisource]: AMD Research, [KIWI source](https://github.com/AMDResearch/kiwi/tree/2b54dea2827612d758180fe63ce97e207bd07a99) and [queue-baseline methodology](https://github.com/AMDResearch/kiwi/blob/2b54dea2827612d758180fe63ce97e207bd07a99/benchmarks/queue_baselines/README.md).
[^efaguide]: AWS, [AWS OFI NCCL GIN getting started](https://github.com/aws/aws-ofi-nccl/blob/5313515727264a1a1019a52b5e915222100ebd19/doc/gin-getting-started.md).
[^efaimpl]: AWS, [GDAKI context resources](https://github.com/aws/aws-ofi-nccl/blob/5313515727264a1a1019a52b5e915222100ebd19/src/rdma/gin/nccl_ofi_gin_gdaki_resources.cpp), and Amazon, [EFA direct CUDA data path](https://github.com/amzn/efa-dp-direct/tree/5b50aab8fa0c81957cfe85461adc2e1201c8016f/CUDA).
[^efaorder]: NVIDIA/AWS, [NCCL EFA-GDA Put, Flush, and signal capabilities](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/nccl_device/gin/efa_gda/gin_efa_gda.h) and [plugin signal capabilities](https://github.com/aws/aws-ofi-nccl/blob/5313515727264a1a1019a52b5e915222100ebd19/src/rdma/gin/nccl_ofi_gin_gdaki.cpp).
