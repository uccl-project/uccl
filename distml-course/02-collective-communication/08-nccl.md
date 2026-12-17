---
slug: collective-communication/nccl
title: "NCCL"
author: "Yang Zhou and the UCCL community"
completed: "2026-12"
description: ""
part: 2
order: 3
---

## Introduction

NCCL (NVIDIA Collective Communication Library) turns collective primitives and algorithms into communication kernels running across GPUs.
It is the cornerstone of multi-GPU communication for LLM training and serving workloads on NVIDIA GPUs. AMD's RCCL [^rccl] provides an NCCL-compatible API on AMD GPUs.

However, I personally think NCCL is not a well-written library, and whenever possible, we should replace it with a better-engineered communication library like MSCCL++.
Nevertheless, NCCL is still widely used, and thus learning its internals would greatly help with real-world troubleshooting.
This chapter will cover the overall architecture of NCCL (the communicator, the semi-persistent kernel, and the host proxy), kernel-proxy interaction (shared step counters), kernel primitives (to compose collective algorithms), proxy operations (the clear-to-send signal, RDMA writes, and writes with immediate data), and finally what I consider a better architecture for NCCL (GPU-initiated networking, or GIN).

We will not cover the lengthy topology and path discovery, misleading environment variable configuration, or mysterious algorithm auto-tuning process in NCCL, as I believe these are poor design practices and should be made clearer.

## Overall Architecture

In the [last chapter](/distml/collective-communication/algorithms/#ring), we let GPU a receive `d₂` from GPU d, add `a₂` to it, and send `a₂ + d₂` to GPU b. Let's put GPUs d and a on server A and GPUs b and c on server B. GPU a receives `d₂` over NVLink and forwards the partial sum to GPU b over RDMA. GPU b adds `b₂` and forwards the result to GPU c over NVLink. We'll follow this example through `ncclAllReduce` [^enqueue] in NCCL 2.32.7 using the ring algorithm, the Simple protocol, and NCCL's built-in InfiniBand transport (`NET/IB`) with GPUDirect RDMA.

**Communicator:** A communicator [^comm] connects a group of GPUs. Let's run one process per GPU. All four processes call `ncclCommInitRank` with the same unique ID, each supplying a different rank from 0 to 3. Each process gets a local handle of type `ncclComm_t` bound to its GPU. NCCL tracks that GPU's previous and next neighbors on each ring.

**Semi-persistent kernel + host proxy:** For our AllReduce, NCCL prepares work for both the GPU kernel and the host proxy [^proxy]. The kernel knows which chunks to reduce and forward. The send proxy knows which network transfers to post but has to wait for the GPU to produce the data. We call the kernel semi-persistent because each thread block can process successive batches of work [^kernel] before exiting.

<figure>
<a href="/distml/02-collective-communication/images/08-architecture.png" aria-label="Open the NCCL architecture diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/08-architecture.png" width="3840" height="1925" loading="lazy" decoding="async" alt="GPU d sends d₂ to GPU a over NVLink on server A. GPU a adds a₂, and the CPU proxies coordinate the RDMA transfer to GPU b on server B. GPU b adds b₂ and sends the partial sum over NVLink to GPU c, which adds c₂ to get s₂." />
</a>

<figcaption>

After three ReduceScatter rounds, GPU c has the full sum `s₂ = a₂ + b₂ + c₂ + d₂`.

</figcaption>
</figure>

* <u>NVLink:</u> During setup, NCCL's proxy helps allocate shareable GPU scratch buffers [^p2p]. The peer process maps them through CUDA IPC or CUDA virtual memory management. GPU a can then read GPU d's data over NVLink, or GPU d can write it to GPU a. Neither operation needs the CPU to move the data.
* <u>RDMA:</u> The proxies set up the network connections and register the GPU scratch buffers [^net] with the NICs. At runtime, GPU a writes the partial sum into its send buffer. Its proxy posts the RDMA write, and the NIC reads the data directly from GPU memory. On the other server, GPU b's proxy tells GPU b when it can read the data. GPU a produces each chunk one slice at a time, so the proxy can start sending the first slice while GPU a is still reducing the next one. By reusing these scratch buffers, NCCL can transfer messages much larger than the buffers themselves.

### Channels

A single ring can leave most of the outgoing bandwidth on each server unused. Let's scale up to two servers with eight GPUs and eight NICs each. Suppose we connect all 16 GPUs in one ring, visiting all eight GPUs on server A before going to server B. The last GPU on server A sends data to server B, while the first GPU on server A receives data from server B. If we simply run eight copies of this ring, we may still be using just one outgoing NIC on server A!

NCCL can split the tensor across multiple **channels**. In our example, each channel runs its own ring on a different part of the tensor. Let's number the GPUs on each server from 0 to 7 and let each GPU use its local NIC. We rotate the GPU order by one position for each successive channel.

<figure>
<a href="/distml/02-collective-communication/images/08-channels.png" aria-label="Open the two-server ring diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/08-channels.png" width="3840" height="1730" loading="lazy" decoding="async" alt="Channel 0 crosses from A7 to B7 and back from B0 to A0. Channel 1 crosses from A0 to B0 and back from B1 to A1. The seven hops within each server use NVLink." />
</a>

<figcaption>

Rotating the ring changes which GPUs send over RDMA.

</figcaption>
</figure>

* <u>Channels and SMs:</u> In this kernel, NCCL launches one CUDA thread block (CTA) per active channel [^kernel] on each GPU. Eight channels give us eight CTAs per GPU. CUDA schedules the CTAs on SMs, and multiple CTAs can share an SM.
* <u>Channels and QPs:</u> On channel 0, GPU A7 sends to B7 over RDMA, while A0 receives from B0. On channel 1, A7 sends to A0 over NVLink and needs no QP for that hop. With one NIC per endpoint, a `NET/IB` connection uses one data QP [^qp] by default. Increasing the QP count per connection does not increase the number of CTAs.

If one CTA cannot drive a NIC at line rate, we can use four copies of each of the eight rings. Now we have 32 channels. On each GPU, four CTAs send different parts of the tensor over RDMA through the same NIC.

**Balancing RDMA and NVLink:** Even with all eight NICs running at line rate, our rings leave some NVLink bandwidth unused. With eight equally loaded rings, each GPU sends over RDMA on one ring and over NVLink on the other seven. For a 64 MiB AllReduce, each GPU sends `2 × 15/16 × 64 = 120 MiB` according to the [ring formula](/distml/collective-communication/algorithms/#ring). That's 105 MiB over NVLink and 15 MiB over RDMA.

A DGX H100 [^h100] has 450 GB/s of one-way NVLink bandwidth per GPU and one 400 Gb/s (50 GB/s) NIC per GPU. With our 7:1 traffic ratio, saturating each NIC would use only `7 × 50 = 350 GB/s` of NVLink bandwidth per GPU. Duplicating the rings won't change this ratio. To get closer to the hardware's 9:1 bandwidth ratio, we could reduce more data locally over NVLink before sending the partial sums over RDMA. Interested readers can ask an LLM agent how to design such a schedule.

## Kernel-Proxy Interaction

**Shared step counters:** Let's return to the RDMA transfer from GPU a to GPU b. To coordinate the use and reuse of each scratch buffer, the GPU kernel and its local proxy share two step counters, `head` and `tail`. NCCL can store these counters in mapped, page-locked host memory [^counters] allocated with `cudaHostAlloc`. Think of the scratch buffer as a circular FIFO. Its producer advances `tail` to publish data, and its consumer advances `head` to return space.

* <u>On the send side,</u> GPU a is the producer. For each slice, it records the byte count in `connFifo`, writes the partial sum, and uses a system-scope fence before publishing `tail` [^simple]. The send proxy [^send] checks both the size and `tail`. Once the send completes, the proxy advances `head` so GPU a can reuse the slots for that slice.
* <u>On the receive side,</u> the roles are reversed. GPU b's proxy [^recv] advances `tail` once the incoming slice is visible to GPU b. GPU b consumes the slice and advances `head`. Only then can the proxy offer the same space for another RDMA write.

**Chunks and slices:** For each RDMA connection in our ring AllReduce, NCCL divides the Simple protocol's default 4 MiB send buffer [^steps] into eight 512 KiB slots (`NCCL_STEPS = 8`). Here, one step corresponds to one buffer slot.

* A **chunk** is the piece of the tensor that GPU a forwards to GPU b in one round on a given channel. A full chunk occupies four slots (`ALLREDUCE_CHUNKSTEPS`), or 2 MiB. So two full chunks fill the 4 MiB buffer.
* GPU a splits each full chunk into two 1 MiB **slices**. Each slice occupies two slots (`ALLREDUCE_SLICESTEPS`). The proxy can post a separate RDMA write for each slice.

<figure>
<a href="/distml/02-collective-communication/images/08-fifo.png" aria-label="Open the diagram of GPU a's RDMA send buffer at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/08-fifo.png" width="3840" height="1615" loading="lazy" decoding="async" alt="GPU a's RDMA send buffer initially holds two chunks for GPU b. Chunk 0 contains slices 0 and 1. Chunk 1 contains slices 2 and 3. Each 1 MiB slice occupies two 512 KiB slots. When the proxy advances head from 0 to 2, the kernel reuses slots 0 and 1 for slice 4, the first half of chunk 2, and advances tail from 8 to 10." />
</a>

<figcaption>

In GPU a's RDMA send buffer, slice 4 reuses the two slots that held slice 0.

</figcaption>
</figure>

GPU a can start writing the third chunk as soon as the proxy frees the first slice. Suppose both counters start at zero and GPU a writes slices 0–3 before any send completes. All eight slots are occupied (`tail = 8`, `head = 0`). Once the send of slice 0 completes, the proxy advances `head` to 2. GPU a can now write slice 4 into slots 0 and 1 and advance `tail` to 10, even if slice 1 is still in flight.

In this example, `tail - head` counts the slots GPU a has published and the proxy has yet to release. GPU a needs two free slots for the next slice, so it waits in `waitPeer` until `tail - head + 2 ≤ 8`. The next slice starts at slot `tail % 8`.

This also explains why a slow receiver can stall a sending GPU. If GPU b stops advancing its receive `head`, its proxy eventually runs out of free slots and stops sending [clear-to-send (CTS) messages](#proxy-operations). Once GPU a's proxy runs out of CTS entries, it can no longer post new writes. GPU a then fills its send buffer and waits for space.

## Kernel Primitives

NCCL's `runRing` [^ring] combines ReduceScatter and AllGather in one kernel launch per GPU. Let's follow shard 2 along the three hops shown in the [overall architecture figure](#overall-architecture), `d → a → b → c`.

* <u>GPU d:</u> `directSend` sends `d₂` to GPU a over NVLink within server A.
* <u>GPU a:</u> `directRecvReduceDirectSend` receives `d₂` and adds `a₂`. The kernel writes `a₂ + d₂` into the send buffer, and the host proxy posts the RDMA write to GPU b on server B.
* <u>GPU b:</u> As its proxy advances the receive `tail`, GPU b uses the same primitive to add `b₂` and forward `b₂ + (a₂ + d₂)` to GPU c over NVLink.
* <u>GPU c:</u> `directRecvReduceCopyDirectSend` adds `c₂`, saves `s₂ = a₂ + b₂ + c₂ + d₂` locally, and sends `s₂` to GPU d. This one primitive finishes ReduceScatter and starts AllGather for shard 2.

During AllGather, `s₂` travels along `c → d → a → b`. GPUs d and a each use `directRecvCopyDirectSend` to save and forward `s₂`. GPU b only needs `directRecv` since GPU c already has `s₂`.

Let's look inside GPU a's `directRecvReduceDirectSend` [^simple]. For each slice, `waitPeer` waits for data from GPU d and free space in GPU a's send buffer. The GPU worker threads use `reduceCopy` to sum the corresponding elements of `a₂` and `d₂` directly into the outgoing slice. After a barrier, `postPeer` returns space to GPU d and advances the send `tail` to tell GPU a's proxy that the slice is ready. The `direct` prefix allows direct peer access when available. On the RDMA hop, the proxy still posts the write.

**Group operations:** NCCL also lets us group multiple API calls. For example, in Ring Attention [^ring-attention], each GPU passes a block of keys and values to the next GPU while receiving another block from the previous GPU. We can group [^groups] the send and receive on each GPU.

```cpp
ncclGroupStart();
ncclSend(sendBuf, count, ncclFloat, next, comm, stream);
ncclRecv(recvBuf, count, ncclFloat, prev, comm, stream);
ncclGroupEnd();
```

Grouping lets NCCL assign different warps [^warps] in one kernel to the send and receive so they can make progress together. This also avoids a potential deadlock in a ring where every GPU queues its send ahead of its receive on the same stream.
NCCL can also aggregate several collectives in one launch. A group can still span multiple launches if its work descriptors exceed the NCCL planner's budget [^plan].

## Proxy Operations

GPU a's proxy can post an RDMA write only when the data is ready and the destination buffer is free. GPU a's send `tail` tells the proxy when a slice of `a₂ + d₂` is ready. Writing it to GPU b too early could overwrite data that GPU b is still reading.

Let's follow the first slice of `a₂ + d₂` from GPU a to GPU b. We use one data QP and show the case where the NIC sends the payload and notification separately. The figure counts steps from the start of this transfer.

<figure>
<a href="/distml/02-collective-communication/images/08-transfer.png" aria-label="Open the NET/IB transfer diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/08-transfer.png" width="3840" height="2010" loading="lazy" decoding="async" alt="The proxy on GPU a's server waits for the send tail and a clear-to-send message from GPU b's server. The NICs transfer the slice and send a notification. The sender releases the source after send completion. The receiver orders the incoming writes before signaling GPU b, which releases its slots after consumption." />
</a>

<figcaption>

One slice on the NET/IB path. The blue arrows show the payload.

</figcaption>
</figure>

* <u>Clear to send (CTS):</u> GPU b's proxy calls `ncclIbIrecv` [^cts] with a free receive buffer. It first makes sure a receive WQE is available for the completion notification. It then uses an RDMA write to put the destination address, `rkey`, size, tag, and sequence number into the sender's CTS FIFO. This can happen before GPU a finishes the reduction.
* <u>RDMA write:</u> Once GPU a publishes the slice, its proxy calls `ncclIbIsend` [^isend]. If the expected CTS entry hasn't arrived, the proxy will retry later. Once the entry matches, GPU a's NIC reads the slice from GPU a's HBM and writes it to the address advertised by GPU b's proxy.
* <u>Write with immediate:</u> A plain RDMA write does not generate a receive CQE on the remote NIC. In `ncclIbMultiSend` [^imm], the last send WQE uses `IBV_WR_RDMA_WRITE_WITH_IMM`. When this write arrives, GPU b's NIC consumes the posted receive WQE and generates a CQE for GPU b's proxy. A write with immediate can carry the payload itself. For large transfers with adaptive routing enabled, NCCL can send the payload first and follow it with a zero-byte write with immediate, as shown above.
* <u>Flush:</u> A receive CQE alone may be insufficient for a running GPU kernel to see the data. On platforms that need a flush, GPU b's proxy [^recv] can ask the local NIC to issue a one-byte RDMA read [^flush] from GPU b's memory. Once the read completes, the proxy can publish the receive `tail`.

The two `head` counters track different events. GPU a's proxy releases the send slots as soon as the send completes, even if GPU b hasn't started reading the slice. GPU b releases the receive slots only after consuming it.

CTS provides flow control because GPU a's proxy can send a slice only after GPU b's proxy advertises space for it. If GPU b consumes slices slowly, its proxy sends CTS messages less often. This slows down GPU a's sends and can help reduce [receiver-side congestion](/distml/gpu-communication/congestion/#multi-pathing). Note that CTS alone cannot detect congestion on shared switch links.

## Alternative Architecture (GIN)

In our ring example, the proxy already knows the peer and the sequence of transfers before the kernel produces the first slice. In expert parallelism, we may know how many tokens to send to each peer only after the router runs on the GPU. Do we have to copy the token counts back to the CPU to schedule the sends? If we use `cudaStreamSynchronize` [^stream] to wait for the copy, the CPU cannot schedule the sends until all preceding work on that stream finishes.

MSCCL++ [^mscclpp] and NCCL's GPU-initiated networking (GIN) [^gin] let us schedule the sends inside the CUDA kernel. The host still sets up the connections and registers the buffers. The kernel chooses the peer, the buffer offsets, the number of bytes, and when to issue the transfer.

**MSCCL++:** Suppose two GPUs each have one slice ready to exchange. In MSCCL++, we can use a `MemoryChannel` [^memory] over NVLink or a `PortChannel` [^port] for proxy-based IBGDA over RDMA. With a `PortChannel` bound to the send and receive buffers, one thread on each GPU can use the channel's device handle to exchange the slices.

```cpp
channel.putWithSignal(dstOffset, srcOffset, bytes);
channel.flush();
channel.wait();
```

* `putWithSignal` combines a `put` and a `signal` in one command to the proxy. The peer gets a semaphore update once the data is ready.
* `flush` waits for our outgoing operation to complete. We can now reuse our source buffer.
* `wait` waits for the incoming signal from the peer. We can now read our receive buffer.

**NCCL GIN:** We can write the same exchange with NCCL's device API [^gin-example]. Assume two ranks on different servers and one thread per GPU. Before launch, each host registers its send and receive buffers as separate symmetric windows and creates `devComm` with GIN connectivity and one signal per rank, initialized to zero. By default, NCCL selects a GIN backend [^backend] supported by both ranks. Both GPUs run the same code with `peer` set to the other rank.

```cpp
ncclGin gin{devComm, 0};
gin.put(ncclTeamWorld(devComm), peer,
        recvWin, dstOffset, sendWin, srcOffset, bytes,
        ncclGin_WeakSignalInc{0});
gin.flush(ncclCoopThread());
gin.waitSignal(ncclCoopThread(), 0, 1);
```

Each GPU increments signal 0 on its peer and waits for its own signal 0 to reach 1. A weak signal [^signal] suffices because it is attached to the only incoming `put`. Notice that `gin.flush` lets us reuse the source buffer, while the `NET/IB` flush in the receive proxy makes incoming writes visible to the receiving GPU.

**Buffer reuse:** If we repeat the exchange, our kernel needs to track the expected signal value and wait for the peer to finish reading before overwriting the same destination. For example, GPU b can signal GPU a after consuming the slice. That signal plays the role of the receive `head` in the earlier example.

**Direct and proxy-based IBGDA:** As we saw in the [IBGDA chapter](/distml/gpu-communication/ibgda/), a GPU can initiate a transfer with or without a host proxy. With NCCL's GDAKI backend, GPU threads post work directly to the NIC. With the proxy backend, they enqueue commands for a CPU thread, which posts the work to the NIC. In either case, we can now write the collective as a CUDA kernel. For example, the kernel can dispatch a batch of tokens as soon as it has enough tokens for a peer. We will discuss this in the [DeepEP chapter](/distml/collective-communication/deepep/).

## Remark

NCCL's implementation is very complex, partly because it needs to support legacy GPUs (e.g., those that do not support NVLink or GPUDirect RDMA) and partly because it splits control between the GPU kernel and the host proxy.
If you just want to do collective communication on a homogeneous cluster of Hopper, Blackwell, or Rubin GPUs, I would suggest starting with MSCCL++ or NCCL GIN and implementing these collectives as standalone kernels rather than directly modifying NCCL.
Implementing a collective as a kernel can greatly reduce your maintenance burden and even bring you performance and numerical benefits. For example, with our own AllReduce kernel in MSCCL++ or NCCL GIN, we can choose how to sum the inputs, e.g., using the [compensated summation from the last chapter](/distml/collective-communication/algorithms/#numerical-precision).

## References

[^rccl]: AMD. [ROCm Communication Collectives Library (RCCL)](https://rocm.docs.amd.com/projects/rccl/en/latest/) and [RCCL compatibility with NCCL](https://rocm.blogs.amd.com/ecosystems-and-partners/rocm-7.1/README.html#enhanced-multi-gpu-communication-and-performance-with-rccl).
[^enqueue]: NVIDIA. NCCL 2.32.7, [`ncclAllReduce` entry point](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/collectives.cc#L192-L211).
[^comm]: NVIDIA. *NCCL User Guide*, [Creating a Communicator](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html).
[^kernel]: NVIDIA. NCCL 2.32.7, [launch grid](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/enqueue/enqueue.cc#L1959-L1962) and [channel assignment and work loop](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/common.h#L430-L500).
[^p2p]: NVIDIA. NCCL 2.32.7, [shareable memory and IPC handles](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/p2p.cc#L224-L265) and [P2P proxy setup](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/p2p.cc#L697-L762).
[^net]: NVIDIA. NCCL 2.32.7, [network buffer allocation and registration](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net.cc#L931-L1036).
[^proxy]: NVIDIA. NCCL 2.32.7, [submitting proxy work](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/enqueue/enqueue.cc#L1560-L1612).
[^qp]: NVIDIA. *NCCL User Guide*, [`NCCL_IB_QPS_PER_CONNECTION`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-ib-qps-per-connection).
[^h100]: NVIDIA. *DGX H100/H200 User Guide*, [System specifications](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html#hardware-overview).
[^counters]: NVIDIA. NCCL 2.32.7, [mapping the step counters](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net.cc#L959-L1002) and [allocating mapped host memory](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/alloc.h#L147-L162).
[^simple]: NVIDIA. NCCL 2.32.7, [`waitPeer`, `postPeer`, and `genericOp`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_simple.h#L104-L298) and [receive and send step pointers](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_simple.h#L485-L560).
[^send]: NVIDIA. NCCL 2.32.7, [`sendProxyProgress`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net.cc#L1327-L1487).
[^recv]: NVIDIA. NCCL 2.32.7, [`recvProxyProgress`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net.cc#L1495-L1776).
[^steps]: NVIDIA. NCCL 2.32.7, [default buffer size](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/init.cc#L1011-L1030), [`NCCL_STEPS`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/device.h#L26), and [AllReduce slice and chunk sizes](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/coll_sizes.h#L16-L17).
[^ring]: NVIDIA. NCCL 2.32.7, [`runRing`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/all_reduce.h#L14-L83) and [Simple protocol specialization](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/all_reduce.h#L227-L233).
[^ring-attention]: Hao Liu, Matei Zaharia, and Pieter Abbeel. [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889). ICLR 2024.
[^groups]: NVIDIA. *NCCL User Guide*, [Group Calls](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/groups.html#aggregated-operations-2-2-and-later) and [Point-to-point Communication](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html#two-sided-communication).
[^warps]: NVIDIA. NCCL 2.32.7, [warp assignment in the SendRecv kernel](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/sendrecv.h#L98-L175).
[^plan]: NVIDIA. NCCL 2.32.7, [scheduling collective and point-to-point tasks into kernel plans](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/enqueue/enqueue.cc#L1772-L1846).
[^cts]: NVIDIA. NCCL 2.32.7, [`ncclIbPostFifo` and `ncclIbIrecv`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L393-L565).
[^isend]: NVIDIA. NCCL 2.32.7, [`ncclIbIsend` and CTS matching](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L275-L387).
[^imm]: NVIDIA. NCCL 2.32.7, [`ncclIbMultiSend` and the final write with immediate](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L83-L160).
[^flush]: NVIDIA. NCCL 2.32.7, [`ncclIbIflush`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L571-L608) and [one-byte read setup](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/connect.cc#L1426-L1438).
[^stream]: NVIDIA. *CUDA Runtime API*, [`cudaStreamSynchronize`](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__STREAM.html#group__cudart__stream_1ga82b5784f674c17c6df64affe618bf45e).
[^mscclpp]: Changho Hwang et al. [MSCCL++: Rethinking GPU Communication Abstractions for AI Inference](https://arxiv.org/abs/2504.09014).
[^gin]: NVIDIA. *NCCL User Guide*, [Device-Initiated Communication](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html#device-initiated-communication).
[^memory]: Microsoft. MSCCL++, [MemoryChannel device interface](https://github.com/microsoft/mscclpp/blob/feda3385954a1558cbfb1afd6356bcd744bbce8c/include/mscclpp/memory_channel_device.hpp#L23-L114).
[^port]: Microsoft. MSCCL++, [PortChannel device interface](https://github.com/microsoft/mscclpp/blob/feda3385954a1558cbfb1afd6356bcd744bbce8c/include/mscclpp/port_channel_device.hpp#L43-L159) and [AllGather example](https://github.com/microsoft/mscclpp/blob/feda3385954a1558cbfb1afd6356bcd744bbce8c/test/mscclpp-test/allgather_test.cu#L32-L51).
[^gin-example]: NVIDIA. NCCL 2.32.7, [GIN AlltoAll kernel and host setup](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/examples/06_device_api/02_alltoall_gin/c/main.cu#L74-L202).
[^signal]: NVIDIA. *NCCL User Guide*, [GIN signals and counters](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/device_gin.html#signals-and-counters).
[^backend]: NVIDIA. NCCL 2.32.7, [GIN backend selection](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/userguide/source/api/device_setup.rst#L195-L204) and [backend types](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/userguide/source/api/device_setup.rst#L353-L372).
