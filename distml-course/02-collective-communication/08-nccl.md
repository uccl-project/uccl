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
It is the cornerstone of multi-GPU communication for LLM training and serving workloads, not only for NVIDIA GPUs but also for AMD GPUs, as AMD's RCCL [^rccl] is a port of NCCL to the AMD architecture.

However, I personally think NCCL is not a well-written library, and whenever possible, we should replace it with a better-engineered communication library like MSCCLPP.
Nevertheless, NCCL is still widely used, and thus learning its internals would greatly help with real-world troubleshooting.
This chapter will cover the overall architecture of NCCL (communicator, semi-persistent kernel + host proxy), kernel-proxy interaction (shared step variables), kernel primitives (to compose collective algorithms), proxy operations (ready-to-write signal, RDMA write and write with immediate), and finally what I consider a better architecture for NCCL (GPU-initiated networking, or GIN).

We will not cover the lengthy topology and path discovery, misleading environment variable configuration, or mysterious algorithm auto-tuning process in NCCL, as I believe these are poor design practices and should be made clearer.

## Overall Architecture

In the [last chapter](/distml/collective-communication/algorithms/#ring), we let GPU a receive `d₂` from GPU d, add `a₂` to it, and send `a₂ + d₂` to GPU b. Let's put GPUs d and a on server A and GPU b on server B. GPU a now receives `d₂` over NVLink and forwards the partial sum over RDMA. Let's follow the `ncclAllReduce` [^enqueue] with the ring algorithm, the Simple protocol, and NCCL's built-in InfiniBand transport (`NET/IB`) with GPUDirect RDMA. 

**Communicator:** A communicator [^comm] connects a group of GPUs, while each GPU has its own local handle `ncclComm_t`. For an AllReduce across two eight-GPU servers, all 16 processes call `ncclCommInitRank` with the same unique ID. Each process supplies a different rank from 0 to 15. Each handle is bound to one GPU and keeps track of its previous and next neighbors on each ring.

**Semi-persistent kernel + host proxy:** For our AllReduce, NCCL prepares work for both the GPU kernel and the host proxy [^proxy]. The kernel knows which chunks to reduce and forward. The proxy knows which network transfers to post but has to wait for the GPU to produce the data. Here, we call the kernel semi-persistent, because each thread block processes successive batches of work coordinated with the host proxy [^kernel] and exits only after its last batch. 

<figure>
<a href="/distml/02-collective-communication/images/08-architecture.png" aria-label="Open the NCCL architecture diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/08-architecture.png" width="3840" height="1925" loading="lazy" decoding="async" alt="GPU a receives d₂ from GPU d over NVLink and adds a₂. The CPU proxies coordinate with the kernels through head and tail counters. The NICs transfer the partial sum directly from GPU a's send buffer to GPU b's receive buffer over RDMA." />
</a>

<figcaption>

The CPU proxies coordinate the transfer while the NICs move the data.

</figcaption>
</figure>

* <u>NVLink:</u> During setup, NCCL's proxy helps allocate shareable GPU scratch buffers [^p2p]. The peer process maps them through CUDA IPC or CUDA virtual memory management. GPU a can then read GPU d's data over NVLink, or GPU d can write it to GPU a. Neither operation needs the CPU to move the data.
* <u>RDMA:</u> The proxies set up the network connections and register the GPU scratch buffers [^net] with the NICs. At runtime, GPU a writes the partial sum into its send buffer. Its proxy posts the RDMA write, and the NIC reads the data directly from GPU memory. On the other server, GPU b's proxy tells GPU b when it can read the data. Note that GPU a produces data chunk by chunk and the proxy sends data chunk by chunk as well; this way, NCCL could recirculate the limited-size GPU scratch buffers to transmit much larger messages. 

### Channels

A single ring can leave seven of the eight NICs idle on each server. Suppose we connect the 16 GPUs in one ring, visiting all eight GPUs in server A before going to server B. Only the last GPU in A sends data to B. If we simply run eight copies of this ring, we may still be using just one outgoing NIC in A!

Instead, NCCL splits the tensor across multiple **channels**. Each channel runs its own ring on a different part of the tensor. Let's number the GPUs in each server from 0 to 7 and let each GPU use its local NIC. We rotate the GPU order by one position for each successive channel.

<figure>
<a href="/distml/02-collective-communication/images/08-channels.png" aria-label="Open the two-server ring diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/08-channels.png" width="3840" height="1730" loading="lazy" decoding="async" alt="Channel 0 crosses from A7 to B7 and back from B0 to A0. Channel 1 crosses from A0 to B0 and back from B1 to A1. The seven hops within each server use NVLink." />
</a>

<figcaption>

Rotating the ring changes which GPUs send over RDMA.

</figcaption>
</figure>

* <u>Channels and SMs:</u> In this kernel, NCCL launches one CUDA thread block (CTA) per active channel [^kernel] on each GPU. Eight channels give us eight CTAs per GPU. CUDA schedules the CTAs on SMs, and multiple CTAs can share an SM.
* <u>Channels and QPs:</u> On channel 0, GPU A7 sends to B7 via RDMA. On channel 1, the same GPU sends to A0 via NVLink and needs no QP for that hop. With one NIC per endpoint, a `NET/IB` connection uses one data QP by default [^qp]. Increasing the QP count per connection does not increase the number of CTAs.

If one CTA cannot drive a NIC at line rate, we can repeat the eight rings four times. Now we have 32 channels and four CTAs per GPU sending over RDMA through the same NIC, each working on a different part of the tensor.

**Balancing RDMA and NVLink:** Even with all eight NICs running at line rate, our rings leave some NVLink bandwidth unused. With eight equally loaded rings, each GPU sends over RDMA on one ring and over NVLink on the other seven. For a 64 MiB AllReduce, each GPU sends `2 × 15/16 × 64 = 120 MiB` using the [ring formula](/distml/collective-communication/algorithms/#ring). That's 105 MiB over NVLink and 15 MiB over RDMA.

A DGX H100 [^h100] has 450 GB/s of one-way NVLink bandwidth per GPU and one 400 Gb/s (50 GB/s) NIC per GPU. With our 7:1 traffic ratio, saturating each NIC would use only `7 × 50 = 350 GB/s` of NVLink bandwidth per GPU. Duplicating the rings won't change this ratio. To get closer to the hardware's 9:1 bandwidth ratio, we could reduce more data locally over NVLink before sending the partial sums over RDMA. Interested readers could prompt LLM agents to know more about this.

## Kernel-Proxy Interaction

**Shared step counters:** To coordinate the use and free of RDMA scratch buffers, the kernel and the proxy share two step counters, `head` and `tail`, for each connection. Such shared step counters can be achieved by using `cudaMallocHost`. Think of the scratch buffer as a circular FIFO. Its producer advances `tail` to publish data, and its consumer advances `head` to return space.

* <u>On the send side,</u> GPU a is the producer. It records the byte count in `connFifo`, writes the partial sum, and uses a system-scope fence before publishing `tail` [^simple]. The send proxy [^send] checks both the size and `tail`. Only after the NIC finishes reading the send buffer can the proxy advance `head` and let GPU a overwrite it.
* <u>On the receive side,</u> the roles are reversed. GPU b's proxy [^recv] advances `tail` once the incoming data is visible to GPU b. GPU b consumes the data and advances `head`. Only then can the proxy offer the same space for another RDMA write.

**Chunks and slices:** as hinted previously, GPU a can send much larger messages to GPU b by reusing the same send buffer. For each RDMA connection in our ring AllReduce, NCCL divides the Simple protocol's default 4 MiB send buffer [^steps] into eight 512 KiB slots (`NCCL_STEPS = 8`). Here, one step corresponds to one buffer slot.

* A **chunk** is the piece of the tensor that GPU a forwards to GPU b in one round on this channel. A full chunk occupies four slots (`ALLREDUCE_CHUNKSTEPS`), or 2 MiB. So two full chunks fill the 4 MiB buffer.
* GPU a splits each full chunk into two 1 MiB **slices**. Each slice occupies two slots (`ALLREDUCE_SLICESTEPS`). The proxy can start sending the first slice while GPU a is still reducing the second.

<figure>
<a href="/distml/02-collective-communication/images/08-fifo.png" aria-label="Open the diagram of GPU a's RDMA send buffer at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/08-fifo.png" width="3840" height="1615" loading="lazy" decoding="async" alt="GPU a's RDMA send buffer initially holds two chunks for GPU b. Chunk 0 contains slices 0 and 1. Chunk 1 contains slices 2 and 3. Each 1 MiB slice occupies two 512 KiB slots. When the proxy advances head from 0 to 2, the kernel reuses slots 0 and 1 for slice 4, the first half of chunk 2, and advances tail from 8 to 10." />
</a>

<figcaption>

In GPU a's RDMA send buffer, slice 4 reuses the two slots that held slice 0.

</figcaption>
</figure>

GPU a can start writing the third chunk as soon as the proxy frees the first slice. Suppose GPU a has written slices 0–3 and no send has completed yet. All eight slots are occupied (`tail = 8`, `head = 0`). Once the send of slice 0 completes, the proxy advances `head` to 2. GPU a can now write slice 4 into slots 0 and 1 and advance `tail` to 10, even if slice 1 is still in flight.

In general, `tail - head` counts the occupied slots. GPU a needs two free slots for the next slice, so it waits in `waitPeer` [^simple] until `tail - head + 2 ≤ 8`. The next slice starts at slot `tail % 8`.

This also explains why a slow receiver can stall a sending GPU. If GPU b stops returning receive space (the Clear to Send or CTS signal that we will cove soon in [proxy operations](#proxy-operations)), GPU a's proxy eventually runs out of destinations. GPU a then fills its own send buffer and waits for space.

## Kernel Primitives

In our four-GPU ring of the last chapter, NCCL can run all three rounds of ReduceScatter and all three rounds of AllGather in one kernel launch per GPU. To implement this, NCCL's `runRing` kernel function [^ring] composes the following primitives. Let's follow GPU a in the ring `a → b → c → d → a`.

* `directSend` sends `a₃` to GPU b.
* `directRecvReduceDirectSend` receives `d₂`, adds `a₂`, and forwards the partial sum to GPU b. GPU a repeats this operation for shard 1.
* `directRecvReduceCopyDirectSend` receives `b₀ + c₀ + d₀`, adds `a₀`, writes `s₀` to its output, and sends `s₀` to GPU b. This one primitive finishes ReduceScatter and starts AllGather.
* `directRecvCopyDirectSend` saves and forwards `s₃` and then `s₂`. Finally, `directRecv` saves `s₁`. There is no need to forward `s₁` to GPU b since GPU b computed it in the first place.

These primitives share the same inner loop [^simple]. To forward `a₂ + d₂`, `waitPeer` waits for data from GPU d and free space toward GPU b. The worker threads call `reduceCopy` to add the two inputs directly into the outgoing slice. After a barrier, `postPeer` returns space to GPU d and publishes the slice to GPU a's proxy. The `direct` prefix allows direct peer access when available. On our RDMA hop, the proxy still posts the write.

**Group operations:** We can also group several `ncclSend` and `ncclRecv` calls into one kernel launch. Here, each GPU exchanges data with both neighbors, using a separate buffer for each transfer.

```cpp
ncclGroupStart();
ncclSend(toPrev,   count, ncclFloat, prev, comm, stream);
ncclRecv(fromNext, count, ncclFloat, next, comm, stream);
ncclSend(toNext,   count, ncclFloat, next, comm, stream);
ncclRecv(fromPrev, count, ncclFloat, prev, comm, stream);
ncclGroupEnd();
```

Without grouping [^groups], all four GPUs could wait in the first send, with the matching receives queued behind it on the same stream. NCCL can fuse the grouped calls into one kernel and assign different warps [^warps] to sends and receives so they make progress together. It can also aggregate several collectives in one launch. A group can still span multiple launches if the work descriptors exceed the planner's budget [^plan].

## Proxy Operations

GPU a's proxy needs both the partial sum and a free destination before it can post the RDMA write. The send `tail` tells the proxy that `a₂ + d₂` is ready. Writing it to GPU b too early could overwrite data that GPU b is still reading.

Let's follow the first slice of `a₂ + d₂` from GPU a to GPU b. We use one data QP and show the case where the NIC sends the payload and notification separately.

<figure>
<a href="/distml/02-collective-communication/images/08-transfer.png" aria-label="Open the NET/IB transfer diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/08-transfer.png" width="3840" height="2010" loading="lazy" decoding="async" alt="The proxy on GPU a's server waits for the send tail and a clear-to-send message from GPU b's server. The NICs transfer the slice and send a notification. The sender releases the source after send completion. The receiver orders the incoming writes before signaling GPU b, which releases its slots after consumption." />
</a>

<figcaption>

One slice on the NET/IB path. The blue arrows show the payload.

</figcaption>
</figure>

* <u>Clear to send (CTS):</u> GPU b's proxy calls `ncclIbIrecv` [^cts] with a free destination. It makes sure a receive WQE is posted for the incoming notification and uses an RDMA write to put the destination address, `rkey`, size, tag, and sequence number into the sender's CTS FIFO. This can happen before GPU a finishes the reduction.
* <u>RDMA write:</u> Once GPU a publishes the slice, its proxy calls `ncclIbIsend` [^isend]. If the expected CTS entry hasn't arrived, the call returns a null request and the proxy retries later. Once the entry matches, the sender's NIC can read the partial sum from GPU a's HBM and write it to GPU b's memory.
* <u>Write with immediate:</u> A plain RDMA write does not generate a receive CQE on the remote NIC. In `ncclIbMultiSend` [^imm], the last WQE uses `IBV_WR_RDMA_WRITE_WITH_IMM` to notify GPU b's proxy. For a single transfer, this WQE can carry the payload itself. With adaptive routing, NCCL can send the bulk data first and follow it with a zero-byte write with immediate.
* <u>Flush:</u> A receive CQE alone may be insufficient for a running GPU kernel to see the data. On platforms that need a flush, GPU b's proxy [^recv] can ask the local NIC to issue a one-byte RDMA read [^flush] from GPU b's memory. Once the read completes, the proxy can publish the receive `tail`.

Notice that the sender can reuse its slots as soon as the send completes, even if GPU b hasn't started reading the slice. This is why a one-way transfer needs two independent `head` counters.

## Alternative Architecture (GIN)

In our ring example, the proxy already knows the peer and the sequence of transfers before the kernel produces the first slice. In expert parallelism, we may only know how many tokens to send to each peer after running the router on the GPU. Do we have to copy the token counts back to the CPU to schedule the sends?

MSCCLPP and NCCL's GPU-initiated networking (GIN) let us make this decision inside the CUDA kernel. The host still sets up the connections and registers the buffers. The kernel chooses the peer, the buffer offsets, the number of bytes, and when to issue the transfer.

**MSCCLPP:** Suppose two GPUs each have one slice ready to exchange. In MSCCLPP, we can use a `MemoryChannel` [^memory] over NVLink or a proxy-backed `PortChannel` [^port] over RDMA. With a `PortChannel` bound to the send and receive buffers, one GPU thread on each side can do the following.

```cpp
channel.putWithSignal(dstOffset, srcOffset, bytes);
channel.flush();
channel.wait();
```

* `putWithSignal` combines a `put` and a `signal` in one command to the proxy. The peer gets a semaphore update once the data is ready.
* `flush` waits for our outgoing operation to complete. We can now reuse our source buffer.
* `wait` waits for the incoming signal from the peer. We can now read our receive buffer.

**NCCL GIN:** We can write the same exchange with NCCL's device API [^gin]. Assume two ranks, one thread per GPU, separate symmetric send and receive windows, and a dedicated signal initialized to zero on each GPU. Before launch, the host registers both windows and creates `devComm` with GIN connectivity and one signal per rank. Both GPUs use the same code with `peer` set to the other rank.

```cpp
ncclGin gin{devComm, 0};
gin.put(ncclTeamWorld(devComm), peer,
        recvWin, dstOffset, sendWin, srcOffset, bytes,
        ncclGin_WeakSignalInc{0});
gin.flush(ncclCoopThread());
gin.waitSignal(ncclCoopThread(), 0, 1);
```

The sender increments signal 0 on its peer. Each GPU waits for its own signal 0 to reach 1. A weak signal [^signal] suffices because it is attached to the only incoming `put`. Notice that `gin.flush` lets us reuse the source buffer, while the `NET/IB` flush above makes incoming writes visible to the receiving GPU.

**Buffer reuse:** If we repeat the exchange, our kernel needs to track the expected signal value and wait for the peer to finish reading before overwriting the same destination. For example, GPU b can signal GPU a after consuming the slice. That signal plays the role of the receive `head` in the earlier example.

**Direct and proxy-based IBGDA:** As we saw in the [IBGDA chapter](/distml/gpu-communication/ibgda/), a GPU can initiate a transfer with or without a host proxy. With NCCL's GDAKI backend [^backend], GPU threads post work directly to the NIC. With the proxy backend, they enqueue commands for a CPU thread to post. In either case, we can now write the collective as a CUDA kernel. For example, the kernel can dispatch a batch of tokens as soon as it has enough tokens for a peer. We will discuss this in the [DeepEP chapter](/distml/collective-communication/deepep/).

## Remark

NCCL's implementation is very complex, partly because it needs to support legacy GPU devices (e.g., those that do not support NVLink or GPUDirect RDMA) and also because it adopts a split-control design mixing kernel and proxy control.
If you just want to do collective communication among Hopper, Blackwell, or Rubin GPUs, I would suggest starting with MSCCLPP or NCCL's device API and implementing these collectives as more maintainable standalone kernels rather than directly modifying NCCL.
Implementing a collective as a kernel can greatly reduce your maintenance burden and even bring you performance and numerical benefits. For example, NCCL already has a direct AllReduce kernel [^sym] for GPUs that can access each other's memory. With our own kernel, we can also choose how to sum the inputs, e.g., using the [compensated summation from the last chapter](/distml/collective-communication/algorithms/#numerical-precision).

## References

[^rccl]: AMD. [ROCm Communication Collectives Library (RCCL)](https://rocm.docs.amd.com/projects/rccl/en/latest/) and [RCCL source](https://github.com/ROCm/rocm-systems/tree/develop/projects/rccl).
[^enqueue]: NVIDIA. [NCCL 2.32.7 release notes](https://docs.nvidia.com/deeplearning/nccl/release-notes/rel_2-32-7.html) and [`ncclAllReduce` entry point](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/collectives.cc#L192-L211).
[^comm]: NVIDIA. *NCCL User Guide*, [Creating a Communicator](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html).
[^kernel]: NVIDIA. NCCL 2.32.7, [launch grid](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/enqueue/enqueue.cc#L1959-L1962) and [channel assignment and work loop](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/common.h#L430-L500).
[^p2p]: NVIDIA. NCCL 2.32.7, [shareable memory and IPC handles](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/p2p.cc#L224-L265) and [P2P proxy setup](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/p2p.cc#L697-L762).
[^net]: NVIDIA. NCCL 2.32.7, [network buffer allocation and registration](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net.cc#L931-L1036).
[^proxy]: NVIDIA. NCCL 2.32.7, [submitting proxy work](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/enqueue/enqueue.cc#L1560-L1612), [proxy progress thread creation](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/proxy.cc#L1488-L1531) and [proxy sharing](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/init.cc#L1844-L1855).
[^qp]: NVIDIA. *NCCL User Guide*, [`NCCL_IB_QPS_PER_CONNECTION`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-ib-qps-per-connection).
[^h100]: NVIDIA. *DGX H100/H200 User Guide*, [System specifications](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html).
[^simple]: NVIDIA. NCCL 2.32.7, [`waitPeer`, `postPeer`, and `genericOp`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_simple.h#L104-L298) and [receive and send step pointers](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_simple.h#L485-L560).
[^send]: NVIDIA. NCCL 2.32.7, [`sendProxyProgress`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net.cc#L1327-L1487).
[^recv]: NVIDIA. NCCL 2.32.7, [`recvProxyProgress`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net.cc#L1495-L1776).
[^steps]: NVIDIA. NCCL 2.32.7, [default buffer size](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/init.cc#L1011-L1030), [`NCCL_STEPS`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/device.h#L26), and [AllReduce slice and chunk sizes](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/coll_sizes.h#L16-L17).
[^ring]: NVIDIA. NCCL 2.32.7, [`runRing`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/all_reduce.h#L14-L83) and [Simple protocol specialization](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/all_reduce.h#L227-L233).
[^groups]: NVIDIA. *NCCL User Guide*, [Group Calls](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/groups.html) and [Point-to-point Communication](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html).
[^warps]: NVIDIA. NCCL 2.32.7, [warp assignment in the SendRecv kernel](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/sendrecv.h#L98-L175).
[^plan]: NVIDIA. NCCL 2.32.7, [scheduling collective and point-to-point tasks into kernel plans](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/enqueue/enqueue.cc#L1772-L1846).
[^cts]: NVIDIA. NCCL 2.32.7, [`ncclIbPostFifo` and `ncclIbIrecv`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L393-L565).
[^isend]: NVIDIA. NCCL 2.32.7, [`ncclIbIsend` and CTS matching](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L275-L387).
[^imm]: NVIDIA. NCCL 2.32.7, [`ncclIbMultiSend` and the final write with immediate](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L83-L160).
[^flush]: NVIDIA. NCCL 2.32.7, [`ncclIbIflush`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/p2p.cc#L571-L608) and [one-byte read setup](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/connect.cc#L1426-L1438).
[^memory]: Microsoft. MSCCL++, [MemoryChannel device interface](https://github.com/microsoft/mscclpp/blob/feda3385954a1558cbfb1afd6356bcd744bbce8c/include/mscclpp/memory_channel_device.hpp#L23-L114).
[^port]: Microsoft. MSCCL++, [PortChannel device interface](https://github.com/microsoft/mscclpp/blob/feda3385954a1558cbfb1afd6356bcd744bbce8c/include/mscclpp/port_channel_device.hpp#L43-L159) and [AllGather example](https://github.com/microsoft/mscclpp/blob/feda3385954a1558cbfb1afd6356bcd744bbce8c/test/mscclpp-test/allgather_test.cu#L32-L51).
[^gin]: NVIDIA. NCCL 2.32.7, [GIN AlltoAll kernel and host setup](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/examples/06_device_api/02_alltoall_gin/c/main.cu#L74-L202).
[^signal]: NVIDIA. *NCCL User Guide*, [GIN signals and counters](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/device_gin.html#signals-and-counters).
[^backend]: NVIDIA. NCCL 2.32.7, [GIN backends](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/userguide/source/api/device_setup.rst#L353-L372).
[^sym]: NVIDIA. NCCL 2.32.7, [`AllReduce_RSxLD_AGxST` symmetric kernel](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/symmetric/all_reduce.cuh#L265-L430) and [algorithm registry](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/config/algorithm_registry.cc#L58).
