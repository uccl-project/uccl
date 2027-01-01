---
slug: kernel-fusion/buffer-management
title: "Buffer Management"
author: "Yang Zhou and the UCCL community"
completed: "2027-01"
description: ""
part: 4
order: 4
---

## Introduction

In [Chapter 18](/distml/kernel-fusion/signaling/), GPU 0 wrote a tile into GPU 1's memory and signaled that it was ready. Suppose GPU 1 starts the GEMM and GPU 0 immediately overwrites the tile. Even if we get the signaling exactly right, GPU 1 may end up multiplying the first half of one tile and the second half of another!

One solution is to allocate a different buffer for every tile. The `32,768 × 32,768` BF16 activation matrix in [Chapter 17](/distml/kernel-fusion/tile-level-overlapping/) takes 2 GiB per GPU. Do we really need another 2 GiB of scratch space just to pipeline the transfers?

This chapter will cover how we register a communication buffer, how we reuse it safely, and how MSCCL++ pipelines ReduceScatter and AllGather in a single AllReduce kernel.

## Registered Communication Buffers

**Which buffers do we register?** Suppose GPU 0 wants to write into GPU 1's memory. A pointer returned by `cudaMalloc` in GPU 1's process tells neither GPU 0's process nor a remote NIC how to access that memory.

* <u>Within a node:</u> With CUDA IPC [^ipc], GPU 1's process exports a handle to the allocation. GPU 0's process opens the handle with `cudaIpcOpenMemHandle` and gets a pointer it can use to access GPU 1's memory. For multicast, we can instead bind physical allocations on several GPUs to a multicast object [^mc].
* <u>Across nodes:</u> Recall the memory region in [Chapter 2](/distml/gpu-communication/rdma/). In a GPUDirect RDMA write, the sending NIC needs access to the source buffer, and the receiving NIC needs write access to the destination buffer. With verbs [^verbs], the sender supplies a local key for the source and the remote address and `rkey` for the destination.

**Register once, reuse many times:** Pinning GPU memory for RDMA can be expensive [^rdma]. We can allocate a scratch buffer during initialization, register it, exchange the handles once, and pass different offsets to successive transfers. We must keep the allocation and its mappings alive until all outstanding accesses finish. Reallocating memory at the same virtual address doesn't make an old registration valid again.

**Can we skip the scratch buffer?** For AllGather + GEMM, we can write the incoming rows directly into the GEMM input if the layout matches and the destination is accessible to the sender. This saves a copy. For ReduceScatter, four GPUs may contribute to the same output element. Four ordinary stores to that address would overwrite one another. We can stage the contributions separately and then reduce them, as we'll see below.

## Double Buffering

**We need a signal in each direction to reuse a slot.** Let's send four tiles, A through D, from GPU 0 to GPU 1. We call a reusable region large enough for one tile a *slot*.

* <u>Ready:</u> GPU 0 finishes writing A into slot 0 and signals GPU 1. GPU 1 can now read A.
* <u>Free:</u> Once GPU 1 finishes reading A, it signals GPU 0. GPU 0 can now overwrite slot 0 with B.

**Double buffering lets us send B while GPU 1 reads A.** We put A and C in slot 0, and B and D in slot 1. GPU 0 only needs to wait for GPU 1 to finish reading A when it wants to send C.

<figure>
<a href="/distml/04-kernel-fusion/images/19-double-buffer.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/19-double-buffer.png" width="3840" height="1570" loading="lazy" decoding="async" alt="Blue boxes write tiles A through D into numbered slots. Orange boxes read them. With two slots the write of B overlaps the read of A." />
</a>

<figcaption>

Blue arrows signal ready. Orange arrows signal free.

</figcaption>
</figure>

**When does a read finish?** Suppose GPU 1 copies A from the communication buffer in HBM into shared memory. As soon as that copy completes, GPU 1 can release the HBM slot and continue computing with the shared memory copy. If another thread block still reads A from HBM, we have to wait for it as well.

## Multi-Stage Pipelining

**A circular buffer generalizes double buffering to `D` slots.** Iteration `i` uses slot `i % D`. With two slots, iterations 0, 2, and 4 all use slot 0. How does the consumer distinguish their signals?

We can number the uses of each slot separately. The pseudocode below uses one producer and one consumer. Each wait checks for the indicated value using the acquire semantics from Chapter 18.

```cpp
// Producer and consumer run independently, in increasing order of i.
// free[s] starts at 0, and ready[s] starts at 0.
int s = i % D;
int round = i / D;

// Producer
wait_acquire(free[s], round);
write_slot_and_wait(s, i);
store_release(ready[s], round + 1);

// Consumer
wait_acquire(ready[s], round + 1);
read_slot_and_wait(s, i);
store_release(free[s], round + 1);
```

For example, with `D = 2`, iteration 2 uses slot 0 for the second time. The producer waits for `free[0] == 1` before writing C. The consumer waits for `ready[0] == 2` before reading C. Even if the producer runs much faster, it cannot overwrite C until the consumer publishes `free[0] = 2`.

**How much data goes into one slot?** The GEMM tile size and the RDMA message size need not match. In UCCL-Fuse [^fuse], one GroupGEMM tile produces 256 BF16 elements for each of 128 tokens. A single token's slice is only `256 × 2 = 512 B`. For example, batching 32 such slices for the same destination gives us a 16 KiB RDMA write. This reduces the number of writes but makes the first slice wait for the rest of the batch.

## Case Study — MSCCL++ AllReduce

**One slot can hold data for multiple stages.** Let's look at the pipelined ReduceScatter (RS) + AllGather (AG) kernel in MSCCL++ [^rsag]. We'll use the four GPUs from [Chapter 7](/distml/collective-communication/algorithms/). In each iteration, GPU a contributes `a₀, a₁, a₂, a₃`, GPU b contributes `b₀, b₁, b₂, b₃`, and so on. GPU a owns the reduction of shard 0.

**Scratch layout:** MSCCL++ registers the scratch buffer with `Transport::CudaIpc` [^reg] and exchanges handles with the other GPUs. Each slot has two regions, one for incoming contributions and one for incoming sums. The figure shows two slots on GPU a.

<figure>
<a href="/distml/04-kernel-fusion/images/19-scratch-layout.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/19-scratch-layout.png" width="3840" height="1684" loading="lazy" decoding="async" alt="Slot 0 has space for b₀, c₀, d₀ in its RS region and s₁, s₂, s₃ in its AG region. GPU a reads a₀ directly and writes s₀ to its output." />
</a>

<figcaption>

MSCCL++ [^rsag] reads a₀ and writes s₀ directly, leaving two entries unused.

</figcaption>
</figure>

**Three groups of CUDA thread blocks (CTAs) work on the same slot in turn.** Let's follow iteration 0.

* <u>PUT:</u> GPU b writes `b₀` into GPU a's RS region at the position reserved for **sender b**. GPUs c and d do the same with `c₀` and `d₀`. Meanwhile, GPU a sends `a₁`, `a₂`, and `a₃` to GPUs b, c, and d, respectively.
* <u>REDUCE:</u> GPU a reads `a₀` from its input and adds the three contributions to get `s₀ = a₀ + b₀ + c₀ + d₀`. It writes `s₀` to its output and to the AG region of every peer at the position reserved for **owner a**.
* <u>RECV:</u> GPU a copies `s₁`, `s₂`, and `s₃` from its AG region into its output. It now has all four sums and can return the slot to PUT.

**Why doesn't a fast PUT overwrite a slow RECV?** Each PUT block starts with `D` credits, one per slot. It spends one credit per iteration. The corresponding RECV block returns a credit after the copy. Local semaphores coordinate the three groups, while peer signals and waits [^rsag] make sure remote writes are ready before each group reads them.

## Performance Evaluation

**How many slots do we need to keep all three groups busy?** Let's first count time steps. Suppose PUT, REDUCE, and RECV each take one step and can run concurrently on different iterations. A slot stays occupied until RECV finishes. The following timeline is a model for six iterations.

<figure>
<a href="/distml/04-kernel-fusion/images/19-pipeline.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/19-pipeline.png" width="3840" height="1909" loading="lazy" decoding="async" alt="Two slots leave PUT idle at times 2 and 5. With three slots PUT issues one iteration per time step and the last RECV ends at time 8." />
</a>

<figcaption>

At time 2, a third slot lets PUT start iteration 2 while RECV finishes iteration 0.

</figcaption>
</figure>

* <u>One slot:</u> Each iteration takes three steps, so six iterations take `6 × 3 = 18` steps.
* <u>Two slots:</u> PUT starts at times 0, 1, 3, 4, 6, and 7. The last RECV finishes at time 10.
* <u>Three slots:</u> PUT starts a new iteration every step. We finish at time `6 + 2 = 8`. A fourth slot saves no time in this model.

**Depth and message size compete for the same memory.** Suppose each of the four shards is 64 KiB. One slot takes `2 × 4 × 64 KiB = 512 KiB`, including the two unused entries. With 1 MiB of scratch per GPU, we get two slots. Halving the shard size gives us four slots, but we now need twice as many iterations to process the same input.

In our RDMA batching experiments [^fuse], GroupGEMM + Combine benefited the most from batching its small slices. GEMM + AllReduce already produced large tiles and benefited little. When tuning a pipeline, we should fix the total input size and time the complete operation as we vary the transfer size and depth.

## Remark

A third slot helped because we had three groups of CTAs that could make progress at the same time. If the RECV blocks never get to run, even a hundred slots will eventually fill up. In [Chapter 20](/distml/kernel-fusion/sm-scheduling/), we'll see how to divide the GPU among these groups.

## References

[^ipc]: NVIDIA, [CUDA Runtime API, Device Management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html), `cudaIpcGetMemHandle`, `cudaIpcOpenMemHandle`, and `cudaIpcCloseMemHandle`.
[^mc]: NVIDIA, [CUDA Programming Guide, Virtual Memory Management](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/04-special-topics/virtual-memory-management.html), multicast mappings and the `all_reduce_norm_barrier_kernel` example.
[^verbs]: rdma-core, [`ibv_reg_mr` and `ibv_dereg_mr`](https://github.com/linux-rdma/rdma-core/blob/master/libibverbs/man/ibv_reg_mr.3), memory registration, access flags, and keys.
[^rdma]: NVIDIA, [GPUDirect RDMA](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html), “Lazy Unpinning Optimization” and “Registration Cache.”
[^fuse]: Xingyu Xiang et al., *UCCL-Fuse: Multi-GPU Fused Kernels for LLM Inference over RDMA*, preprint. The paper and code will be publicly available soon.
[^rsag]: Microsoft MSCCL++, `ecc40039`, [pipelined ReduceScatter and AllGather](https://github.com/microsoft/mscclpp/blob/ecc40039b54c9424235ba332d9160d773118e868/src/ext/collectives/allreduce/allreduce_rsag_pipeline.cu#L57-L219).
[^reg]: Microsoft MSCCL++, `ecc40039`, [scratch buffer registration and handle exchange](https://github.com/microsoft/mscclpp/blob/ecc40039b54c9424235ba332d9160d773118e868/src/ext/collectives/allreduce/allreduce_rsag_pipeline.cu#L256-L277).
