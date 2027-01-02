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

One solution is to allocate a different buffer for every tile. However, in [AllGather + GEMM](/distml/kernel-fusion/tile-level-overlapping/), a full `32,768 × 32,768` BF16 activation matrix takes 2 GiB per GPU. Do we really need another 2 GiB of scratch space just to pipeline the transfers?

To answer this question, we'll look at how we register a communication buffer, how we reuse it safely, and how MSCCL++ pipelines ReduceScatter and AllGather in a single AllReduce kernel.

## Registered Communication Buffers

**Which buffers do we register?** Suppose GPU 0 wants to write into GPU 1's memory. A pointer returned by `cudaMalloc` in GPU 1's process tells neither GPU 0's process nor a remote NIC how to access that memory.

* <u>Within a node:</u> With CUDA IPC [^ipc], GPU 1's process exports a handle to the allocation. GPU 0's process opens the handle with `cudaIpcOpenMemHandle` and gets a pointer it can use to access GPU 1's memory. For multicast, we can instead bind physical allocations on several GPUs to a multicast object [^mc].
* <u>Across nodes:</u> Recall the memory region in [Chapter 2](/distml/gpu-communication/rdma/). In a GPUDirect RDMA write, the sending NIC needs read access to the source buffer, and the receiving NIC needs write access to the destination buffer. With verbs [^verbs], the sender supplies the source address and `lkey` for the local buffer and the destination address and `rkey` for the remote buffer.

**Register once, reuse many times:** Pinning GPU memory for RDMA can be expensive [^rdma]. We can allocate a scratch buffer during initialization, register it, exchange the handles once, and pass different offsets to successive transfers. We must keep the allocation and its mappings alive until all outstanding accesses finish. Note that reallocating memory at the same virtual address doesn't make an old registration valid again.

**Can we skip the scratch buffer?** For AllGather + GEMM, we can write the incoming rows directly into the GEMM input if the layout matches and the destination is accessible to the sender. This saves a copy. For ReduceScatter, four GPUs may contribute to the same output element. However, four ordinary stores to that address would overwrite one another. Instead, we should stage the contributions separately and then reduce them, as we'll see below.

## Double Buffering

**We need a signal in each direction to reuse a slot.** Let's send four tiles, A through D, from GPU 0 to GPU 1. We call a reusable region of the buffer a *slot*. In this example, each slot holds one tile. Double buffering uses two slots. To see why, let's start with just slot 0.

* <u>Ready:</u> GPU 0 finishes writing A into slot 0 and signals GPU 1. GPU 1 can now read A.
* <u>Free:</u> Once GPU 1 finishes reading A, it signals GPU 0. GPU 0 can now overwrite slot 0 with B.

**Double buffering lets us send B while GPU 1 reads A.** GPU 0 writes A and C to slot 0, and B and D to slot 1. It only needs to wait for GPU 1 to finish reading A when it reuses slot 0 for C.

<figure>
<a href="/distml/04-kernel-fusion/images/19-double-buffer.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/19-double-buffer.png" width="3840" height="1570" loading="lazy" decoding="async" alt="With one slot, GPU 0 waits for GPU 1 to read A before writing B. With two slots, GPU 0 writes B to slot 1 while GPU 1 reads A from slot 0." />
</a>

<figcaption>

Blue arrows signal that a tile is ready. Orange arrows signal that a slot is free.

</figcaption>
</figure>

**When does a read finish?** Suppose GPU 1 copies A from the communication buffer in HBM into shared memory. Once the copy completes, GPU 1 can release the HBM slot and continue computing on the copy in shared memory, provided no other thread block still needs to read A from HBM.

## Multi-Stage Pipelining

**A circular buffer generalizes double buffering to `D` slots.** We number tiles A through D from 0 to 3, using `i` as the tile index. Tile `i` uses slot `s = i % D`. With two slots, both A and C use slot 0. So how does GPU 1 tell their signals apart? We use integer division (`round = i / D`) to number the rounds for each slot, starting at 0. A uses slot 0 in round 0, and C uses it in round 1. For each slot, `ready[s]` counts the tiles GPU 0 has finished writing, and `free[s]` counts the tiles GPU 1 has finished reading. Both counters start at 0.

Let's follow the double-buffering example above (`D = 2`). Step 0 shows the initial state of both slots. Each subsequent row shows both slots at the end of a time step, with the updated counters in bold.

| **Step** | **Slot 0** | **(ready, free)** | **Slot 1** | **(ready, free)** |
| :---: | :---: | :---: | :---: | :---: |
| 0 | — | (0, 0) | — | (0, 0) |
| 1 | GPU 0 writes A (round 0) | (**1**, 0) | — | (0, 0) |
| 2 | GPU 1 reads A (round 0) | (1, **1**) | GPU 0 writes B (round 0) | (**1**, 0) |
| 3 | GPU 0 writes C (round 1) | (**2**, 1) | GPU 1 reads B (round 0) | (1, **1**) |
| 4 | GPU 1 reads C (round 1) | (2, **2**) | GPU 0 writes D (round 1) | (**2**, 1) |
| 5 | — | (2, 2) | GPU 1 reads D (round 1) | (2, **2**) |

At the end of step 2, GPU 1 finishes reading A and sets slot 0's free counter to 1. Once GPU 0 sees `free[0] == 1`, it can overwrite A with C in step 3 while GPU 1 reads B from slot 1. GPU 1 waits for `ready[0] == 2` before reading C, so it won't mistake A's signal for C's.

**When can we signal?** Each GPU waits for its own read or write to finish before signaling the other GPU. The following pseudocode uses the acquire and release operations from [Chapter 18](/distml/kernel-fusion/signaling/#signaling-between-gpus).

```cpp
// The producer and consumer each advance their own tile index i from 0.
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

* <u>Producer:</u> `write_slot_and_wait(s, i)` writes tile `i` to slot `s` and waits for the entire write to complete. GPU 0 then sets `ready[s] = round + 1`.
* <u>Consumer:</u> `read_slot_and_wait(s, i)` reads tile `i` from slot `s` and waits for all reads from that slot to complete. GPU 1 can then set `free[s] = round + 1` even if it's still computing on a local copy.

**How much data goes into one slot?** The GEMM tile size and the RDMA message size need not match. In UCCL-Fuse [^fuse], one GroupGEMM tile produces 256 BF16 elements for each of 128 tokens. A single token's slice is only `256 × 2 = 512 B`. For example, batching 32 such slices for the same destination gives us a 16 KiB RDMA write. This reduces the number of writes but makes the first slice wait for the rest of the batch.

## Case Study — MSCCL++ AllReduce

We use MSCCL++ AllReduce [^rsag] as an example because its three stages make it easy to follow a single slot from the first write to the last read. The same principles of pipelining and safe buffer reuse apply to [mKernel](https://github.com/uccl-project/mKernel) and UCCL-Fuse [^fuse].

**One slot can hold data for multiple pipeline stages.** MSCCL++ pipelines ReduceScatter (RS) and AllGather (AG) in a single kernel. We'll use the four GPUs from [Chapter 7](/distml/collective-communication/algorithms/). Each GPU processes one chunk of its input per iteration. We split each chunk into four shards. GPU a contributes `a₀, a₁, a₂, a₃`, GPU b contributes `b₀, b₁, b₂, b₃`, and so on. GPU a owns the reduction of shard 0.

**Scratch layout:** MSCCL++ registers the scratch buffer with `Transport::CudaIpc` [^reg] and exchanges handles with the other GPUs. Each slot has two regions, one for incoming contributions and one for incoming sums. The figure shows three slots on GPU a (`D = 3`) and zooms in on slot 0.

<figure>
<a href="/distml/04-kernel-fusion/images/19-scratch-layout.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/19-scratch-layout.png" width="3840" height="1684" loading="lazy" decoding="async" alt="GPU a has three slots numbered 0, 1, and 2. The enlarged view of slot 0 shows b₀, c₀, and d₀ in the RS region and s₁, s₂, and s₃ in the AG region." />
</a>

<figcaption>

MSCCL++ [^rsag] reads a₀ and writes s₀ directly, leaving two entries unused in each slot.

</figcaption>
</figure>

**Three groups of CUDA thread blocks (CTAs) work on the same slot in turn.** Let's follow iteration 0 through slot 0.

* <u>PUT:</u> GPU b writes `b₀` into GPU a's RS region at the position reserved for **sender b**. GPUs c and d do the same with `c₀` and `d₀`. Meanwhile, GPU a sends `a₁`, `a₂`, and `a₃` to GPUs b, c, and d, respectively.
* <u>REDUCE:</u> GPU a reads `a₀` from its input and adds the three contributions to get `s₀ = a₀ + b₀ + c₀ + d₀`. It writes `s₀` to its output and to the AG region of every peer at the position reserved for **owner a**. In parallel, GPUs b, c, and d reduce their own shards and write `s₁`, `s₂`, and `s₃`, respectively, into their reserved positions in GPU a's AG region.
* <u>RECV:</u> GPU a copies `s₁`, `s₂`, and `s₃` from its AG region into its output. It now has all four sums and can return the slot to PUT.

**What keeps PUT from reusing a slot too early?** Each PUT block starts with `D` credits, one per slot. It spends one credit per iteration. The corresponding RECV block returns a credit once it finishes copying its portion of the slot. Local semaphores coordinate the three groups, while peer signals and waits [^rsag] ensure that REDUCE and RECV read their inputs only after the other GPUs have finished writing them.

## Performance Evaluation

**How many slots do we need to keep all three groups busy?** Let's first count time steps. Suppose PUT, REDUCE, and RECV each take one step and can run concurrently on different iterations. A slot stays occupied until RECV finishes. The following timeline is a model for six iterations.

<figure>
<a href="/distml/04-kernel-fusion/images/19-pipeline.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/19-pipeline.png" width="3840" height="1909" loading="lazy" decoding="async" alt="Two slots leave PUT idle at times 2 and 5. With three slots, PUT starts one iteration per time step, and the last RECV ends at time 8." />
</a>

<figcaption>

At time 2, a third slot lets PUT start iteration 2 while RECV works on iteration 0.

</figcaption>
</figure>

* <u>One slot:</u> Each iteration takes three steps, so six iterations take `6 × 3 = 18` steps.
* <u>Two slots:</u> PUT starts at times 0, 1, 3, 4, 6, and 7. The last RECV finishes at time 10.
* <u>Three slots:</u> PUT starts a new iteration every step. We finish at time `6 + 2 = 8`. A fourth slot saves no time in this model.

Here, the minimum number of slots equals the number of pipeline stages. At time 2, PUT, REDUCE, and RECV work on iterations 2, 1, and 0, respectively. Each of these three in-flight iterations needs its own slot.
More generally, let `L` be the time from the start of PUT to the end of RECV for one slot. If we start a new PUT every `T` time units, we reuse the same slot every `D × T` time units. To avoid waiting for a slot, we need `D × T ≥ L`. The minimum depth is `D_min = ⌈L / T⌉`, or `⌈3 / 1⌉ = 3` in this example.

**Pipeline depth and message size compete for the same memory.** Suppose each of the four shards is 64 KiB. One slot takes `2 × 4 × 64 KiB = 512 KiB`, including the two unused entries. With 1 MiB of scratch space per GPU, we get two slots. Halving the shard size gives us four slots, but we now need twice as many iterations to process the same input.

In the UCCL-Fuse RDMA batching experiments [^fuse], GroupGEMM + Combine benefited the most from batching its small slices. GEMM + AllReduce already produced large tiles and benefited little. When tuning a pipeline, we should keep the total input size fixed and time the entire operation as we vary the transfer size and pipeline depth.

## Remark

So far, we've covered signaling and buffer management in tile-level overlapping.
We've seen different roles for GPU thread blocks, such as PUT, REDUCE, and RECV.
The remaining question is how to assign these roles to the GPU's SMs to overlap computation and communication as efficiently as possible.
In [Chapter 20](/distml/kernel-fusion/sm-scheduling/), we'll see how to divide the work among SMs and warps.

## References

[^ipc]: NVIDIA, [CUDA Runtime API, Device Management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html), `cudaIpcGetMemHandle`, `cudaIpcOpenMemHandle`, and `cudaIpcCloseMemHandle`.
[^mc]: NVIDIA, [CUDA Programming Guide, Virtual Memory Management](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/04-special-topics/virtual-memory-management.html), multicast mappings and the `all_reduce_norm_barrier_kernel` example.
[^verbs]: rdma-core, [`ibv_reg_mr` and `ibv_dereg_mr`](https://github.com/linux-rdma/rdma-core/blob/master/libibverbs/man/ibv_reg_mr.3), memory registration, access flags, and keys.
[^rdma]: NVIDIA, [GPUDirect RDMA](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html), “Lazy Unpinning Optimization” and “Registration Cache.”
[^fuse]: Xingyu Xiang et al., *UCCL-Fuse: Multi-GPU Fused Kernels for LLM Inference over RDMA*, preprint. The paper and code will be publicly available soon.
[^rsag]: Microsoft MSCCL++, `ecc40039`, [pipelined ReduceScatter and AllGather](https://github.com/microsoft/mscclpp/blob/ecc40039b54c9424235ba332d9160d773118e868/src/ext/collectives/allreduce/allreduce_rsag_pipeline.cu#L57-L219).
[^reg]: Microsoft MSCCL++, `ecc40039`, [scratch buffer registration and handle exchange](https://github.com/microsoft/mscclpp/blob/ecc40039b54c9424235ba332d9160d773118e868/src/ext/collectives/allreduce/allreduce_rsag_pipeline.cu#L256-L277).
