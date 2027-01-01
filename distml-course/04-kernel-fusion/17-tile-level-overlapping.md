---
slug: kernel-fusion/tile-level-overlapping
title: "Tile-Level Overlapping"
author: "Dezhen Lu, Yang Zhou, and the UCCL community"
completed: "2026-12"
description: ""
part: 4
order: 2
---

## Introduction

Recall [two-batch overlapping (TBO)](/distml/kernel-fusion/two-batch-overlapping/) [^tbo] from Chapter 16. While we dispatch the tokens of microbatch A, we run attention for microbatch B. TBO thus overlaps computation and communication from different microbatches.
However, kernel launches and cross-microbatch synchronization can be costly, especially as GPU compute throughput and HBM bandwidth increase. TBO works at a coarse granularity, and we may need hundreds of tokens per microbatch to offset this overhead.

Now let's look inside a single microbatch. If the first 128 tokens for an expert have already arrived, we can start computing on them.
Consider that a GEMM already divides its output matrix into small blocks called *tiles*. We can start computing one tile as soon as its inputs are ready, while the GPU is still receiving the inputs for other tiles. We call this *tile-level overlapping* [^flux], which works even with a single microbatch.
At this finer granularity, we usually cannot afford the overhead of launching and synchronizing kernels for each tile. When we need to communicate across NVLink domains, we typically use [IBGDA](/distml/gpu-communication/ibgda/) to let the GPU initiate the transfers.

I also want to clarify that tile-level overlapping does not necessarily mean using a megakernel, which, for example, can fuse the whole forward pass [^together] into a single kernel and may stress the GPU's instruction cache [^muse]. Tile-level overlapping is simply a kernel programming paradigm that works well for overlapping computation and communication to hide communication overhead.

Now, let's use the MLP in [Chapter 12](/distml/ml-parallelism/tensor-parallelism/) as an example to illustrate how tile-level overlapping works. We'll use our own mKernel [^paper], a library of fused GPU kernels, to see how we can overlap AllGather with the column-parallel GEMM. For the row-parallel GEMM, we'll cover both ReduceScatter with Megatron SP and AllReduce with standard TP. Finally, we'll compare mKernel with cuBLAS + NCCL for all three operations.

## AllGather + GEMM

Megatron SP splits the activation matrix `A` by rows, while the column-parallel GEMM splits the weight matrix `B` by columns. To compute `C = A @ B`, each GPU needs all of `A` but only its own columns of `B`.

**Setup:** Suppose we have two nodes, each with eight GPUs numbered 0–7. The full matrices `A`, `B`, and `C` each have shape `32,768 × 32,768` (rows × columns). We use BF16 for both inputs.

* <u>Activations:</u> Each row of `A` represents one token. Each GPU starts with `32,768 / 16 = 2,048` consecutive rows (128 MiB). AllGather gives each GPU the full 2 GiB of `A`.
* <u>Weights and outputs:</u> Each GPU holds 2,048 consecutive columns of `B` and computes the corresponding columns of `C`. Each vertical strip in the figure represents one GPU's `32,768 × 2,048` shard.

<figure>
<a href="/distml/04-kernel-fusion/images/17-tiles.png" aria-label="Open the AllGather + GEMM diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-tiles.png" width="3840" height="2150" loading="lazy" decoding="async" alt="AllGather replicates A across 16 GPUs. Each GPU owns matching columns of B and C. Dashed lines connect the full matrices to the enlarged tiles below. GPU 1 loads a 128 × 64 block from GPU 0’s NVLink tile and multiplies it by a 64 × 256 weight block. After 512 steps it has a 128 × 256 output tile." />
</a>

<figcaption>

AllGather + GEMM: GPU 1 uses rows from GPU 0 with its own columns of `B`.

</figcaption>
</figure>

**Computing the first output tile:** Let's follow GPU 1 on node 0. It owns columns 2,048–4,095 of `B` and `C`. To compute its first output tile, `C[:128, 2048:2304]`, GPU 1 needs the first 128 rows of `A` from GPU 0 over NVLink. It already has the corresponding weights.

* <u>First step:</u> The `256 × 128` NVLink tile contains four input blocks, each spanning 128 tokens and 64 features per token. GPU 1 loads the top-left `128 × 64` block [^tiles] of `A` (16 KiB) and multiplies it by its local `64 × 256` weight block `B[:64, 2048:2304]`.
* <u>Remaining steps:</u> We move 64 columns to the right in `A` and 64 rows down in `B` each time. After accumulating `32,768 / 64 = 512` partial products, we have one complete `128 × 256` output tile.

**AllGather across two nodes:** The first 256 rows of `A` start on GPU 0 of node 0, and all 16 GPUs need them.

* <u>Across nodes:</u> mKernel sends 128 full rows per RDMA data write [^writes], or `128 × 32,768 × 2 = 8 MiB`. GPU 0 on node 0 thus sends the first 256 rows to GPU 0 on node 1 in two writes.
* <u>Within node 0:</u> At the same time, GPU 0 multicasts these rows over NVLink [^gather] to all eight GPUs on node 0, one `256 × 128` tile (64 KiB) at a time. GPU 1 can start its GEMM as soon as the first tile arrives.
* <u>Within node 1:</u> Once both writes arrive, GPU 0 on node 1 multicasts the same tiles [^phase2] to all eight GPUs on that node. We need no additional RDMA writes for the other seven GPUs.

**Why send 8 MiB at a time?** Sending each 16 KiB block separately would require `128 MiB / 16 KiB = 8,192` RDMA writes per GPU. At 8 MiB per write, we need only 16 data writes. This saves work for the proxy and NIC, but the receiver waits longer for the first block.

**Overlapping AllGather with GEMM:** With separate kernels on the same CUDA stream, the GEMM waits for the entire AllGather. In contrast, with mKernel, both nodes compute on local rows while their NICs exchange the two halves of `A`.

* <u>Starting RDMA early:</u> A small kernel [^prologue] queues RDMA writes for proxy-based IBGDA without waiting for NVLink. While the NIC transfers the data, the main kernel [^aggemm] assigns some SMs to NVLink communication and the rest to the GEMM.
* <u>Computing local rows first:</u> If both nodes started at row 0, node 1 would have to wait for node 0. Since output tiles are independent, mKernel [^order] starts by computing rows 0–16,383 of `C` on node 0 and rows 16,384–32,767 on node 1. This gives RDMA time to deliver the other half of `A`.

<figure>
<a href="/distml/04-kernel-fusion/images/17-timeline.png" aria-label="Open the AllGather + GEMM timeline at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-timeline.png" width="3840" height="1440" loading="lazy" decoding="async" alt="A small GPU kernel queues RDMA writes. The CPU proxy starts posting them before the fused kernel starts. NVLink distributes local rows first so the GPU can compute on them while remote rows arrive." />
</a>

<figcaption>

AllGather + GEMM: RDMA can start before NVLink and overlap computation on local rows.

</figcaption>
</figure>

### Dependencies and Synchronization

**When can GPU 1 read a tile?** Recall GPU 1's first output tile on node 0. GPU 0 is the *producer* of the first NVLink tile, and GPU 1's GEMM is a *consumer*. GPU 1 must wait for a signal from GPU 0 before reading the tile.

* <u>Producer:</u> A communication SM [^gather] on GPU 0 uses the Tensor Memory Accelerator (TMA) to multicast the tile from shared memory. Since the store is asynchronous, the SM waits for it to finish and executes a system-wide fence before incrementing the tile's counter on all eight GPUs.

```cpp
tma::store_async(G.A, A_smem[warp_id], {global_row_idx, col_idx});
tma::store_async_wait();
__threadfence_system();
signal_all(G.barrier, {0, global_row_idx, col_idx}, 1);
```

* <u>Consumer:</u> The load warp [^load] on GPU 1 waits for the corresponding counter to reach 1 before loading the input. One NVLink tile covers two 128-row blocks and two 64-column steps. This explains both divisions by two in the simplified loop below.

```cpp
// Local rows only. row_idx counts 128-row blocks of A.
for (int red_idx = 0; red_idx < num_iters; ++red_idx) {
    if (red_idx % 2 == 0)
        wait(G.barrier, {0, row_idx / 2, red_idx / 2}, G.dev_idx, 1);
    // Load the next 64 columns of A and 64 rows of B into shared memory.
}
```

**When are remote rows ready?** Now follow the first 256 rows of `A` on node 1. GPU 0 waits for both RDMA arrival flags [^phase2] to match the current launch number, or *epoch* [^epoch]. It then multicasts these rows over NVLink in `32,768 / 128 = 256` tiles. When can GPU 1 start computing on these rows?

* <u>By default:</u> All 256 tiles share one counter [^remote]. GPU 1 waits for all 256 tiles to arrive before starting the GEMM on these rows.
* <u>Per tile:</u> With `AG_GEMM_REMOTE_READY_PER_COL=1` [^skip], each NVLink tile has its own counter. As soon as `A[:256, :128]` arrives, GPU 1 can multiply it by the first 128 rows of its shard of `B` while GPU 0 multicasts the remaining tiles.

**Ordering the data and the signal:** How does GPU 0 on node 1 know that each 128-row block is ready to multicast?

* <u>InfiniBand:</u> The sender's CPU proxy [^ibflag] posts two RDMA writes on the same RC QP, first the 8 MiB of data and then a 4-byte arrival flag.
* <u>AWS EFA:</u> Separate writes may arrive out of order. The sender uses `write-with-imm` to identify the block, and the receiving proxy [^efaflag] sets its flag after polling the completion for that write.

## GEMM + ReduceScatter

The row-parallel down projection in Chapter 12 reverses the dependency in AllGather + GEMM. As soon as the GEMM produces a partial tile, ReduceScatter can start reducing it.

**Setup:** On the same 16 GPUs, we split `A` by columns and `B` by rows.

* <u>Inputs:</u> Each GPU holds a `32,768 × 2,048` shard of `A` and the corresponding `2,048 × 32,768` shard of `B`.
* <u>Output:</u> Each GPU computes a partial sum for every element of `C`. ReduceScatter adds the 16 partial sums for each element and leaves each GPU with its share of `C`.

<figure>
<a href="/distml/04-kernel-fusion/images/17-row-parallel.png" aria-label="Open the GEMM + ReduceScatter diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-row-parallel.png" width="3840" height="1940" loading="lazy" decoding="async" alt="GPU 1 on node 0 holds the second column shard of A and the second row shard of B. Their product contributes to every element of C. The enlarged blocks show how four adjacent partial tiles form a chunk." />
</a>

<figcaption>

GEMM + ReduceScatter: GPU 1 contributes to every output tile.

</figcaption>
</figure>

**From a tile to a chunk:** Let's follow GPU 1 on node 0.

* <u>Computing a tile:</u> At each step, GPU 1 multiplies a `128 × 64` input block by a `64 × 256` weight block. Since GPU 1 holds only 2,048 input columns, it takes `2,048 / 64 = 32` steps to compute one `128 × 256` partial tile [^chunks].
* <u>Grouping tiles:</u> To reduce the number of RDMA requests, mKernel groups adjacent tiles in the same row block into a *chunk*. In our example, four tiles form a `128 × 1,024` chunk, which occupies `128 × 1,024 × 2 = 256 KiB` in BF16.

**ReduceScatter across two nodes:** Suppose the final destination of this chunk is GPU 0 on node 1. On each node, GPU 0 collects the local contributions to the chunk. We call that GPU the chunk's local *owner*.

* <u>Within each node:</u> As each GPU finishes a tile, it adds its partial result [^add] to GPU 0's buffer. Once all eight GPUs have contributed all four tiles, GPU 0 has the local sum.
* <u>Across nodes:</u> GPU 0 on node 0 sends its sum `s₀` [^send] over RDMA to GPU 0 on node 1. The receiver adds `s₀` to its local sum `s₁` [^reduce] to get `y` while other SMs compute later tiles.

<figure>
<a href="/distml/04-kernel-fusion/images/17-reducescatter.png" aria-label="Open the GEMM + ReduceScatter diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-reducescatter.png" width="3840" height="1390" loading="lazy" decoding="async" alt="Each node adds eight partial chunks into GPU 0's buffer. Node 0 sends its 256 KiB sum to node 1, where GPU 0 adds the two sums." />
</a>

<figcaption>

GEMM + ReduceScatter: Only GPU 0 on node 1 keeps the reduced chunk.

</figcaption>
</figure>

**Why two levels of counters?** GPU 0 can send a chunk only after all eight GPUs have contributed their four tiles. If each GPU incremented a counter on GPU 0 after every tile, the other seven GPUs would issue `7 × 4 = 28` atomic increments over NVLink per chunk. By counting tiles locally first, mKernel [^rs] cuts this to seven, one per peer.

```cpp
// Each GPU counts its own tiles. The owner counts GPUs.
if (atomicAdd(local_tiles_done, 1) == tiles_per_chunk - 1) {
    __threadfence_system();
    if (atomicAdd(owner_gpus_done, 1) == gpus_per_node - 1)
        atomicOr(owner_ready_word, bit);
}
```

* <u>Counting tiles:</u> Each GPU increments its own `local_tiles_done` after each tile. Since `atomicAdd` returns the old value, only the fourth increment returns 3 and triggers an update to GPU 0's counter.
* <u>Counting GPUs:</u> All eight GPUs, including GPU 0, increment `owner_gpus_done` once each. The last GPU sees 7 and sets the ready bit. GPU 0 can now send the chunk.

**Choosing what to compute first:** If we compute all of GPU 0's rows first, the other seven owners have nothing to send in the meantime. To get all eight NICs busy early, mKernel [^rs-order] schedules one 128-row block for each owner before moving on to the second block for any owner. Each GPU starts with its own rows and cycles through the other owners, spreading NVLink writes across GPUs. Within each block, mKernel schedules the four tiles of a chunk consecutively so the owner can send it as soon as all eight GPUs have contributed.

## GEMM + AllReduce

With standard TP, every GPU needs the down projection's output for every token. Each GPU on a node is responsible for reducing one-eighth of the output. Together, the eight owners multicast their results to perform a local AllGather.

<figure>
<a href="/distml/04-kernel-fusion/images/17-allreduce-layout.png" aria-label="Open the GEMM + AllReduce diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-allreduce-layout.png" width="3840" height="1684" loading="lazy" decoding="async" alt="On node 0, GPU 1 contributes a partial chunk. GPU 0 reduces its 4,096 rows, exchanges node sums, and multicasts the global sum. Each GPU ends up with all 32,768 rows." />
</a>

<figcaption>

GEMM + AllReduce: Each GPU reduces one-eighth of the output and receives the full result.

</figcaption>
</figure>

**AllReduce across two nodes:** Let's follow the same chunk owned by GPU 0 on each node. We can start reducing it while the GEMM computes later chunks.

* <u>Within each node:</u> The eight GPUs on node 0 write their partial results `a₀` through `a₇` to their own buffers. When GPU 0 reads the chunk with `multimem.ld_reduce` [^nvls], NVSwitch returns `s₀ = a₀ + … + a₇`. Similarly, GPU 0 on node 1 gets `s₁ = b₀ + … + b₇`.
* <u>Across nodes:</u> The two owners exchange `s₀` and `s₁` over RDMA. Each computes `y = s₀ + s₁`.
* <u>Multicasting the result:</u> All eight GPUs on each node need `y`, so each owner uses NVSwitch to multicast only the final sum [^publish].

<figure>
<a href="/distml/04-kernel-fusion/images/17-allreduce.png" aria-label="Open the GEMM + AllReduce diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-allreduce.png" width="3840" height="1630" loading="lazy" decoding="async" alt="The two owners use NVSwitch to reduce eight local contributions each. They exchange their sums over RDMA and multicast the final chunk to all eight GPUs on each node." />
</a>

<figcaption>

GEMM + AllReduce: Both nodes compute the same sum and multicast it locally.

</figcaption>
</figure>

## Performance Measurement

**Setup:** The mKernel team [^paper] ran all three operations on two nodes, each with eight H200 GPUs and eight 400 Gb/s ConnectX-7 NICs. We compare their fused kernels with a cuBLAS + NCCL baseline [^baseline] that runs the GEMM and the collective sequentially. The reported throughput [^plot] is the number of BF16 GEMM FLOPs per GPU divided by the elapsed time, including communication.

**Matrix shapes:** Let `M` be the number of tokens. The benchmarks also set the hidden dimension to `M`, so each GPU performs `2 × M × M × (M / 16)` GEMM FLOPs in all three cases.

* <u>AllGather + GEMM:</u> Each GPU gathers all `M` rows of activations and computes `M / 16` output columns. Its GEMM is `[M × M] @ [M × (M / 16)]`.
* <u>GEMM + ReduceScatter or AllReduce:</u> Each GPU computes a partial sum for every output element. Its GEMM is `[M × (M / 16)] @ [(M / 16) × M]`.

<figure>
<a href="/distml/04-kernel-fusion/images/17-throughput.png" aria-label="Open the throughput comparison at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-throughput.png" width="3840" height="3190" loading="lazy" decoding="async" alt="Per-GPU throughput for cuBLAS + NCCL and mKernel. At M = 32,768, the respective results are 367 and 492 TFLOPS for AllGather + GEMM, 364 and 461 for GEMM + ReduceScatter, and 300 and 409 for GEMM + AllReduce." />
</a>

<figcaption>

Throughput per GPU on 16 H200s. A dash marks an unreported matrix size.

</figcaption>
</figure>

**When does fusion help?** At `M = 32,768`, mKernel speeds up AllGather + GEMM by 1.34×, GEMM + ReduceScatter by 1.27×, and GEMM + AllReduce by 1.36×. At `M = 8,192`, the same row-parallel GEMM gives us two different outcomes.

* <u>ReduceScatter:</u> Throughput drops from 89 to 81 TFLOPS per GPU.
* <u>AllReduce:</u> Throughput rises from 73 to 101 TFLOPS per GPU.

Therefore, when choosing a fused kernel, always benchmark the GEMM and its collective together at the matrix sizes your model uses.

## Remark

In Chapter 16, we used another microbatch to keep the GPU busy. Here, even within one microbatch, GPU 1 on node 0 can compute its share of the first 128 rows of `C` while the NICs are still receiving the remote rows of `A`. The hard part is making sure each SM knows which inputs it can safely read and scheduling computation and communication to keep every GPU busy.

In the next three chapters, we'll see how we [signal that a tile is ready](/distml/kernel-fusion/signaling/), when we can [reuse its buffer](/distml/kernel-fusion/buffer-management/), and how we [assign SMs to communication](/distml/kernel-fusion/sm-scheduling/).

## References

[^tbo]: The SGLang Team, [Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism on 96 H100 GPUs](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/), LMSYS Org, May 2025. See “Ablation Study: Two-batch Overlap.”
[^flux]: Li-Wen Chang et al., [FLUX: Fast Software-based Communication Overlap On GPUs Through Kernel Fusion](https://arxiv.org/abs/2406.06858), 2024.
[^together]: Dylan Lim, Reyna Abhyankar, and Simran Arora, [Last year we built megakernels. This year we deleted them: The road to Together Compiler](https://www.together.ai/blog/road-to-together-compiler), Together AI, November 2026. See Part 2.
[^muse]: Pranjal Shankhdhar, [Muse Spark Open Ultrafast: Pushing beyond 1,000 Tokens per second](https://www.lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast/), LMSYS Org, November 2026. See Figures 2 and 3.
[^paper]: Ziming Mao et al., [mKernel: Fast Multi-GPU, Multi-Node Fused Kernels](https://arxiv.org/abs/2609.13585), 2026.
[^tiles]: mKernel, `760bbd8`, [GEMM and NVLink tile shapes](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/operators/ag_gemm/ag_gemm.cuh#L81-L97).
[^prologue]: mKernel, `760bbd8`, [posting the RDMA writes before the fused kernel](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L555-L642).
[^aggemm]: mKernel, `760bbd8`, [AllGather + GEMM kernel](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L489-L505).
[^gather]: mKernel, `760bbd8`, [NVLink gather loop](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L52-L83).
[^writes]: mKernel, `760bbd8`, [one RDMA write per 128-row block](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/operators/ag_gemm/ag_gemm.cuh#L208-L290).
[^phase2]: mKernel, `760bbd8`, [republishing tiles received over RDMA](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L115-L179).
[^order]: mKernel, `760bbd8`, [local tiles before remote tiles](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L217-L259).
[^load]: mKernel, `760bbd8`, [compute load loop](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L370-L401).
[^epoch]: mKernel, `760bbd8`, [waiting for the current epoch](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/operators/ag_gemm/ag_gemm.cuh#L157-L173).
[^remote]: mKernel, `760bbd8`, [waiting for remote rows or individual tiles](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L345-L382).
[^skip]: mKernel, `760bbd8`, [profiling and readiness options](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/operators/ag_gemm/ag_gemm.cuh#L476-L499).
[^ibflag]: mKernel, `760bbd8`, [data write followed by a flag write](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/comm/internode/proxy.h#L1032-L1104).
[^efaflag]: mKernel, `760bbd8`, [flag set by the receiving proxy on EFA](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/comm/internode/proxy_efa.h#L1040-L1070).
[^chunks]: mKernel, `760bbd8`, tile and chunk sizes for [GEMM + ReduceScatter](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/operators/gemm_rs/gemm_rs.cuh#L117-L175) and [GEMM + AllReduce](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/operators/gemm_ar/gemm_ar.cuh#L170-L211).
[^add]: mKernel, `760bbd8`, [adding an output tile into the owner GPU's buffer](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/gemm_rs.cu#L70-L97).
[^send]: mKernel, `760bbd8`, [selecting and sending a ready chunk](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/gemm_rs.cu#L236-L338).
[^reduce]: mKernel, `760bbd8`, [adding a remote contribution to the local sum](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/gemm_rs.cu#L528-L599).
[^rs]: mKernel, `760bbd8`, [per-chunk completion counters in GEMM + ReduceScatter](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/gemm_rs.cu#L903-L947).
[^rs-order]: mKernel, `760bbd8`, [assigning GEMM tasks](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/gemm_rs.cu#L888-L902) and [mapping tasks to row blocks and column tiles](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/operators/gemm_rs/gemm_rs.cuh#L304-L353).
[^nvls]: mKernel, `760bbd8`, [intra-node ReduceScatter with NVSwitch](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/gemm_ar.cu#L263-L342).
[^publish]: mKernel, `760bbd8`, [adding the remote sum and multicasting the result](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/gemm_ar.cu#L1142-L1173).
[^baseline]: mKernel, `760bbd8`, [sequential cuBLAS + NCCL benchmarks](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/bench/nccl_baseline_bench.py#L108-L148).
[^plot]: mKernel, `760bbd8`, ConnectX-7 measurements for [AllGather + GEMM](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/plots/ag_gemm_cx7.png), [GEMM + ReduceScatter](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/plots/gemm_rs_cx7.png), and [GEMM + AllReduce](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/plots/gemm_ar_cx7.png).
