---
slug: kernel-fusion/sm-scheduling
title: "SM Scheduling"
author: "Yang Zhou and the UCCL community"
completed: "2027-01"
description: ""
part: 4
order: 5
---

## Introduction

In [Chapter 19](/distml/kernel-fusion/buffer-management/), we gave PUT, REDUCE, and RECV three slots. Suppose all the streaming multiprocessors (SMs) on a GPU are busy running PUT. After three iterations, every PUT thread block is waiting for RECV to return a slot. Where can we run RECV?

We run into the same problem when fusing GEMM with communication. Giving all the SMs to GEMM may give us the fastest GEMM. But if we have to wait for GEMM to finish before starting communication, we lose the very benefit of kernel fusion!

In this chapter, we'll look at two ways of dividing the work, *SM specialization* and *warp specialization*. We'll then put signaling, buffer management, and SM scheduling together to implement GEMM + AllReduce on two nodes.

## SM Specialization

**Assigning work to thread blocks:** In CUDA, all the threads in a thread block (CTA) run on the same SM [^blocks]. We can assign different jobs to different CTAs using `blockIdx.x`. If we keep one CTA resident on each SM for the lifetime of the kernel, assigning a CTA to communication effectively gives it an entire SM.

**An AllReduce example:** Let's take eight GPUs connected by NVSwitch. In Chapter 19, each GPU added up the contributions it received from its peers. The NVLS block pipeline in MSCCL++ [^msblock] offloads this reduction to NVSwitch. On each GPU, three groups of CTAs loop over chunks of the input.

* <u>Copy in:</u> CTAs 0–15 copy the local input into a scratch buffer accessible through NVSwitch. They signal their peers once the data is ready.
* <u>Reduce:</u> CTAs 16–23 reduce this GPU's share of the data across the eight GPUs and multicast the sums back to their scratch buffers. Each reduction CTA handles the work from two input CTAs.
* <u>Copy out:</u> CTAs 24–39 copy the sums from the local scratch buffer into the output and return the slots to the input CTAs.

<figure>
<a href="/distml/04-kernel-fusion/images/20-specialization.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/20-specialization.png" width="3840" height="1335" loading="lazy" decoding="async" alt="The block pipeline assigns 16 CTAs to copy in, eight to reduce, and 16 to copy out. The warp pipeline assigns these roles to 14, four, and 14 warps." />
</a>

<figcaption>

MSCCL++ assigns the same three jobs to CTAs [^msblock] or to warps [^mswarp].

</figcaption>
</figure>

**Can we pick which SM runs CTA 0?** CUDA [^blocks] can schedule CTAs in any order and place several on one SM. The top half of the figure specifies 40 CTA roles. How many SMs they occupy depends on the launch and the resources each CTA uses.

**Making sure every group can run:** If all the resident CTAs wait for a CTA that has yet to start, the kernel can deadlock. In our opening example, adding a fourth slot only postpones the deadlock by one iteration.

* <u>Size the grid:</u> For a persistent kernel, we launch a fixed set of CTAs that repeatedly pick up work. We can use `cudaOccupancyMaxActiveBlocksPerMultiprocessor` [^occ] with the actual block size and dynamic shared memory size to check how many CTAs fit on one SM.
* <u>Guarantee progress:</u> If the algorithm requires all CTAs to be resident together, we can use a cooperative launch [^coop] on a supported GPU and keep the grid within that limit. An ordinary launch alone gives us no such guarantee.

## Warp Specialization

**A communication task may need only a few warps.** For example, polling a completion queue takes very little computation. Dedicating one SM to polling would leave most of its execution units idle. We can assign the polling to a warp and let the other warps on the same SM do useful work.

**Let's revisit the bottom half of the figure.** In the warp pipeline [^mswarp], each CTA has `1,024 / 32 = 32` warps. Warps 0–13 copy data in, warps 28–31 reduce it, and warps 14–27 copy the sums out. The warp IDs tell us who does each job. The barriers tell us when each job can start.

* <u>Before reduction:</u> The 14 input warps wait for the peer signals and meet the four reduction warps at a named barrier. Only these `18 × 32 = 576` threads participate.
* <u>After reduction:</u> The four reduction warps meet the 14 output warps at a second barrier. The input warps can already start copying the next chunk into another slot.

**Why use two barriers?** A CTA-wide `__syncthreads()` would also make the input warps wait for the reduction. Calling it in a branch taken by only 18 warps would be incorrect. A named barrier [^mswarp] lets us synchronize just the warps that share a dependency.

## Combining SM and Warp Specialization

**SM specialization vs. warp specialization:** A GEMM can keep an entire SM busy with tensor core instructions. A few warps may suffice to post RDMA writes. We can use both forms of specialization in the same kernel.

| **What changes?** | **SM specialization** | **Warp specialization** |
| --- | --- | --- |
| Unit of allocation | One SM with a dedicated CTA | One or more warps in a CTA |
| Local handoff | Flags or semaphores between CTAs | Shared memory and barriers within a CTA |
| Resources | Separate SM register files and shared memory | Warps share the SM's register and shared memory budgets |
| Tuning | Move a whole CTA to another job | Adjust warp counts and the corresponding barriers |

**Dispatch + GroupGEMM:** In UCCL-Fuse [^fuse], we launch 132 persistent CTAs on an H200, one per SM. Let's give 120 CTAs to GroupGEMM and 12 to dispatch for illustration. We further divide the warps within each communication CTA.

<figure>
<a href="/distml/04-kernel-fusion/images/20-hybrid.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/20-hybrid.png" width="3840" height="1430" loading="lazy" decoding="async" alt="Of 132 SMs, 120 run GroupGEMM and 12 handle communication. A communication CTA contains RDMA send, RDMA receive, and NVLink fetch warps." />
</a>

<figcaption>

One possible split for Dispatch + GroupGEMM in UCCL-Fuse [^fuse].

</figcaption>
</figure>

* <u>RDMA TX:</u> Send warps post batches of tokens to remote nodes. Each has its own queue pair, so two send warps don't have to agree on who gets the next entry in a send queue.
* <u>RDMA RX:</u> Receive warps poll for completions and signal when all the slices of a batch have arrived, as we saw in [Chapter 18](/distml/kernel-fusion/signaling/).
* <u>NVLink fetch:</u> The GPU hosting an expert fetches the tokens it needs from the receiving GPU. As soon as an input tile is ready, a GroupGEMM CTA can start computing on it.

**Assigning the roles in CUDA:** We use the CTA ID to pick computation or communication. Within a communication CTA, the warp ID selects one of the three jobs.

```cpp
// One persistent grid. Each routine loops over its share of the work.
if (blockIdx.x < num_comm_ctas) {
    int warp = threadIdx.x / 32;
    if (warp < num_tx_warps)
        send_batches();
    else if (warp < num_tx_warps + num_rx_warps)
        receive_batches();
    else
        fetch_tokens_over_nvlink();
} else {
    run_grouped_gemm();
}
```

**The two groups still share the GPU's memory bandwidth.** Putting communication on separate SMs keeps the communication warps from using the GEMM SMs' registers and shared memory [^resources]. Both groups still access HBM. A copy that saturates HBM can slow down GEMM even when they run on different SMs.

## Balancing Computation and Communication

**The slower group determines how fast we can finish tiles.** Suppose one compute CTA processes one tile per time step and one communication CTA supplies ten. Let's assume their rates scale linearly for now.

* <u>126 compute CTAs and 6 communication CTAs:</u> We have enough compute for 126 tiles per step but can only supply 60. Adding more compute CTAs would make us slower!
* <u>120 compute CTAs and 12 communication CTAs:</u> Both groups can now process 120 tiles per step. Giving communication one more CTA would leave us with compute for only 119.

**Where do the CTAs spend their time waiting?** In practice, once we saturate the NIC, doubling the number of send warps won't double the bandwidth. We first look at where the pipeline stalls.

* <u>GEMM waits for input:</u> Check whether batches are waiting to be sent or have already arrived but are waiting for NVLink fetch. Adding send warps helps only in the former case, and only if the NIC still has bandwidth to spare.
* <u>Communication waits for free slots:</u> If the GEMM CTAs are busy consuming the previous tiles, taking SMs away from GEMM can make the wait longer. If the slots are tied up by transfers in flight, try increasing the pipeline depth.

**Tune for the batch size:** In UCCL-Fuse [^fuse], we use Optuna to try 300 configurations for each representative batch size, varying the CTA and warp counts and the RDMA batch size together. At runtime, we use the fastest configuration for the nearest profiled batch size.

## End-to-End Example — GEMM + AllReduce

**Baseline:** Recall the row-parallel GEMM in [Chapter 12](/distml/ml-parallelism/tensor-parallelism/). Each GPU computes a partial output. With 16 GPUs on two nodes, we can first run cuBLAS on each GPU and then run NCCL AllReduce on the same stream. AllReduce has to wait for the last output tile even if the first tile has been ready for quite a while.

**Fused implementation:** Let's follow a chunk of the output assigned to GPU 0 on each node. Each `128 × 256` BF16 tile in the chunk takes 64 KiB. In UCCL-Fuse [^fuse], different groups of warps handle the three communication stages below.

* <u>NVSwitch Reduce:</u> Each GPU signals when it finishes its partial tile. Once all eight local contributions are ready, GPU 0 uses `multimem.ld_reduce` [^ptx] to sum them. Call this sum `s₀` on node 0 and `s₁` on node 1.
* <u>RDMA exchange:</u> GPU 0 on node 0 sends `s₀` to GPU 0 on node 1 and receives `s₁`. The other seven pairs of GPUs exchange their own shares of the output in parallel.
* <u>Add and multicast:</u> GPU 0 adds `s₀` and `s₁` in registers and immediately multicasts the result to all eight local GPUs with `multimem.st`. This saves a write to HBM and a read back from HBM between the addition and multicast.

<figure>
<a href="/distml/04-kernel-fusion/images/20-fused-pipeline.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/20-fused-pipeline.png" width="3840" height="1255" loading="lazy" decoding="async" alt="At time step 3, GEMM computes chunk 3, NVSwitch reduces chunk 2, RDMA exchanges chunk 1, and the GPUs multicast chunk 0." />
</a>

<figcaption>

At step 3, four groups work on four different chunks. Each stage takes one step in this example.

</figcaption>
</figure>

**When can we reuse the send buffer?** There are two readers of `s₀` on node 0. Its NIC reads `s₀` to send it to node 1, and its add warps read `s₀` to compute the final sum. A send completion alone cannot free the slot. We have to wait for both readers before reusing it for the next round.

**Measuring the speedup:** We first check the output against the baseline with a tolerance for floating-point reduction order. After warmup, we time the entire operation on each GPU with CUDA events [^event] and compare the slowest rank in each run. In one two-node trace [^fuse], GEMM, NVLink, and RDMA were active together for 96% of the kernel's duration. The communication left after GEMM finished accounted for 2.5% of the total time.

**Does this speed up prefill?** We ran Llama-3.1-405B on ShareGPT prompts using SGLang on two and four AWS `p5en.48xlarge` nodes, each with eight H200 GPUs. In the prefill experiment [^fuse], we compared throughput in input tokens/s at the same mean time to first token (TTFT) of one second.

<figure>
<a href="/distml/04-kernel-fusion/images/20-prefill.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/20-prefill.png" width="3840" height="1560" loading="lazy" decoding="async" alt="At one second mean TTFT, UCCL-Fuse achieves 1.47× and 1.38× the two-node baselines and 1.58×, 1.18×, and 1.78× the four-node baselines." />
</a>

<figcaption>

UCCL-Fuse [^fuse] prefill speedup at a mean TTFT of one second ([data](https://github.com/uccl-project/uccl/blob/main/distml-course/04-kernel-fusion/code/20-prefill.csv)).

</figcaption>
</figure>

On four nodes, UCCL-Fuse with TP32 achieved 1.58× the throughput of ordinary TP32 and 1.18× that of TP16 + PP2. The first comparison keeps the parallelism strategy fixed. The second also changes how many GPUs work on each layer. Both measure the whole serving system, so we cannot attribute either speedup to the SM allocation alone.

## Remark

We started this part with two microbatches in [Chapter 16](/distml/kernel-fusion/two-batch-overlapping/). We could run B's attention while dispatching A's tokens. In [Chapter 17](/distml/kernel-fusion/tile-level-overlapping/), we went one step further and started computing on the first tile of A while the remaining tiles of A were still in flight.

I find it useful to follow one tile through a fused kernel. Who tells us when we can read it? Who still needs it before we can overwrite it? And when we wait for a signal, does the warp responsible for sending it actually get to run? These are the three questions we tried to answer in Chapters 18–20.

## References

[^blocks]: NVIDIA, [CUDA Programming Guide, Programming Model](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/01-introduction/programming-model.html), thread blocks and scheduling.
[^msblock]: Microsoft MSCCL++, `ecc40039`, [NVLS block pipeline](https://github.com/microsoft/mscclpp/blob/ecc40039b54c9424235ba332d9160d773118e868/src/ext/collectives/allreduce/allreduce_nvls_block_pipeline.cu#L25-L145).
[^mswarp]: Microsoft MSCCL++, `ecc40039`, [NVLS warp pipeline](https://github.com/microsoft/mscclpp/blob/ecc40039b54c9424235ba332d9160d773118e868/src/ext/collectives/allreduce/allreduce_nvls_warp_pipeline.cu#L37-L109).
[^occ]: NVIDIA, [CUDA Runtime API, Occupancy](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__OCCUPANCY.html), `cudaOccupancyMaxActiveBlocksPerMultiprocessor`.
[^coop]: NVIDIA, [CUDA Programming Guide, Cooperative Groups](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/04-special-topics/cooperative-groups.html), grid synchronization and cooperative launches.
[^fuse]: Xingyu Xiang et al., *UCCL-Fuse: Multi-GPU Fused Kernels for LLM Inference over RDMA*, preprint. The paper and code will be publicly available soon.
[^resources]: NVIDIA, [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy), occupancy, register pressure, and shared memory.
[^ptx]: NVIDIA, [Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-multimem-ld-reduce-multimem-st-multimem-red), “`multimem.ld_reduce`, `multimem.st`, `multimem.red`.”
[^event]: NVIDIA, [CUDA Runtime API, Event Management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html), `cudaEventRecord` and `cudaEventElapsedTime`.
