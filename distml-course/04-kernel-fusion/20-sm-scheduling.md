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

In the AllReduce example in [Chapter 19](/distml/kernel-fusion/buffer-management/#case-study--msccl-allreduce), we divided each GPU's scratch buffer into three reusable regions called *slots*. Each slot holds the intermediate data for one pipeline iteration, from the start of PUT to the end of RECV.
Suppose the PUT thread blocks occupy all the streaming multiprocessors (SMs) on a GPU, leaving no room for REDUCE or RECV. After using slots 0, 1, and 2, PUT must wait for RECV to free slot 0 before it can start the fourth iteration. To avoid deadlock, we need to leave room for REDUCE and RECV to run alongside PUT.

We run into the same problem when fusing GEMM with communication. Giving all the SMs to GEMM may give us the fastest GEMM. But if we have to wait for GEMM to finish before starting communication, we lose the very benefit of kernel fusion!
In this chapter, we'll look at two ways of dividing the work, *SM specialization* and *warp specialization*. We'll then put signaling, buffer management, and SM scheduling together to implement GEMM + AllReduce on two nodes.

## SM Specialization

**Assigning work to thread blocks:** In CUDA, all the threads in a thread block (CTA) run on the same SM [^blocks]. We can assign different jobs to different CTAs using `blockIdx.x`. If we keep one CTA resident on each SM for the lifetime of the kernel, assigning a CTA to communication effectively gives it an entire SM.

**An AllReduce example:** Let's take eight GPUs connected by NVSwitch. In Chapter 19, each GPU added up the contributions it received from its peers. MSCCL++ [^msblock] uses NVLS to offload this reduction to NVSwitch. For the *SM pipeline* below, let's assume the 40 CTAs on each GPU run on 40 separate SMs.

* <u>Copy in:</u> 16 SMs (CTAs 0–15) copy the local input into a scratch buffer accessible through NVSwitch. They signal their peers once the data is ready.
* <u>Reduce:</u> 8 SMs (CTAs 16–23) use NVSwitch to reduce this GPU's share of the data across the eight GPUs and multicast the sums back to their scratch buffers. Each reduction CTA handles the work from two input CTAs.
* <u>Copy out:</u> 16 SMs (CTAs 24–39) copy the sums from the local scratch buffer into the output and return the slots to the input CTAs.

<figure>
<a href="/distml/04-kernel-fusion/images/20-specialization.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/20-specialization.png" width="3840" height="1335" loading="lazy" decoding="async" alt="With one CTA per SM, the SM pipeline uses 16 SMs to copy in, eight to reduce, and 16 to copy out. The warp pipeline assigns these jobs to 14, four, and 14 warps within each CTA." />
</a>

<figcaption>

The SM pipeline [^msblock] and warp pipeline [^mswarp] perform the same three jobs in MSCCL++ AllReduce.

</figcaption>
</figure>

**Can we pick which SM runs CTA 0?** No. MSCCL++ assigns jobs by CTA ID, and CUDA [^blocks] decides which SM runs each CTA. If resources allow, several CTAs can share one SM, so launching 40 CTAs doesn't guarantee that they occupy 40 SMs.

**Making sure every group can run:** The kernel can deadlock if all resident CTAs are waiting for another CTA to start and no SM has room to run it.

* <u>Size the grid:</u> For a persistent kernel, we launch a fixed set of CTAs that repeatedly pick up work. We can use `cudaOccupancyMaxActiveBlocksPerMultiprocessor` [^occ] with the actual block size and dynamic shared memory size to check how many CTAs fit on one SM. The limit for the whole GPU is `CTAs per SM × number of SMs`.
* <u>Guarantee progress:</u> If the algorithm requires all CTAs to be resident together, we can use a cooperative launch [^coop] on a supported GPU and keep the grid within that limit. An ordinary launch gives us no such guarantee.

## Warp Specialization

**A communication task may need only a few warps.** For example, polling a completion queue takes very little computation. Dedicating one SM to polling would leave most of its execution units idle. We can assign the polling to a warp and let the other warps on the same SM do useful work.

**Let's revisit the bottom half of the figure.** In the warp pipeline [^mswarp], each CTA has `1,024 / 32 = 32` warps. Warps 0–13 copy data in, warps 28–31 reduce it, and warps 14–27 copy the sums out. The warp IDs tell us who does each job. The barriers tell us when each job can start.

* <u>Before reduction:</u> Once the peer signals arrive, the 14 input warps meet the four reduction warps at a named barrier. Only these `18 × 32 = 576` threads participate.
* <u>After reduction:</u> The four reduction warps meet the 14 output warps at a second barrier. The input warps can already start copying the next chunk into another slot.

**Why use separate barriers before and after reduction?** A CTA-wide `__syncthreads()` would also make the input warps wait for the reduction to finish. Calling it in a branch taken by only 18 warps would be incorrect. A named barrier [^mswarp] lets us synchronize just the warps that share a dependency.

## Combining SM and Warp Specialization

**SM specialization vs. warp specialization:** A GEMM can keep an entire SM busy with Tensor Core instructions. A few warps may suffice to post RDMA writes.

| **What changes?** | **SM specialization** | **Warp specialization** |
| --- | --- | --- |
| Unit of allocation | One SM with a dedicated CTA | One or more warps in a CTA |
| Local handoff | Flags or semaphores between CTAs | Shared memory and barriers within a CTA |
| Resources | Separate SM register files and shared memory | Warps share the SM's register and shared memory budgets |
| Tuning | Change how many SMs handle each job | Adjust warp counts and the corresponding barriers |

Putting communication on separate SMs keeps the communication warps from using the GEMM SMs' registers and shared memory [^resources]. Both groups still access HBM, so a copy that saturates HBM can slow down GEMM even when the two run on different SMs.

**Dispatch + GroupGEMM:** UCCL-Fuse [^fuse] uses both SM and warp specialization in the same kernel. On an H200, we launch 132 persistent CTAs, one per SM.

* <u>SM specialization:</u> We dedicate separate SMs to computation and communication. For example, let's give 120 SMs to GroupGEMM and 12 to dispatch.
* <u>Warp specialization:</u> Within each communication CTA, we assign different warps to RDMA send, RDMA receive, and NVLink fetch.

<figure>
<a href="/distml/04-kernel-fusion/images/20-hybrid.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/20-hybrid.png" width="3840" height="1430" loading="lazy" decoding="async" alt="Of 132 SMs, 120 run GroupGEMM and 12 handle communication. A communication CTA contains RDMA send, RDMA receive, and NVLink fetch warps." />
</a>

<figcaption>

One possible split for Dispatch + GroupGEMM in UCCL-Fuse [^fuse].

</figcaption>
</figure>

* <u>RDMA TX:</u> Send warps post RDMA writes to send batches of tokens to remote nodes. Each warp has its own queue pair, so two send warps don't have to agree on who gets the next entry in a send queue.
* <u>RDMA RX:</u> Receive warps poll for completions and signal when all the slices of a batch have arrived, as we saw in [Chapter 18](/distml/kernel-fusion/signaling/#cross-node-signaling).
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

## Balancing Computation and Communication

**The slower group determines how fast we can finish tiles.** Suppose one compute SM processes one tile per time step and one communication SM supplies ten. Let's assume their rates scale linearly for now.

* <u>126 compute SMs and 6 communication SMs:</u> We can process 126 tiles per step but can supply only 60. Giving more SMs to computation would make us slower!
* <u>120 compute SMs and 12 communication SMs:</u> We can now supply and process 120 tiles per step. Giving communication one more SM would leave us with enough compute for only 119 tiles per step.

**Where do the CTAs spend their time waiting?** In practice, once we saturate the NIC, doubling the number of send warps won't double the bandwidth. We first look at where the pipeline stalls.

* <u>GEMM waits for input:</u> Check whether batches are waiting to be sent or have already arrived but are waiting for NVLink fetch. Adding send warps helps only in the former case, and only if the NIC still has bandwidth to spare.
* <u>Communication waits for GEMM:</u> We can't overwrite a receive slot while GEMM is still reading its tile. Taking SMs away from GEMM can make the wait longer.
* <u>Communication waits for a free send slot:</u> Suppose the NIC is still reading tiles A and B from slots 0 and 1. We can't overwrite either slot with tile C yet. If the NIC has bandwidth to spare, increasing the pipeline depth to three slots lets us start sending C without waiting for A or B to finish.

**Tune for the batch size:** In UCCL-Fuse [^fuse], we use Optuna [^optuna], an open-source Python library for automatic parameter tuning. For each representative input batch size, Optuna suggests combinations of SM allocations, warp counts, and RDMA batch sizes. We benchmark 300 such configurations offline and save the fastest one. At runtime, we use the configuration for the nearest profiled input batch size.

## End-to-End Example — GEMM + AllReduce

**Baseline:** Recall the row-parallel GEMM in [Chapter 12](/distml/ml-parallelism/tensor-parallelism/). Each GPU computes a partial output. With 16 GPUs on two nodes, we can first run cuBLAS on each GPU and then run NCCL AllReduce on the same stream. AllReduce has to wait for the last output tile even if the first tile has been ready for quite a while.

**Fused implementation:** Let's follow a chunk of the output assigned to GPU 0 on each node. Each `128 × 256` BF16 tile in the chunk takes 64 KiB. In UCCL-Fuse [^fuse], different groups of warps handle the three communication stages below.

* <u>NVSwitch Reduce:</u> Each GPU signals when it finishes its partial tile. Once all eight local contributions are ready, GPU 0 uses `multimem.ld_reduce` [^ptx] to sum them. Call this sum `s₀` on node 0 and `s₁` on node 1.
* <u>RDMA exchange:</u> GPU 0 on node 0 sends `s₀` to GPU 0 on node 1 and receives `s₁` in return. The other seven pairs of GPUs exchange their own shares of the output in parallel.
* <u>Add + Multicast:</u> On each node, GPU 0 adds `s₀` and `s₁` in registers and immediately multicasts the result to all eight local GPUs with `multimem.st`. This saves an HBM write and an HBM read between the addition and the multicast.

<figure>
<a href="/distml/04-kernel-fusion/images/20-fused-pipeline.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/20-fused-pipeline.png" width="3840" height="1255" loading="lazy" decoding="async" alt="At time step 3, GEMM computes chunk 3, NVSwitch reduces chunk 2, RDMA exchanges chunk 1, and the GPUs multicast chunk 0." />
</a>

<figcaption>

At step 3, four groups work on four different chunks. Each stage takes one step in this example.

</figcaption>
</figure>

**When can we reuse the send buffer?** On node 0, the NIC reads `s₀` to send it to node 1, and GPU 0's Add + Multicast warps read `s₀` to compute the final sum. A send completion tells us only that the NIC has finished reading `s₀`. We have to wait for both readers to finish before reusing the slot for the next round.

**Measuring the speedup:** We first check the output against the baseline, allowing for small floating-point differences due to the order of reduction. After warmup, we time the entire operation on each GPU with CUDA events [^event] and use the slowest GPU's time for each run. In one two-node trace [^fuse], GEMM, NVLink, and RDMA were active together for 96% of the kernel's duration. The communication that remained after GEMM finished accounted for only 2.5% of the total time.

**Does this speed up prefill?** We ran Llama-3.1-405B on ShareGPT prompts using SGLang on two and four AWS `p5en.48xlarge` nodes, each with eight H200 GPUs. In the prefill experiment [^fuse], we compared throughput in input tokens/s at the same mean time to first token (TTFT) of one second.

<figure>
<a href="/distml/04-kernel-fusion/images/20-prefill.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/20-prefill.png" width="3840" height="1560" loading="lazy" decoding="async" alt="At a mean TTFT of one second, UCCL-Fuse achieves 1.47× and 1.38× the throughput of the two-node baselines and 1.58×, 1.18×, and 1.78× the throughput of the four-node baselines." />
</a>

<figcaption>

UCCL-Fuse [^fuse] prefill speedup at a mean TTFT of one second ([data](https://github.com/uccl-project/uccl/blob/main/distml-course/04-kernel-fusion/code/20-prefill.csv)).

</figcaption>
</figure>

On four nodes, UCCL-Fuse with TP32 achieved 1.58× the throughput of standard TP32 and 1.18× that of TP16 + PP2. In the first comparison, both systems use all 32 GPUs for each layer. In the second, the TP16 + PP2 baseline splits the layers between two pipeline stages, so only 16 GPUs work on each layer. Note that both comparisons measure the throughput of the whole serving system. We'll release the UCCL-Fuse paper and open-source the code soon!

## Remark

We started this part on kernel fusion with two microbatches in [Chapter 16](/distml/kernel-fusion/two-batch-overlapping/). During prefill, we ran microbatch B's attention while dispatching A's tokens.
We then went one step further in [Chapter 17](/distml/kernel-fusion/tile-level-overlapping/) and started computing on the first input tile while the remaining tiles were still in flight.
Finally, in Chapters 18–20, we covered [signaling](/distml/kernel-fusion/signaling/), [buffer management](/distml/kernel-fusion/buffer-management/), and SM scheduling for tile-level overlapping.

Personally, I love writing efficient code for tile-level overlapping. With today's coding agents, I don't think kernel fusion is all that challenging for developers (assuming you've fully understood all the concepts and mechanisms in this course, lol).

However, kernel fusion can make the code messy and obscure the control flow, making it hard for humans to maintain.
Some of this complexity is hard to avoid because computation (e.g., GEMM and attention) and communication (e.g., NVLink transfers and RDMA writes) have very different semantics.
For that reason, I think there's a limit to how far we should take tile-level overlapping. For example, if overlapping computation and communication speeds up a fused kernel by 1% but adds thousands of lines of unreadable code, I don't think it's worth it.

This dilemma sometimes reminds me of *callback hell* in asynchronous web programming. In Google's `CountWords` example [^microseconds], the asynchronous version splits the logic across two callbacks, one after looking up the document's location and the other after reading the document. The authors [^microseconds] prefer synchronous code because it's easier to understand and debug, even though blocking a thread can incur context-switch overhead.

Anyway, have fun implementing tile-level overlapping with your agent :)

## References

[^blocks]: NVIDIA, [CUDA Programming Guide, Programming Model](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/01-introduction/programming-model.html), thread blocks and scheduling.
[^msblock]: Microsoft MSCCL++, `ecc40039`, [NVLS AllReduce kernel used in the SM pipeline example](https://github.com/microsoft/mscclpp/blob/ecc40039b54c9424235ba332d9160d773118e868/src/ext/collectives/allreduce/allreduce_nvls_block_pipeline.cu#L25-L145).
[^mswarp]: Microsoft MSCCL++, `ecc40039`, [NVLS warp pipeline](https://github.com/microsoft/mscclpp/blob/ecc40039b54c9424235ba332d9160d773118e868/src/ext/collectives/allreduce/allreduce_nvls_warp_pipeline.cu#L37-L109).
[^occ]: NVIDIA, [CUDA Runtime API, Occupancy](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__OCCUPANCY.html), `cudaOccupancyMaxActiveBlocksPerMultiprocessor`.
[^coop]: NVIDIA, [CUDA Runtime API, Execution Control](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION.html), grid size limits for `cudaLaunchCooperativeKernel`.
[^fuse]: Xingyu Xiang et al., *UCCL-Fuse: Multi-GPU Fused Kernels for LLM Inference over RDMA*, preprint. The paper and code will be publicly available soon.
[^resources]: NVIDIA, [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy), occupancy, register pressure, and shared memory.
[^optuna]: [Optuna documentation](https://optuna.readthedocs.io/en/stable/), studies and trials.
[^ptx]: NVIDIA, [Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-multimem-ld-reduce-multimem-st-multimem-red), “`multimem.ld_reduce`, `multimem.st`, `multimem.red`.”
[^event]: NVIDIA, [CUDA Runtime API, Event Management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html), `cudaEventRecord` and `cudaEventElapsedTime`.
[^microseconds]: Luiz André Barroso et al., [Attack of the Killer Microseconds](https://research.google/pubs/attack-of-the-killer-microseconds/), *Communications of the ACM*, 60(4), 2017. See [Google's experience with synchronous I/O](https://barroso.org/publications/AttackoftheKillerMicroseconds.pdf#page=3) on p. 50 and the [`CountWords` example](https://barroso.org/publications/AttackoftheKillerMicroseconds.pdf#page=6) on p. 53.
