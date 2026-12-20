---
slug: collective-communication/fault-tolerance
title: "Fault Tolerance"
author: "Yang Zhou and the UCCL community"
completed: "2026-12"
description: ""
part: 2
order: 5
---

## Introduction

Real-world large-scale training jobs fail almost every day.
For example, based on the figures in Meta's recent blog post [^prometheus], we'd expect a 10K-GPU job to be interrupted every 5.4 hours on average and a 100K-GPU job every 32 minutes.
Note that these interruptions do not necessarily mean that a GPU has malfunctioned and needs to be repaired or replaced by NVIDIA. They can also result from CUDA runtime bugs, GPU kernel hangs, or even RDMA network errors (e.g., due to severe congestion).

Traditional distributed systems use many fancy fault-tolerant designs, such as Paxos and Raft. We can use consensus to agree on which GPUs should continue training, but no one wants to double or triple the number of GPUs just to replicate the computation.
In fact, a common failure recovery strategy in GPU systems is remarkably simple. We just replace the failed GPUs with new ones, load the latest checkpoint, and restart from there.
However, for collectives, a single failed GPU rank can leave other ranks waiting and prevent the whole job from making progress.
Therefore, this chapter will cover how to detect that situation, stop the affected communication, and rebuild the communication group after a failure.

## Fault-Tolerant Training

**Interruption rate:** Meta reports a mean time between interruptions [^prometheus] of over 54,000 GPU-hours on Prometheus. If we take 54,000 as a round number and assume the same interruption rate per GPU-hour, we get `54,000 / 10,000 = 5.4` hours for a 10K-GPU job and `54,000 / 100,000 = 0.54` hours (~32 minutes) for a 100K-GPU job. Since these interruptions include network and storage issues, we cannot infer how often an individual GPU fails.

**Spare GPUs:** Meta uses 64 of the 72 GPUs in each NVL72 domain [^prometheus] for training and keeps the other eight as spares. This way, we can replace a failed GPU without waiting for someone to fix it. But the spare GPU has neither the model weights nor the optimizer state of the failed GPU. Where do we get them?

* <u>Checkpointing:</u> Suppose our last checkpoint was taken after step 100 and a GPU fails during step 104. We can restore the model and optimizer state from step 100 on all ranks and resume from step 101. Even if only one GPU fails, all GPUs have to redo steps 101–103. Basically, taking checkpoints more frequently reduces the amount of wasted computation.
* <u>Parallelism-aware fault tolerance (PAFT):</u> With data parallelism, we already have multiple replicas of the model. If the failure is confined to one replica, Meta's PAFT [^prometheus] takes that replica offline. The remaining replicas can retry step 104 and continue training while the failed replica restarts on spare GPUs.

**Catching up:** The tricky part is that the other replicas are still training while we copy their state. In Meta's Fault Tolerant Hybrid-Shared Data Parallelism (FT-HSDP) [^hsdp], each replica shards the model and optimizer state across many GPUs. Let's say we have three replicas, and replica 1 fails before we finish exchanging gradients for step 104.

* <u>Step 104:</u> Before applying the optimizer update, the ranks within each replica check whether they have all finished exchanging gradients. Suppose replicas 0 and 2 have incomplete gradients. They can simply discard them and retry step 104 without replica 1, as they still have the weights from step 103.
* <u>Step 105:</u> Suppose replica 1 has restarted by now. While the healthy replicas compute gradients `g₀` and `g₂`, replica 1 copies their state as of the end of step 104. Replica 1 contributes a zero gradient to Meta's fault-tolerant AllReduce (FTAR) [^catch-up]. All three replicas get the same reduced gradient `g` and apply it to the same state. They can now start step 106 together.

<figure>
<a href="/distml/02-collective-communication/images/10-catch-up.png" aria-label="Open the replica catch-up diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/10-catch-up.png" width="3840" height="1210" loading="lazy" decoding="async" alt="Replica 1 copies the state after step 104 and contributes zero to the gradient reduction for step 105. All three replicas apply the same gradient and start step 106 together." />
</a>

<figcaption>

Replica 1 catches up without running the forward and backward passes of step 105.

</figcaption>
</figure>

So how does FTAR work? Unfortunately, its implementation is not open source.
NCCL also provides mechanisms for recovering from failures during AllReduce.
Let's look at what happens to an ordinary NCCL AllReduce when one rank stops making progress.

## Stall Detection

**A single missing call can stall the entire ring.** Recall the [ring AllReduce in Chapter 8](/distml/collective-communication/nccl/#overall-architecture), where GPUs a, b, c, and d are ranks 0, 1, 2, and 3, respectively. Suppose all four ranks finish collective 41, but GPU b's training thread gets stuck before calling AllReduce 42.

* <u>GPU c waits for data.</u> In the [first round of ReduceScatter](/distml/collective-communication/algorithms/#ring), GPU c expects to receive `b₀` over NVLink. But GPU b never launches the kernel to send it.
* <u>GPU a waits for space.</u> GPU a can still write `a₃` and then `a₂ + d₂` into its [send buffer](/distml/collective-communication/nccl/#kernel-proxy-interaction). However, without a clear-to-send (CTS) message from GPU b's proxy, GPU a's proxy cannot post the RDMA write. Once the buffer fills up, GPU a cannot write another slice.

**PyTorch's watchdog:** A call to `ncclAllReduce` can return long before the GPU finishes the reduction. PyTorch's `ProcessGroupNCCL` records a CUDA event [^event] on its internal stream after the collective. By default, a CPU watchdog thread [^watchdog] periodically checks outstanding collectives for two kinds of problems.

* <u>Asynchronous errors:</u> If a proxy encounters an RDMA error after the kernel launch, the watchdog can learn about it through `ncclCommGetAsyncError` [^async].
* <u>Timeouts:</u> In our example, GPU a's proxy hasn't even posted the RDMA write, so the NIC may never report an error. The watchdog can still detect that the CUDA event hasn't completed within the timeout (10 minutes by default).

**NCCL's RAS thread:** NCCL also runs a reliability, availability, and serviceability (RAS) thread [^ras] in each process. These threads exchange keep-alive messages over TCP. A process can still respond to keep-alives even if its training thread is stuck. Running `ncclras -v` a few times lets us see whether the same rank keeps falling behind in the number of collectives it has issued.

**Locating the stall:** Rank 2 (GPU c) may be the first to report a timeout even though rank 1 caused it. If we compare the PyTorch Flight Recorder [^flight] traces for the same process group, we'll see that ranks 0, 2, and 3 have all enqueued AllReduce 42, while rank 1's last collective is 41. We should first check what kept rank 1 from calling AllReduce 42.

## Abort In-flight Collectives

**Aborting a running kernel requires its cooperation.** Suppose we decide to stop AllReduce 42. Queuing another kernel on the same CUDA stream won't help, as it has to wait for AllReduce 42 to finish. Instead, the CPU can set a flag in GPU-accessible host memory [^flag] that the running NCCL kernel periodically checks.

Let's revisit GPU a's send buffer. In Chapter 8, each slice takes two of the eight slots. With `tail = 8` and `head = 0`, GPU a needs its proxy to advance `head` to at least 2 before it can write the next slice. Thus, the send side of `waitPeer` [^simple] in NCCL 2.32.7's Simple protocol boils down to the following loop.

```cpp
// GPU a waits for two free slots or an abort from the CPU.
int spins = 0;
while (head + 8 < tail + 2) {
  head = loadStepValue(connStepPtr);
  if (checkAbort(flags, Aborted, spins)) break;
}
```

* <u>Polling:</u> To avoid an extra host memory read on every iteration, `checkAbort` [^poll] reads the abort flag once every 10,000 spins. Once a thread observes the flag, it caches the result and sets `ncclShmem.aborted` in the CTA's shared memory.
* <u>Exiting:</u> The waiting thread cannot simply return from the kernel, as other threads may be waiting for it at a barrier. Instead, after the barrier, that thread sets `workSize` to zero [^simple] to skip the copy or reduction for this slice. This lets the CTA exit even if the proxy never advances `head`.

Only the surviving GPUs need to exit their polling loops. We can stop GPU a's kernel even if GPU b is completely unresponsive.

## Communicator Recovery

**Rebuilding all the communicators can be expensive.** In Meta's FT-HSDP study [^startup], setting up all the NCCL connections took 17 seconds on 16K GPUs and about 200 seconds on 98K GPUs, even with a customized NCCL implementation. If a failure affects only one group, we would like to rebuild just that group.

PyTorch's default watchdog error handling [^watchdog] can terminate the worker process. To see how a training system can recover in place, let's work directly with NCCL. Suppose a coordinator has confirmed that rank 1 failed and notified the other ranks over a separate TCP connection. We have two options.

* <u>Abort and recreate:</u> Each surviving rank calls `ncclCommAbort` [^abort] to stop outstanding operations and free its local communicator. For safe aborts, NCCL requires a nonblocking communicator and no concurrent NCCL calls on it. We can then use `ncclCommInitRank` to build a fresh group with the replacement GPU.
* <u>Shrink and grow:</u> If we can continue with fewer GPUs, we can first remove rank 1 and add a spare GPU later. In this case, we must keep the original communicator handle for the shrink operation.

<figure>
<a href="/distml/02-collective-communication/images/10-membership.png" aria-label="Open the communicator rank changes at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/10-membership.png" width="3840" height="1400" loading="lazy" decoding="async" alt="Shrinking the communicator removes GPU b and moves GPUs c and d to ranks 1 and 2. Growing it adds GPU e at rank 3." />
</a>

<figcaption>

GPU c takes over rank 1 when the communicator shrinks, and GPU e joins as rank 3.

</figcaption>
</figure>

**Shrink:** GPUs a, c, and d call `ncclCommShrink` [^shrink] with the same exclusion list `{1}`. GPU b does not participate. Since AllReduce 42 is still in flight, we pass `NCCL_SHRINK_ABORT` [^shrink-abort] to stop it before NCCL creates the new communicator. Once the shrink completes, we can call `ncclCommAbort` on the old communicator to free its resources.

**Grow:** Once the three ranks have finished all outstanding operations, one of them calls `ncclCommGetUniqueId` [^grow] and sends the ID to GPU e's process over TCP. All four ranks call `ncclCommGrow` with a new group size of four. GPU e supplies the ID and joins as rank 3. GPUs a, c, and d keep their ranks and can destroy the three-rank communicator once the new one is ready.

**Retrying the collective:** A new communicator gives us a way to exchange data again. It doesn't restore the contents of an in-place AllReduce buffer. Suppose a four-GPU AllReduce stalls during AllGather, after GPU c has computed `s₂ = a₂ + b₂ + c₂ + d₂`. If GPU c retries with `s₂` in place of `c₂`, we will count `a₂`, `b₂`, and `d₂` twice. Before retrying, the training system has to restore or recompute the inputs and make sure each rank owns the right shard.

## Remark

While failures are common in large-scale pretraining jobs, it has often been unclear to the public how to handle them.
Fortunately, Meta has published blog posts and papers on interruption rates, spare GPUs in NVL72 systems, PAFT, FT-HSDP, and FTAR. NCCL and PyTorch also provide mechanisms for fault tolerance.
Based on these public materials, this chapter tries to lift the curtain on fault-tolerant pretraining in the context of collective communication.

## References

[^prometheus]: Engineering at Meta. [*Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Supercluster*](https://engineering.fb.com/2026/10/19/data-center-engineering/inside-prometheus-meta-gigawatt-scale-supercluster/), October 2026.
[^hsdp]: Omkar Salpekar et al. [*Training LLMs with Fault Tolerant HSDP on 100,000 GPUs*](https://arxiv.org/abs/2602.00277), [§§4.1–4.2, retrying a step and exchanging gradients across replicas](https://arxiv.org/pdf/2602.00277#page=6).
[^catch-up]: Omkar Salpekar et al. *Training LLMs with Fault Tolerant HSDP on 100,000 GPUs*, [§4.3 and Figure 6, non-blocking catch-up](https://arxiv.org/pdf/2602.00277#page=8).
[^event]: PyTorch 2.15.0. `ProcessGroupNCCL`, [recording the completion event](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp#L3894-L3905) and [checking the event and elapsed time](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp#L698-L736).
[^watchdog]: PyTorch 2.15.0. `ProcessGroupNCCL`, [watchdog configuration](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp#L968-L1037), [error and timeout checks](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp#L2348-L2472), and [default timeout and error handling modes](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp#L164-L183).
[^async]: PyTorch 2.15.0, [`NCCLComm::checkForNcclError`](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/distributed/c10d/NCCLUtils.cpp#L444-L456), and NVIDIA NCCL 2.32.7, [checking the proxy's asynchronous error status](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/init.cc#L4084-L4092).
[^ras]: NVIDIA. *NCCL User Guide*, [RAS architecture and interpreting `ncclras` output](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2327/user-guide/docs/troubleshooting/ras.html).
[^flight]: Phillip Liu et al. PyTorch Blog, [*Flight Recorder: A New Lens for Understanding NCCL Watchdog Timeouts*](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/).
[^flag]: NVIDIA. NCCL 2.32.7, [allocating the abort flags](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/init.cc#L3006-L3009) and [setting the flags from the host](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/init.cc#L3500-L3510).
[^simple]: NVIDIA. NCCL 2.32.7, [`waitPeer` in the Simple protocol](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_simple.h#L104-L118) and [skipping the data movement after an abort](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_simple.h#L228-L232).
[^poll]: NVIDIA. NCCL 2.32.7, [`NCCL_SPINS_BEFORE_CHECK_ABORT`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/primitives.h#L16) and [`checkAbort`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/primitives.h#L154-L164).
[^startup]: Omkar Salpekar et al. *Training LLMs with Fault Tolerant HSDP on 100,000 GPUs*, [Figure 2 and NCCL initialization time](https://arxiv.org/pdf/2602.00277#page=4).
[^abort]: NVIDIA. *NCCL User Guide*, [fault tolerance and safe aborts](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2327/user-guide/docs/usage/communicators.html#fault-tolerance), and NCCL 2.32.7, [`ncclCommAbort`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/init.cc#L3615-L3650).
[^shrink]: NVIDIA. *NCCL User Guide*, [`ncclCommShrink`, rank ordering and shrink flags](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2327/user-guide/docs/api/comms.html#ncclcommshrink).
[^shrink-abort]: NVIDIA. NCCL 2.32.7, [aborting outstanding operations before shrinking](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/init.cc#L3802-L3819) and [releasing the parent communicator's resources](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2327/user-guide/docs/api/flags.html).
[^grow]: NVIDIA. *NCCL User Guide*, [`ncclCommGetUniqueId`](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2327/user-guide/docs/api/comms.html#ncclcommgetuniqueid) and [`ncclCommGrow`](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2327/user-guide/docs/api/comms.html#ncclcommgrow).
