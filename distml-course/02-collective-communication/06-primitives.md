---
slug: collective-communication/primitives
title: "Collective Primitives"
author: "Yang Zhou and the UCCL community"
completed: "2026-12"
description: ""
part: 2
order: 1
---

## Introduction

Collective primitives such as AllReduce, AllGather, and ReduceScatter are widely used to build LLM training and serving systems to exchange and combine data across distributed GPUs.
For example, if every GPU wants to get the sum of gradients from all participating GPUs, an AllReduce will be the collective primitive to use.
These primitives represent a set of well-defined operations and effectively hide the implementation details from upper-layer LLM infra developers.
Under the hood, collective primitives are basically a series of GPU communication operations (i.e., NVLink and RDMA operations we covered in the last part of the course) + a series of data copy and reduction operations.
This chapter will talk about what the interface and semantics of these primitives look like, and how to correctly use the collective primitives from the most widely used NCCL library.

## PyTorch Interface

A collective describes what a group of GPUs should produce together. Each participant has a **rank**, an integer identifying it within a communicator. We use one process per GPU here, and call NCCL through PyTorch's `torch.distributed` [^pytorch]. All four ranks run the same example below; process-launch and rendezvous settings are assumed to be provided by the launcher.

```python
import os

import torch
import torch.distributed as dist

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group(backend="nccl")

x = torch.ones(4, dtype=torch.float32, device="cuda")
dist.all_reduce(x, op=dist.ReduceOp.SUM)
y = x * 2  # On the same CUDA stream: every element of y becomes 8.
```

The short call hides several requirements that matter for correctness and performance:

* <u>Execution and completion:</u> NCCL's host API enqueues communication operations as a GPU kernel into a CUDA stream [^streams]. The host call returning does not mean those kernels have finished; only a `cudaStreamSynchronize` call returning after those kernels does. Once the collective completes on the GPU, its input can be reused and its output can be consumed. Subsequent operations on the properly ordered stream can use the buffers safely, while another stream needs an explicit dependency.
* <u>Host-side size:</u> The element count in the underlying `ncclAllReduce` [^nccl-api] is a host-side `size_t`, not a pointer to a count in GPU memory. PyTorch normally obtains it from tensor metadata on the host such as `x.numel()`. If a GPU kernel computes the count itself (such as in MoE), extracting it with `.item()` usually requires a `cudaDeviceSynchronize()` to wait for that value and transfer it to the host; this is often not compatible with CUDA graphs.
* <u>Matching calls:</u> All ranks must issue compatible operations in the same order on a communicator (i.e., a CUDA stream). For a fixed-size AllReduce [^collectives], the count, datatype, and reduction operator must match. Calling AllReduce on one rank and AllGather on another, or passing different counts, can hang or produce incorrect results. Uneven AlltoAll is a separate case discussed below.
* <u>Buffer location:</u> These PyTorch examples use CUDA tensors backed by GPU global memory, normally HBM. A kernel's shared-memory allocation cannot serve as a host-launched collective's buffer. Note that the raw NCCL API accepts a broader set of CUDA-accessible pointers [^pointers], including suitable registered host memory and managed memory.

**Dynamic sizes:** A GPU-computed count introduces a host dependency before a conventional collective can launch. Therefore, extracting it through `.item()` or a blocking `.cpu()` copy cannot run inside ordinary PyTorch CUDA Graph capture [^cuda-graphs]. Instead, NCCL itself supports CUDA Graphs for fixed-size collectives [^nccl-graphs]. In practice, people pad to a fixed capacity or choose among pre-captured size buckets to avoid changing the collective's count during replay, at the cost of extra bytes or more graphs.

## Copy-Only Collectives

Copy-only collectives rearrange or replicate data without doing arithmetic on its values. Broadcast, AllGather, and AlltoAll differ mainly in which input each rank contributes and which outputs it receives:

* <u>Broadcast:</u> One root supplies the data, and every rank receives a copy. In the figure, rank 0's `1` becomes the output on all four ranks; the other ranks' initial values do not contribute.
* <u>AllGather:</u> Every rank contributes a shard, and every rank receives all shards in rank order. Four one-element inputs become a four-element output `[1, 1, 1, 1]` on each GPU.
* <u>AlltoAll:</u> Each rank partitions its input by destination, and each destination receives one piece from every source. Here each input contains four `1`s, one per destination. The output also has four elements, ordered by source rank. Unlike AllGather, a source sends a different piece to each peer instead of replicating the same piece.

<figure>
<a href="/distml/02-collective-communication/images/06-copy-collectives.png" aria-label="Open the copy-only collective diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/06-copy-collectives.png" width="3840" height="3450" loading="lazy" decoding="async" alt="Four-rank Broadcast, AllGather, and AlltoAll. Broadcast copies rank 0's value to every rank. AllGather replicates all four input values. AlltoAll sends each input chunk to its destination rank. Blue highlights rank 0's contribution." />
</a>

<figcaption>

Four-rank copy collectives [^collectives], with arrows showing rank 0's contribution.

</figcaption>
</figure>

**AllGather in FSDP:** AllGather is often used to reconstruct the parameters needed by a sharded model in LLM training. In FSDP [^fsdp], each GPU stores only a shard of a layer's weights between uses. Before computing that layer, AllGather assembles the full weights on each participating GPU. Prefetching the next layer's weights can usually overlap this communication with the current layer's computation.

**SM-free implementation:** Copy-only collectives can be implemented in a way to avoid consuming GPU SMs, e.g., as described in the zero-SM NCCL paper [^zero-sm] from NVIDIA and ETH Zurich. Note that moving bytes is only half the problem for zero-SM NCCL: the implementation must also wait for input readiness and signal output completion without a polling kernel. Its two main techniques are:

* <u>Within an NVLink domain:</u> Copy engines move the payload between GPU memories. The implementation leverages CUDA stream memory operations to wait on or update synchronization flags, keeping communication ordered with surrounding computation without occupying SMs.
* <u>Across NVLink domains:</u> A CPU proxy posts and progresses RDMA. It uses stream-ordered ready and completion flags to connect the proxy to GPU execution, so it neither reads unfinished input nor exposes unfinished output.

Freeing SMs helps communication overlap with compute, but does not remove all contention, as transfers still use memory bandwidth and interconnects. The paper also reports higher per-operation latency, so an SM-free path is not automatically the best choice for small messages.

## Reduction Collectives

Reduction collectives combine corresponding elements across ranks before placing the result, supporting operators such as `SUM`, `MIN`, `MAX`, and `PRODUCT` [^nccl-api]. The examples below use `SUM`, so four input `1`s produce `4`:

* <u>Reduce:</u> All ranks contribute, but only the root receives the reduced result. Here rank 0 receives `4`; the operation does not promise a result on the other ranks.
* <u>AllReduce:</u> Every rank receives the reduced result. Four one-element inputs produce a one-element output `4` on every GPU, rather than AllGather's four separate `1`s.
* <u>ReduceScatter:</u> Each rank supplies a full input array, but receives only its assigned shard of the reduced array. Here every rank contributes `[1, 1, 1, 1]`. The elementwise sum is `[4, 4, 4, 4]`, and rank `r` receives element `r`.

<figure>
<a href="/distml/02-collective-communication/images/06-reduce-collectives.png" aria-label="Open the reduction collective diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/06-reduce-collectives.png" width="3840" height="3450" loading="lazy" decoding="async" alt="Four-rank sum reductions. Reduce produces 4 only on root rank 0. AllReduce produces 4 on every rank. ReduceScatter reduces four input arrays of ones and gives each rank a different element of the reduced array." />
</a>

<figcaption>

Four-rank sum reductions, with ReduceScatter arrows showing contributions to shard 0.

</figcaption>
</figure>

AllReduce and ReduceScatter are especially common in ML systems:

* <u>Tensor parallelism:</u> A GEMM split along its reduction dimension produces partial outputs on different GPUs. In tensor parallelism (TP), AllReduce sums these partial outputs when every GPU needs the complete result.
* <u>FSDP:</u> Backward computation produces gradient contributions on each GPU. ReduceScatter [^fsdp] sums them and returns only the shard owned by each rank, allowing that rank to update its local parameter shard. The next parameter AllGather makes the updated weights available for computation again.

**Reduction offload:** Reduction adds arithmetic that a plain copy engine cannot perform. Conventional implementations use SMs to combine incoming values with local values. Recent hardware such as NVLink SHARP [^nvls] can offload reduction into the NVSwitch fabric, so arithmetic does not always have to run on SMs. However, we note that offloading arithmetic alone does not make the whole collective SM-free: its data movement and synchronization may still use GPU kernels. The zero-SM paper's copy-only path does not support AllReduce or ReduceScatter.

## BusBw and AlgoBw

You might have heard both many times in LLM infra engineering, but what do they mean? The most common definition is covered in `nccl-tests` [^performance], which reports both algorithm bandwidth (`algbw`) and bus bandwidth (`busbw`), calculated from the completed operation's elapsed time `t`:

* <u>AlgoBw:</u> `S / t`, where `S` is the logical data size defined for the collective. It answers how quickly the operation processes its data, and lets us estimate its time as `S / algbw`.
* <u>BusBw:</u> `algbw × factor`, with a collective-specific factor accounting for the normalized communication volume. It is useful for comparing collective throughput with hardware capacity. It is not a NIC counter or a direct measurement of bytes traversing one physical link.

The size convention is as important as the correction factor. For `n` ranks, the standard `nccl-tests` definitions are:

| Collective | Logical size `S` in bytes | `busbw / algbw` |
| --- | --- | --- |
| Broadcast | Root's input size | `1` |
| AllGather | Full output size on each rank | `(n − 1) / n` |
| AlltoAll | Full input size on each rank, including the self-directed piece | `(n − 1) / n` |
| Reduce | Input size on each rank | `1` |
| AllReduce | Input size on each rank | `2(n − 1) / n` |
| ReduceScatter | Full input size on each rank | `(n − 1) / n` |

For example, gathering a 1 GB shard from each of eight ranks produces an 8 GB output per rank. If this takes 0.1 s, AlgoBw is `8 / 0.1 = 80 GB/s`, and BusBw is `80 × 7/8 = 70 GB/s`: each GPU obtains 7 GB from its peers. The AlltoAll implementation in `nccl-tests` [^alltoall-bw] similarly excludes the self-directed piece from BusBw. These are decimal GB/s, not GiB/s or bidirectional sums.

## NCCL PyTorch Ops

PyTorch wrappers add their own buffer and completion conventions on top of NCCL. Understanding both PyTorch's and NCCL's semantics is critical to building correct and efficient distributed ML systems.

**Async and sync:** A synchronous PyTorch collective guarantees ordering for subsequent GPU work, and does not necessarily guarantee completion before the CPU call returns. The `async_op` flag in a PyTorch collective [^pytorch] controls when that ordering is established.

To understand that, we need to differentiate between the **current CUDA stream** and the PyTorch `ProcessGroupNCCL`-managed internal communication stream.
The former is the stream selected by the caller, which may be the default stream or one selected with `torch.cuda.stream(...)`.
The latter is a PyTorch implementation choice; it is not a stream automatically assigned by the NCCL communicator, as raw NCCL [^streams] only uses the CUDA stream explicitly passed to its API.

PyTorch can run communication on a separate stream from the caller's computation. For ordinary AllReduce calls, PyTorch 2.15 [^pytorch-nccl] uses the following ordering:

* <u>Synchronous (`async_op=False`):</u> AllReduce runs directly on the current stream, after `x = a @ b` and before later work. A subsequent `z = c @ d` on that stream must wait for AllReduce, even though it does not use `x`.
* <u>Asynchronous (`async_op=True`):</u> The call returns a `Work` handle, called `work` here, without waiting for GPU completion. AllReduce runs on the internal PyTorch stream after an input-ready event confirms that `x = a @ b` has finished. The current stream can meanwhile run independent `z = c @ d`. Calling `work.wait()` makes the stream current at that call wait for AllReduce's completion event, normally without blocking the CPU. Later work on that stream can safely use `x`.

<figure>
<a href="/distml/02-collective-communication/images/06-stream-ordering.png" aria-label="Open the CUDA stream ordering diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/06-stream-ordering.png" width="3900" height="2400" loading="lazy" decoding="async" alt="PyTorch 2.15 AllReduce stream ordering. Both paths first compute x = a @ b. Synchronous AllReduce runs before z = c @ d on the current CUDA stream. Asynchronous AllReduce runs on the internal PyTorch stream after an input-ready event, overlaps independent z = c @ d, and signals a completion event that the current stream waits on before using x." />
</a>

<figcaption>

CUDA stream ordering for synchronous and asynchronous AllReduce in PyTorch 2.15.

</figcaption>
</figure>

**In-place and out-of-place:** These terms describe whether input and output share storage. An in-place collective writes the result into its input buffer, replacing the original values. An out-of-place collective writes into separate output storage and preserves the input. PyTorch's collective APIs [^pytorch-buffers] expose this distinction through their tensor arguments:

* <u>AllReduce:</u> `dist.all_reduce(x)` operates in place: `x` is both input and output, and the call has no separate output-tensor argument.
* <u>AllGather, ReduceScatter, and AlltoAll:</u> `dist.all_gather_single(output, x)`, `dist.reduce_scatter_single(output, x)`, and `dist.all_to_all_single(output, x)` take explicit output tensors. With separately allocated output storage, these calls are out-of-place. The caller must allocate `output` with the required size.

To preserve `x` when using `dist.all_reduce`, reduce a copy:

```python
reduced = x.clone()
dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
```

This still performs an in-place AllReduce on `reduced`; the clone preserves `x` at the cost of an extra buffer and copy. We note that the underlying `ncclAllReduce` API [^nccl-api] accepts separate input and output pointers, while passing the same pointer selects an in-place operation [^inplace].

**SendRecv:** Point-to-point communication only requires the participating sender and receiver, rather than the whole group. Each send must match a receive with the same element count and datatype [^p2p]. Multiple messages between the same ordered pair of ranks match in order; NCCL does not provide message tags to distinguish them. The following exchanges data with neighboring ranks using one batch:

```python
rank = dist.get_rank()
nranks = dist.get_world_size()
send_buffer = torch.full((4,), float(rank), device="cuda")
recv_buffer = torch.empty_like(send_buffer)

ops = [
    dist.P2POp(dist.isend, send_buffer, (rank + 1) % nranks),
    dist.P2POp(dist.irecv, recv_buffer, (rank - 1) % nranks),
]
requests = dist.batch_isend_irecv(ops)
for request in requests:
    request.wait()

received = recv_buffer + 1  # Safe on the stream on which we waited.
```

Batching allows mutually dependent sends and receives to progress together [^p2p]. Calling a blocking send first on every rank can otherwise leave everyone waiting for a receive that has not been issued. The order between a batch's send and receive is not itself the matching rule; the message sequence for each peer and direction is. If rank 0 sends `A` then `B` to rank 1, rank 1 must receive `A` then `B` from rank 0.

**Uneven AlltoAll:** `dist.all_to_all_single` [^pytorch-splits] accepts `input_split_sizes` and `output_split_sizes` for different amounts of data per peer. The amount rank `i` sends to rank `j` must equal what `j` expects from `i`, and both ranks must agree on the datatype. These split sizes are still host-side lists. This supports irregular traffic volumes, but does not remove the GPU-to-host dependency when an MoE router produces the sizes on the GPU.

## Remark

Collective primitives are a great abstraction to simplify building distributed ML systems. However, as we will talk more about in later chapters on NCCL and DeepEP, regular collective primitives also sacrifice efficiency for emerging MoE workloads in some cases.
Nevertheless, collective primitives are widely used in ML workloads, so we will look at their specific implementation algorithms in the next chapter.

## References

[^pytorch]: PyTorch. *Distributed communication package*, Python collective APIs and synchronous/asynchronous operation semantics, version 2.15. <https://docs.pytorch.org/docs/2.15/distributed.html#synchronous-and-asynchronous-collective-operations>
[^streams]: NVIDIA. *NCCL User Guide*, “CUDA Stream Semantics.” <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/streams.html>
[^nccl-api]: NVIDIA. *NCCL User Guide*, “Collective Communication Functions.” <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html>
[^collectives]: NVIDIA. *NCCL User Guide*, “Collective Operations.” <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html>
[^pointers]: NVIDIA. *NCCL User Guide*, “Data Pointers.” <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/data.html>
[^cuda-graphs]: PyTorch. *CUDA semantics*, CUDA Graph capture constraints, version 2.15. <https://docs.pytorch.org/docs/2.15/notes/cuda.html#constraints>
[^nccl-graphs]: NVIDIA. *NCCL User Guide*, “Using NCCL with CUDA Graphs.” <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html>
[^fsdp]: PyTorch. *Getting Started with Fully Sharded Data Parallel (FSDP2)*, parameter AllGather, gradient ReduceScatter, and prefetching. <https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html>
[^zero-sm]: Zhenhao He, Siyuan Shen, Ke Wen, et al. *Zero-SM NCCL: A Systematic Guide to Designing and Deploying SM-Free GPU Communication*. NVIDIA and ETH Zurich, arXiv:2611.18075v1, 2026. <https://arxiv.org/html/2611.18075v1>
[^megatron]: Mohammad Shoeybi, Mostofa Patwary, Raul Puri, et al. *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*. Section 3, arXiv:1909.08053v4. <https://arxiv.org/html/1909.08053v4#S3>
[^nvls]: NVIDIA. *NCCL User Guide*, `NCCL_NVLS_ENABLE` and NVLink SHARP reduction offload. <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-nvls-enable>
[^performance]: NVIDIA. *nccl-tests*, “Performance reported by NCCL tests.” <https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md>
[^alltoall-bw]: NVIDIA. *nccl-tests*, `AlltoAllGetBw` in `src/alltoall.cu`, logical size and bandwidth correction. <https://github.com/NVIDIA/nccl-tests/blob/master/src/alltoall.cu>
[^pytorch-nccl]: PyTorch. `ProcessGroupNCCL.cpp`, stream selection in `collective`, input ordering in `syncStream`, and completion ordering in `WorkNCCL::wait` and `synchronizeStream`, version 2.15.0. <https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp>
[^pytorch-buffers]: PyTorch. *Distributed communication package*, `all_reduce`, `all_gather_single`, `reduce_scatter_single`, and `all_to_all_single` tensor arguments, version 2.15. <https://docs.pytorch.org/docs/2.15/distributed.html#collective-functions>
[^inplace]: NVIDIA. *NCCL User Guide*, “In-place Operations.” <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/inplace.html>
[^p2p]: NVIDIA. *NCCL User Guide*, “Point-to-point communication.” <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html>
[^pytorch-splits]: PyTorch. `distributed_c10d.py`, `all_to_all_single` and split-size arguments, version 2.15.0. <https://github.com/pytorch/pytorch/blob/v2.15.0/torch/distributed/distributed_c10d.py>
