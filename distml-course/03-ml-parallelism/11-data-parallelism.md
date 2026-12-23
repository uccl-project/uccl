---
slug: ml-parallelism/data-parallelism
title: "Data Parallelism"
author: "Yang Zhou and the UCCL community"
completed: "2026-12"
description: ""
part: 3
order: 1
---

## Introduction

A 7B model takes only 14 GB of GPU memory to store in BF16. Suppose we have four 80 GB GPUs. Can we train this model with the commonly used AdamW optimizer? That depends on how much of the model state we keep on each GPU.
If we simply put a copy of the model on each GPU, let the four GPUs train on different data, AllReduce the gradients, and then update the weights with AdamW, we can run out of memory on all four GPUs. In our mixed-precision setup, each GPU also has to store the gradients, a master copy of the weights, and the AdamW moments.

Data parallelism (DP) distributes training data across GPUs while keeping their model updates consistent. To solve the memory issue, we can also shard the model state across GPUs. The tricky part is deciding which GPU should do the update and where we should keep the updated weights. As we will see, placing the optimizer step between the ReduceScatter and AllGather phases of a ring AllReduce can save us tens of gigabytes of GPU memory.

This chapter will cover training on a single GPU, distributed data parallelism (DDP), the Zero Redundancy Optimizer (ZeRO), fully sharded data parallelism (FSDP), hybrid sharded data parallelism (HSDP), and the performance of these approaches.
In the following chapters, we will see how to partition an operator (tensor parallelism), the experts (expert parallelism), a long sequence (context parallelism), and the model layers (pipeline parallelism).

## Training on a Single GPU

**The training step:** Let's first train on a single GPU. Take a linear layer `Y = X @ W` as an example. Each row of `X` represents a token, and all tokens use the same weight matrix `W`.

* <u>Forward:</u> We compute `Y` and feed it to the next layer. After the last layer, we compute a loss, e.g., the average cross-entropy loss over the tokens we want the LLM to predict.
* <u>Backward:</u> Given the gradient `dY` from the next layer, we do two more matrix multiplications. `dX = dY @ W.T` gives the activation gradient (`dgrad`) to pass to the previous layer. `dW = X.T @ dY` gives the weight gradient (`wgrad`) to update this layer.
* <u>Optimizer step:</u> With SGD, we can simply do `W -= lr * dW`. AdamW [^adamw] also keeps two running averages for each parameter, one of the gradient and the other of its square. It uses them to scale the update and applies weight decay separately.

**Memory consumption:** The two running averages alone can take up four times as much memory as the BF16 model. Let's use the mixed-precision layout in the ZeRO paper [^zero] with BF16 as our 16-bit format. We keep an FP32 master copy of the weights so that small updates can accumulate even when rounding to BF16 would lose them.
We count the master weights and the two moments as optimizer state throughout this chapter. We use decimal GB and round the model size to 7 billion parameters until we get to the experiments.

| Model state | Bytes per parameter | 7B model |
| --- | ---: | ---: |
| BF16 weights | 2 | 14 GB |
| BF16 gradients | 2 | 14 GB |
| FP32 master weights | 4 | 28 GB |
| Two FP32 AdamW moments | 8 | 56 GB |
| Total | 16 | 112 GB |

**Activations:** We also need to keep `X` around for `X.T @ dY`. Doubling the number of tokens doubles the size of `X`, while the sizes of `W` and `dW` stay the same. This distinction is important. Splitting a batch across four GPUs can reduce the activation memory on each GPU, but we still have 112 GB of model state per GPU if we replicate everything.

## PyTorch DDP

**Data-parallel execution:** Let's say we train on 32 sequences of the same length per optimizer step. We start GPUs a, b, c, and d with the same weights and optimizer state, and give each GPU eight different sequences. Each GPU can now run forward and backward locally.

**Gradient synchronization:** Only `dW` needs to be combined across GPUs. Take GPU a as an example. Its `dX` goes to the previous layer on GPU a for the same eight sequences. However, its `dW` only tells us how to update the weights based on these eight sequences.

Suppose each GPU computes its mean loss over the same number of tokens. If we call the local losses `L_a` through `L_d`, the global loss is `(L_a + L_b + L_c + L_d) / 4`. Taking the derivative gives us exactly the average of the four local weight gradients. PyTorch DDP [^ddp] AllReduces these gradients during backward. All four GPUs then run AdamW independently and get the same updated weights. We don't have to broadcast the weights after every step.

**Gradient accumulation:** If eight sequences still take too much activation memory, we can process two at a time and accumulate gradients over four microbatches. Note that our global batch size remains `4 GPUs × 2 sequences × 4 microbatches = 32 sequences`. We only need to synchronize gradients on the last backward pass.
Assume we have initialized NCCL as in [Chapter 6](/distml/collective-communication/primitives/), placed the model on the local GPU, and prepared four equal-sized microbatches per rank. Below, `loss_fn` returns the mean loss, and each microbatch has the same number of valid tokens.

```python
from contextlib import nullcontext
from torch.nn.parallel import DistributedDataParallel as DDP

model = DDP(model, device_ids=[torch.cuda.current_device()])
optimizer = torch.optim.AdamW(model.parameters())
optimizer.zero_grad(set_to_none=True)

for i, (x, target) in enumerate(microbatches):
    last = i == len(microbatches) - 1
    sync = nullcontext() if last else model.no_sync()
    with sync:
        loss = loss_fn(model(x), target)
        (loss / len(microbatches)).backward()

optimizer.step()
```

To skip synchronization on the first three microbatches, we need to put both forward and backward inside `no_sync()` [^no-sync]. Otherwise, we may end up communicating the same amount of data four times. Accumulation lets us reuse the activation memory after each backward pass, at the cost of running smaller matrix multiplications.

**Communication overhead:** The gradient size is independent of the batch size. For our 7B model, we AllReduce 14 GB of gradients per step. Recall the [ring AllReduce](/distml/collective-communication/algorithms/#ring) in Chapter 7. With four GPUs, each GPU sends `3/4 × 14 = 10.5 GB` during the ReduceScatter phase and another 10.5 GB during the AllGather phase. Each GPU receives just as much. For simplicity, we count only the bytes sent per GPU below.

**Gradient bucketing:** We can overlap AllReduce with backward by grouping gradient tensors into *buckets* [^buckets]. For example, suppose we have four layers and put each layer's gradients in a separate bucket. As soon as layer 3's gradients are ready, we can AllReduce them while computing the gradients of layers 2, 1, and 0. PyTorch DDP launches the AllReduces in the same bucket order on all ranks.

* <u>Small buckets:</u> We can start communication earlier, but we pay the collective startup cost more often. Note that `bucket_cap_mb` is a target. DDP can put a single 224 MiB gradient in a bucket even if we set the cap to 64 MiB.
* <u>Large buckets:</u> Each AllReduce can better amortize its startup cost. However, a single late gradient can delay the communication of the entire bucket.

## DeepSpeed ZeRO

**Sharding model state:** Right after ReduceScatter, GPU a already has the averaged gradient for the first quarter of a layer. It also has the weights and AdamW moments for that quarter. So why wait for AllGather to update those weights?
Let's follow one layer on GPUs a, b, c, and d. Each GPU computes `Y = X @ W` in forward and `dX` and `dW` in backward. We split `W` into four shards `[w₀, w₁, w₂, w₃]`. GPU a's local `dW` is `[a₀, a₁, a₂, a₃]`. After ReduceScatter and averaging, GPU a gets `g₀ = (a₀ + b₀ + c₀ + d₀) / 4`. We use `w′₀` for the updated first weight shard.

**DDP:** Each GPU has all four weight shards for forward and backward. After ReduceScatter, GPU a AllGathers `g₁`, `g₂`, and `g₃` and updates all four weight shards. GPUs b, c, and d do exactly the same updates.

<figure>
<a href="/distml/03-ml-parallelism/images/11-ddp.png" aria-label="Open the four-GPU DDP training schedule">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/11-ddp.png" width="3840" height="920" loading="lazy" decoding="async" alt="All four GPUs gather the averaged gradients during backward and apply the same AdamW update to all four weight shards." />
</a>
</figure>

ZeRO [^zero] removes this redundancy in three stages. Notice where backward ends in each diagram.

* <u>ZeRO-1:</u> We shard the optimizer state. In the schedule below, each GPU keeps its full local gradients until backward finishes. We then ReduceScatter the gradients and let GPU a update only `w₀` using `g₀`. GPUs b, c, and d update the other three shards in parallel. Finally, we AllGather the updated BF16 weights so that each GPU has the full model for the next forward pass. This cuts the optimizer state per GPU from 84 GB to 21 GB.

  <figure>
  <a href="/distml/03-ml-parallelism/images/11-zero-1.png" aria-label="Open the four-GPU ZeRO-1 training schedule">
    <img class="course-diagram" src="/distml/03-ml-parallelism/images/11-zero-1.png" width="3840" height="920" loading="lazy" decoding="async" alt="Each GPU keeps its local gradients through backward, then runs ReduceScatter, updates one weight shard, and gathers all four updated shards." />
  </a>
  </figure>

* <u>ZeRO-2:</u> We move ReduceScatter into backward so GPU a can keep just its gradient shard `g₀` once each layer's ReduceScatter finishes. For example, suppose our 7B model has four equal-sized layers. Each layer produces `14 / 4 = 3.5 GB` of gradients per GPU. GPU a keeps `3.5 / 4 = 0.875 GB` per layer, saving `14 − 3.5 = 10.5 GB` in total. To amortize the collective startup cost, we can group gradient tensors from multiple layers into a *gradient bucket* and launch a single ReduceScatter once all the tensors in the bucket are ready. Note that the AdamW update and weight AllGather stay the same as in ZeRO-1.

  <figure>
  <a href="/distml/03-ml-parallelism/images/11-zero-2.png" aria-label="Open the four-GPU ZeRO-2 training schedule">
    <img class="course-diagram" src="/distml/03-ml-parallelism/images/11-zero-2.png" width="3840" height="920" loading="lazy" decoding="async" alt="Each GPU runs ReduceScatter during backward, then updates its own weight shard and gathers all four updated shards." />
  </a>
  </figure>

* <u>ZeRO-3:</u> We also shard the weights. GPU a starts with `w₀`, AllGathers the full `W` for `X @ W`, and releases it after forward. We need `W` again for `dX = dY @ W.T`, so we AllGather it again in backward. After ReduceScatter and AdamW, GPU a keeps only `w′₀`. The next AllGather can wait until we run this layer again.

  <figure>
  <a href="/distml/03-ml-parallelism/images/11-zero-3.png" aria-label="Open the four-GPU ZeRO-3 training schedule">
    <img class="course-diagram" src="/distml/03-ml-parallelism/images/11-zero-3.png" width="3840" height="920" loading="lazy" decoding="async" alt="Each GPU gathers weights for forward and again for backward, reduces the gradients with ReduceScatter, and keeps only its updated weight shard." />
  </a>
  </figure>

**Memory vs. communication:** Suppose we have `P` parameters and `D` GPUs, i.e., a DP degree of `D`. Each ring AllGather or ReduceScatter sends `S = 2P × (D − 1) / D` bytes per GPU over the whole model. We assume one forward and one backward per step, and release the gathered weights after forward in ZeRO-3. The following memory calculation assumes equal-sized shards and excludes temporary buffers and activations.
Recall that each parameter takes 2 bytes for the BF16 weight, 2 for its gradient, and 12 for the FP32 master weight and two AdamW moments. We divide only the sharded terms by `D`.

| Strategy | Weights | Gradients | Optimizer state | Total per GPU (bytes) | 7B on 4 GPUs | Sent per GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DDP | `2P` | `2P` | `12P` | `16P` | 112 GB | 21 GB |
| ZeRO-1 | `2P` | `2P` | `12P/D` | `4P + 12P/D` | 49 GB | 21 GB |
| ZeRO-2 | `2P` | `2P/D` | `12P/D` | `2P + 14P/D` | 38.5 GB | 21 GB |
| ZeRO-3 | `2P/D` | `2P/D` | `12P/D` | `16P/D` | 28 GB | 31.5 GB |

DDP, ZeRO-1, and ZeRO-2 all send `2S` bytes per GPU per step. Across all layers, the communication volume is equivalent to one ReduceScatter and one AllGather over the whole model. Switching the AllGather from gradients to updated weights costs no extra bytes since both use BF16. ZeRO-3 sends `3S` bytes, or 50% more, because it gathers the weights twice.

## PyTorch FSDP

PyTorch's Fully Sharded Data Parallelism (FSDP) [^fsdp] uses the same idea as ZeRO-3. The interesting implementation challenge is to let a layer see the full weight matrix when each GPU owns only a shard.

**Parameter lifetime:** Let's zoom in on a layer with 4 MB of BF16 weights. PyTorch FSDP2 [^fully-shard] represents each sharded parameter as a `DTensor`. Each of our four GPUs owns a 1 MB shard of this layer's weights.

* <u>Forward:</u> Before entering the layer, FSDP AllGathers the four shards into a 4 MB buffer on each GPU. The layer sees an ordinary tensor and runs the same `X @ W` as on a single GPU. Once the layer finishes, we can free the gathered buffer.
* <u>Backward:</u> We need `X` to compute `dW` and `W` to compute `dX = dY @ W.T`. If we freed the gathered buffer after forward, we have to AllGather `W` again. Once we have `dW`, a ReduceScatter leaves each GPU with 1 MB of averaged gradients for its own weights.
* <u>Optimizer step:</u> Each GPU updates its own 1 MB shard using its local optimizer state. The next forward pass will gather the updated weights, so we don't need another AllGather here.

**Weight rematerialization:** GPU a always keeps its 1 MB shard `w₀`, but we can free the separate 4 MB buffer holding `W`. For the first layer, setting `reshard_after_forward=True` frees this buffer while all the other layers run. For the last layer, backward starts almost immediately, so we can set `reshard_after_forward=False` and reuse `W`.

<figure>
<a href="/distml/03-ml-parallelism/images/11-lifecycle.png" aria-label="Open the FSDP weight buffer comparison on GPU a">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/11-lifecycle.png" width="3840" height="1170" loading="lazy" decoding="async" alt="GPU a keeps its 1 MB shard in both cases. Both paths AllGather the four shards for forward. Resharding frees the 4 MB buffer and gathers the weights again for backward. Keeping the buffer lets backward reuse it." />
</a>

<figcaption>

Resharding frees 4 MB until the next AllGather.

</figcaption>
</figure>

**Activation checkpointing:** We can also save memory by recomputing intermediate activations during backward. Suppose a Transformer layer produces the input `X` to our linear layer halfway through its forward pass. With activation checkpointing [^checkpoint], we save the Transformer layer's input and rerun the first half during backward to recover `X` for `dW = X.T @ dY`. Basically, recovering `W` (i.e., weight rematerialization) costs extra communication, while recovering `X` costs extra computation.

**Sharding granularity:** FSDP can bucket both weights and gradients to improve collective efficiency. Each call to `fully_shard` [^fully-shard] groups parameters for communication, typically one Transformer layer at a time, but we can also group two or more layers together. We AllGather the group's weights in one collective and ReduceScatter its gradients in another.

**Parameter prefetching:** FSDP can overlap the AllGather of the next layer's weights with the current layer's forward computation. For example, while computing layer 0, we can AllGather layer 1's weights on a separate CUDA stream. The compute stream only needs to wait if the weights are still being gathered when it reaches layer 1. Two issues make parameter prefetching interesting yet challenging in practice.

* <u>Memory management:</u> Prefetching too far ahead can undo much of the memory savings from sharding. PyTorch FSDP2 already prefetches the next layer's weights by default. We can explicitly prefetch [^prefetch] layers 1 and 2 while processing layer 0, but now we may have three layers' worth of full weights in memory. If layer 0 already hides the AllGather for layer 1, fetching layer 2 earlier may buy us very little.
* <u>Resource contention:</u> Even a fully overlapped NCCL kernel can slow down a GEMM. The two kernels may compete for SMs and HBM bandwidth. In FSDP backward, AllGather and ReduceScatter can also compete for NVLink bandwidth. Therefore, we should measure the entire training step along with the communication left after computation finishes.

<figure>
<a href="/distml/03-ml-parallelism/images/11-overlap.png" aria-label="Open the communication overlap timelines">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/11-overlap.png" width="3840" height="1440" loading="lazy" decoding="async" alt="DDP overlaps AllReduce for layers 3, 2, and 1 with backward on layers 2, 1, and 0, respectively. FSDP gathers the next layer's weights during forward. The last AllReduce and first AllGather remain exposed." />
</a>

<figcaption>

The last AllReduce in DDP and the first AllGather in FSDP remain exposed.

</figcaption>
</figure>

## PyTorch HSDP

Full sharding can put the RDMA network on the critical path of every Transformer layer. Suppose we have two nodes with eight GPUs each. If we shard a layer across all 16 GPUs, half of its weights reside on the other node. Even before the first matrix multiplication, we have to fetch those weights over RDMA.

**Hybrid sharding:** HSDP [^fsdp] lets us shard within each node and replicate across nodes. We still process 16 different microbatches in parallel. The two nodes simply keep identical copies of the model state, each distributed across eight GPUs.

<figure>
<a href="/distml/03-ml-parallelism/images/11-hsdp.png" aria-label="Open the two-node HSDP diagram">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/11-hsdp.png" width="3840" height="1420" loading="lazy" decoding="async" alt="Two rows of eight GPUs form two NVLink sharding groups. GPU i on the first node and GPU i plus eight on the second node AllReduce the same gradient shard over RDMA." />
</a>

<figcaption>

HSDP on two nodes with eight GPUs each.

</figcaption>
</figure>

Let's follow the first shard on GPUs 0 and 8.

* <u>Within a node:</u> We AllGather weights and ReduceScatter gradients over NVLink. GPU 0 gets the first gradient shard reduced over GPUs 0–7. GPU 8 gets the same portion reduced over GPUs 8–15.
* <u>Across nodes:</u> GPUs 0 and 8 AllReduce [^reduce] just this shard over RDMA. The other seven pairs do the same in parallel. After averaging over all 16 inputs, GPUs 0 and 8 apply identical updates. This is why we don't have to exchange weights across nodes in the next forward pass.

**Sharding degree:** For our 7B model, HSDP increases the model state per GPU from `112 / 16 = 7 GB` to `112 / 8 = 14 GB`. In return, each GPU only needs to AllReduce `14 / 8 = 1.75 GB` of gradients with one remote peer per step. The eight GPUs together still send 14 GB per node, so the [GPU-to-NIC topology](/distml/gpu-communication/topology/) matters.
In PyTorch FSDP2, we pass the same two-dimensional device mesh to each layer via `fully_shard(layer, mesh=mesh)`. Here we assume consecutive ranks within each node.

```python
from torch.distributed.device_mesh import init_device_mesh
mesh = init_device_mesh("cuda", (2, 8), mesh_dim_names=("replicate", "shard"))
```

Note that having another copy of each shard also comes in handy for [fault recovery](/distml/collective-communication/fault-tolerance/#fault-tolerant-training). A surviving replica has the parameters and optimizer state that a replacement replica needs to catch up.

## Performance Evaluation

**Setup:** Our [benchmark](https://github.com/uccl-project/uccl/blob/main/distml-course/03-ml-parallelism/code/11-bench.py) trains 40 [SwiGLU](https://arxiv.org/abs/2002.05202) MLP layers (7.05B parameters) with BF16 weights and gradients and FP32 AdamW updates. We implement ZeRO-1 and ZeRO-2 with PyTorch collectives.
By default, we use four GB300 GPUs connected by NVLink, 2,048 tokens per GPU, a 64 MiB DDP bucket cap, and FSDP2 resharding after forward. Our [results](https://github.com/uccl-project/uccl/blob/main/distml-course/03-ml-parallelism/code/11-results.csv) show the median of 15 step times after five warmup steps, using the slowest rank at each step. Note that this benchmark illustrates the tradeoffs among DP schemes. Its results may differ from those of real-world large-scale training runs.

**Memory consumption:** Switching from DDP to FSDP cuts peak tensor memory [^peak] from 123.1 GB to 36.0 GB per GPU. HSDP uses two groups of two GPUs on the same node.
ZeRO-2 saves 10.6 GB of gradient storage per GPU compared with ZeRO-1, yet peak memory drops by only about 4 GB. By the time ZeRO-1 holds all the gradients, the backward pass has already freed most of the saved activations.

| Strategy | State (GB) | Peak (GB) | Step (ms) |
| --- | ---: | ---: | ---: |
| DDP | 112.7 | 123.1 | 135.3 |
| ZeRO-1 | 49.3 | 49.5 | 121.3 |
| ZeRO-2 | 38.8 | 45.6 | 121.1 |
| FSDP | 28.2 | 36.0 | 117.5 |
| HSDP | 56.4 | 60.7 | 135.5 |

**Training scalability:** On four GPUs, DDP is slightly faster than FSDP at 512 tokens per GPU. At 2,048 tokens per GPU, FSDP reaches 97% of linear scaling, compared with 84% for DDP. More tokens give us more computation to overlap with the same amount of communication.

<figure>
<a href="/distml/03-ml-parallelism/images/11-scaling.png" aria-label="Open the GB300 throughput plots">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/11-scaling.png" width="3840" height="1590" loading="lazy" decoding="async" alt="At four GPUs, DDP and FSDP reach 19.4 and 18.5 thousand tokens per second at 512 tokens per GPU, and 60.6 and 69.7 thousand at 2,048 tokens per GPU." />
</a>

<figcaption>

MLP throughput on up to four GB300s.

</figcaption>
</figure>

## Remark

DP is one of the two most complicated forms of parallelism in my opinion (the other is pipeline parallelism). It couples memory and SM management, collective scheduling, and fault tolerance.
Although the idea seems simple in theory, implementing it efficiently and running it reliably at scale are challenging in practice. You often face interference between compute and communication kernels, RDMA network congestion that's hard to diagnose, and unexpected GPU software and hardware failures.
Anyway, we'll leave it to you to explore these practical challenges once you begin to train LLMs at scale.

So far, every GPU still computes the entire `X @ W` for its own tokens. If even one weight matrix is too large to materialize on a GPU, we need to partition the matrix multiplication itself. This brings us to [tensor parallelism](/distml/ml-parallelism/tensor-parallelism/).

## References

[^adamw]: Ilya Loshchilov and Frank Hutter. *Decoupled Weight Decay Regularization*. ICLR 2019. <https://arxiv.org/abs/1711.05101>

[^zero]: Samyam Rajbhandari et al. *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*. SC 2020, Sections 3–5 and 7. <https://arxiv.org/pdf/1910.02054>

[^ddp]: Shen Li et al. *PyTorch Distributed: Experiences on Accelerating Data Parallel Training*. VLDB 2020. <https://arxiv.org/abs/2006.15704>

[^no-sync]: PyTorch. `DistributedDataParallel.no_sync` in `torch/nn/parallel/distributed.py`. <https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/nn/parallel/distributed.py#L1659-L1678>

[^buckets]: PyTorch. DDP bucket assignment in `torch/csrc/distributed/c10d/reducer.cpp`. <https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/csrc/distributed/c10d/reducer.cpp#L2352-L2370>

[^fsdp]: Yanli Zhao et al. *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel*. VLDB 2023, Section 3.2 and Figure 4. <https://arxiv.org/pdf/2304.11277#page=5>

[^fully-shard]: PyTorch. `fully_shard`, parameter grouping, mixed precision, and resharding in FSDP2. <https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/distributed/fsdp/_fully_shard/_fully_shard.py#L98-L219>

[^checkpoint]: PyTorch. *Current and New Activation Checkpointing Techniques in PyTorch*. <https://pytorch.org/blog/activation-checkpointing-techniques/>

[^prefetch]: PyTorch. `FSDPModule.set_modules_to_forward_prefetch`. <https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/distributed/fsdp/_fully_shard/_fully_shard.py#L513-L532>

[^reduce]: PyTorch. `foreach_reduce` in FSDP2, AllReduce after ReduceScatter. <https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py#L632-L664>

[^peak]: PyTorch. `torch.cuda.max_memory_allocated` in `torch/cuda/memory.py`. <https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/cuda/memory.py#L550-L569>
