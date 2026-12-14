---
slug: collective-communication/algorithms
title: "Collective Algorithms"
author: "Yang Zhou and the UCCL community"
completed: "2026-12"
description: ""
part: 2
order: 2
---

## Introduction

Collective primitives specify how to call these collective communication operations, while collective algorithms determine how data moves between GPUs.
Commonly used collective algorithms include ring, tree, PAT, and direct AlltoAll.
Collective algorithms also have a big impact on the numerical errors in reduction collectives on low-precision floating-point numbers. The root cause is the non-associativity of floating-point arithmetic. This becomes especially critical during long pretraining runs.

## AllReduce Algorithms

AllReduce can be viewed as a ReduceScatter followed by an AllGather, or a Reduce followed by a Broadcast. Thus, we mainly focus here on how to efficiently implement AllReduce, while ReduceScatter, AllGather, Reduce, and Broadcast can be derived from it.
We will use the same four GPUs throughout this chapter. Each GPU has a 4 MB tensor, which we split into four 1 MB shards. GPU a has `[a₀, a₁, a₂, a₃]`, GPU b has `[b₀, b₁, b₂, b₃]`, and so on.
After a sum AllReduce, every GPU should have `[s₀, s₁, s₂, s₃]`, where `s₀ = a₀ + b₀ + c₀ + d₀`, and so on.

### Ring

At a high level, each GPU is responsible for one shard in ReduceScatter. For example, GPU a is responsible for getting `s₀` and then sharing it with the other three GPUs in AllGather.
In a ring, each GPU sends to its next neighbor and receives from its previous neighbor.
Let's connect our GPUs in the order `a → b → c → d → a`. All four GPUs send one shard at the same time.

* During <u>ReduceScatter</u>, GPUs a, b, c, and d first send `a₃`, `b₀`, `c₁`, and `d₂`, respectively. Each GPU adds its local contribution to the shard it receives and forwards the partial sum in the next step. For example, GPU a receives `d₂` from GPU d and sends `a₂ + d₂` to GPU b in step 2. After three steps, GPUs a, b, c, and d have `s₀`, `s₁`, `s₂`, and `s₃`, respectively.
* During <u>AllGather</u>, each GPU sends its completed sum once and then forwards the sums it receives. For example, GPU a sends `s₀`, `s₃`, and `s₂` to GPU b in the three steps. Meanwhile, it receives `s₃`, `s₂`, and `s₁` from GPU d. In NCCL's ring implementation [^ring], each GPU can start forwarding its own sum as soon as it finishes the last addition.

<figure>
<a href="/distml/02-collective-communication/images/07-ring.png" aria-label="Open the ring AllReduce diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/07-ring.png" width="3840" height="4843" loading="lazy" decoding="async" alt="At every step, each GPU sends one shard to its next neighbor. Three ReduceScatter steps leave one completed sum per GPU, and three AllGather steps copy those sums to every GPU." />
</a>

<figcaption>

AllReduce ring: each GPU sends one shard per step.

</figcaption>
</figure>

The ring is bandwidth efficient, but its latency grows linearly with the number of GPUs. With `n` GPUs and an `M`-byte input per GPU, each GPU sends `M/n` bytes in each of `2(n − 1)` steps. That's `2(n − 1)M/n` bytes, exactly the volume we used to calculate AllReduce BusBw in the [last chapter](/distml/collective-communication/primitives/). In our example, each GPU sends 6 MB and receives 6 MB.

For a small message, we can spend much more time waiting for the next partial sum than transmitting the real data, due to fixed small-message latency and network stragglers. For example, with 1,024 GPUs, a single shard goes through 1,023 hops to finish the reduction and another 1,023 hops to reach the last GPU, with each hop adding the fixed latency plus any delay caused by stragglers. Can we let different groups of GPUs reduce their inputs at the same time?

### Tree

In a tree, multiple GPUs can send their inputs to the same parent in parallel. Let's first use a single tree for the entire 4 MB tensor, with GPU a as the root.

* During <u>Reduce</u>, GPUs b and d send their tensors to GPU c at the same time. GPU c adds both tensors to its own and sends the partial sum to GPU a. GPU a adds its own tensor to get the final sum.
* During <u>Broadcast</u>, the data flows back down the same tree. GPU a sends the 4 MB result to GPU c. GPU c then sends one copy to GPU b and another to GPU d.

Notice how uneven the traffic is during Broadcast. GPU c sends `2 × 4 MB = 8 MB`, while GPUs b and d only receive data. Can we let GPU b do half of GPU c's forwarding work?

<figure>
<a href="/distml/02-collective-communication/images/07-single-tree.png" aria-label="Open the single-tree AllReduce diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/07-single-tree.png" width="3840" height="4171" loading="lazy" decoding="async" alt="GPUs b and d send all four shards through GPU c to the root, GPU a. During Broadcast, GPU a sends 4 MB to GPU c, which forwards 4 MB each to GPUs b and d. GPUs b and d send 0 MB." />
</a>

<figcaption>

The AllReduce single tree (strawman) causes severe traffic imbalance.

</figcaption>
</figure>

NCCL's double binary trees [^trees] do exactly this. We split the tensor into two 2 MB halves and run the two trees in parallel, as shown below.

* For <u>shards 0 and 1</u>, we keep the same tree. GPU a computes `s₀` and `s₁` and sends them back through GPU c to GPUs b and d.
* For <u>shards 2 and 3</u>, GPUs a and c send their shards to GPU b. GPU b adds its own contributions and forwards the partial sums to GPU d. GPU d finishes `s₂` and `s₃` and sends them back through GPU b to GPUs a and c.

During Broadcast, GPUs b and c now each send `2 × 2 MB = 4 MB`. This cuts GPU c's outgoing traffic in half.

<figure>
<a href="/distml/02-collective-communication/images/07-tree.png" aria-label="Open the tree AllReduce diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/07-tree.png" width="3840" height="4171" loading="lazy" decoding="async" alt="GPUs b and d send shards 0 and 1 through c to a. GPUs a and c send shards 2 and 3 through b to d. During Broadcast, GPUs a and d each send 2 MB, and GPUs b and c each send 4 MB." />
</a>

<figcaption>

AllReduce double binary tree: each tree handles two shards.

</figcaption>
</figure>

A balanced tree reduces the number of dependent steps from linear to logarithmic. For example, a tree of depth 10 can connect 1,024 GPUs in 10 steps up and 10 steps down. This is why a tree can outperform a ring for small messages at scale [^tree]. Note that one step here can involve receiving from two children, so it need not take the same time as one ring step.

### PAT

What if we only need ReduceScatter, e.g., to shard gradients in FSDP? Each GPU should end up with one reduced shard. The Parallel Aggregated Trees (PAT) algorithm [^pat] gives each shard its own tree, rooted at the GPU that needs the result.

* In <u>ReduceScatter step 1</u>, each GPU sends two shards to its previous neighbor. GPUs b and d send shards 0 and 2 to GPUs a and c, respectively. GPUs a and c send shards 1 and 3 to GPUs d and b, respectively. Now each shard has two partial sums on opposite GPUs.
* In <u>ReduceScatter step 2</u>, opposite GPUs exchange one partial sum each. GPU c sends `c₀ + d₀` to GPU a, and GPU a sends `a₂ + b₂` to GPU c. Similarly, GPU d sends `a₁ + d₁` to GPU b, and GPU b sends `b₃ + c₃` to GPU d. Each GPU now has one completed sum.
* During <u>AllGather</u>, we reverse these two steps. GPUs a and c exchange `s₀` and `s₂`, while GPUs b and d exchange `s₁` and `s₃`. Each GPU then sends both of its completed sums to its next neighbor.

<figure>
<a href="/distml/02-collective-communication/images/07-pat.png" aria-label="Open the PAT diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/07-pat.png" width="3840" height="3931" loading="lazy" decoding="async" alt="Each GPU sends two shards to its previous neighbor, then exchanges one partial sum with the opposite GPU. AllGather reverses both exchanges." />
</a>

<figcaption>

AllReduce PAT: PAT sends two shards, then one.

</figcaption>
</figure>

With this aggregation, each GPU sends 2 MB and then 1 MB during ReduceScatter, compared with three 1 MB sends in a ring. Notice that we send the larger message to the closer peer. If we order the ranks by topology, we can keep more traffic within a server. In our example, putting GPUs a and b on one server and GPUs c and d on another keeps both 2 MB transfers for the even shards local.

With `n` GPUs, PAT can complete ReduceScatter and AllGather in `O(log n)` communication steps each.
PAT is particularly useful for small and medium messages across many GPUs [^nccl-pat]. NCCL implements PAT for `ncclReduceScatter` and `ncclAllGather`.

### Direct AlltoAll

Can we finish ReduceScatter in just one round of communication? That is a **two-shot AllReduce** implemented in a direct AlltoAll way, where each GPU communicates directly with all three peers in both rounds. What changes between the two rounds is which shards it sends.

* During <u>ReduceScatter</u>, each GPU sends a different shard to each peer. For example, GPU a keeps `a₀` and sends `a₁`, `a₂`, and `a₃` to GPUs b, c, and d, respectively. Meanwhile, it receives `b₀`, `c₀`, and `d₀` and computes `s₀` locally. GPUs b, c, and d compute `s₁`, `s₂`, and `s₃` in the same way.
* During <u>AllGather</u>, each GPU sends the same completed sum to all three peers. GPU a sends `s₀` three times and receives `s₁`, `s₂`, and `s₃` directly from their owners.

A practical example is vLLM's `cross_device_reduce_2stage` [^direct], which implements both rounds with peer memory reads within an NVLink domain.

<figure>
<a href="/distml/02-collective-communication/images/07-direct.png" aria-label="Open the direct AlltoAll diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/07-direct.png" width="3840" height="2596" loading="lazy" decoding="async" alt="In the first round, every GPU sends each peer a different shard. In the second, every GPU sends its completed sum to all three peers." />
</a>

<figcaption>

AllReduce direct: each GPU sends three shards per round.

</figcaption>
</figure>

Direct AlltoAll also puts more pressure on the network at scale because each GPU talks to every remote GPU, and flows can collide on the same switch links. However, it has the advantage of better numerical precision, as we will discuss in the next section.
In practice, efficiently running direct AlltoAll would require multi-pathing transports such as MRC [^mrc] and UCCL-Tran [^uccl] to help spread traffic across paths and avoid network congestion.

### Numerical Precision

Because floating-point math is not associative, changing the order of floating-point additions [^fp] can change the result of an AllReduce. For example, let's pick one element of shard 0 and set `a₀ = 2²⁴`, `b₀ = 1`, `c₀ = −2²⁴`, and `d₀ = 1`. The exact sum is 2. What do we get in FP32?

* In the <u>ring</u>, GPU c first computes `1 − 2²⁴`. Both this value and the result of adding `d₀` are exactly representable. GPU a adds `2²⁴` and gets 2.
* In <u>PAT</u>, GPU a first computes `2²⁴ + 1`. This is halfway between two FP32 numbers and rounds to `2²⁴` under round-to-nearest-even. GPU c gets `−2²⁴ + 1`. Adding the two partial sums gives us 1.

Does this mean a ring usually has better numerical precision? Let's do a simple [simulation](https://github.com/uccl-project/uccl/blob/main/distml-course/02-collective-communication/code/07-simulate.py) comparing the ring, double binary trees, PAT, and direct AlltoAll.
We vary the number of ranks from 4 to 1,024. Each rank contributes 32,768 independent standard normal samples in FP32.
We sum the same inputs in FP64 as our reference and report the [relative L₂ error](https://github.com/uccl-project/uccl/blob/main/distml-course/02-collective-communication/code/07-error.csv) `‖S₃₂ − S₆₄‖₂ / ‖S₆₄‖₂` over the entire output tensor.

With direct AlltoAll, the owner of each shard has all the inputs locally and can choose how to sum them. Here we use compensated summation (Sum2) [^sum2]. For each addition, we recover the rounding error and accumulate it in a separate FP32 variable. We add this correction back at the end. This costs extra local arithmetic without increasing the communication volume.

<figure>
<a href="/distml/02-collective-communication/images/07-error.png" aria-label="Open the numerical error plot at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/07-error.png" width="3840" height="1770" loading="lazy" decoding="async" alt="FP32 error grows fastest for the ring and more slowly for the tree and PAT. Direct AlltoAll with Sum2 stays near 2.5 times 10 to the minus 8 from 4 to 1,024 ranks." />
</a>

<figcaption>

FP32 AllReduce error relative to FP64.

</figcaption>
</figure>

How much does the summation order matter at 1,024 ranks?

* The <u>ring</u> has the largest error. Its first contribution goes through 1,023 successive additions.
* The <u>tree</u> and <u>PAT</u> combine partial sums in parallel. In PAT, each contribution goes through only 10 pairwise additions. The ring has about 5.7× the error of the tree and 6.7× that of PAT.
* <u>Direct AlltoAll with Sum2</u> has the smallest relative L₂ error, `2.54 × 10⁻⁸`, about 23× smaller than the ring's. The accuracy gain comes from compensating for rounding errors. The direct exchange gives each owner the freedom to choose this summation method.

## Reduce and Broadcast

In the double binary tree example, each half of the tensor goes through a Reduce to its root followed by a Broadcast from that root. What if we only need one of the two operations?

### Reduce

Only the root needs the final result of a Reduce. With 1,024 ranks, the root would have to receive and reduce 1,023 inputs by itself.
A **butterfly shuffle tree** halves the number of active ranks at each step. We pair up the ranks and let the higher rank in each pair send its value to the lower rank. The receiver combines the two values and moves on to the next step. We can use the same pairing for sum, min, or max.
Let's use GPUs a, b, c, and d as ranks 0, 1, 2, and 3, with GPU a as the root. All four shards follow the same path.

* In <u>step 1</u>, GPU b sends to GPU a, and GPU d sends to GPU c. For shard 0, GPUs a and c now have `a₀ + b₀` and `c₀ + d₀`, respectively.
* In <u>step 2</u>, GPU c sends its four partial sums to GPU a. GPU a adds them to its own partial sums and gets `[s₀, s₁, s₂, s₃]`. We are done since only GPU a needs the result.

<figure>
<a href="/distml/02-collective-communication/images/07-reduce.png" aria-label="Open the Reduce diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/07-reduce.png" width="3840" height="2020" loading="lazy" decoding="async" alt="GPUs b and d send all four shards to GPUs a and c, respectively. GPU c then sends its partial sums to GPU a. Only GPU a holds the four completed sums." />
</a>

<figcaption>

Butterfly reduction to GPU a.

</figcaption>
</figure>

The distance between partners doubles at each step. For a Reduce to rank 0, each active rank `i` pairs with rank `i ^ mask`, where `mask` starts at 1 and doubles after each step. For `n` ranks, where `n` is a power of two, this binomial tree [^binomial] takes `log₂ n` steps. With 1,024 ranks, the root receives just 10 tensors.

One example of this pairing on a GPU is a reduction within a CUDA warp. Each of the 32 lanes holds one value in a register. The butterfly mode of `shfl.sync` [^shuffle] lets each lane read its partner's value directly.

```cpp
// One full warp in a 1D block. Each lane starts with one float x.
int lane = threadIdx.x % warpSize;
for (int mask = 1; mask < warpSize; mask <<= 1) {
    float peer = __shfl_xor_sync(0xffffffffu, x, mask);
    if (lane % (2 * mask) == 0) x += peer;
}
```

All 32 lanes execute each shuffle. The `if` condition lets only the even lanes add in step 1 and only lanes 0, 4, 8, and so on in step 2. By then, lane 2 has already added lane 3's value, so lane 0 gets the sum of the first four values in two steps. After five steps, lane 0 has the sum of all 32 values.

### Broadcast

Broadcast has the opposite problem. GPU a already has the entire tensor `[a₀, a₁, a₂, a₃]`, and all other GPUs need a copy. Within a warp, all lanes can read lane 0's value with one shuffle, `__shfl_sync(0xffffffffu, x, 0)`. However, across GPUs, sending the whole tensor directly to three peers would require GPU a to send 12 MB for a 4 MB input, which is too costly.

**Two-tree broadcast** [^two-tree] lets GPU a send each shard only once. GPU a alternates between two forwarding trees so that GPUs b and c can help distribute the data.

* For <u>even shards</u> `a₀` and `a₂`, GPU a sends to GPU b, which forwards each shard to GPU d and then GPU c.
* For <u>odd shards</u> `a₁` and `a₃`, GPU a sends to GPU c, which forwards each shard to GPU d and then GPU b.

<figure>
<a href="/distml/02-collective-communication/images/07-broadcast.png" aria-label="Open the two-tree Broadcast diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/07-broadcast.png" width="3840" height="4843" loading="lazy" decoding="async" alt="GPU a sends the even shards to GPU b and the odd shards to GPU c. GPUs b and c forward their shards until all four GPUs have the original tensor from GPU a." />
</a>

<figcaption>

Two-tree broadcast from GPU a.

</figcaption>
</figure>

Notice that three GPUs can send different shards at the same time. In step 3, GPU a sends `a₂` to GPU b, GPU b forwards `a₀` to GPU c, and GPU c forwards `a₁` to GPU d. GPU a sends only 4 MB in total, with GPUs b and c each forwarding another 4 MB.

## Remark

Collective algorithms often appear in technical interviews as a sort of brain teaser, and their implementation is also quite error-prone during interviews. This chapter might be a good starting point for people who need to prepare for such interviews.
In real-world engineering, fortunately, implementing these collective algorithms correctly is no longer an issue when using frontier LLM coding models.
Instead, the more challenging issues involve numerical trade-offs, debugging hangs, irregular collectives, and fault tolerance.
We will cover these topics in the following three chapters.

## References

[^ring]: NVIDIA. NCCL, `runRing` in `src/device/all_reduce.h`. <https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/all_reduce.h#L14>
[^tree]: Sylvain Jeaugey. *Massively Scale Your Deep Learning Training with NCCL 2.4*. NVIDIA Technical Blog, 2019. <https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/>
[^trees]: NVIDIA. NCCL, `ncclGetBtree` and `ncclGetDtree` in `src/graph/trees.cc`. <https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/trees.cc>
[^pat]: Sylvain Jeaugey. *PAT: a new algorithm for all-gather and reduce-scatter operations at scale*. Figures 3 and 11, arXiv:2506.20252, 2025. <https://arxiv.org/pdf/2506.20252>
[^nccl-pat]: NVIDIA Technical Blog. *New Scaling Algorithm and Initialization with NVIDIA Collective Communications Library 2.23*. <https://developer.nvidia.com/blog/new-scaling-algorithm-and-initialization-with-nvidia-collective-communications-library-2-23/>
[^direct]: vLLM. `cross_device_reduce_2stage` in `csrc/custom_all_reduce.cuh`. <https://github.com/vllm-project/vllm/blob/349acd674cd14ca3e41774ebf9e6b134bb35bd07/csrc/custom_all_reduce.cuh#L32>
[^mrc]: OpenAI. *Supercomputer networking to accelerate large-scale AI training*. <https://openai.com/index/mrc-supercomputer-networking/>
[^uccl]: Yang Zhou et al. *UCCL-Tran: An Extensible Software Transport Layer for GPU Networking*. USENIX OSDI 2026. <https://www.usenix.org/system/files/osdi26-zhou-yang.pdf>
[^fp]: NVIDIA. *CUDA C++ Best Practices Guide*, “Floating Point Math Is Not Associative.” <https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#floating-point-math-is-not-associative>
[^sum2]: Takeshi Ogita, Siegfried M. Rump, and Shin’ichi Oishi. *Accurate Sum and Dot Product*. Algorithm 4.4, SIAM Journal on Scientific Computing, 2005. <https://www.tuhh.de/ti3/paper/rump/OgRuOi05.pdf#page=11>
[^binomial]: MPICH. `MPIR_Reduce_intra_binomial`, rank pairing and reduction order. <https://github.com/pmodels/mpich/blob/474886c936bef3cf6b711fbb1055e58cfd78dbbc/src/mpi/coll/reduce/reduce_intra_binomial.c#L45-L111>
[^shuffle]: NVIDIA. *CUDA Programming Guide*, [Warp Shuffle Functions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-shuffle-functions), and *PTX ISA*, [`shfl.sync`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-shfl-sync).
[^two-tree]: Peter Sanders, Jochen Speck, and Jesper Larsson Träff. *Two-tree algorithms for full bandwidth broadcast, reduction and scan*. Parallel Computing, 2009. <https://www.sciencedirect.com/science/article/pii/S0167819109000957> See also the [illustrated two-tree schedule](https://en.wikipedia.org/wiki/Two-tree_broadcast).
