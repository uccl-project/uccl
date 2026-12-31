---
slug: ml-parallelism/expert-hybrid-parallelism
title: "Expert Parallelism"
author: "Yang Zhou and the UCCL community"
completed: "2026-12"
description: ""
part: 3
order: 3
---

## Introduction

Suppose we have eight experts and four GPUs. We put two experts on each GPU—this is called expert parallelism (EP). Does this guarantee that each GPU does a quarter of the computation? Unfortunately, the answer is no, and this is exactly what makes EP complex.

In the [DeepEP chapter](/distml/collective-communication/deepep/), we followed a token from the GPU running the router to the GPUs running the experts and back. So in the example above, if the router sends most of the tokens to two experts on the same GPU, we may still have three GPUs waiting for one GPU to finish its GEMMs!

In this chapter, we will see how EP partitions a mixture-of-experts (MoE) layer, why balancing token assignments can increase the number of GEMM tiles, and how MoonEP and DeepEP balance the load across GPUs.

## Expert Parallelism

**What do we partition?** Let's replace the [SwiGLU MLP in Chapter 12](/distml/ml-parallelism/tensor-parallelism/#tp-in-a-transformer-layer) with eight such MLPs, called experts `E₀` through `E₇`. For each token, a router picks two experts (top-2) and assigns a weight to each. Some MoE models also have *shared experts* that process every token. We will focus on the eight routed experts.

* <u>Data parallelism (DP):</u> With ordinary DDP, each GPU keeps all eight experts and processes its own tokens. We have to synchronize the gradients of the same expert across GPUs.
* <u>Tensor parallelism (TP):</u> We can shard each of the eight MLPs across four GPUs. All four GPUs work on each selected expert. If an expert already has a small intermediate dimension, splitting it four ways leaves us with very narrow GEMMs.
* <u>Expert parallelism (EP):</u> We give GPU a `E₀` and `E₁`, GPU b `E₂` and `E₃`, GPU c `E₄` and `E₅`, and GPU d `E₆` and `E₇`. Each GPU stores the full weights of its local experts. The router decides which tokens each expert processes.

**Forward:** Each time the router picks an expert for a token, we count one *token assignment*. Suppose GPU b's router picks `E₀` and `E₄` for token `x` with weights `g₀ = 0.75` and `g₄ = 0.25`. We have one token and two token assignments, `(x, E₀)` and `(x, E₄)`.

* <u>Dispatch:</u> GPU b sends `x` and `g₀` to GPU a, and `x` and `g₄` to GPU c.
* <u>Expert computation:</u> GPU a computes `z₀ = E₀(x)` and scales it to get `s₀ = g₀ × z₀`. GPU c does the same for `E₄`.
* <u>Combine:</u> GPU b adds the two results to get `y = s₀ + s₄`.

<figure>
<a href="/distml/03-ml-parallelism/images/13-forward.png" aria-label="Open the MoE forward pass at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/13-forward.png" width="3840" height="1045" loading="lazy" decoding="async" alt="GPU b makes two token assignments for x, one to expert 0 on GPU a and one to expert 4 on GPU c. Both experts apply their routing weights before returning their results to GPU b." />
</a>

<figcaption>

Top-2 routing gives `x` two token assignments.

</figcaption>
</figure>

**Grouped GEMM:** Each token assignment contributes one row to the expert's GEMM input matrix. In our example, the activation vector `x` appears once in the input matrix for `E₀` and once in the input matrix for `E₄`. Suppose GPU a gets ten token assignments for `E₀` and two for `E₁`. We can't simply concatenate the twelve rows and run one ordinary GEMM, as the two experts use different weights. Instead, a grouped GEMM [^grouped] lets us run both GEMMs in one kernel launch, specifying a different weight matrix and row range for each expert.

**Backward:** The backward pass of combine is a dispatch, and the backward pass of dispatch is a combine. Let's follow `dy`, the gradient of the loss with respect to `y`.

* <u>Dispatch:</u> Since `y = s₀ + s₄`, GPU b sends the same `dy` to GPUs a and c. We already know the destinations from the forward pass.
* <u>Expert computation:</u> On GPU a, `s₀ = g₀ × z₀` gives us two gradients, `dz₀ = g₀ × dy` and `dg₀ = dot(dy, z₀)`. We backpropagate `dz₀` through `E₀` to get its weight gradients `dW₀` and its contribution `v₀` to the input gradient. GPU c does the same for `E₄`.
* <u>Combine:</u> GPU b gets `v₀` and `v₄` back along with `dg₀` and `dg₄`. Backpropagating the latter two through the router gives us one more contribution `vᵣ`. So `dx = v₀ + v₄ + vᵣ`. The expert weight gradients stay on GPUs a and c.

<figure>
<a href="/distml/03-ml-parallelism/images/13-backward.png" aria-label="Open the MoE backward pass at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/13-backward.png" width="3840" height="1045" loading="lazy" decoding="async" alt="GPUs a and c receive dy, compute their local weight gradients, and return the input and routing weight gradients to GPU b. GPU b adds the router contribution to dx." />
</a>

<figcaption>

The router also contributes to `dx`.

</figcaption>
</figure>

**Scaling EP:** Suppose our EP group has `R` GPUs and processes `B` sequences of length `S`, or `M = B × S` tokens in total. We distribute `E` experts evenly across the GPUs and pick `k` experts per token. As in Chapter 12, each MLP has hidden dimension `H` and intermediate dimension `K`. Let's fix the batch size, increase `R`, and see what happens.

* <u>Weights:</u> Each expert has two `H × K` weight matrices for the gate and up projections and one `K × H` matrix for the down projection. Each GPU stores `E / R` experts, or `3 × E × H × K / R` parameters.
* <u>Computation:</u> The three GEMMs cost roughly `6 × H × K` FLOPs per token assignment in the forward pass. We have `M × k` token assignments in total, or `M × k / R` per GPU on average. Each expert still gets `M × k / E` assignments on average, regardless of the EP degree.
* <u>Communication:</u> With uniform routing, we expect `(R − 1) / R` of the token assignments to go to remote GPUs. If we send one copy of the BF16 activation vector per assignment, each GPU sends `(M × k / R) × (R − 1) / R × H × 2` bytes on average during dispatch and as many during combine, ignoring metadata. As we saw in Chapter 9, two experts on the same destination GPU can share one copy of `x`.

## Expert Load Imbalance

**The slowest GPU determines when we can finish the layer.** Load balancing is probably the most challenging part of making EP efficient. Suppose each of our four GPUs starts with four tokens. With top-2 routing, these 16 tokens give us `4 × 4 × 2 = 32` token assignments. Let's see how they might be distributed across the eight experts.

| GPU | Experts | Token assignments per expert | Total per GPU |
| :-- | :-- | :-- | --: |
| a | E₀, E₁ | 10, 2 | 12 |
| b | E₂, E₃ | 4, 4 | 8 |
| c | E₄, E₅ | 4, 4 | 8 |
| d | E₆, E₇ | 2, 2 | 4 |

* <u>Expert imbalance:</u> `E₀` gets ten token assignments, or `10 / 4 = 2.5×` the average per expert. Even if we give `E₀` a GPU all to itself, its load already exceeds our target of eight assignments per GPU.
* <u>GPU imbalance:</u> GPU a gets 12 token assignments, or `12 / 8 = 1.5×` the average per GPU. If all GPUs process assignments at the same rate, we use only `32 / (4 × 12) = 66.7%` of their aggregate compute capacity during the expert computation.
* <u>Network imbalance:</u> The table doesn't tell us how many bytes GPU a receives. A token starting on GPU a and selecting `E₀` and `E₁` needs no communication. If the token starts on GPU b, we still have two token assignments on GPU a, but with per-GPU deduplication, GPU b needs to send the activation vector only once.

**Balancing token assignments doesn't guarantee balanced GEMM work.** We need to dive deep into the GEMM implementation to address EP load imbalance.
Suppose each GEMM tile covers four rows and we keep the other GEMM dimensions fixed. On GPU b, `E₂` and `E₃` each get four assignments, so we need just two tiles. If `E₂` gets six assignments and `E₃` gets two, we still have eight assignments, but we need `⌈6 / 4⌉ + ⌈2 / 4⌉ = 3` tiles. We cannot fill the last two rows of `E₂`'s second tile with `E₃`'s inputs, as the two experts use different weights. If we have two SMs and each runs one tile at a time, the third tile takes an extra wave.

**Training the router strategically:** We can encourage the router to spread tokens more evenly. The Switch Transformer [^switch] adds an auxiliary loss that penalizes concentrating traffic on a few experts. DeepSeek-V3 [^v3] adjusts a per-expert bias after each step, lowering it for overloaded experts and raising it for underloaded ones. This bias affects which experts win the top-`k` selection. The weights multiplying the expert outputs still come from the original scores. In the rest of this chapter, we'll focus on systems-side solutions to load imbalance, such as expert placement and replication.

## Static Load Balancing

With static load balancing, we decide which experts to replicate and where to place the replicas *before* the router runs for the current layer and microbatch. For example, DeepSeek-V3 [^v3-serving] periodically updates this placement based on recent expert loads.

Generally speaking, static placement works well for decoding when the same experts stay busy across steps. Each active sequence typically contributes just one token per step, so it's rarely worth replicating an entire expert to offload a handful of token assignments.

**Placing experts:** We call the GPU memory reserved for one expert's weights an *expert slot*. DeepSeek's Expert Parallelism Load Balancer (EPLB) [^eplb] takes the estimated load of each expert and the number of available slots as inputs.

* <u>Replication:</u> EPLB gives the next available slot to the expert with the largest estimated load per replica. In our example, an extra replica of `E₀` brings the estimated number of token assignments per replica down from ten to five.
* <u>Packing:</u> EPLB places the busiest replicas on GPUs first. When routing limits each token to a few groups of experts, its hierarchical policy first places whole groups on nodes, as scattering the experts of one group across nodes could turn a single RDMA transfer into several.

**Splitting the work:** Suppose we keep our original placement and put one extra replica of `E₀` on GPU d. Should we split the ten token assignments for `E₀` evenly? GPU a would get `5 + 2 = 7` assignments and GPU d would get `5 + 2 + 2 = 9`. To give both GPUs eight assignments, we should give six of the ten to GPU a and four to GPU d.

<figure>
<a href="/distml/03-ml-parallelism/images/13-replication.png" aria-label="Open the token assignment comparison at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/13-replication.png" width="3840" height="1309" loading="lazy" decoding="async" alt="GPU a starts with 12 token assignments and GPU d with four. GPU a keeps six of expert 0's assignments and GPU d takes four. Each GPU now has eight." />
</a>

<figcaption>

Each dashed line marks eight assignments.

</figcaption>
</figure>

With static placement, we can still decide how to split the token assignments between replicas at runtime. But if `E₄` becomes popular in the next microbatch, GPU d's replica of `E₀` does little to help GPU c.

## Dynamic Load Balancing

With dynamic load balancing, we decide which experts to replicate and where to place the replicas *after* the router runs for the current layer and microbatch. In our example, if `E₄` gets the most token assignments this time, we can give GPU d a replica of `E₄` instead of `E₀`.

Dynamic expert replication is particularly useful in training and prefilling [^ultraep] when the busiest experts change from one microbatch to the next. We often process thousands of tokens at once, so splitting a busy expert's work across GPUs can save more time than it takes to transfer its weights.

The [DeepEP chapter](/distml/collective-communication/deepep/#deepep-v25-and-v26) explained how to replicate an expert on another GPU. But we still need to figure out which experts to replicate, how many slots to reserve, and how to split the token assignments.

### MoonEP

**How many slots do we need?** Suppose all `R` GPUs share one NVLink domain, each starts with `M / R` tokens, and we keep all `k` assignments per token. MoonEP [^moon] can give each GPU exactly `M × k / R` token assignments for *any* routing decisions while reserving only `E / R` extra expert slots per GPU.

Let's change the number of token assignments per GPU from `[12, 8, 8, 4]` to `[11, 10, 9, 2]`. GPU d needs six more assignments to reach eight. GPUs a, b, and c are above the target by three, two, and one, respectively. If we take just the excess from each GPU, GPU d may need replicas of experts from **three** GPUs. Instead, MoonEP's planner [^plan] pairs the busiest GPU with the least busy one and fills the latter in one shot.

* <u>Step 1:</u> Move six token assignments from GPU a to GPU d. GPU d now has eight. GPU a has only five!
* <u>Step 2:</u> Move three token assignments from GPU b to GPU a. GPU a now has eight, and GPU b has seven.
* <u>Step 3:</u> Move one token assignment from GPU c to GPU b. All four GPUs now have eight assignments each.

<figure>
<a href="/distml/03-ml-parallelism/images/13-planning.png" aria-label="Open the MoonEP planning example at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/13-planning.png" width="3840" height="1090" loading="lazy" decoding="async" alt="Starting with 11, 10, 9, and 2 token assignments, MoonEP moves six from a to d, three from b to a, and one from c to b." />
</a>

<figcaption>

Each GPU takes work from at most one peer.

</figcaption>
</figure>

**Why does this work?** Each step fills one underloaded GPU, which we never touch again. A GPU can give away some of its original work and later take on someone else's work, but it only gets filled once. Its extra token assignments all come from one GPU, which owns just `E / R` experts. In our example, two extra slots per GPU are enough.

**Which six token assignments does GPU d take over?** The planner starts with GPU a's busiest expert and takes assignments from the next busiest one only if needed. For example, if GPU a has seven assignments for `E₀` and four for `E₁`, GPU d can take six of the seven assignments for `E₀`. We only need to replicate `E₀`. The source GPUs dispatch the corresponding token activations directly to GPU d.

### DeepEP V2.5 and V2.6

**Separating planning from execution:** DeepEP V2.5 [^v25] lets the framework supply a plan. V2.6 [^v26] adds a planner that takes the current routing decisions. There are two different mappings to keep track of.

* <u>Which replica handles each token assignment?</u> In our original example, the router picks logical expert `E₀` ten times. The remapped top-`k` indices send six of these assignments to its original slot on GPU a and four to its extra slot on GPU d. All ten keep their original routing weights.
* <u>Whose weights go into each slot?</u> The redundancy mapping tells `lb_prefetch_weights` to transfer `E₀`'s weights from GPU a to GPU d. In the backward pass, `lb_reduce_grads` uses the same mapping to add GPU d's contribution to `dW₀` on GPU a. GPU d doesn't need another AdamW optimizer state for `E₀`.

**What should we balance?** DeepEP's `lb_get_redundancy_mapping` [^mapping] balances the load within each NVLink domain. With `token_alignment=1`, it counts individual token assignments, so the 6–4 split above is possible. The default is 128, so it counts groups of 128 assignments per expert, rounding up. Suppose a GEMM tile covers 128 rows. Splitting 128 assignments evenly between two replicas of an expert would turn one full tile into two half-empty tiles. The planner [^alignment] allows at most one partial group per logical expert, so splitting an expert adds no extra tiles. With `E / R` extra slots per GPU, the aligned loads within a domain differ by at most one such group.

**What if EP spans two servers?** Let's set `token_alignment=1` again. Suppose GPUs a and b share one NVLink domain and GPUs c and d share another. With loads `[12, 8 | 8, 4]`, the first domain has 20 token assignments and the second has 12. Even with unlimited local replicas, some GPU must process at least `20 / 2 = 10` assignments. If we swap the experts on GPUs b and d, we get `[12, 4 | 8, 8]`. We can now reach eight assignments per GPU with just one local replica. This is why static placement still matters even with dynamic replication.

**When is it worth replicating an expert?** Recall from Chapter 9 that replicating one Kimi K3 expert during training requires transferring 63 MiB of BF16 weights in the forward pass and 126 MiB of FP32 gradients in the backward pass. Suppose we can sustain 600 GB/s for both transfers. Moving these 189 MiB takes about 330 µs. If we hide 80% of that time, we still need to save more than 66 µs of computation on the critical path, plus any exposed planning and dispatch overhead. During inference, we can skip the gradient transfer, and a replica that stays resident can serve many decoding steps.

| Workload | Token assignments per expert | Typical strategy |
| --- | --- | --- |
| Training | Many | Dynamic when the busiest experts change across microbatches |
| Prefilling | Varies with prompt length and batch size | Static for small batches, dynamic for large, skewed batches |
| Decoding | Few | Static placement, splitting work across existing replicas at runtime |

## EP with DP and TP

**Which GPUs synchronize gradients?** Let's use eight GPUs and keep the same eight experts. We can run attention with `TP = 2` and `DP = 4`, and use the very same GPUs for MoE with `EP = 4` and two data-parallel replicas of each expert (`expert DP = 2`). Megatron calls this *parallel folding* [^folding].

<figure>
<a href="/distml/03-ml-parallelism/images/13-groups.png" aria-label="Open the parallel group diagram at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/13-groups.png" width="3840" height="1095" loading="lazy" decoding="async" alt="The eight GPUs form four attention TP pairs, then either two four-GPU EP groups with two experts per GPU or one eight-GPU EP group with one expert per GPU." />
</a>

<figcaption>

Each box marks a TP or EP group.

</figcaption>
</figure>

* <u>Attention:</u> GPUs 0 and 1 work on the same sequences and own different shards of the attention weights. GPUs 0, 2, 4, and 6 own the same shard `W₀` and synchronize its gradients across four DP replicas.
* <u>EP = 4:</u> GPUs 0–3 form one EP group and GPUs 4–7 form another. Both GPU 0 and GPU 4 own `E₀` and `E₁`, so they synchronize these experts' gradients. GPU 1 owns different experts and doesn't participate in this reduction.
* <u>EP = 8:</u> Each GPU owns one expert. There is only one replica of `E₀`, so we can skip its DP gradient synchronization. Now a token on GPU 4 selecting `E₀` has to travel to GPU 0.

**Gradients of temporary replicas:** Suppose GPU 3 helps GPU 0 run `E₀` in the `EP = 4` case. We first add GPU 3's partial gradient to GPU 0's. Together they account for all the token assignments to `E₀` in one EP group. If the two EP groups average their losses over the same number of tokens, we then average that sum with GPU 4's gradient across the expert DP group. Averaging all three gradients would give the wrong result.

**From TP attention to EP:** Let's zoom in on GPUs 0–3 in the figure above. They form two TP groups for attention and one EP group for MoE. GPUs 0 and 1 compute different attention heads for tokens 0–3, and GPUs 2 and 3 do the same for tokens 4–7 from another sequence.

* <u>ReduceScatter:</u> With [Megatron SP](/distml/ml-parallelism/tensor-parallelism/#megatron-sp), each TP pair sums its partial outputs and splits the tokens between the two GPUs. GPU 0 keeps tokens 0 and 1, GPU 1 keeps tokens 2 and 3, and so on. If we used AllReduce and both GPUs dispatched the same tokens, the experts would process them twice!
* <u>Dispatch:</u> Each GPU now routes its two tokens across the four GPUs. In this example, GPU 1 sends both tokens 2 and 3 to GPUs 0 and 2. GPU 0 runs `E₀` on token 2 and `E₁` on token 3. GPU 2 runs `E₄` and `E₅` on the same two tokens, respectively.
* <u>Combine:</u> The experts return their weighted outputs to the sending GPUs. GPU 1 adds the outputs of `E₀` and `E₄` for token 2 and those of `E₁` and `E₅` for token 3.

<figure>
<a class="block mx-auto max-w-screen-sm" href="/distml/03-ml-parallelism/images/13-tp-to-ep.png" aria-label="Open the TP and EP groups at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/13-tp-to-ep.png" width="3840" height="1820" loading="lazy" decoding="async" alt="GPUs 0–1 and 2–3 each run ReduceScatter within their TP pair. In the shared EP group, GPUs 0, 1, 2, and 3 host experts E₀–E₁, E₂–E₃, E₄–E₅, and E₆–E₇, respectively. Blue arrows show GPU 1 dispatching tokens 2 and 3 to GPUs 0 and 2 and receiving their weighted outputs." />
</a>

<figcaption>

Two TP groups share one EP group.

</figcaption>
</figure>

**Sharding a single expert:** If an individual expert is too large, we can apply TP to the expert itself. For example, with `EP = 4` and expert `TP = 2`, GPUs 0 and 1 can jointly own `E₀` and `E₁`. Both GPUs now need the activations of the tokens routed to these experts, and we need to sum their partial down projection results as in Chapter 12.

## Performance Evaluation

**Balancing token assignments can increase the number of GEMM tiles.** We [replay](https://github.com/uccl-project/uccl/blob/main/distml-course/03-ml-parallelism/code/13-bench.py) a FLAME-MoE-290M trace [^flame] on the CPU with `EP = 16`, 64 experts, and top-6 routing. We pair busy GPUs with lightly loaded ones. In each pair, we replicate the busier GPU's most popular expert on its peer. We choose the pairs and replicas once using past loads (static) or once per batch (dynamic). Both policies split token assignments without accounting for tile boundaries.

For each batch, we measure the max-to-mean ratio of token assignments across GPUs and the peak tile count on any GPU. Each expert replica needs `⌈assignments / 128⌉` tiles. We [average the results](https://github.com/uccl-project/uccl/blob/main/distml-course/03-ml-parallelism/code/13-results.csv) over batches and use the original placement without replication as our baseline.

| Tokens | Metric | Baseline | Static | Dynamic |
| ---: | --- | ---: | ---: | ---: |
| 512 | Max / mean | 1.23 | 1.18 | 1.04 |
| 512 | Peak tiles | 4.03 | 5.00 | 5.00 |
| 4,096 | Max / mean | 1.16 | 1.12 | 1.03 |
| 4,096 | Peak tiles | 16.18 | 16.00 | 15.41 |

* <u>512 tokens:</u> Each expert gets just `512 × 6 / 64 = 48` token assignments on average. Splitting them across two replicas often turns one partial tile into two.
* <u>4,096 tokens:</u> Each expert gets `4,096 × 6 / 64 = 384` token assignments on average, enough to fill three tiles. Dynamic replication now reduces the peak tile count.

**End-to-end training:** Moonshot AI [^bench] compared MoonEP and DeepEP on eight H20 GPUs. When the busiest expert's target load was `1.2×` the mean, MoonEP took 1.9% longer per iteration. At `16×` the mean, it took 11.1% less time.

## Remark

Expert weights account for most of the parameters in many modern MoE LLMs, and expert computation can dominate training and serving time.
This is why expert parallelism and efficient communication libraries like DeepEP are so important.
Meanwhile, balancing the load across GPUs without too much overhead is critical to keeping one overloaded GPU from slowing down the whole cluster.

In ML systems, it is usually hard to find a single best solution for all scenarios, especially for EP load balancing. For example, we may be willing to reserve extra HBM for expert replicas and pay the cost of transferring their weights and gradients if doing so reduces end-to-end training time.

## References

[^grouped]: DeepSeek AI. DeepGEMM, [grouped GEMMs with a contiguous layout](https://github.com/deepseek-ai/DeepGEMM#grouped-gemms-contiguous-layout).
[^switch]: William Fedus, Barret Zoph, and Noam Shazeer. [*Switch Transformers*, Equations 4–6](https://arxiv.org/pdf/2101.03961#page=7).
[^v3]: DeepSeek AI. [*DeepSeek-V3 Technical Report*, §2.1.2](https://arxiv.org/pdf/2412.19437#page=9), expert bias updates and the complementary sequence-wise loss.
[^v3-serving]: DeepSeek AI. [*DeepSeek-V3 Technical Report*, §§3.4.1–3.4.2](https://arxiv.org/pdf/2412.19437#page=19), redundant experts in prefilling and decoding.
[^eplb]: DeepSeek AI. [Expert Parallelism Load Balancer](https://github.com/deepseek-ai/EPLB/tree/d52c72d5b2f2fb4c41afbf8eb21366820239913d), [replication and hierarchical packing](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py#L44-L129).
[^ultraep]: Xinming Wei et al. [*UltraEP: Unleash MoE Training and Inference on Rack-Scale Nodes with Near-Optimal Load Balancing*](https://arxiv.org/pdf/2606.04101#page=3), expert load imbalance in training and prefilling.
[^moon]: Kimi Team. *Kimi K3: Open Frontier Intelligence*, [§5.2.1](https://arxiv.org/pdf/2607.24653#page=19) and [Appendix E, Theorem 1](https://arxiv.org/pdf/2607.24653#page=45). Moonshot AI. [MoonEP buffer layout and padding](https://github.com/MoonshotAI/MoonEP/tree/d86fda40329de4002e0cade6817df7b4b5512ee5#usage).
[^plan]: Moonshot AI. MoonEP, [pairing ranks and assigning expert quotas](https://github.com/MoonshotAI/MoonEP/blob/d86fda40329de4002e0cade6817df7b4b5512ee5/moonep/planning.py#L640-L752).
[^v25]: DeepSeek AI. [DeepEP V2.5](https://github.com/deepseek-ai/DeepEP/pull/763), weight prefetch and gradient reduction.
[^v26]: DeepSeek AI. [DeepEP V2.6](https://github.com/deepseek-ai/DeepEP/pull/841), redundant expert planning.
[^mapping]: DeepSeek AI. DeepEP, [EPBuffer mapping, alignment, and NVLink transfers](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/buffers/ep.py#L891-L968).
[^alignment]: DeepSeek AI. DeepEP, [tests for routing correctness, partial tiles, and per-domain balance](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/tests/ep/test_lb_get_redundancy_mapping.py#L62-L100).
[^folding]: NVIDIA. Megatron Core, [MoE parallel folding](https://docs.nvidia.com/megatron/moe#moe-parallel-folding).
[^flame]: CMU FLAME. [FLAME-MoE routing traces](https://huggingface.co/datasets/CMU-FLAME/FLAME-MoE-Traces), [290M model, iteration 5,473, layer 2](https://huggingface.co/datasets/CMU-FLAME/FLAME-MoE-Traces/blob/394919b1ce3b166ce364d6749ba35d3a04ea358e/flame-moe-290m/actives/iter_5473/layer_02.parquet), first 1,048,576 tokens in `indices`.
[^bench]: Moonshot AI. MoonEP, [H20 benchmark setup](https://github.com/MoonshotAI/MoonEP/tree/d86fda40329de4002e0cade6817df7b4b5512ee5#performance) and [normalized training iteration times](https://github.com/MoonshotAI/MoonEP/blob/d86fda40329de4002e0cade6817df7b4b5512ee5/figure/e2e_vs_deepep.png).
