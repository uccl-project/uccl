---
slug: kernel-fusion/two-batch-overlapping
title: "Two-Batch Overlapping"
author: "Dezhen Lu, Yang Zhou, and the UCCL community"
completed: "2026-12"
description: ""
part: 4
order: 1
---

## Introduction

We have talked about various forms of parallelism and the communication they require among GPUs.
In this part of the course, we will look at techniques for hiding communication costs by overlapping communication with computation.
In this chapter, we will look at a general technique called *two-batch overlapping* (TBO) [^design]. The next four chapters cover *tile-level overlapping* and its low-level implementation details.

Recall the MoE layer in [Chapter 13](/distml/ml-parallelism/expert-hybrid-parallelism/). GPU b sends the activation of token `x` to experts `E₀` and `E₄` on GPUs a and c, respectively. GPU b needs both results to compute the output for `x`. While waiting for them, can GPU b run attention for another request?

This is the idea behind TBO. We split a batch of requests into two microbatches, A and B. While we dispatch A's tokens to their experts, we run attention for B. We can overlap communication and computation even when they run in separate GPU kernels.

We'll follow SGLang's implementation of TBO for DeepSeek-V3 inference with [DeepEP V1](/distml/collective-communication/deepep/). We'll see why SGLang launches B's attention *before* A's dispatch during prefill, why it changes the order during decode, and when splitting a batch actually hurts throughput.

## Batch Partitioning

**Balancing the two microbatches:** We'd like A and B to take roughly the same time. Once B finishes, we can no longer hide A's communication behind B's computation.

* <u>Decode:</u> In ordinary autoregressive decoding, each request contributes one new token per step. SGLang [^split] splits 256 requests into two groups of 128.
* <u>Prefill:</u> Each request can contribute a different number of new tokens. Suppose we have four prompts of 1,000, 1,000, 2,000, and 4,000 tokens. Splitting after the second prompt gives us 2,000 tokens in A and 6,000 in B. SGLang [^split] picks the request boundary closest to half the tokens, so it splits after the third prompt.

**Splitting a single prompt:** Suppose we now have two prompts of 7,000 and 1,000 tokens. Splitting at the request boundary gives us a 7:1 ratio. The smaller microbatch gets just 12.5% of the tokens, below SGLang's default token-distribution threshold [^twochunk] of 48%, so SGLang splits the long prompt after the first 4,000 tokens.

* <u>Microbatch A:</u> We process the first 4,000 tokens of the long prompt.
* <u>Microbatch B:</u> We process the remaining 3,000 tokens and the 1,000-token prompt. SGLang [^prefix] adds A's 4,000 tokens to the prefix length of the long prompt.

**Can A and B still overlap?** Recall [causal attention](/distml/ml-parallelism/sequence-context-parallelism/) in Chapter 14. In each layer, the last 3,000 tokens of the long prompt need the keys and values of the first 4,000 tokens. Once A has written them to the KV cache, B can run attention while A dispatches its tokens. B doesn't need A's expert outputs.

**Balancing GEMMs and attention:** Equal token counts don't guarantee equal attention work. We count one *query-key pair* for each key a query can attend to. If the query, key, and value vectors each have `D` elements, each pair costs about `4D` FLOPs across the two GEMMs, excluding scaling and softmax.

* <u>QKᵀ:</u> We compute the dot product of the query and key. That's `D` multiplications and `D − 1` additions, or about `2D` FLOPs.
* <u>PV:</u> We multiply each value vector by its corresponding attention weight in `P` and sum these weighted vectors to obtain the attention output for each token. Each pair contributes `D` multiplications and `D` additions, or another `2D` FLOPs.

With full causal attention and no previously cached prefix, A has `4,000 × 4,001 / 2 ≈ 8 million` query-key pairs per head. B has `3,000 × 4,000 = 12 million` pairs across the split alone! Including attention within B's two prompt segments brings its total to about 17 million. Let's compare three ways to split the same two prompts.

| Split | Tokens in A | Tokens in B | Pairs in A | Pairs in B |
| --- | ---: | ---: | ---: | ---: |
| Request boundary | 7,000 | 1,000 | 24.5M | 0.5M |
| Equal token counts | 4,000 | 4,000 | 8M | 17M |
| Balanced attention | 5,000 | 3,000 | 12.5M | 12.5M |

* <u>GEMMs:</u> The amount of work per token is roughly constant for the projection and MLP GEMMs. Splitting at 4,000 tokens balances this work and reduces the attention imbalance from about 49:1 to 2.1:1.
* <u>Attention:</u> Moving the split to 5,000 tokens nearly equalizes the number of query-key pairs, but A now has `5,000 / 3,000 ≈ 1.67×` as much projection and MLP work as B. This tradeoff can pay off for long prompts when attention dominates prefill time.

**Agreement across GPUs:** The GPUs in an expert parallelism (EP) group can split their local batches at different positions, but they must issue matching dispatch and combine calls. If one GPU dispatches twice and another dispatches only once, the second dispatch can hang. SGLang [^agree] checks that all ranks can run TBO and that the active ranks agree on the forward mode.

## Execution Schedule

**Yield points:** SGLang describes the work for one microbatch as a list of operations. A `YieldOperation` marks where the CPU can switch to the other microbatch. We'll call the operations between two yield points a *stage*. Here a stage is a group of operations on one GPU, unlike a [pipeline stage](/distml/ml-parallelism/pipeline-parallelism/) that owns a group of layers.

**Launch order:** One Python thread submits work for both microbatches. Let's denote stage 0 of microbatch A by `A₀`. The executor [^executor] gives A a head start of `delta_stage` stages and then alternates between A and B.

* <u>Prefill:</u> With `delta_stage = 0`, we launch `A₀ → B₀ → A₁ → B₁ → A₂ → B₂ → …`.
* <u>Decode:</u> With `delta_stage = 2`, we launch `A₀ → A₁` first, then `A₂ → B₀ → A₃ → B₁ → A₄ → B₂ → …`. We'll see in the [Decode section](#decode) why we launch `A₀` and `A₁` before we start alternating between A and B.

Each microbatch still executes its own stages in order. The trick is to place useful work from B between two dependent operations in A.

## Prefill

**Overlapping dispatch and combine with computation:** In DeepEP's high-throughput mode, also called normal mode, we use a compute stream and a communication stream. Let's follow one layer on GPU b in SGLang's prefill schedule [^strategy]. We omit the shared expert from the prefill diagrams for clarity. The timelines in this chapter are schematic.

<figure>
<a href="/distml/04-kernel-fusion/images/16-prefill.png" aria-label="Open the prefill timeline at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/16-prefill.png" width="3840" height="940" loading="lazy" decoding="async" alt="A's dispatch overlaps B's attention. B's dispatch overlaps A's experts. A's combine overlaps B's experts, and B's combine overlaps A's next attention layer." />
</a>

<figcaption>

Prefill: The arrows mark when A's dispatch can start and when A's experts can start.

</figcaption>
</figure>

* <u>Dispatch A:</u> Once the router selects the experts for A, we can dispatch A's tokens while running attention and routing for B.
* <u>Dispatch B:</u> Once A's dispatch finishes, GPU b can run its local experts on the tokens it received for A. Meanwhile, we dispatch B's tokens.
* <u>Combine A:</u> While GPU b runs its local experts for B, we send A's expert outputs back to the GPUs that dispatched the tokens.
* <u>Combine B:</u> Once A's combined output is ready, we can start A's next layer while returning B's results.

### Dependencies and Synchronization

**Why launch B's attention first?** GPU b knows how many tokens it will send for A, but how many will it receive? That depends on the routing decisions on the other GPUs. For an inter-node dispatch without a cached routing layout, DeepEP V1 [^counts] exchanges token counts. The CPU can start polling for the receive counts while the GPU is still routing A's tokens, but it needs the counts before it can allocate the output tensors. Even with `async_finish=True`, this wait can stall the Python thread.

<figure>
<a href="/distml/04-kernel-fusion/images/16-launch.png" aria-label="Open the launch order timeline at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/16-launch.png" width="3840" height="1690" loading="lazy" decoding="async" alt="Once A's dispatch inputs are ready, the compute stream either sits idle or runs B's attention while the CPU waits for A's receive counts. A's experts may still have to wait for the tokens." />
</a>

<figcaption>

Launch order: The CPU bar shows only the wait remaining once A's dispatch inputs are ready.

</figcaption>
</figure>

* <u>Dispatch A first:</u> Once A's routing finishes, the compute stream sits idle until the CPU gets the counts. We haven't even submitted B's attention yet.
* <u>Queue B's attention first:</u> SGLang [^blog] queues B's attention before the CPU waits for A's counts. In the bottom timeline, B's attention hides the remaining CPU wait. The shorter gap labeled *Wait* is the time the compute stream still spends waiting for A's tokens to arrive.

**Two calls per operation:** During prefill, SGLang [^dispatch] uses `_a` and `_b` for the first and second phases of the *same* operation. The suffixes are independent of the microbatch names. SGLang makes all four calls for each microbatch.

| Call | What it does during prefill |
| --- | --- |
| `dispatch_a` | Prepare the dispatch inputs and record an input-ready event. |
| `dispatch_b` | Launch dispatch and queue a wait for its completion on the compute stream. |
| `combine_a` | Record an event after the expert GEMMs. |
| `combine_b` | Launch combine and queue a wait for its completion on the compute stream. |

**Ordering A's dispatch:** Two CUDA events let B's attention run alongside A's dispatch.

* <u>E1 (inputs ready):</u> `dispatch_a` records E1 on the compute stream before B's attention. The communication stream waits for E1 before starting A's dispatch.
* <u>E2 (dispatch done):</u> DeepEP records E2 on the communication stream when A's dispatch finishes. `dispatch_b` queues the wait for E2 after B's attention and before A's expert GEMMs.

<figure>
<a href="/distml/04-kernel-fusion/images/16-dispatch-events.png" aria-label="Open the E1 and E2 diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/16-dispatch-events.png" width="3840" height="1080" loading="lazy" decoding="async" alt="On the compute stream, dispatch_a records E1 after A's routing and dispatch_b queues a wait for E2 between B's attention and A's expert GEMMs. The communication stream waits for E1, dispatches A's tokens, and records E2." />
</a>

<figcaption>

Prefill: A dot marks where we record an event. The arrow points to the stream that waits for it.

</figcaption>
</figure>

Combine follows the same pattern, so A's combine can overlap B's expert GEMMs.

**Keeping track of the tokens:** By the time we combine A's results, we've already dispatched B's tokens. Recall that [DeepEP](/distml/collective-communication/deepep/) returns a `handle` that tells `combine` where to send the results. If B overwrote A's `handle`, we'd lose A's return paths. SGLang [^inner] gives each microbatch its own dispatcher and keeps its intermediate tensors in a separate state dictionary [^state].

## Decode

**Overlapping RDMA with computation:** DeepEP V1's low-latency mode [^hook] sizes the receive buffers using the maximum token count per rank. This lets the GPU issue RDMA writes without the CPU having to wait for the actual receive counts. With `return_recv_hook=True`, the send and receive kernels run on the same compute stream.

* <u>Send:</u> `dispatch_a` [^lowlat] launches a kernel that posts the writes. SGLang saves the receive hook returned by DeepEP.
* <u>In flight:</u> The NIC can move the data while the GPU runs other kernels. No SM needs to spin on the receive flag during this interval.
* <u>Receive:</u> `dispatch_b` invokes the hook to launch the receive kernel. If the data hasn't arrived, this kernel still has to wait. Combine uses the same mechanism.

**Why give A a two-stage head start?** We want to run B's attention while the NIC returns A's expert outputs. Let's follow the first five stages of SGLang's decode schedule [^decode] for A. B goes through the same stages.

| Stage | Operations |
| --- | --- |
| `A₀` | Prepare the inputs for attention. |
| `A₁` | Run attention and select the experts. |
| `A₂` | Send tokens for dispatch and run the shared expert. |
| `A₃` | Receive tokens, run the routed experts, and send their outputs for combine. |
| `A₄` | Receive the expert outputs for combine. |

Note that a stage can span two layers [^executor]. The current layer's last yield comes right after `A₄`, so `A₅` both finishes the current layer's output and prepares the inputs for the next layer's attention. Now, let's compare the following two cases:

* <u>`delta_stage = 0`:</u> If we used the prefill offset for decode, we'd launch `A₀ → B₀ → A₁ → B₁ → A₂ → …`. B's attention would finish before A's dispatch even started, so it couldn't hide any of A's communication.
* <u>`delta_stage = 2`:</u> We launch `A₀ → A₁ → A₂ → B₀ → A₃ → B₁ → A₄ → …`. Now B's attention (`B₁`) runs between the send (`A₃`) and receive (`A₄`) kernels of A's combine. Placing `B₁` right after `A₃` gives us an offset of `3 − 1 = 2`.

<figure>
<a href="/distml/04-kernel-fusion/images/16-decode.png" aria-label="Open the decode timeline at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/16-decode.png" width="3840" height="945" loading="lazy" decoding="async" alt="During A's dispatch, the GPU runs A's shared expert and prepares the inputs for B's attention. During A's combine, it runs attention and routing for B between A's send and receive kernels." />
</a>

<figcaption>

Decode: The NIC transfers A's results while the GPU runs attention and routing for B.

</figcaption>
</figure>

* <u>`A₂ → B₀`:</u> GPU b starts A's dispatch, runs the shared expert on A's local tokens, and prepares the inputs for B's attention.
* <u>`A₃ → B₁`:</u> GPU b receives A's tokens, runs the routed experts, and starts A's combine. It can now run attention and routing for B while A's results are in flight.
* <u>`A₄`:</u> GPU b runs the receive kernel for A's combine. If all the results have arrived, this kernel can process them right away.

This schedule is specific to the DeepSeek-V3 path. For example, the DeepSeek-V4 strategy [^v4] in the same SGLang revision supports TBO only for prefill.

## Resource Contention and Tuning

**How many SMs should we give DeepEP?** Even when two kernels can run concurrently, they compete for GPU resources.

* <u>Prefill:</u> SGLang [^strategy] subtracts DeepEP's configured SM count from the GPU's total when setting the SM budget for DeepGEMM. For example, giving DeepEP 20 of 132 SMs leaves 112 for DeepGEMM. A faster dispatch can come at the cost of slower expert GEMMs. We'll revisit this tradeoff in [SM scheduling](/distml/kernel-fusion/sm-scheduling/).
* <u>Decode:</u> SGLang [^decode] leaves the DeepGEMM SM budget unchanged. As we saw in [Chapter 9](/distml/collective-communication/deepep/), the send and receive kernels still use SMs, but the NIC doesn't need an SM to keep the transfer moving between them.

**Smaller GEMMs:** For small decode batches, we may get higher throughput with TBO off. Suppose an expert gets 32 token assignments, one per row of its GEMM input. If A and B each contribute 16 rows, we launch the expert kernels twice, and each launch may have too little work to keep the GPU busy. To decide when to enable TBO, we should compare decode throughput with and without it across several batch sizes.

## Performance Measurement

**Break-even point:** With a small batch, microbatch B may finish computing too soon to hide much of A's communication. Meanwhile, smaller GEMMs, extra kernel launches, and contention for SMs can slow us down. TBO breaks even when the communication time we hide just covers these extra costs.

**Measuring the speedup:** We should use a wall-clock timer on the CPU to compare how long it takes to process the same batch with and without TBO. We stop the timer once the GPU finishes the entire batch. Simply adding up kernel times would double-count the overlap.

**SGLang's results:** The SGLang team [^blog] measured the throughput of DeepSeek-V3 on H100 GPUs with and without TBO. The decode results show why the batch size matters.

| Phase | Tokens per GPU before splitting | Throughput change with TBO |
| --- | ---: | ---: |
| Prefill | Same count with and without TBO | +27% to +35% |
| Decode | 32 | −27% |
| Decode | 256 | +25.5% |

* <u>Decode:</u> With 32 tokens per GPU, we have only 16 per microbatch before routing. In these tests, TBO broke even between 64 and 128 tokens per GPU.
* <u>Prefill:</u> Smaller microbatches also reduced peak memory usage. Without TBO, the team could process 8,192 tokens per GPU but ran out of memory at 16,384. With TBO, 16,384 tokens fit.

## Remark

With TBO, A's routed expert GEMMs still have to wait for A's dispatch to finish. Suppose the first 128 token assignments for an expert have arrived while the NIC is still writing the rest. Can we start the GEMM on those 128 rows right away? This is the idea behind [tile-level overlapping](/distml/kernel-fusion/tile-level-overlapping/) in the next chapter.

## References

[^design]: DeepSeek. [DeepSeek-V3/R1 Inference System Overview, *Computation-Communication Overlapping*](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md#computation-communication-overlapping).
[^split]: SGLang, `e696b2a`. [Per-mode split index](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L81-L97) and [balancing the number of tokens at a request boundary](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L155-L171).
[^twochunk]: SGLang, `e696b2a`. [Default threshold](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/arg_groups/fields/exec_.py#L1274-L1277), [when to split a request](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L100-L137), and [token split index](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L289-L300).
[^prefix]: SGLang, `e696b2a`. [Updating the second microbatch's prefix length](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L608-L653).
[^agree]: SGLang, `e696b2a`. [Checking local eligibility and agreement on the forward mode](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L396-L497).
[^executor]: SGLang, `e696b2a`. [Concatenating operations across layers](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations_strategy.py#L20-L46), [yield points and stages](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations.py#L228-L248), and [interleaving the two executors](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations.py#L38-L71).
[^strategy]: SGLang, `e696b2a`. [DeepSeek prefill schedule and SM budget](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations_strategy.py#L93-L121) and [applying the DeepGEMM limit](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L996-L1006).
[^counts]: DeepEP, `v1.2.1`. [Inter-node dispatch, receive counters, and allocation](https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/csrc/deep_ep.cpp#L796-L850).
[^blog]: The SGLang Team. [*Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism on 96 H100 GPUs*](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/), May 2025.
[^dispatch]: SGLang, `e696b2a`. [Capturing the input event](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L787-L796), [submitting dispatch and waiting on the compute stream](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L846-L921), and [the corresponding combine calls](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L937-L970).
[^inner]: SGLang, `e696b2a`. [Selecting a dispatcher by microbatch](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L1162-L1209) and [passing the handle to combine](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L952-L970).
[^state]: SGLang, `e696b2a`. [Per-executor state](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations.py#L110-L122) and [checking for leftover tensors at the layer boundary](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/models/deepseek_v2.py#L3427-L3448).
[^hook]: DeepEP, `v1.2.1`. [Receive buffer capacity and hook semantics](https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/deep_ep/buffer.py#L546-L582), [stream selection and dispatch phases](https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/csrc/deep_ep.cpp#L1131-L1202), and [combine phases](https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/csrc/deep_ep.cpp#L1273-L1305).
[^lowlat]: SGLang, `e696b2a`. [Enabling receive hooks](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L275-L288), [low-latency dispatch](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L999-L1043), and [low-latency combine](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L1165-L1184).
[^decode]: SGLang, `e696b2a`. [DeepSeek decode schedule](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations_strategy.py#L124-L149) and [shared expert computation](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/models/deepseek_v2.py#L2342-L2349).
[^v4]: SGLang, `e696b2a`. [DeepSeek-V4 prefill strategy](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations_strategy.py#L155-L171).
