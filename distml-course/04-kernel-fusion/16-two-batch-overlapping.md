---
slug: kernel-fusion/two-batch-overlapping
title: "Two-Batch Overlapping"
author: "Dezhen Lu and the UCCL community"
completed: "2026-12"
description: ""
part: 4
order: 1
---

## Introduction

In [expert parallelism](/distml/ml-parallelism/expert-hybrid-parallelism/), an MoE layer sends tokens to the GPUs that own their experts and sends the results back. The experts cannot start before the tokens arrive, and the next layer cannot start before the results return. Within a single batch, communication and computation form a serial chain, so the GPU's compute units wait whenever the network is busy. With two-batch overlapping (TBO), we split the batch into two microbatches, A and B, so B can compute while A communicates. When A and B contain separate requests, they share no data inside the model, so no dependency prevents them from overlapping.

TBO leaves the kernels unchanged and only changes their launch order and which streams they run on. That makes it the coarsest form of overlap in this part of the book; [tile-level overlapping](/distml/kernel-fusion/tile-level-overlapping/) later moves the same idea inside one kernel. We'll follow one MoE layer through SGLang's TBO implementation, which uses [DeepEP](/distml/collective-communication/deepep/) for dispatch and combine.

## Batch partitioning

The two microbatches should take about the same time; if A is much larger than B, B finishes early and A's remaining communication has nothing to hide behind. In decode, each request contributes the same number of tokens (usually one), so SGLang cuts the list of requests in the middle [^split], turning a batch of 256 requests into two microbatches of 128. In prefill, each request contributes its whole prompt, so equal request counts do not mean equal work. Instead, SGLang chooses the request boundary that makes the two token sums closest [^split]. Suppose we have four prompts with 3,000, 1,000, 2,500, and 1,500 tokens, 8,000 in total:

| Cut after | Tokens in A | Tokens in B | Difference |
| --- | ---: | ---: | ---: |
| Prompt 1 | 3,000 | 5,000 | 2,000 |
| Prompt 2 | 4,000 | 4,000 | 0 |
| Prompt 3 | 6,500 | 1,500 | 5,000 |

Cutting after the second prompt gives 4,000 tokens on each side, though a request boundary is not always enough. With prompts of 7,000 and 1,000 tokens, the only boundary gives a 7:1 split. SGLang handles this case with a configurable threshold, 0.48 by default: if the smaller side would fall below that fraction of the tokens, it cuts at half of the total token count instead, even when the cut lands inside a prompt [^twochunk]. Here A gets the first 4,000 tokens of the long prompt and B gets its other 3,000 tokens plus the short prompt. Both microbatches now hold part of the same request, so they are no longer fully independent: B's part of the long prompt attends to A's first 4,000 tokens, which SGLang adds to B's prefix length [^prefix]. In every layer, B's attention needs the KV entries that A's attention writes, so it must run after A's attention. It needs nothing from A's MoE stage, however, and can still overlap with A's dispatch.

Because dispatch and combine are collective operations, every GPU in the EP group has to call them in the same order. If one GPU ran two microbatches while another ran one, the calls wouldn't match. Before each step, the GPUs exchange two values: whether they can run TBO locally and whether they are in prefill or decode. TBO is enabled only if every GPU can run it and all GPUs with work are in the same mode [^agree], while the split points may still differ from GPU to GPU because dispatch already handles a different number of tokens on each one.

## Execution schedule

Writing the interleaving by hand would mix the code of two microbatches inside every model. Instead, SGLang writes each layer as a list of operations for one microbatch, with **yield points** marking where the other microbatch may take over. For a DeepSeek MoE layer in prefill, that list looks like this [^strategy]:

```python
operations=[
    layer.op_comm_prepare_attn,
    layer.self_attn.op_prepare,
    layer.self_attn.op_core,
    layer.op_comm_prepare_mlp,
    layer.mlp.op_gate,
    layer.mlp.op_select_experts,
    layer.mlp.op_dispatch_a,
    operations.YieldOperation(),
    layer.mlp.op_dispatch_b,
    layer.mlp.op_experts,
    layer.mlp.op_combine_a,
    operations.YieldOperation(),
    layer.mlp.op_shared_experts,
    layer.mlp.op_combine_b,
    layer.mlp.op_output,
    layer.op_comm_postprocess_layer,
]
```

SGLang concatenates the lists from all layers and cuts them at the yield points into **stages**. Two yield points per layer produce `2L + 1` stages for `L` layers, because the tail of one layer shares a stage with the head of the next. A small executor then runs the stages of both microbatches from one Python thread [^executor]:

```python
for _ in range(delta_stage):
    executor_a.next()

for _ in range(executor_a.num_stages - delta_stage):
    executor_a.next()
    executor_b.next()

for _ in range(delta_stage):
    executor_b.next()
```

Here `delta_stage` sets A's head start: `delta_stage = 0` launches A0, B0, A1, B1, and so on, whereas `delta_stage = 2` gives A0, A1, A2, B0, A3, B1, and so on.

### Prefill

For DeepSeek prefill, SGLang uses `delta_stage = 0` [^strategy]. Grouping a layer's work into attention and the gate (`Attn`), dispatch, the experts (`MoE`), and combine gives the GPU timeline below.

<figure>
<a href="/distml/04-kernel-fusion/images/16-prefill.png" aria-label="Open the two-batch prefill timeline at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/16-prefill.png" width="3840" height="1060" loading="lazy" decoding="async" alt="Two streams for DeepSeek prefill. The compute stream runs A attention, B attention, A experts, B experts, then A shared experts and next attention. The communication stream runs A dispatch, B dispatch, A combine, and B combine, each below computation of the other microbatch." />
</a>

<figcaption>

TBO prefill on the GPU with `delta_stage = 0`. Box widths are not to scale.

</figcaption>
</figure>

In the timeline above, A's dispatch runs while B computes attention, and B's dispatch runs during A's experts. A's combine then overlaps with B's experts, while B's combine runs alongside A's shared experts and the next layer's attention, so every communication step is paired with computation from the other microbatch.

### Decode

Decode uses a different operation list with five yield points per layer and `delta_stage = 2` [^decode], splitting a layer into five pieces:

| Stage | Operations |
| --- | --- |
| 0 | Prepare attention |
| 1 | Attention, gate, expert selection |
| 2 | Start dispatch, shared experts |
| 3 | Wait for dispatch, experts, start combine |
| 4 | Wait for combine |

The output operations come after the last yield point and therefore join stage 0 of the next layer. With A two stages ahead, B's stage 1 follows A's stage 3, so B computes attention right after A starts its combine; next come A's stage 4, which waits for that combine, and B's stage 2, which starts B's dispatch. Since attention is the long computation in decode, this offset overlaps it with the combine.

The best schedule varies by model, so SGLang keeps one strategy per model and mode. Its DeepSeek-V4 strategy supports prefill only; the source notes that decode TBO is not implemented yet and slowed things down in tests [^v4].

## Dependencies and synchronization

The schedule above only sets the order of kernel *launches*. Because the CPU enqueues GPU work well ahead of execution, TBO needs two more mechanisms: one to overlap communication with computation, and one to keep operations ordered within each microbatch. Kernels on a single CUDA stream execute sequentially, so for prefill, DeepEP's normal mode (the high-throughput mode of the DeepEP chapter) runs asynchronously and puts communication on its own stream next to the default compute stream, letting kernels on different streams run at the same time. To express dependencies across streams without blocking the CPU, SGLang uses events, each marking a position in one stream that another stream can wait for. In prefill, the `_a` and `_b` halves of dispatch use events like this [^dispatch]:

```python
def dispatch_a(self, hidden_states, topk_output):
    # ...
    previous_event = Buffer.capture() if self.async_finish else None
    return hidden_states, topk_ids, topk_weights, previous_event

def dispatch_b(self, hidden_states, topk_ids, topk_weights, previous_event):
    (
        # ...
        event,
    ) = self._dispatch_core(hidden_states, topk_ids, topk_weights, previous_event)
    event.current_stream_wait() if self.async_finish else ()
```

Let's follow microbatch A through these two calls. First, `dispatch_a` records event `eA` on the compute stream right after A's gate. The executor then switches to B and launches B's attention on the compute stream. Next, `dispatch_b` launches A's dispatch on the communication stream and makes it wait on `eA`, so it depends only on A's gate and can start as soon as the gate finishes, even though it was launched *after* B's attention. Finally, `current_stream_wait` makes the compute stream wait for the dispatch to end, holding back only the work launched afterwards, starting with A's experts.

Launching the dispatch in `dispatch_a` looks simpler, but in normal mode a GPU does not know in advance how many tokens it will receive. The SGLang team points out that even in asynchronous mode, dispatch blocks the CPU until metadata from the other ranks has arrived, because the receive tensors need the right size [^blog]. If A's dispatch came first, the CPU would stall before launching B's attention, leaving the compute stream empty; launching B's attention first keeps the GPU busy while the CPU waits.

<figure>
<a href="/distml/04-kernel-fusion/images/16-launch.png" aria-label="Open the launch-order diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/16-launch.png" width="3840" height="2540" loading="lazy" decoding="async" alt="Two launch orders. If dispatch is launched first, the CPU is blocked and the compute stream is idle until metadata arrives, so B attention starts late. If B attention is launched first, it runs during the blocked period and A experts start earlier." />
</a>

<figcaption>

The CPU is blocked for the same time in both cases. Launching B's attention first removes the idle gap. Box widths are not to scale.

</figcaption>
</figure>

Decode uses DeepEP V1's low-latency mode, whose receive buffers are allocated ahead of time [^blog], so there is no size to wait for. Here `dispatch_a` launches only the sending kernel, and `dispatch_b` calls a hook that launches the receiving kernel [^lowlat]. Both kernels run on the compute stream [^hook]; the overlap comes from the network transfer between them, which uses no SMs. This is the zero-SM overlap that DeepEP V2 gives up.

Keeping two microbatches in flight at once also requires separate state for each one. From dispatch until `combine_b`, the dispatcher stores a handle describing where each token went, so a single dispatcher object would let one microbatch overwrite the other's handle. SGLang therefore creates two dispatchers and selects one by the microbatch index [^inner]. Intermediate tensors need the same isolation: each executor owns a state dictionary that refuses to overwrite an existing key and checks at the end of a layer that nothing was left behind [^state], which matters for memory because a forgotten tensor would stay allocated for both microbatches.

## Resource contention and tuning

The timelines above treat overlapped communication and computation as independent, but in practice both share the same GPU. In prefill, DeepEP's normal-mode kernels use SMs to copy tokens, taking those SMs away from compute. SGLang reads the number of SMs on the GPU, subtracts the number used by DeepEP, and limits its GEMM kernels to the rest [^strategy]. Giving 20 of 132 SMs to communication, for example, leaves 112 (about 85%) for the GEMMs. Allocating more SMs to communication shortens dispatch while lengthening every GEMM, so the split has to be tuned; [SM scheduling](/distml/kernel-fusion/sm-scheduling/) revisits this trade-off inside one kernel. For decode, the strategy sets no such limit [^decode], because the SGLang team observed that decode communication kernels use either all SMs (while sending or receiving) or none (while the data is in flight) [^blog].

Splitting the batch also means each kernel processes half of the tokens and is launched twice. Because GPU kernels are less efficient on small inputs, TBO wins only if the hidden communication time is larger than this loss.

Although TBO holds two sets of communication state, each kernel's temporary tensors shrink with the microbatch. For prefill, the SGLang team reports a net reduction in peak memory: without TBO, a GPU could process 8,192 tokens but ran out of memory at 16,384, whereas with TBO it could process 16,384 [^blog].

## Performance measurement

Let `T_comp` be the compute time of a layer on the whole batch and `T_comm` its communication time. Without overlap, a layer takes

`T_seq = T_comp + T_comm`.

With TBO, each microbatch computes for `T_comp/2` and communicates for `T_comm/2`. Suppose splitting and contention multiply the total compute time by `1 + p`. Even when communication hides behind computation, neither resource can finish before its own work is done:

`T_tbo ≥ max((1 + p) · T_comp, T_comm)`.

Let's plug in `p = 0.1` with hypothetical numbers to illustrate the model:

| Case | `T_comp` (ms) | `T_comm` (ms) | `T_seq` (ms) | Lower bound of `T_tbo` (ms) | Best speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced | 6 | 4 | 10 | 6.6 | 1.52× |
| Compute-heavy | 9 | 1 | 10 | 9.9 | 1.01× |
| Communication-heavy | 2 | 8 | 10 | 8 | 1.25× |

TBO helps most when `T_comp` and `T_comm` are close: if compute dominates, there is little communication to hide and the penalty absorbs almost all of the gain, whereas if communication dominates, the network becomes the limit and the GPU still waits.

On H100 GPUs, the SGLang team compared DeepSeek serving with and without TBO [^blog]:

| Phase | Setting | Throughput change with TBO |
| --- | --- | ---: |
| Prefill | Same token count per GPU | +27% to +35% |
| Decode | 32 tokens per GPU | −27% |
| Decode | 256 tokens per GPU | +25.5% |

Decode with 32 tokens per GPU shows the small-batch penalty, since 16 tokens per microbatch are too few for the kernels to run efficiently; in their tests, the break-even point lay between 64 and 128 tokens per GPU.

When measuring TBO, compare the time of the whole step instead of the sum of kernel times. Overlapped kernels each look slower than before, so that sum can grow even while the step gets shorter. On a timeline trace, we can check directly whether the compute stream is ever empty and whether every communication kernel has a compute kernel running above it; a gap in the compute stream usually means a missing overlap partner or a blocked CPU.

Even so, TBO still operates on whole kernels: A's experts wait until *all* of A's tokens have arrived, although the first ones came much earlier. The next chapter removes this limit so computation can start when the first [tile](/distml/kernel-fusion/tile-level-overlapping/) is ready.

## References

[^split]: SGLang, `e696b2a`, [split index for decode and prefill](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L81-L97) and [balanced token sums](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L155-L171).
[^twochunk]: SGLang, `e696b2a`, [threshold for splitting inside a request](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L100-L130), [default threshold](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/arg_groups/fields/exec_.py#L1274-L1277), and [token split index](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L289-L299).
[^prefix]: SGLang, `e696b2a`, [A's tokens added to B's prefix length](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L636-L651).
[^agree]: SGLang, `e696b2a`, [agreement across ranks](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L396-L469).
[^strategy]: SGLang, `e696b2a`, [DeepSeek prefill schedule](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations_strategy.py#L93-L121).
[^executor]: SGLang, `e696b2a`, [overlapped stage executor](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations.py#L36-L72).
[^decode]: SGLang, `e696b2a`, [DeepSeek decode schedule](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations_strategy.py#L124-L149).
[^v4]: SGLang, `e696b2a`, [DeepSeek-V4 strategy](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations_strategy.py#L160-L171).
[^dispatch]: SGLang, `e696b2a`, [event capture](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L787-L796) and [normal-mode dispatch](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L846-L854).
[^blog]: The SGLang Team, [Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism on 96 H100 GPUs](https://lmsys.org/blog/2025-05-05-large-scale-ep/), May 2025.
[^lowlat]: SGLang, `e696b2a`, [low-latency dispatch](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L1017-L1042) and [receive hook enabled by default](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L275-L288).
[^hook]: DeepEP, `v1.2.1`, [stream selection in low-latency dispatch](https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/csrc/deep_ep.cpp#L1130-L1138).
[^inner]: SGLang, `e696b2a`, [one dispatcher per microbatch](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L1162-L1203).
[^state]: SGLang, `e696b2a`, [per-microbatch state](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations.py#L190-L225).
