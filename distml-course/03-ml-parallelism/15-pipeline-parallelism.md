---
slug: ml-parallelism/pipeline-parallelism
title: "Pipeline Parallelism"
author: "Yang Zhou and the UCCL community"
completed: "2026-12"
description: ""
part: 3
order: 5
---

## Introduction

Suppose we can fit eight Transformer layers and their model states on one GPU, but our LLM has 32 layers. With [FSDP](/distml/ml-parallelism/data-parallelism/#pytorch-fsdp), we can shard the model states across four GPUs and AllGather the weights layer by layer. With pipeline parallelism (PP), we can simply put eight consecutive layers on each GPU and leave their weights there. At each stage boundary, we send the hidden states to the next GPU during forward and their gradients back during backward.

However, the tricky part is how to keep all four GPUs busy. If GPU a runs the entire batch through its eight layers before sending the output to GPU b, the other three GPUs have to wait. Instead, we can split the batch into smaller *microbatches* and start the second one on GPU a while GPU b works on the first one. This is called pipelining. But GPU a has to keep the activations for each microbatch until its gradients come back. So we face the question of how many microbatches we can afford to keep in flight—the memory management issue again.

We borrow the idea of comparing PP schedules with the same model, GPUs, and microbatches from Ailing Zhang's excellent blog post *Pipeline Parallelism Demystified* [^blog]. We'll follow eight microbatches through GPipe, 1F1B, interleaved 1F1B, and Zero Bubble to see where GPUs sit idle and when we can free the activations to save memory. We'll also see why the first and last stages often need special treatment and how vocab parallelism helps.

## A Four-GPU Pipeline

**Stages and microbatches:** A stage is a group of consecutive layers. A microbatch is a subset of the training samples that goes through *all* the stages. Let's start with a simple example.

* <u>Model:</u> We put one stage on each of `P = 4` GPUs. GPUs a, b, c, and d run layers 1–8, 9–16, 17–24, and 25–32, respectively.
* <u>Data:</u> We split a batch of 16 sequences into `M = 8` microbatches of two sequences each. As in [gradient accumulation](/distml/ml-parallelism/data-parallelism/#training-on-a-single-gpu), we use the same weights for all eight microbatches and update them once after accumulating their gradients.
* <u>Time:</u> We use `Fᵢ` and `Bᵢ` for the forward and backward passes of microbatch `i` on a stage. Let's assume eight layers take one time unit for forward and two for backward. For now, we ignore communication and the optimizer step.

**What goes over the wire?** Suppose the sequence length `S = 2,048` and the hidden dimension `H = 4,096`. After layer 8, GPU a sends GPU b a BF16 tensor of `2 × 2,048 × 4,096 × 2 bytes = 32 MiB`. During backward, GPU b sends a BF16 gradient of the same shape back to GPU a. GPU a computes the weight gradients for layers 1–8 locally.

Note that the size of this transfer tells us little about the activation memory on GPU a. For example, consider a linear layer `Y = X @ W` on GPU a. We need to save its input activation `X` during forward to compute the weight gradient `dW = X.T @ dY` during backward. Sending the output of layer 8 doesn't free the inputs to the GEMMs in layers 1–8!

**Pipeline schedules:** Compare GPU d's row in the [GPipe](#gpipe-timeline) and [1F1B](#1f1b-timeline) timelines below. In both figures, GPU d finishes `F₁` at time 4, just as GPU c sends it the input for `F₂`. Should GPU d run `F₂` or `B₁` next? This choice illustrates two ways to schedule microbatches [^blog].

* <u>Breadth-first:</u> Run the same operation on more microbatches. GPU d runs `F₂` next, keeping the activations for microbatch 1.
* <u>Depth-first:</u> Advance an earlier microbatch when its next operation is ready. GPU d runs `B₁` next, freeing the activations for microbatch 1 before starting `F₂`.

## GPipe

GPipe [^gpipe] takes the breadth-first approach. Each GPU runs all eight forward passes before starting backward. We'll run backward in microbatch order as in PyTorch [^pytorch].

In each timeline, the number inside a box is the microbatch ID. We call a gap in which a GPU is idle a *pipeline bubble*. The *Peak* column shows the maximum number of activation sets a GPU keeps at once. One set belongs to one stage running one microbatch.

<figure id="gpipe-timeline" class="scroll-mt-32">
<a href="/distml/03-ml-parallelism/images/15-gpipe.png" aria-label="Open the GPipe schedule at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/15-gpipe.png" width="3840" height="1315" loading="lazy" decoding="async" alt="GPU a runs all eight forward passes, waits from time 8 to 17, then runs all eight backward passes. Every GPU keeps eight sets of activations." />
</a>

<figcaption>

GPipe: Each GPU saves activations for all eight microbatches.

</figcaption>
</figure>

**Bubbles and load balance:** Even with perfectly balanced stages, GPU a sits idle for nine time units. It finishes `F₈` at time 8. GPU d still needs three more time units to finish `F₈`. Then `B₁` takes another six time units to go through GPUs d, c, and b. GPU a can finally start `B₁` at time 17.

* <u>Busy time:</u> Each GPU does `8 × (1 + 2) = 24` units of work.
* <u>Bubble time:</u> With one stage per GPU, each GPU waits for `(P − 1) × (1 + 2) = 9` units in total. The GPUs wait at different times.
* <u>Bubble fraction:</u> We spend `9 / (24 + 9) = 27.3%` of the elapsed time waiting. In general, this fraction is `(P − 1) / (M + P − 1)`. Note that the Megatron-LM paper [^megatron] divides bubble time by *busy* time, giving `9 / 24 = 37.5%` for the same schedule.

**Activation memory:** GPU d already has everything it needs to start `B₁` at time 4. However, GPipe makes it run seven more forward passes first. By time 11, it has saved activations for all eight microbatches. So instead, can we run `B₁` right away and reuse the memory for `F₂`?

## 1F1B

One forward, one backward (1F1B) [^megatron] takes the depth-first approach. GPU d runs `B₁` at time 4, followed by `F₂` at time 6. We'll use the synchronous version, also called PipeDream-Flush. Each GPU alternates between forward and backward once it has enough microbatches in flight.

<figure id="1f1b-timeline" class="scroll-mt-32">
<a href="/distml/03-ml-parallelism/images/15-1f1b.png" aria-label="Open the 1F1B schedule at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/15-1f1b.png" width="3840" height="1315" loading="lazy" decoding="async" alt="GPU d starts backward for microbatch 1 at time 4. GPUs c, b, and a start it at times 6, 8, and 10. GPUs a, b, c, and d keep up to four, three, two, and one activation sets, respectively." />
</a>

<figcaption>

1F1B: GPU a now keeps at most four sets of activations.

</figcaption>
</figure>

**Activation memory:** Both GPipe and 1F1B take 33 time units. What changes is the number of microbatches waiting for backward. In 1F1B, GPU a keeps at most four sets of activations, GPU b keeps three, GPU c keeps two, and GPU d keeps one. In general, a stage keeps at most one set for itself plus one for each downstream stage [^megatron].

**Following GPU c:** Let's walk through its three phases.

* <u>Warm-up:</u> GPU c runs `F₁` and `F₂` back to back. It then waits for GPU d to finish `B₁` at time 6.
* <u>Steady state:</u> GPU c runs `B₁`, frees the saved activations for microbatch 1, and reuses the space for `F₃`. It then runs `B₂` and `F₄`, and so on.
* <u>Cool-down:</u> After `F₈`, GPU c still has to run `B₇` and `B₈`. It can release both sets of activations without starting another forward pass.

**Why leave GPU c idle at time 4?** GPU b has already finished `F₃`, so GPU c *could* run `F₃` from time 4 to 5. However, GPU d is busy with `B₁`, `F₂`, and `B₂` until time 9. Running `F₃` from time 8 to 9 is just in time. Running it early would require GPU c to keep three sets of activations and wouldn't let GPU d start any earlier.

**Eager 1F1B:** Running `F₃` early makes sense once we account for communication. Finishing it at time 9 leaves no time to send the 32 MiB to GPU d. Eager 1F1B [^eager] starts with seven, five, three, and one forward passes on GPUs a, b, c, and d, respectively. GPU c can now send the output of `F₃` while GPU d works on earlier microbatches.

<figure>
<a href="/distml/03-ml-parallelism/images/15-eager-1f1b.png" aria-label="Open the Eager 1F1B schedule at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/15-eager-1f1b.png" width="3840" height="1315" loading="lazy" decoding="async" alt="GPU c finishes forward for microbatch 3 at time 5. GPU d starts it at time 9. GPUs a, b, c, and d keep up to seven, five, three, and one activation sets, respectively." />
</a>

<figcaption>

Eager 1F1B: GPU c has four time units to send microbatch 3's activations to GPU d.

</figcaption>
</figure>

## Interleaved 1F1B

**Smaller stages:** We can reduce the bubble by letting GPU b start after just four layers. Let's partition our 32 layers into eight stages and assign two stages to each GPU. However, if GPU a owns layers 1–4 and 5–8, GPU b still has to wait for layer 8. Instead, Megatron-LM [^megatron] assigns the stages in a loop. We give GPUs a, b, c, and d one four-layer stage each, then start again at GPU a for the next four stages. GPU a now owns layers 1–4 and 17–20, so GPU b can start layer 5 as soon as GPU a finishes layer 4.

* <u>First visit:</u> Microbatch 1 goes through GPUs a → b → c → d for layers 1–16. GPU a finishes layers 1–4 at time 0.5 and starts microbatch 2.
* <u>Second visit:</u> At time 2, GPU d sends the output of layer 16 back to GPU a. By then GPU a has finished layers 1–4 for microbatches 1–4. It can immediately run layers 17–20 for microbatch 1. The microbatch goes through GPUs a → b → c → d again.

<figure>
<a href="/distml/03-ml-parallelism/images/15-interleaved.png" aria-label="Open the interleaved 1F1B schedule at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/15-interleaved.png" width="3840" height="1815" loading="lazy" decoding="async" alt="Each GPU has two rows for its two four-layer stages. GPU a runs microbatches 1–4 through layers 1–4 and then through layers 17–20." />
</a>

<figcaption>

Interleaved 1F1B: Peak counts both stages on each GPU.

</figcaption>
</figure>

**Interleaving:** A gap on GPU d is a bubble only if both of its rows are idle. For example, GPU d runs `B₁` for layers 29–32 at time 4. While the gradient travels back through GPUs c, b, and a, GPU d works on other microbatches. It runs `B₁` for layers 13–16 at time 10.

**Depth-first vs. breadth-first:** With two stages per GPU, the same choice comes up even during forward [^bfs]. At time 2, GPU a has finished layers 1–4 for microbatches 1–4. Should it switch stages or start microbatch 5?

* <u>Interleaved 1F1B (depth-first):</u> GPU a switches to layers 17–20 for microbatches 1–4. In the figure, Megatron Core [^order] groups four consecutive microbatches together.
* <u>Looped breadth-first:</u> GPU a stays on layers 1–4 for microbatches 5–8. Only then does it switch to layers 17–20 for all eight microbatches.

**Bubble time:** Each GPU still does 24 units of work. GPU d starts its first forward pass at time 1.5 and finishes its last backward pass at time 25.5. It then waits another three time units for GPUs c, b, and a to finish backward for microbatch 8. Its total idle time therefore drops from 9 to `1.5 + 3 = 4.5` units. We pay for this reduction in two ways.

* <u>Communication:</u> Each microbatch crosses seven GPU boundaries during forward, up from three. We send `7 × 32 = 224 MiB` across the pipeline instead of 96 MiB. Backward incurs the same increase.
* <u>Memory:</u> Before its first backward, GPU a has saved activations for seven microbatches on layers 1–4 and four on layers 17–20. That's why its peak is 11 even though we have only eight microbatches! If each layer saves the same amount of data, that's `11 × 4 = 44` layers' worth of activations, compared with `4 × 8 = 32` for 1F1B.

**V-shaped placement:** The earliest layers typically keep their activations the longest. A V-shaped pipeline [^vshape] pairs them with the last layers, which can start backward almost immediately. This helps balance activation memory across GPUs. Also, GPU d can pass the output of layer 16 to layer 17 locally.

<figure>
<a href="/distml/03-ml-parallelism/images/15-placement.png" aria-label="Open the loop and V-shaped placements at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/15-placement.png" width="3840" height="915" loading="lazy" decoding="async" alt="Loop placement puts layers 1–4 and 17–20 on GPU a. V-shaped placement puts layers 1–4 and 29–32 on GPU a and keeps layers 13–20 on GPU d." />
</a>

<figcaption>

Loop and V-shaped placements: The numbers are layer IDs in forward order.

</figcaption>
</figure>

## Zero Bubble

**Splitting backward:** Let's go back to one stage per GPU. Recall that GPU c waits two time units for GPU d to finish `B₁`. How much of that computation does GPU c actually depend on?

For a linear layer `Y = X @ W`, the two backward GEMMs are independent once we have `dY`.

* <u>Input gradient:</u> `dX = dY @ W.T`. The preceding layer needs `dX` to start backward. We'll call this work `I₁` for microbatch 1.
* <u>Weight gradient:</u> `dW = X.T @ dY`. We need `dW` for the optimizer step, but the preceding layer doesn't use it. We'll call this work `W₁`.

Zero Bubble [^zb] prioritizes the input gradients all the way back to the stage boundary. Once GPU d has computed the input gradient of layer 25, it can send it to GPU c even if it hasn't computed the weight gradients for layers 25–32. In the following ZB-H1 schedule, let's give `I₁` and `W₁` one time unit each across the eight layers of a stage.

<figure>
<a href="/distml/03-ml-parallelism/images/15-zb-h1.png" aria-label="Open the ZB-H1 schedule at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/15-zb-h1.png" width="3840" height="1315" loading="lazy" decoding="async" alt="For microbatch 1, GPU d computes input gradients from time 4 to 5 and weight gradients from time 11 to 12. GPU c starts computing input gradients at time 5. All four GPUs finish at time 27." />
</a>

<figcaption>

ZB-H1: We defer weight gradient computation [^zb] to fill gaps in the schedule.

</figcaption>
</figure>

**Returning gradients early:** GPU d runs `I₁` from time 4 to 5. GPU c can now start `I₁` at time 5, GPU b at time 6, and GPU a at time 7. In 1F1B, GPU a had to wait until time 10. Meanwhile, GPU d saves `W₅` through `W₈` for the end, from time 23 to 27.

**Memory cost:** GPU d has to keep `X` and `dY` until it computes `dW`. For example, at time 5, GPU d sends the input gradient of layer 25 for microbatch 1 to GPU c. It can then reuse that buffer. However, it still needs `X` and `dY` for each linear layer to compute `dW = X.T @ dY` during `W₁`.

In the ZB-H1 schedule above, we allow up to four outstanding microbatches per GPU. By time 11, GPU d has run forward for four microbatches. It runs `W₁` from time 11 to 12 to make room for `F₅`.

**Is the bubble really zero?** ZB-H1 still leaves three idle time units per GPU. The more aggressive ZB-H2 schedule [^zb] starts additional microbatches during warm-up and lets GPUs start the next iteration at different times. This requires more activation memory. It also complicates gradient clipping. Waiting for the global gradient norm before the optimizer step would bring back the bubble. The paper [^zb] lets stages update speculatively and roll back if the global check fails.

## Practical Considerations

**Choosing the microbatch size:** With a fixed batch of 16 sequences, we can double `M` from 8 to 16 by putting only one sequence in each microbatch. This reduces the bubble fraction in 1F1B, but it also halves the number of rows in the input to each MLP projection and doubles the number of sends and receives. Smaller GEMMs can underutilize the GPU [^megatron]. We also pay the communication startup cost twice as often.

**Managing memory:** The best order for reusing activation buffers can be quite different from the best order for reusing weights.

* <u>Activation checkpointing:</u> As in [Chapter 11](/distml/ml-parallelism/data-parallelism/#pytorch-fsdp), we can save just the input to a group of layers and rerun forward during backward. In 1F1B, GPU a keeps four sets of activations while GPU d keeps only one. Checkpointing on GPU a alone might be enough to fit the model, but the extra computation can make GPU a the bottleneck.
* <u>Combining PP with FSDP:</u> Suppose we AllGather a stage's weights, run one microbatch, and immediately reshard the weights. We would repeat the AllGather for every microbatch. A breadth-first schedule [^bfs] lets us run several microbatches through the same stage before resharding. Basically, we save communication at the cost of keeping more activations.

**Balancing stages:** In practice, giving each GPU eight layers doesn't guarantee equal execution times. For example, GPU d also runs the output projection and computes the loss. If GPU d is consistently slower, we should try moving a layer from GPU d to GPU c. This load imbalance can be even worse in an MoE model, as a single [overloaded expert](/distml/ml-parallelism/expert-hybrid-parallelism/) can delay all the upstream stages waiting for gradients.

**Overlapping communication:** PP involves communication between stages and often also requires collectives within a stage.

* <u>Between stages:</u> GPU c may need to send activations to GPU d while GPU d needs to send gradients back. If both GPUs issue a blocking send first, they can deadlock. PyTorch's 1F1B implementation [^pytorch] batches the matching sends and receives so both directions can make progress.
* <u>On the same GPU:</u> DeepSeek's DualPipe [^dual] places two model replicas on the same GPUs in opposite orders. Microbatches 1–4 start on GPU a, and microbatches 5–8 start on GPU d. Both groups still run layers 1–32 in order during forward. For example, GPU a can pair `F₄` on layers 1–8 with `B₆` on layers 25–32. This lets us overlap one microbatch's expert communication with the other's GEMMs. DualPipeV [^dualv] uses the V-shaped placement above to pair forward and backward work without storing two model replicas.

<figure id="dualpipe-figure" class="scroll-mt-32">
<a href="/distml/03-ml-parallelism/images/15-dualpipe.png" aria-label="Open the DualPipe schedule at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/15-dualpipe.png" width="3840" height="1335" loading="lazy" decoding="async" alt="Microbatches 1–4 go from GPU a to d and 5–8 go from d to a during forward. GPU a pairs F₄ with B₆, F₇ with B₁, and F₈ with B₂." />
</a>

<figcaption>

DualPipe: Each column in the bottom row is one step on GPU a. Stacked passes can overlap.

</figcaption>
</figure>

## Comparing PP Schedules

Let's use the same 32 layers, four GPUs, and eight microbatches to compare the schedules.

* <u>Idle:</u> Time units each GPU spends waiting per iteration, assuming instantaneous transfers.
* <u>Peak:</u> The largest number of activation sets on any GPU × layers per set. This gives us a rough idea of activation memory, excluding model states.
* <u>Sends:</u> The number of GPU-to-GPU transfers for one microbatch during forward. Each carries 32 MiB. Backward sends the same number of gradients in reverse.

| Schedule | Key idea | Idle | Peak | Sends |
| --- | --- | ---: | ---: | ---: |
| GPipe | Breadth-first across the full batch | 9 | 8×8 | 3 |
| 1F1B | Depth-first after warm-up | 9 | 4×8 | 3 |
| Eager 1F1B [^eager] | Start forward passes early to hide transfers | 9 | 7×8 | 3 |
| Interleaved 1F1B | Looped depth-first in groups of four | 4.5 | 11×4 | 7 |
| Looped breadth-first [^bfs] | Reuse gathered weights for the full batch | 4.5 | 16×4 | 7 |
| ZB-H1 | Defer weight gradients to fill gaps | 3 | 4×8 | 3 |
| ZB-H2 [^zb] | Start more forward passes and stagger updates | 0 | 7×8 | 3 |
| DualPipe [^dual] | Feed two replicas from opposite ends | Varies | 5×8 | 3 |
| DualPipeV [^dualv] | Fold one replica into a V | Varies | 9×4 | 6 |

The two looped schedules have the same bubble time and communication volume. With breadth-first scheduling, GPU a saves activations for all eight microbatches on both stages before starting backward. That's `8 × 2 = 16` sets, compared with 11 for depth-first scheduling.

The zero for ZB-H2 assumes consecutive iterations with no global barrier between them. For DualPipe and DualPipeV [^dualv], idle time depends on how much forward and backward work can overlap on the same GPU. DualPipe also stores two replicas of the model, which the *Peak* column doesn't count.

**Which one should we try first?** I'd start with 1F1B and check why a GPU is idle.

* <u>Waiting for computation:</u> In the [1F1B timeline](#1f1b-timeline), GPU a finishes `F₄` at time 4 but can't start `B₁` until time 10. GPUs d, c, and b each spend two time units on `B₁`, one after another. With ZB-H1, each of these three GPUs sends its input gradient after just one time unit and computes its weight gradients later. GPU a can now start backward at time 7.
* <u>Waiting for communication:</u> Suppose GPU d is ready to run `F₃`, but the 32 MiB of activations from GPU c are still in flight. I'd try Eager 1F1B so GPU c can send them earlier, while GPU d is still working on microbatches 1 and 2.

Interleaved 1F1B cuts the bubble from 9 to 4.5 time units per iteration in our example. However, splitting four stages into eight means each microbatch crosses seven GPU boundaries instead of three in each direction. If the extra transfers add more than 4.5 time units of waiting per iteration, interleaving slows us down.

## Vocab Parallelism

With a vocabulary of `V = 131,072` tokens and `H = 4,096`, the BF16 embedding table alone takes `V × H × 2 bytes = 1 GiB`. The output projection has just as many weights. To save memory per GPU, vocab parallelism applies [TP](/distml/ml-parallelism/tensor-parallelism/) to the vocabulary dimension. For this example, let's give each of our four stages two GPUs. On both the first and last stages, TP rank 0 owns token IDs 0–65,535 and rank 1 owns the rest.

* <u>First stage:</u> For input token 100,000, only rank 1 has the embedding [^embedding]. It reads local row `100,000 − 65,536 = 34,464`. Rank 0 contributes a zero vector. An AllReduce gives both ranks the embedding.
* <u>Last stage:</u> Each rank computes 65,536 logits per token. To compute cross-entropy [^loss], we AllReduce the local maxima with `MAX` and subtract the global maximum from every logit for numerical stability. Then two more AllReduces with `SUM` give us the sum of the exponentials of the shifted logits (`sum_exp`) and the shifted target logit (`target_logit`). Note that only the rank owning the target contributes its shifted logit, while the other rank contributes zero. We can now compute `loss = log(sum_exp) − target_logit` by reducing just three scalars per token, saving an AllGather of all 131,072 logits.

## Remark

In [Chapter 11](/distml/ml-parallelism/data-parallelism/), I mentioned that I consider DP and PP the two most complicated forms of parallelism. Now I guess you have a rough sense of why.

In DP, memory management is closely tied to how we overlap computation and communication. In PP, it's closely tied to how we reduce pipeline bubbles. We often use DP and PP together for large-scale pretraining, which makes optimizing the two even more complicated. For example, changing the number of DP replicas while keeping the global batch size and microbatch size fixed changes the number of microbatches per pipeline. In 1F1B, this changes the bubble fraction and can also affect peak activation memory!

Looking back at the last five chapters on different forms of parallelism, I often find it useful to follow one token through the model. DP determines which replica gets the token. [TP](/distml/ml-parallelism/tensor-parallelism/) splits the GEMMs that process it. [EP](/distml/ml-parallelism/expert-hybrid-parallelism/) sends it to the GPUs holding its experts. [CP](/distml/ml-parallelism/sequence-context-parallelism/) lets it attend to tokens on other GPUs. PP passes its hidden state from one group of layers to the next.

From a distributed systems perspective, each form of parallelism raises the same questions. What do we have to communicate at each partition boundary? Which GPU needs the result, and when? What else can we run in the meantime? In Part 4 on kernel fusion, we'll ask the same questions inside a single MoE layer from the kernel's perspective.

## References

[^blog]: Ailing Zhang. [*Pipeline Parallelism Demystified*](https://ailzhang.github.io/posts/pipeline-parallelism-demystified/), Ailing's Blog, August 2025.
[^gpipe]: Yanping Huang et al. [*GPipe: Easy Scaling with Micro-Batch Pipeline Parallelism*, §2](https://arxiv.org/pdf/1811.06965#page=3), NeurIPS 2019.
[^pytorch]: PyTorch 2.9.0. [`ScheduleGPipe` and `Schedule1F1B`](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/distributed/pipelining/schedules.py#L640-L875), microbatch order and batched point-to-point communication.
[^megatron]: Deepak Narayanan et al. [*Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*, §2.2](https://arxiv.org/pdf/2104.04473#page=3) and [§3.4](https://arxiv.org/pdf/2104.04473#page=6), SC 2021.
[^eager]: Yonghao Zhuang et al. [*On Optimizing the Communication of Model Parallelism*, Figure 4 and eager 1F1B](https://arxiv.org/pdf/2211.05322#page=7).
[^order]: NVIDIA. Megatron Core 0.14.0, [warm-up and interleaved microbatch order](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.14.0/megatron/core/pipeline_parallel/schedules.py#L646-L748).
[^vshape]: Penghui Qi et al. [*Pipeline Parallelism with Controllable Memory*, §3.2](https://arxiv.org/pdf/2405.15362#page=6).
[^zb]: Penghui Qi et al. [*Zero Bubble Pipeline Parallelism*, Figures 2–3](https://arxiv.org/pdf/2401.10241#page=3) and [optimizer synchronization, §4](https://arxiv.org/pdf/2401.10241#page=5), ICLR 2024.
[^bfs]: Joel Lamy-Poirier. [*Breadth-First Pipeline Parallelism*, looped pipelines and sharded weights](https://arxiv.org/pdf/2211.05953#page=6).
[^dual]: DeepSeek-AI. [*DeepSeek-V3 Technical Report*, §3.2.1](https://arxiv.org/pdf/2412.19437#page=12) and [DualPipe scheduling code](https://github.com/deepseek-ai/DualPipe/blob/main/dualpipe/dualpipe.py#L318-L382).
[^dualv]: DeepSeek-AI. [DualPipeV and its V-shaped schedule](https://github.com/deepseek-ai/DualPipe#dualpipev).
[^embedding]: NVIDIA. Megatron Core 0.14.0, [`VocabParallelEmbedding.forward`](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.14.0/megatron/core/tensor_parallel/layers.py#L241-L274).
[^loss]: NVIDIA. Megatron Core 0.14.0, [vocab-parallel cross-entropy](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.14.0/megatron/core/tensor_parallel/cross_entropy.py#L113-L149).
