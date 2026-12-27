---
slug: ml-parallelism/tensor-parallelism
title: "Tensor Parallelism"
author: "Yang Zhou and the UCCL community"
completed: "2026-12"
description: ""
part: 3
order: 2
---

## Introduction

What if a GEMM operation is too big to fit on a single GPU (especially considering the other model states during training)? Tensor parallelism (TP) aims to address this basic issue.
It shards one or both inputs to a GEMM across multiple GPUs to reduce per-GPU HBM consumption and runs collectives to gather the needed input shards or combine the partial results.
Because multiple GPUs work together on the same GEMM, TP can also make it run faster than it would on a single GPU.

This chapter will go over several commonly used concepts in TP, such as column and row parallelism, and how partitioned GEMMs interact with different collectives (ReduceScatter, AllGather, AllReduce, etc.).
We will also see how TP fits into an LLM layer during the forward and backward passes, how Megatron optimizes TP with sequence parallelism (SP), and how computation and communication trade off on real hardware over NVLink.

## Column and Row Parallelism

**Sharding a GEMM:** Recall that in [Chapter 11](/distml/ml-parallelism/data-parallelism/), FSDP AllGathers the weights of a layer before running the GEMM on each GPU. With TP, we can run the GEMM directly on the weight shards. Let's take the same linear layer `Y = X @ W` and have GPUs a and b work on the same token.

Suppose the token has two input features (`X = [1, 2]`), and we want to compute four output features. Our weight matrix `W` has two rows and four columns. For example, if its first column is `[1, 5]`, the first output feature is `1 × 1 + 2 × 5 = 11`. We can split the work in two ways.

* <u>Column parallelism:</u> We give GPU a the first two columns of `W` and GPU b the last two. GPU a computes the first two output features (`[11, 14]`), and GPU b computes the other two (`[17, 20]`). Each GPU finishes half of the dot products. If both GPUs need the full output, we AllGather the two shards along the feature dimension.
* <u>Row parallelism:</u> GPU a gets the first row of `W` and the first input feature (`1`). GPU b gets the second row and the second input feature (`2`). Now each GPU computes half of *each* dot product. For example, GPU a contributes `1` and GPU b contributes `10` to the first output feature. We AllReduce the two partial results with `SUM` to get all four output features on both GPUs.

<figure>
<a href="/distml/03-ml-parallelism/images/12-gemm.png" aria-label="Open the column-parallel and row-parallel GEMMs at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/12-gemm.png" width="3840" height="1700" loading="lazy" decoding="async" alt="Column parallelism concatenates [11, 14] and [17, 20]. Row parallelism adds [1, 2, 3, 4] and [10, 12, 14, 16] to produce the same four features." />
</a>

<figcaption>

Two ways to compute the same four dot products.

</figcaption>
</figure>

**Avoiding AllGather:** We can skip the AllGather in column parallelism if the next linear layer is row parallel. The output of the first layer, `[11, 14, 17, 20]`, is the input to the second. The second layer's weight matrix therefore has four rows, one per input feature. Let's call these rows `r₀` through `r₃`. GPU a already has `[11, 14]`, so we give it the first two rows to compute `11 × r₀ + 14 × r₁`. GPU b uses `[17, 20]` and the last two rows to compute `17 × r₂ + 20 × r₃`. We only need to AllReduce the two partial results to get the second layer's output `Y′`.

<figure>
<a href="/distml/03-ml-parallelism/images/12-avoid-allgather.png" aria-label="Open the two consecutive GEMMs at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/12-avoid-allgather.png" width="3840" height="960" loading="lazy" decoding="async" alt="GPU a feeds [11, 14] directly to rows 0 and 1 of the next weight matrix. GPU b feeds [17, 20] to rows 2 and 3. AllReduce sums their partial outputs on both GPUs." />
</a>

<figcaption>

Each GPU reuses its output shard as input.

</figcaption>
</figure>

## TP in a Transformer Layer

**MLP forward:** Megatron-LM [^megatron] pairs a column-parallel GEMM with a row-parallel GEMM. Let's apply this idea to a SwiGLU MLP [^pytorch]. The MLP first projects each token from 8 features to 12 with two weight matrices, `W_gate` and `W_up`. We compute `G = X @ W_gate`, `U = X @ W_up`, and `Z = SiLU(G) * U`, where `*` is element-wise multiplication. The down projection `Y = Z @ W_down` brings us back to 8 features.

* <u>Gate and up projections:</u> GPU a takes the first six columns of both weight matrices. Since we multiply each `SiLU(G)` value by the corresponding value in `U`, GPU a can compute `Z_a = SiLU(G_a) * U_a` locally. GPU b does the same for the last six columns.
* <u>Down projection:</u> GPU a takes the first six rows of `W_down` and computes `Y_a = Z_a @ W_down_a`. GPU b computes `Y_b` using the remaining rows. We only need one AllReduce to get `Y = Y_a + Y_b`. If the down projection has a bias, we add it after AllReduce to avoid counting it twice.

Each GPU now stores half of each weight matrix and half of `G`, `U`, and `Z`. We never need to materialize the full matrices on either GPU, even during the GEMMs.

<figure>
<a href="/distml/03-ml-parallelism/images/12-mlp-forward.png" aria-label="Open the forward pass of the two-GPU MLP">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/12-mlp-forward.png" width="3840" height="1040" loading="lazy" decoding="async" alt="Each GPU applies 8 × 6 gate and up weight shards to the S × 8 input. The 6 × 8 down projection maps the S × 6 intermediate to an S × 8 partial output. AllReduce sums the two outputs." />
</a>

<figcaption>

S is the sequence length.

</figcaption>
</figure>

**MLP backward:** The AllReduce now moves to the other end of the MLP. Both GPUs start with the same gradient `dY` from the next layer. Since `Y = Y_a + Y_b`, the gradient with respect to either partial result is already `dY`.

* <u>Down projection:</u> GPU a computes `dW_down_a = Z_a.T @ dY` and `dZ_a = dY @ W_down_a.T`. It has everything it needs to backpropagate through the element-wise operations and obtain `dG_a` and `dU_a`.
* <u>Gate and up projections:</u> GPU a computes its own weight gradients, e.g., `dW_gate_a = X.T @ dG_a`. However, `dX_a = dG_a @ W_gate_a.T + dU_a @ W_up_a.T` only accounts for six of the twelve intermediate features. We AllReduce `dX_a` and `dX_b` to get `dX` for the previous layer.

<figure>
<a href="/distml/03-ml-parallelism/images/12-mlp-backward.png" aria-label="Open the backward pass of the two-GPU MLP">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/12-mlp-backward.png" width="3840" height="1040" loading="lazy" decoding="async" alt="Each GPU multiplies S × 8 dY by the 8 × 6 transposed down weight shard to get S × 6 dZ. The transposed gate and up shards are each 6 × 8. AllReduce sums the two S × 8 partial input gradients." />
</a>

<figcaption>

AllReduce sums the partial input gradients.

</figcaption>
</figure>

Note the difference from DDP. In Chapter 11, we averaged the gradients of the same weights over different training samples. Here, the two GPUs own different weights and process the same tokens. We sum their contributions to `dX` and keep each `dW` shard local to its owner in the TP group.

**Multi-head attention:** We can apply the same trick by assigning whole attention heads to GPUs. Let's keep the hidden dimension `H = 8` and use `N = 4` heads. Each head has `D = H / N = 2` features. GPU a handles heads 0 and 1, and GPU b handles heads 2 and 3.

* <u>QKV projection:</u> For a batch of one sequence (`B = 1`), both GPUs start with the same `S × 8` input `X`. We shard the packed query, key, and value (Q, K, V) weight matrix by column. Each GPU needs `3 × 2 heads × 2 features = 12` columns, so its weight shard is `8 × 12`.
* <u>Local attention:</u> For each of its two heads, GPU a has `S × 2` matrices for Q, K, and V. It can compute `Q @ K.T`, scale and mask the scores, apply softmax, and multiply the result by V locally. GPU a then concatenates the two `S × 2` outputs of heads 0 and 1 into an `S × 4` matrix.
* <u>Output projection:</u> We give GPU a the first four rows of the `8 × 8` output weight matrix and GPU b the last four rows. Each GPU multiplies its `S × 4` matrix by its `4 × 8` weight shard. We AllReduce the two `S × 8` partial outputs to get `Y = Y_a + Y_b` on both GPUs.

<figure>
<a href="/distml/03-ml-parallelism/images/12-attention.png" aria-label="Open the four-head attention diagram at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/12-attention.png" width="3840" height="1180" loading="lazy" decoding="async" alt="GPU a computes heads 0 and 1, and GPU b computes heads 2 and 3. Each GPU projects its two local heads from S × 4 to S × 8. AllReduce sums the projected outputs and returns the result to both GPUs." />
</a>

<figcaption>

AllReduce follows the output projection.

</figcaption>
</figure>

**Grouped-query attention:** Several query heads can share one KV head. If we have eight query heads, two KV heads, and four GPUs, each GPU gets two query heads, but we can't give each GPU a distinct KV head. vLLM [^vllm], for example, replicates each KV head on the two GPUs that use it.

**Collective count:** Suppose we pack the query, key, and value projections into one GEMM and the gate and up projections into another. Each dense Transformer layer then runs two AllReduces in the forward pass, one for the attention output and one for the MLP output. We run two more in the backward pass for their input gradients.

## Megatron SP

**Replicated activations:** After the MLP AllReduce, GPU a and GPU b have exactly the same `Y`. Both GPUs now add the same residual and run the same normalization on every token. For 2,048 tokens with 4,096 BF16 features each, we keep `2,048 × 4,096 × 2 = 16 MiB` per GPU just for `Y`. Since LayerNorm only needs the features of one token at a time, why keep all the tokens on both GPUs?

**Sharding along the sequence dimension:** Megatron SP (sequence parallelism) [^sp] lets the two GPUs work on different tokens between attention and the MLP. Let's follow four tokens through both.

* <u>Attention:</u> We AllGather the four tokens so that GPU a can compute heads 0 and 1 and GPU b can compute heads 2 and 3. After the output projection, we ReduceScatter the partial outputs. GPU a keeps tokens 0 and 1, and GPU b keeps tokens 2 and 3.
* <u>MLP input:</u> Each GPU adds the residual and runs LayerNorm on its two tokens. We then AllGather the normalized rows of `X` because both GPUs need to apply their own MLP weight shards to *all four* tokens.
* <u>Local GEMMs:</u> Each GPU runs its part of the MLP as before. Let's look at just the first output feature of the four tokens. Suppose GPU a gets `[1, 2, 3, 4]` and GPU b gets `[10, 20, 30, 40]`.
* <u>ReduceScatter:</u> We reduce across GPUs and scatter along the sequence dimension. For token 0, we add `1 + 10`. For token 1, we add `2 + 20`. GPU a keeps `[11, 22]` and GPU b keeps `[33, 44]`. We do the same for every feature. Each GPU now has complete rows for its own tokens and can add its local residual.

<figure>
<a href="/distml/03-ml-parallelism/images/12-sequence-parallelism.png" aria-label="Open the sequence-parallel attention and MLP diagram at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/12-sequence-parallelism.png" width="3840" height="1400" loading="lazy" decoding="async" alt="AllGather precedes both attention and the MLP, and ReduceScatter follows each. Between them, each GPU adds the residual and runs LayerNorm on two tokens. The MLP example shows GPU a keeping 11 and 22 and GPU b keeping 33 and 44." />
</a>

<figcaption>

Each GPU keeps two tokens after ReduceScatter.

</figcaption>
</figure>

**Communication overhead:** Recall that a [ring AllReduce](/distml/collective-communication/algorithms/#ring) consists of a ReduceScatter followed by an AllGather. With SP, we postpone the AllGather until after the residual addition and LayerNorm, just before the next column-parallel GEMM. In our 16 MiB example, each GPU sends 8 MiB in ReduceScatter and 8 MiB in AllGather, just as before. In between, each GPU only needs to keep 8 MiB of `Y`.

**Backward:** Each AllGather in the forward pass becomes a ReduceScatter in the backward pass, and vice versa. Let's follow the gradient of token 0 through the MLP.

* <u>AllGather:</u> Both GPUs contributed to token 0's output, but only GPU a kept it after ReduceScatter. Both GPUs need the same `dy₀` to backpropagate through their down projection shards. We therefore AllGather `dY` so each GPU gets the output gradients of all four tokens.
* <u>ReduceScatter:</u> After backpropagating through the gate and up projections, GPUs a and b have partial input gradients `a₀` and `b₀` for token 0. ReduceScatter adds the two GPUs' contributions for each token, e.g., `dx₀ = a₀ + b₀`. GPU a keeps `dx₀` and `dx₁`, and GPU b keeps `dx₂` and `dx₃`.

<figure>
<a href="/distml/03-ml-parallelism/images/12-sequence-parallelism-backward.png" aria-label="Open the sequence-parallel backward pass at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/12-sequence-parallelism-backward.png" width="3840" height="1400" loading="lazy" decoding="async" alt="AllGather gives both GPUs all four output gradients. MLP backward computes each GPU's contribution to each input gradient. ReduceScatter sums the contributions for each token and returns the gradients for tokens 0 and 1 to GPU a and those for tokens 2 and 3 to GPU b." />
</a>

<figcaption>

Each GPU keeps two rows of dX.

</figcaption>
</figure>

Each GPU now backpropagates through LayerNorm and the residual addition for its two tokens before the backward pass through attention. Since the GPUs use the same LayerNorm weights on different tokens, we also need to sum the weight gradients [^norm] across the TP group.

**Megatron SP vs. context parallelism:** These two are easy to confuse because both split the sequence across GPUs. With Megatron SP, each GPU still sees the entire sequence inside attention for its local heads. With [context parallelism](/distml/ml-parallelism/sequence-context-parallelism/) [^cp], each GPU only handles a subset of the queries and needs to access remote K and V to attend to tokens on other GPUs.

## Performance Evaluation

**Computation vs. communication:** Doubling the TP degree halves the GEMM work per GPU, but each GPU still contributes to every output feature of a row-parallel GEMM. Let's use the above 16 MiB tensor and count the bytes sent by each GPU in one ring AllReduce over [NVLink](/distml/gpu-communication/nvlink/).

* <u>Computation:</u> For a single sequence, the down projection multiplies an `S × K` input by a `K × H` weight matrix, where `K` is the intermediate dimension. This takes roughly `2 × S × K × H` floating-point operations. With `p` GPUs, each GPU handles `K / p` input features and does `2 × S × K × H / p` operations.
* <u>Communication:</u> Each GPU sends `(p − 1) / p` of the tensor during ReduceScatter and the same amount during AllGather. Going from four to eight GPUs, we actually increase the bytes sent per GPU from `2 × 3/4 × 16 = 24 MiB` to `2 × 7/8 × 16 = 28 MiB`.

**Scaling TP:** The Megatron-LM team [^scaling] trained a 1.2B-parameter model with a fixed batch size of eight samples per iteration on V100 GPUs connected by NVSwitch. The table shows their measured training speedup and the parallel efficiency we get by dividing the speedup by the number of GPUs.

| TP degree | Speedup | Efficiency |
| ---: | ---: | ---: |
| 1 | 1.00× | 100% |
| 2 | 1.64× | 82% |
| 4 | 2.34× | 58.5% |
| 8 | 2.98× | 37.25% |

Doubling the number of GPUs from four to eight only improves throughput by about 27% (`2.98 / 2.34 ≈ 1.27`). If the model already fits on four GPUs, we may want to use the other four for a second DP replica to process more samples in parallel.

**Overlapping communication with GEMM:** Recall the four tokens in our SP example. GPU a can start computing the gate and up projections of tokens 0 and 1 while fetching tokens 2 and 3 from GPU b. To overlap the down projection with ReduceScatter, GPU a can first compute its partial results for tokens 2 and 3. It can then send them to GPU b while computing its partial results for tokens 0 and 1.

The TorchTitan team [^async-tp] evaluated this optimization for Llama 3 70B on 64 H100 GPUs, with eight GPUs connected via NVSwitch on each host. They used BF16, full activation checkpointing, and `torch.compile` for both the baseline and asynchronous TP. They reported speedups of up to 20% for the forward pass and up to 8% for end-to-end training.

## Remark

TP is a critical building block for both LLM training and serving. It is therefore supported by various kernel libraries such as NVIDIA CUTLASS [^cutlass], Tri Dao's Quack [^quack], and mKernel [^mkernel].
In the [kernel fusion part](/distml/kernel-fusion/tile-level-overlapping/) of this course, we will revisit the implementation of TP and learn when we can fully hide the communication overhead with tile-level overlapping in fused kernels like those in mKernel.

## References

[^megatron]: Mohammad Shoeybi et al. *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*. Figure 3, partitioning the MLP and attention layers. <https://arxiv.org/pdf/1909.08053#page=4>
[^pytorch]: PyTorch Tutorials. *Large Scale Transformer Model Training with Tensor Parallel (TP)*. Sharding the three projections of a Llama MLP. <https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html>
[^vllm]: vLLM. `QKVParallelLinear` and KV head replication. <https://docs.vllm.ai/en/v0.32.0/api/vllm/model_executor/layers/linear/#vllm.model_executor.layers.linear.QKVParallelLinear>
[^sp]: Vijay Korthikanti et al. *Reducing Activation Recomputation in Large Transformer Models*. Section 4.2.2 and Figures 5–6. <https://arxiv.org/pdf/2205.05198#page=7>
[^norm]: NVIDIA Megatron Core. Synchronizing gradients of replicated parameters in `finalize_model_grads.py`. <https://github.com/NVIDIA/Megatron-LM/blob/3ee1c1cdf3fb2af8685c5bcf9cc9b2f93671455b/megatron/core/distributed/finalize_model_grads.py#L579-L635>
[^cp]: NVIDIA Megatron Core. *Context Parallel Overview*. <https://docs.nvidia.com/megatron/parallelism-guide/context-parallel>
[^scaling]: Mohammad Shoeybi et al. *Megatron-LM*. Section 5 and Appendix D.2, Table 8, strong scaling at a fixed batch size. <https://arxiv.org/pdf/1909.08053#page=15>
[^async-tp]: Yifu Wang et al. *Introducing Async Tensor Parallelism in PyTorch*. PyTorch Forums, Figures 7–8 and hardware details in footnote 6. <https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487>
[^cutlass]: NVIDIA CUTLASS. Blackwell distributed GEMM, Example 82. <https://github.com/NVIDIA/cutlass/blob/12e371ab1dbb8eed2f7878b212a2c347c63cc9cc/examples/82_blackwell_distributed_gemm/README.md#L1-L10>
[^quack]: Dao AI Lab. Quack's overlapped AllGather and GEMM in `all_gather_gemm.py`. <https://github.com/Dao-AILab/quack/blob/41b9b43444dc568991a4ca0542eb769d12ac100b/quack/distributed/all_gather_gemm.py#L1-L32>
[^mkernel]: UCCL. mKernel's fused AllGather + GEMM and GEMM + ReduceScatter kernels. <https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/README.md#L38-L43>
