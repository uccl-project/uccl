---
slug: ml-parallelism/sequence-context-parallelism
title: "Context Parallelism"
author: "Yang Zhou and the UCCL community"
completed: "2026-12"
description: ""
part: 3
order: 4
---

## Introduction

Suppose we have a single training sample with 128K tokens. With four GPUs, can we simply give each GPU 32K tokens and let it run the Transformer layers independently? Recall [Megatron SP](/distml/ml-parallelism/tensor-parallelism/#megatron-sp) in Chapter 12. We did give each GPU a subset of the tokens to run LayerNorm. However, right before the QKV projection, we ran an AllGather to get the whole sequence back! Each GPU still computed attention over all 128K tokens for its own heads.

With context parallelism (CP) [^cp], we partition the sequence across GPUs even for the QKV projection and the MLP. Intuitively, increasing tensor parallelism (TP) makes our weight shards narrower, while increasing CP gives each GPU fewer tokens to process with the same weights. However, the tricky part is attention. For example, how does the GPU holding the last 32K tokens access the first 96K tokens?

In this chapter, we'll follow eight tokens across four GPUs to see how AllGather, Ring Attention, and Ulysses handle this dependency. Even with two tokens per GPU, one GPU can have five times as many query-key pairs as another! We'll see how zigzag CP balances the work within one sequence and how Flexible Context Parallelism (FCP) handles sequences of different lengths.

## Attention and Data Dependencies

**Self-attention:** Let's reuse the four attention heads in [Chapter 12](/distml/ml-parallelism/tensor-parallelism/#tp-in-a-transformer-layer). We have one sequence of eight tokens (`S = 8`), each with eight features (`H = 8`). Each of the `N = 4` heads has `D = H / N = 2` features. For now, let's turn off TP so that each of our four GPUs has all the weights.

For one head, we compute `O = softmax(Q @ K.T / √D + mask) @ V`. Let's follow one row of this computation.

* <u>QKV projection:</u> GPUs a, b, c, and d get tokens 0–1, 2–3, 4–5, and 6–7, respectively. For one head, GPU c multiplies its `2 × 8` input by three `8 × 2` weight matrices to get its local queries, keys, and values. Each is a `2 × 2` matrix.
* <u>Attention scores:</u> Take query `q₅` on GPU c as an example. We compute its score for token `j` as `sⱼ = q₅ @ kⱼ.T / √D`. With causal attention [^attention], token 5 can attend to itself and all earlier tokens. We mask out the scores for tokens 6 and 7 by setting them to `−∞` before softmax.
* <u>Attention output:</u> Softmax converts the six remaining scores to weights that sum to one. We use them to compute a weighted sum of `v₀` through `v₅`, giving us two output features. We concatenate the four heads' outputs and apply the output projection locally.

<figure>
<a href="/distml/03-ml-parallelism/images/14-dependency.png" aria-label="Open the causal attention diagram at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/14-dependency.png" width="3840" height="1410" loading="lazy" decoding="async" alt="Rows are queries and columns are keys. Query 5 on GPU c uses the keys and values of tokens 0–3 on GPUs a and b and tokens 4–5 on GPU c. Tokens 6 and 7 are masked." />
</a>

<figcaption>

GPU c needs four remote KV pairs for query 5.

</figcaption>
</figure>

**Intra-sequence dependency:** GPU c needs the keys and values (KV) of tokens 0–3, but it doesn't need their attention outputs. During training and prefill, the inputs to this layer are already available for all eight tokens. So all four GPUs can compute their queries in parallel and start exchanging KV as soon as the projection finishes.

**Online softmax:** For each query, we compute `o = (Σⱼ exp(sⱼ − m) × vⱼ) / Σⱼ exp(sⱼ − m)`, summing over the unmasked tokens. Subtracting the maximum score `m` prevents overflow without changing the ratio.

With online softmax [^flash], we update the running maximum as each KV block arrives. If it increases from `m_old` to `m_new`, we multiply both the previous numerator and denominator by `exp(m_old − m_new)`. We then add the new block's contributions using `m_new` and divide only once at the end.

## AllGather Attention

**Attention across ranks:** The simplest way to satisfy the above dependency is to AllGather KV [^cp]. For each head, GPU c now has two queries and all eight KV pairs. It computes `Q @ K.T` with shapes `(2 × 2) @ (2 × 8)`. Note that we still need to tell the attention kernel that the two queries start at position 4. Otherwise, a causal mask starting at position 0 would let `q₅` attend to only two tokens!

**Backward:** The gradient of a query stays on its GPU, while the gradients of a key and a value can come from multiple GPUs.

* <u>Query gradient:</u> GPU c has the output gradient for token 5 and can compute `dq₅` once it has the KV pairs used in the forward pass. If we free the remote KV after the forward pass, we need to AllGather KV again.
* <u>Key and value gradients:</u> Every query uses `k₀` and `v₀`, so all four GPUs contribute to `dk₀` and `dv₀`. A ReduceScatter sums these contributions and returns the gradients for tokens 0 and 1 to GPU a, tokens 2 and 3 to GPU b, and so on.

<figure>
<a href="/distml/03-ml-parallelism/images/14-allgather.png" aria-label="Open the AllGather and ReduceScatter diagram at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/14-allgather.png" width="3840" height="1400" loading="lazy" decoding="async" alt="Each GPU gathers KV for all eight tokens. During the backward pass, the GPUs sum the partial gradients for each token and return the sums to its owner. Dashed boxes indicate zero contributions from masked pairs." />
</a>

<figcaption>

The numbers identify tokens. Dashed boxes indicate zero gradient contributions.

</figcaption>
</figure>

The projection weights are replicated across the CP group. As in [data parallelism](/distml/ml-parallelism/data-parallelism/), we also need to synchronize their gradients since each GPU uses the same weights on different tokens.

**Temporary memory:** AllGather still requires space for the entire sequence's KV on each GPU. For example, with 131,072 tokens, 32 KV heads, and `D = 128`, the gathered BF16 buffer alone takes `2 × 131,072 × 32 × 128 × 2 bytes = 2 GiB` per GPU. We just saw that online softmax only needs one KV block at a time. Can we start using the first block while receiving the second?

## Ring Attention

**Circulating KV:** Ring Attention [^ring] keeps the queries on their original GPUs and passes KV blocks around a ring. Let's connect our four GPUs in the order `a → b → c → d → a` and follow GPU c.

* <u>Local computation:</u> GPU c computes attention for `q₄` and `q₅` using its local KV for tokens 4 and 5. Meanwhile, it sends this KV block to GPU d and receives the block for tokens 2 and 3 from GPU b.
* <u>First hop:</u> GPU c uses the KV block for tokens 2 and 3 to update both outputs. It forwards this block to GPU d while receiving the block for tokens 0 and 1.
* <u>Second hop:</u> GPU c incorporates the KV pairs for tokens 0 and 1 and divides each query's accumulated numerator by its denominator to get the final outputs for `q₄` and `q₅`.
* <u>Third hop:</u> GPU c forwards the KV block for tokens 0 and 1 to GPU d and receives the block for tokens 6 and 7. GPU c skips the computation on this last block because the causal mask excludes both tokens for `q₄` and `q₅`.

<figure>
<a href="/distml/03-ml-parallelism/images/14-ring.png" aria-label="Open the Ring Attention diagram at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/14-ring.png" width="3840" height="1270" loading="lazy" decoding="async" alt="Each row keeps its queries fixed over four steps. GPU c sees KV blocks 4–5, 2–3, 0–1 and finally 6–7. The last block is masked for both queries." />
</a>

<figcaption>

Dashed blocks are fully masked. The arrows from GPU d back to GPU a are omitted.

</figcaption>
</figure>

**Backward:** We circulate KV again [^ring], this time together with their gradients. GPU c accumulates `dq₄` and `dq₅` locally. For each KV block, it adds its contributions to `dK` and `dV` before forwarding the block. By the time a block gets back to its owner, its gradients have been summed across the ring.

**Overlapping communication with computation:** A full ring sends the same number of KV bytes as a ring AllGather. The benefit is that we can reuse two receive buffers and overlap the next transfer with the current attention computation. For a block of `L` queries and `L` keys, doubling `L` quadruples the number of query-key pairs but only doubles the KV bytes. This is why it's usually easier to hide communication with large blocks.

## Ulysses Attention

**Partitioning attention heads:** In the above ring, each GPU eventually sees the KV for all eight tokens and all four heads. Recall that in ordinary multi-head attention, each head only needs its own KV. DeepSpeed-Ulysses [^ulysses] exploits this property with two AlltoAlls.

* <u>First AlltoAll:</u> GPU c has Q, K, and V for tokens 4 and 5 for all four heads. It sends head 0 to GPU a, head 1 to GPU b, and head 3 to GPU d. It keeps head 2 and receives head 2 for the other six tokens. Each of Q, K, and V goes from `2 × 4 × 2` to `8 × 1 × 2` on GPU c.
* <u>Local attention:</u> GPU c computes head 2 for the entire sequence. It can directly use a single-GPU causal attention kernel.
* <u>Second AlltoAll:</u> GPU c sends the outputs of head 2 back to the GPUs owning the corresponding tokens. It now has all four heads' outputs for tokens 4 and 5 and can run the output projection. During the backward pass, we reverse both AlltoAlls.

<figure>
<a href="/distml/03-ml-parallelism/images/14-ulysses.png" aria-label="Open the Ulysses diagram at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/14-ulysses.png" width="3840" height="1560" loading="lazy" decoding="async" alt="Before the first AlltoAll, GPU ownership varies by token. During attention, it varies by head. The second AlltoAll restores the original token layout." />
</a>

<figcaption>

Each letter identifies the GPU holding that token and head.

</figcaption>
</figure>

Note that the Ulysses paper calls this *sequence parallelism* [^ulysses], but Ulysses and Megatron SP exchange activations at different points. With Megatron SP, we AllGather the tokens *before* the QKV projection, and each GPU projects all the tokens for *its own* heads. With Ulysses, GPU c projects its own tokens for *all* heads and exchanges the activations *after* the projection.

**Memory and communication tradeoffs:** Let's count the bytes each GPU sends during the forward pass. With ordinary multi-head attention on `p` GPUs, the local shards of Q, K, V, and the attention output are all the same size. For one sequence, each shard takes `M = (S / p) × N × D × bytes per element` bytes. We exclude local copies.

* <u>AllGather and Ring Attention:</u> In a full ring, each GPU sends one K block and one V block in each of `p − 1` hops, or `2(p − 1)M` bytes.
* <u>Ulysses:</u> Each GPU sends `(p − 1) / p` of Q, K, and V in the first AlltoAll and the same fraction of the output in the second. In total, we send `4(p − 1)M / p` bytes.

For our four GPUs, we get the following comparison.

| Method | Sent per GPU | KV in memory | Main constraint |
| --- | ---: | --- | --- |
| AllGather | 6M | Entire sequence | Temporary memory |
| Ring Attention | 6M | Current and prefetched blocks | Hiding each hop |
| Ulysses | 3M | All tokens for local heads | Splitting heads evenly |

**Grouped-query attention (GQA):** Sharing KV across query heads [^gqa] can reverse the above comparison. Suppose we keep four GPUs and use 32 query heads sharing eight KV heads. If the local Q shard takes `M` bytes, each K or V shard takes only `M / 4` bytes. The ring sends `6M / 4 = 1.5M` bytes. Ulysses still needs to exchange Q and the output, so it sends `3/4 × (M + M/4 + M/4 + M) = 1.875M` bytes.

The number of KV heads also limits how far we can scale Ulysses. Without replicating KV, we can split those eight heads across at most eight GPUs. With multi-query attention (MQA), we have only one KV head, so we must replicate KV to run Ulysses across multiple GPUs.

**Combining Ulysses and Ring Attention:** Suppose we have two eight-GPU servers and eight KV heads. We can run Ulysses [^usp] over NVLink within each server. The two GPUs numbered 0 now hold the same KV head for different halves of the sequence. They form a two-GPU ring and exchange KV over RDMA, as do the other seven pairs. This way, we can use all 16 GPUs with only eight KV heads.

## Zigzag Load Balancing

**Equal numbers of queries can give very different workloads.** Look at the dashed boxes in the ring figure. GPU a only computes attention on its local block, while GPU d has to process every block. For each head, GPU a computes `1 + 2 = 3` valid query-key pairs and GPU d computes `7 + 8 = 15`. Both GPUs have exactly two tokens!

**Zigzag CP** [^zigzag] pairs an early chunk with a late chunk. We split the sequence into `2p` equal chunks and give GPU `i` chunks `i` and `2p − 1 − i`. With eight tokens and four GPUs, each chunk happens to contain one token.

<figure>
<a href="/distml/03-ml-parallelism/images/14-zigzag.png" aria-label="Open the zigzag load balancing diagram at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/14-zigzag.png" width="3840" height="1545" loading="lazy" decoding="async" alt="With contiguous token placement, GPUs a through d compute 3, 7, 11, and 15 valid pairs per head. With zigzag placement, they each compute nine." />
</a>

<figcaption>

Each square is one valid query-key pair, colored by the GPU computing it.

</figcaption>
</figure>

GPU a now gets tokens 0 and 7, GPU b gets 1 and 6, GPU c gets 2 and 5, and GPU d gets 3 and 4. Each GPU computes nine pairs per head. We keep the original token positions for positional encoding and causal masking. In particular, `q₇` can still attend to all eight tokens even though we moved it to GPU a.

Note that zigzag balances the number of valid pairs. The actual kernel time also depends on how many partially masked tiles we process. With pure Ulysses, each GPU already computes the whole triangle for its own heads.

## Flexible Context Parallelism

**Variable-length sequences:** We often pack sequences of very different lengths into the same training batch. In multimodal pre-training [^fcp], for example, a video can contribute tens of thousands more tokens than a short text sample.

Suppose GPU a gets one eight-token sequence A and GPU b gets four independent two-token sequences B, C, D, and E. We mask out attention across sequences.

* <u>GPU a:</u> Sequence A has `8 × 9 / 2 = 36` valid query-key pairs per head.
* <u>GPU b:</u> Each short sequence has only three pairs. Together they give us `4 × 3 = 12` pairs.

Why don't we apply zigzag to every sequence? With two GPUs, we would have to split even a two-token sequence into four chunks! In practice, over-sharding short sequences gives us small attention kernels and unnecessary communication.

**Block placement:** In our work on Flexible Context Parallelism (FCP) [^fcp], we fix the block size and let the number of blocks vary with sequence length. Let's use four tokens per block in this example.

* <u>Long sequences:</u> We split A into four two-token chunks and use zigzag to form two blocks. GPU a gets tokens 0, 1, 6, and 7, and GPU b gets tokens 2–5. Each block contributes 18 pairs.
* <u>Short sequences:</u> We pack B and C into one block on GPU a and D and E into another on GPU b. Each GPU gets six more pairs. The attention kernel respects the sequence boundaries, so B never attends to C.

<figure>
<a href="/distml/03-ml-parallelism/images/14-packing.png" aria-label="Open the FCP block placement diagram at full resolution">
  <img class="course-diagram" src="/distml/03-ml-parallelism/images/14-packing.png" width="3840" height="1270" loading="lazy" decoding="async" alt="GPU a takes the outer four tokens of A plus B and C. GPU b takes the middle four tokens of A plus D and E. Each GPU still holds eight tokens." />
</a>

<figcaption>

The two GPUs exchange KV only for sequence A.

</figcaption>
</figure>

Each GPU now computes 24 pairs per head. More generally, FCP treats block placement as a bin-packing problem [^placement]. It considers expensive blocks first and assigns each to a lightly loaded GPU with enough memory. In our example, a four-token block from A has three times as many valid query-key pairs as a four-token block containing B and C.

**Scheduling the communication:** Once we can put a block on any GPU, its KV may be needed by several GPUs at the same time. For example, suppose GPUs a and b both need a block from GPU c, and GPU a also needs a block from GPU d. If GPUs a and b both pull from GPU c first, they share its send bandwidth while GPU d sits idle.

FCP's communication planner [^planner] groups transfers into rounds. We can schedule `c → b` and `d → a` together, followed by `c → a`. Each GPU sends at most one block and receives at most one block per round. We overlap these transfers with attention on previously received blocks, just as we did in Ring Attention. Finally, we return the outputs to the original token owners so that the rest of the model can keep its existing layout.

## Performance Evaluation

**Worked example and experiments:** We [benchmark](https://github.com/uccl-project/uccl/blob/main/distml-course/03-ml-parallelism/code/14-bench.py) one attention forward pass on three GB300 GPUs connected via NVLink. We use PyTorch 2.13, BF16, `B = 1`, `N = 24`, and `D = 128`. To isolate the communication patterns from causal load imbalance, we let every query attend to every key. We start with local Q and KV, include packing and communication, and check the output against single-GPU attention.

We time 15 forward passes and record the slowest GPU's time for each pass. We divide `S` by the [median time](https://github.com/uccl-project/uccl/blob/main/distml-course/03-ml-parallelism/code/14-results.csv) in seconds and report throughput in millions of tokens per second. Peak memory is the largest increase in PyTorch's allocated memory on any GPU, including the output.

| Tokens | Method | Throughput<br>(million tokens/s) | Peak memory<br>(MiB) |
| ---: | --- | ---: | ---: |
| 3,072 | AllGather | 12.53 | 42 |
| | Ring Attention | 4.39 | 42 |
| | Ulysses | 6.65 | 36 |
| 12,288 | AllGather | 6.44 | 168 |
| | Ring Attention | 5.65 | 169 |
| | Ulysses | 6.05 | 144 |
| 49,152 | AllGather | 2.06 | 674 |
| | Ring Attention | 2.07 | 677 |
| | Ulysses | 2.02 | 576 |

* <u>Throughput:</u> At 3,072 tokens, AllGather followed by one attention kernel is the fastest. Our ring runs three attention kernels and two merges. At 49,152 tokens, all three implementations are within 3% of each other.
* <u>Memory:</u> Why didn't Ring Attention save memory here? At 49,152 tokens, each GPU has a 192 MiB KV block. AllGather allocates `3 × 192 = 576 MiB` for KV. Our ring uses two 192 MiB receive buffers and a 192 MiB FP32 output accumulator. These already add up to 576 MiB!

**Variable-length pre-training:** In the FCP paper [^eval], we used causal attention with the Llama 3 70B head configuration and 32K tokens per GPU. On 128 GPUs, adding block-level pipelining improved model FLOPs utilization (MFU) for the attention forward pass from 29% to 48%. Scheduling the block transfers to avoid contention further improved it to 62%. With all optimizations enabled, FCP reached 75%.

## Remark

It is truly amazing that the same online softmax trick works at two very different scales. Within a GPU, FlashAttention brings a tile of KV from HBM into shared memory. Across GPUs, Ring Attention brings a block of KV from a peer GPU over NVLink or RDMA. In both cases, we can start computing attention long before we have fetched the last key.

Beyond Ring Attention, AllGather and Ulysses make different trade-offs between speed and memory usage. AllGather replicates KV across GPUs, while Ulysses redistributes Q, K, and V by head.

## References

[^cp]: NVIDIA. Megatron Core, [Context Parallel Overview](https://docs.nvidia.com/megatron/parallelism-guide/context-parallel), Figure 1 and KV communication in forward and backward.
[^attention]: Ashish Vaswani et al. [*Attention Is All You Need*, §3.2](https://arxiv.org/pdf/1706.03762#page=4), scaled dot-product attention and masking.
[^flash]: Tri Dao. [*FlashAttention-2*, §§2.3 and 3.1](https://arxiv.org/pdf/2307.08691#page=3), online softmax and blockwise accumulation.
[^ring]: Hao Liu, Matei Zaharia, and Pieter Abbeel. [*Ring Attention with Blockwise Transformers for Near-Infinite Context*](https://arxiv.org/pdf/2310.01889#page=3), [forward and backward passes](https://arxiv.org/pdf/2310.01889#page=15).
[^ulysses]: Sam Ade Jacobs et al. [*DeepSpeed Ulysses*, §3.1](https://arxiv.org/pdf/2309.14509#page=4), sequence and head partitioning with AlltoAll.
[^gqa]: Joshua Ainslie et al. [*GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, Figure 2](https://arxiv.org/pdf/2305.13245#page=2).
[^usp]: Jiarui Fang and Shangchun Zhao. [*USP: A Unified Sequence Parallelism Approach for Long Context Generative AI*, §3](https://arxiv.org/pdf/2405.07719#page=3), combining Ulysses and Ring Attention.
[^zigzag]: Fang and Zhao. [*USP*, Figure 3 and Algorithm 2](https://arxiv.org/pdf/2405.07719#page=4), pairing early and late chunks.
[^fcp]: Yilong Zhao et al. *Unleashing Scalable Context Parallelism for Foundation Models Pre-Training via FCP*, [§2.1](https://arxiv.org/pdf/2605.08524#page=3) on multimodal sequence lengths, [Figure 4](https://arxiv.org/pdf/2605.08524#page=5) on zigzag packing, and [§4.1](https://arxiv.org/pdf/2605.08524#page=7) on block distribution.
[^placement]: Zhao et al. [*FCP*, Appendix A.1](https://arxiv.org/pdf/2605.08524#page=15), assigning blocks under a memory constraint.
[^planner]: Zhao et al. [*FCP*, §§4.2–4.3](https://arxiv.org/pdf/2605.08524#page=7), communication scheduling and reshuffling.
[^eval]: Zhao et al. [*FCP*, §6.1](https://arxiv.org/pdf/2605.08524#page=9) and [Table 2](https://arxiv.org/pdf/2605.08524#page=10), attention MFU on 128 GPU-X devices.
