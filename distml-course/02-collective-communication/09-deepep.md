---
slug: collective-communication/deepep
title: "DeepEP"
author: "Yang Zhou and the UCCL community"
completed: "2026-12"
description: ""
part: 2
order: 4
---

## Introduction

Many frontier LLMs are Mixture-of-Experts (MoE) models in which a small on-GPU router decides which experts each token's activation should go to for FFN computation.
The weights of these experts account for the majority of each model's weights, e.g., ~98% for Kimi K3.
Because of the large size of the expert weights, we must place different experts on different GPUs, thus incurring expert communication.

Expert communication is a fun and challenging topic in LLM infra, both for training and for serving.
It is fun because it has an asymmetric and somewhat chaotic communication pattern, unlike regular collective communication in which each GPU sends and receives the same amount of data.
It is challenging because the destination ranks of each token depend on GPU computation in an online and unpredictable manner, each token is only a few KB in size (stressing the network's I/O operation rate), and expert load imbalance can easily destroy training and serving efficiency.

Until Feb 2025, the public did not have a good understanding of how to perform expert communication efficiently.
Then DeepSeek AI released its expert communication library called DeepEP (V1), which elegantly solves the expert communication problem with GPU-initiated networking via IBGDA.
DeepSeek continued upgrading DeepEP to V2 in Apr 2026, V2.5 in Sep 2026, and most recently V2.6 in Nov 2026.
DeepEP is becoming the de facto standard for expert communication in open-source training and serving frameworks and is arguably the most efficient way to perform it.
This chapter will dive into how DeepEP works in different scenarios and how it moves beyond just expert communication.

## DeepEP V1

With expert parallelism (EP), a single MoE layer basically involves two rounds of [AlltoAll](/distml/collective-communication/algorithms/#direct-alltoall), called dispatch and combine. What makes this AlltoAll special is that the router decides how much data each GPU sends to each peer at runtime. Strictly speaking, the exchanges in MoE dispatch and combine are AlltoAllv operations because different destinations can receive different numbers of tokens.

Let's use two servers, A and B, each with eight GPUs numbered 0 to 7. Suppose the router on GPU A0 selects three experts for a token with activation `x`. Experts `E₁` and `E₂` reside on GPU B1, and `E₃` resides on GPU B2.

* <u>Dispatch:</u> A0 sends `x` to the GPUs holding the three experts.
* <u>Combine:</u> A0 needs the weighted sum `s₁ + s₂ + s₃`, where `sᵢ = wᵢ × Eᵢ(x)` and `wᵢ` is the weight the router assigns to expert `Eᵢ`.

So how many times should A0 send `x` over RDMA? DeepEP V1 [^v1] gives two very different answers depending on the batch size.

### High-Throughput Mode

For training and inference prefilling, we often have thousands of tokens per GPU and can easily saturate the RDMA NIC. Since NVLink has much higher bandwidth than RDMA, we can save RDMA bandwidth by sending `x` just once to server B and replicating it over NVLink.

<figure>
<a href="/distml/02-collective-communication/images/09-ht.png" aria-label="Open the high-throughput routing diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/09-ht.png" width="3840" height="1410" loading="lazy" decoding="async" alt="A0 sends x to B0 over RDMA. B0 forwards x to B1 and B2 over NVLink, adds their partial sums, and sends one result back to A0." />
</a>

<figcaption>

B0 forwards the token during dispatch and reduces the results during combine.

</figcaption>
</figure>

DeepEP's high-throughput (HT) mode exploits data locality at both the server and GPU levels. A0 counts `x` once for server B, twice across the destination GPUs, and three times across the experts. This explains why `get_dispatch_layout` [^layout] returns three sets of token counts.

* <u>Dispatch:</u> A0 sends `x` to B0, the GPU with the same local GPU index [^dispatch] on server B. B0 forwards one copy each to B1 and B2. The two experts on B1 can share the same input buffer.
* <u>Expert computation:</u> B1 computes the two expert outputs, applies their routing weights, and adds them up locally. B2 computes `s₃`. Note that V1's HT `combine` [^weights] expects the caller to have already applied the weights.
* <u>Combine:</u> B1 and B2 send `s₁ + s₂` and `s₃`, respectively, to B0 over NVLink. B0 adds them up [^combine] and sends just one result back to A0 over RDMA. If the router also selects experts on other servers, A0 adds up the partial sums from those servers.

DeepEP also aggregates *different* tokens going to the same server into one RDMA write [^chunk]. Suppose A0 packs 16 tokens for B0 into one chunk. With 7,168 FP8 values per token, we issue one 112 KiB write instead of 16 separate 7 KiB writes, ignoring metadata and scales.

**Pipelining** RDMA and NVLink requires some flow control. A0 may fill up B0's RDMA buffer while B0 is still forwarding tokens to B1 and B2. Recall the [FIFO in NCCL](/distml/collective-communication/nccl/#kernel-proxy-interaction). DeepEP uses the same idea, except that GPU warps now manage both ends of the RDMA FIFO.

* <u>A0:</u> Sender warps pack tokens into consecutive slots. A coordinator warp posts the RDMA write and then an atomic add [^chunk] to advance the `tail` on B0.
* <u>B0:</u> Different warps forward tokens to different NVLink peers. B0 can start forwarding the first chunk while A0 is still packing the next one. B0 advances the `head` on A0 only as far as the slowest forwarder warp [^head] has progressed.

For example, suppose the warp forwarding to B1 has finished reading a chunk but the warp forwarding to B2 is still reading it. A0 cannot reuse those slots yet. Otherwise, B2 may receive the wrong tokens!

### Low-Latency Mode

During decoding, each sequence typically generates one token per step. With a small batch, waiting to form a chunk and forwarding it through B0 can take longer than sending a few more copies of `x` directly.
DeepEP's low-latency (LL) mode sends one copy per selected expert [^ll]. A0 issues two RDMA writes to B1 and one to B2, bypassing B0. Each expert reserves a separate buffer region for each source GPU, so A0 already knows where to write before B1 knows how many tokens it will receive.

<figure>
<a href="/distml/02-collective-communication/images/09-ll.png" aria-label="Open the low-latency receive layout at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/09-ll.png" width="3840" height="1290" loading="lazy" decoding="async" alt="A0 writes x into the first slot reserved for it at each of B1’s two experts and B2’s one expert. Each count signal is −2, encoding one received token." />
</a>

<figcaption>

Each expert reserves four slots for A0 in this example, even though A0 uses only one.

</figcaption>
</figure>

How does B1 know when all the tokens from A0 have arrived? DeepEP uses a small trick to distinguish “no tokens” from “still waiting.”

* <u>Sender:</u> After posting `n` token writes to an expert, A0 issues an RDMA atomic add of `−(n + 1)` [^count] to that expert's counter for A0. All counters start at zero. The writes and the atomic are ordered on the same QP.
* <u>Receiver:</u> B1 polls the counter [^receive]. A value of `0` means keep waiting, `−1` means A0 has no tokens for this expert, and `−2` means one token is ready. B1 then packs the received tokens from different GPUs together for each expert's GEMM.

During combine, the three experts return their outputs directly to A0. This time, `low_latency_combine` [^llcombine] on A0 applies the routing weights and sums the results. We save the forwarding hop in both directions at the cost of more RDMA traffic and larger receive buffers.

**Zero-SM:** V1 LL also allows us to overlap communication with computation without occupying SMs while the NIC transfers data. With `return_recv_hook=True` [^hook], the sending kernel posts the operations and exits. We can run attention for another microbatch and then call the returned hook to launch the receiving kernel. Both the sending and receiving kernels still use SMs.

## DeepEP V2

**NVSHMEM IBGDA → NCCL GIN**

DeepEP still lets the GPU decide where to send each token. What changed in V2 [^v2] is how the GPU issues the RDMA write. In V1, DeepEP's device code [^ibgda] gets a QP from NVSHMEM, prepares the WQEs, and rings the doorbell. In V2, DeepEP calls NCCL GIN's `put` [^gin] and leaves these operations to the GIN backend. Recall from the [NCCL chapter](/distml/collective-communication/nccl/#alternative-architecture-gin) that we can call GIN inside our own CUDA kernels. A0 can thus issue a `put` to B0 as soon as it figures out where `x` should go. There is no need to copy the routing decisions back to the CPU to schedule an NCCL AlltoAll.

**Unified HT and LL**

In V2, `ElasticBuffer` [^v2] provides the same `dispatch` and `combine` APIs for training, prefilling, and decoding. We can choose how to route the tokens independently of how to lay them out for the expert GEMMs.

* <u>Hybrid mode:</u> A0 sends one copy of `x` to B0 over RDMA. B0 forwards it to B1 and B2 over NVLink, as in V1 HT.
* <u>Direct mode:</u> With `allow_hybrid_mode=False` [^modes], A0 sends one copy to B1 and one to B2. The direct kernel [^direct] checks for duplicate destination GPUs. So even though B1 has two selected experts, A0 sends a total of **two** copies over RDMA, compared with three in V1 LL.

One feature we lose is V1 LL's zero-SM overlap [^v2]. The communication kernel now occupies SMs while it moves the tokens. This leaves fewer SMs for the computation we want to overlap with communication.

**Reducing SM usage**

Reducing SM usage is probably the biggest benefit of V2. DeepSeek reported that the SM count dropped from 24 to 4–6 [^v2] for a DeepSeek-V3-like training workload. To achieve this, DeepEP V2 chooses to do *less* message aggregation on the GPU.

Recall that in V1 HT, several warps fill a FIFO, and a coordinator checks how many consecutive tokens are ready before issuing a write. In V2's hybrid dispatch kernel [^hybrid], each sending warp manages its own channel. It reserves a slot on B0 for `x`, starts loading the next token with TMA, and issues a GIN `put` for `x`. It no longer needs to wait for other warps to fill a chunk.

The trade-off is that smaller writes require a higher message rate from the NIC. For example, to saturate a 400 Gb/s NIC with 7 KiB tokens, we need roughly `50 GB/s ÷ 7 KiB ≈ 7 million` writes per second, ignoring transport header overhead. If the NIC can sustain this rate (as ASIC-based NICs from NVIDIA and Broadcom can), why spend more GPU cycles aggregating 16 tokens into one write?

DeepEP can still batch the control operations. It passes `ncclGinOptFlagsAggregateRequests` [^hybrid] to GIN so that the GDAKI backend can batch doorbell updates [^doorbell]. It also periodically advances the `tail` [^tail] to tell B0 how many tokens it can forward. A final update covers the last few tokens.

One subtlety when using `ElasticBuffer.dispatch` is that `num_sms=0` [^api] asks DeepEP to estimate how many SMs to use. Assuming balanced routing, its bandwidth model [^sm] estimates how much traffic a token generates over RDMA and NVLink and how many SMs it takes to saturate the bottleneck link.

**GEMM-friendly token layout**

We want to send `x` to B1 only once, but both expert GEMMs on B1 need `x` as input. Suppose B1 receives two more tokens, `y` for `E₁` and `z` for `E₂`. A grouped GEMM needs `[x, y]` for `E₁` and `[x, z]` for `E₂`.

<figure>
<a href="/distml/02-collective-communication/images/09-layout.png" aria-label="Open the token layout diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/09-layout.png" width="3840" height="1085" loading="lazy" decoding="async" alt="On B1, x goes to E1 and E2, y to E1, and z to E2. Three received rows x, y, z become two expert groups x, y and x, z." />
</a>

<figcaption>

B1 receives three tokens and expands them into four input rows for the two GEMMs.

</figcaption>
</figure>

V2 lets us do this permutation while copying the received tokens out of the communication buffer. With `do_expand=True` [^expand], the copy kernel puts `x` into both experts' input regions. This saves a separate permutation kernel at the cost of storing an extra copy of `x` in GPU memory.

```python
recv_x, _, recv_weights, handle, _ = buffer.dispatch(
    activations,
    topk_idx=topk_idx,
    topk_weights=topk_weights,
    num_experts=num_experts,
    do_expand=True,
)
```

Here `buffer` is an `ElasticBuffer` configured for the batch size. The returned `handle` [^api] records where each token went so that `combine` can map the expert outputs back to the original tokens.

## DeepEP V2.5 and V2.6

V2.5 moved the expert communication APIs from `ElasticBuffer` to `EPBuffer` [^v25]. With `async_with_compute_stream=True` and `defer_epilogue=True` [^defer], `dispatch` returns an event and defers unpacking the received tokens until we call `event.current_stream_wait()`. I think the most useful feature, though, is dynamic expert replication.

**Dynamic expert replication**

Even if dispatch and combine take zero time, an overloaded expert can still stall all the GPUs. Let's focus on just two GPUs. Suppose B1 has 768 tokens to process, all for `E₁`, and B2 has 256, all for `E₃`. If both GPUs process tokens at the same rate, B2 spends two-thirds of the expert computation time waiting for B1.

We can move some of B1's computation to B2 by temporarily replicating `E₁` on B2. This is the idea behind MoonEP [^moon] and UltraEP [^ultra]. Since the router can select different experts for the next microbatch, we can decide which experts to replicate after seeing the current routing decisions.

<figure>
<a href="/distml/02-collective-communication/images/09-replication.png" aria-label="Open the expert replication diagram at full resolution">
  <img class="course-diagram" src="/distml/02-collective-communication/images/09-replication.png" width="3840" height="1125" loading="lazy" decoding="async" alt="B1 starts with 768 assignments for E1 and B2 with 256 for E3. A replica of E1 on B2 handles 256 assignments, leaving 512 on each GPU." />
</a>

<figcaption>

Replicating E₁ on B2 lets the two GPUs split the 1,024 assignments evenly.

</figcaption>
</figure>

DeepEP V2.5 added the weight and gradient transfers [^v25]. V2.6 added the planning step [^v26]. Let's walk through one training iteration with these three APIs [^balance].

* <u>Planning:</u> `lb_get_redundancy_mapping` counts the assignments across the EP group and plans replicas within each NVLink domain. In our example, we reserve a slot for `E₁` on B2 and remap 256 of its 768 assignments to that slot.
* <u>Forward:</u> `lb_prefetch_weights` copies `E₁`'s weights from B1 to B2 over NVLink. We dispatch with the remapped expert IDs. B2 processes 256 tokens for `E₁` and 256 for `E₃` while B1 processes the remaining 512 for `E₁`.
* <u>Backward:</u> B1 and B2 each compute part of `E₁`'s weight gradient. With the same mapping, `lb_reduce_grads` adds B2's FP32 gradient to B1's gradient so that we can update a single copy of the weights.

Note that moving an expert is not free and can be much more expensive than moving its tokens. Take Kimi K3 [^kimi] as an example. The gate, up, and down projections of one routed expert have `3 × 3,584 × 3,072 = 33,030,144` parameters in total.

* In the forward pass, B1 sends 63 MiB of BF16 weights (2 bytes per parameter) to B2.
* In the backward pass, B1 reads 126 MiB of FP32 gradients (4 bytes per parameter) from B2.

That's `63 + 126 = 189 MiB` of NVLink traffic per replica per training iteration, as much as sending 27,648 BF16 token activations of 3,584 elements each! Replication only pays off when the time saved by balancing the computation exceeds the extra communication time we cannot hide.

Finally, DeepEP has also moved beyond expert communication. V2.5 split out `PPBuffer` for pipeline parallelism, `EngramBuffer` for remote memory access, and `BucketBuffer` for batched collectives [^v25]. For example, V2.6's `ring_send_recv` [^v26] lets each GPU send a block of keys and values to its next neighbor while receiving another block from its previous neighbor in Ring Attention.

## UCCL-EP: Portable DeepEP

For a long time, DeepEP V1's inter-node kernels relied on NVIDIA GPUs and NVIDIA NICs because of their dependence on NVSHMEM IBGDA. In Dec 2025, we introduced UCCL-EP [^uccl] to remove this constraint by replacing NVSHMEM IBGDA in DeepEP with [proxy-based IBGDA](/distml/gpu-communication/ibgda/#proxy-based-ibgda). UCCL-EP supports NVIDIA and AMD GPUs, AWS EFA, and NICs from NVIDIA, Broadcom, and Intel [^intel].

UCCL-EP's key idea is as follows. As in DeepEP V1, the GPU still decides where to send each token. Instead of preparing NIC-specific WQEs, a GPU warp puts a command in a FIFO for a CPU proxy thread. The proxy posts the write, and the NIC transfers the token directly between GPU memories.

One interesting part of porting DeepEP to AWS EFA using our UCCL-EP approach is how to enforce [ordering](/distml/gpu-communication/rdma/#ordering-and-completion) in software. Recall that in V1 LL, A0 first writes `x` to B1 and then adds `−2` to the counter for `E₁`. On EFA, the count signal can arrive before `x`! If B1 sees `−2` too early, it may feed stale data to the expert GEMM.
To address this issue, UCCL-EP's receiving proxy [^ordering] enforces just the ordering each kernel needs.

* <u>LL:</u> The proxy counts completed writes from A0 to `E₁` using `write-with-imm` notifications. If the count signal arrives first, the proxy holds it until the corresponding write arrives. It need not wait for A0's write to `E₂`.
* <u>HT:</u> The proxy tracks sequence numbers for each FIFO channel. If the second chunk arrives before the first, the proxy holds back the `tail` update until the gap is filled. Other channels can still make progress.

To the best of our knowledge, UCCL-EP was the first to enable GPU-initiated token-level communication [^uccl] on non-NVIDIA NICs, including AWS EFA, and it has been deployed in production by a variety of AWS teams and customers.

## Remark

We salute DeepSeek AI for contributing such an amazing library for the challenging task of expert communication.
Beyond DeepEP, DeepSeek also released DeepGEMM [^deepgemm], which is widely adopted for grouped GEMM, and MegaMoE [^megamoe], which fuses grouped GEMM and EP communication within an NVLink domain.
Go DeepSeek!

<img class="block mx-auto" src="/distml/02-collective-communication/images/09-deepseek.svg" alt="DeepSeek" width="220" height="47" />

## References

[^v1]: DeepSeek AI. [DeepEP V1.2.1, normal and low-latency kernels](https://github.com/deepseek-ai/DeepEP/tree/v1.2.1) and the [February 2025 release](https://github.com/deepseek-ai/DeepEP/commit/ebfe47e46fa86a5b41be96c326a92f62ed6721da).
[^layout]: DeepSeek AI. DeepEP V1.2.1, [`Buffer.get_dispatch_layout`](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/deep_ep/buffer.py#L276-L302).
[^dispatch]: DeepSeek AI. DeepEP V1.2.1, [RDMA and NVLink ranks](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/internode.cu#L369-L401) and [forwarding from the RDMA buffer](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/internode.cu#L738-L823).
[^weights]: DeepSeek AI. DeepEP V1.2.1, [`Buffer.combine` reduction semantics](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/deep_ep/buffer.py#L387-L413).
[^combine]: DeepSeek AI. DeepEP V1.2.1, [reducing NVLink inputs before the return RDMA write](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/internode.cu#L1573-L1706).
[^chunk]: DeepSeek AI. DeepEP V1.2.1, [chunk formation, IBGDA writes, and tail updates](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/internode.cu#L648-L687).
[^head]: DeepSeek AI. DeepEP V1.2.1, [tracking the minimum head across forwarders](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/internode.cu#L842-L868).
[^ll]: DeepSeek AI. DeepEP V1.2.1, [slot allocation and per-expert writes](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/internode_ll.cu#L152-L174).
[^count]: DeepSeek AI. DeepEP V1.2.1, [sending the encoded token count](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/internode_ll.cu#L220-L235).
[^receive]: DeepSeek AI. DeepEP V1.2.1, [polling the count and packing received tokens](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/internode_ll.cu#L269-L326).
[^llcombine]: DeepSeek AI. DeepEP V1.2.1, [weighted reduction in low-latency combine](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/internode_ll.cu#L861-L902).
[^hook]: DeepSeek AI. DeepEP V1.2.1, [`return_recv_hook`](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/deep_ep/buffer.py#L558-L582) and [overlapping two microbatches](https://github.com/deepseek-ai/DeepEP/tree/v1.2.1#interfaces-and-examples).
[^v2]: DeepSeek AI. [DeepEP V2, April 2026](https://github.com/deepseek-ai/DeepEP/tree/b306af06afd412c88e51e71802951606e40b7358#news), features, limitations, and reported SM counts.
[^ibgda]: DeepSeek AI. DeepEP V1.2.1, [IBGDA write implementation](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/ibgda_device.cuh#L339-L390) and [posting requests](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/ibgda_device.cuh#L145-L170).
[^gin]: DeepSeek AI. DeepEP V2, [GIN data transfer wrapper](https://github.com/deepseek-ai/DeepEP/blob/b306af06afd412c88e51e71802951606e40b7358/deep_ep/include/deep_ep/common/handle.cuh#L166-L189).
[^modes]: DeepSeek AI. DeepEP V2, [`ElasticBuffer` configuration](https://github.com/deepseek-ai/DeepEP/blob/b306af06afd412c88e51e71802951606e40b7358/deep_ep/buffers/elastic.py#L104-L152).
[^direct]: DeepSeek AI. DeepEP V2, [per-rank deduplication and direct dispatch](https://github.com/deepseek-ai/DeepEP/blob/b306af06afd412c88e51e71802951606e40b7358/deep_ep/include/deep_ep/impls/dispatch.cuh#L330-L385).
[^hybrid]: DeepSeek AI. DeepEP V2, [per-warp channels](https://github.com/deepseek-ai/DeepEP/blob/b306af06afd412c88e51e71802951606e40b7358/deep_ep/include/deep_ep/impls/hybrid_dispatch.cuh#L54-L80) and [per-token staging and GIN writes](https://github.com/deepseek-ai/DeepEP/blob/b306af06afd412c88e51e71802951606e40b7358/deep_ep/include/deep_ep/impls/hybrid_dispatch.cuh#L383-L458).
[^doorbell]: NVIDIA. NCCL GDAKI, [mapping the aggregation flag to `SKIP_DB_RINGING`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/nccl_device/gin/gdaki/gin_gdaki.h#L44-L49).
[^tail]: DeepSeek AI. DeepEP V2, [periodic and final tail notifications](https://github.com/deepseek-ai/DeepEP/blob/b306af06afd412c88e51e71802951606e40b7358/deep_ep/include/deep_ep/impls/hybrid_dispatch.cuh#L332-L346).
[^api]: DeepSeek AI. DeepEP V2, [`ElasticBuffer.dispatch` arguments and return values](https://github.com/deepseek-ai/DeepEP/blob/b306af06afd412c88e51e71802951606e40b7358/deep_ep/buffers/elastic.py#L663-L726) and [`EPHandle` metadata](https://github.com/deepseek-ai/DeepEP/blob/b306af06afd412c88e51e71802951606e40b7358/deep_ep/buffers/elastic.py#L24-L56).
[^sm]: DeepSeek AI. DeepEP V2, [`get_theoretical_num_sms` and its balanced routing assumption](https://github.com/deepseek-ai/DeepEP/blob/b306af06afd412c88e51e71802951606e40b7358/deep_ep/buffers/elastic.py#L537-L642).
[^expand]: DeepSeek AI. DeepEP V2, [assigning expert-specific output rows in the dispatch epilogue](https://github.com/deepseek-ai/DeepEP/blob/b306af06afd412c88e51e71802951606e40b7358/deep_ep/include/deep_ep/impls/dispatch_copy_epilogue.cuh#L102-L138).
[^v25]: DeepSeek AI. [DeepEP V2.5 release](https://github.com/deepseek-ai/DeepEP/pull/763), September 2026.
[^defer]: DeepSeek AI. DeepEP, [deferred unpacking in `EPBuffer.dispatch`](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/buffers/ep.py#L594-L668).
[^moon]: Moonshot AI. [MoonEP](https://github.com/MoonshotAI/MoonEP) and *Kimi K3: Open Frontier Intelligence*, [§5.2.1, expert-parallel training](https://arxiv.org/pdf/2607.24653#page=19).
[^ultra]: Xinming Wei et al. [*UltraEP: Unleash MoE Training and Inference on Rack-Scale Nodes with Near-Optimal Load Balancing*](https://arxiv.org/abs/2606.04101).
[^v26]: DeepSeek AI. [DeepEP V2.6 release](https://github.com/deepseek-ai/DeepEP/pull/841), November 2026.
[^balance]: DeepSeek AI. DeepEP, [expert load balancing](https://github.com/deepseek-ai/DeepEP/tree/009ee50ae7f076c2e73a15318a4429a442971c5f#expert-load-balancing) and [mapping, weight prefetch, and gradient reduction](https://github.com/deepseek-ai/DeepEP/blob/009ee50ae7f076c2e73a15318a4429a442971c5f/deep_ep/buffers/ep.py#L891-L968).
[^kimi]: Kimi Team. *Kimi K3: Open Frontier Intelligence*, [Table 1, model dimensions](https://arxiv.org/pdf/2607.24653#page=11) and [§2.3, Stable LatentMoE](https://arxiv.org/pdf/2607.24653#page=6).
[^uccl]: UCCL. [*UCCL-EP: Portable Expert-Parallel Communication*](https://arxiv.org/pdf/2512.19849), §§1 and 3, and [supported platforms](https://github.com/uccl-project/uccl/tree/f5d3ffee1e37ec3c9c24e5345f767d5d38efaf9f/ep).
[^intel]: UCCL. [Intel RDMA NIC detection and build flags](https://github.com/uccl-project/uccl/blob/f5d3ffee1e37ec3c9c24e5345f767d5d38efaf9f/ep/setup.py#L295-L302).
[^ordering]: UCCL. *UCCL-EP: Portable Expert-Parallel Communication*, [receiver-side ordering for LL and HT](https://arxiv.org/pdf/2512.19849#page=8).
[^deepgemm]: DeepSeek AI. [DeepGEMM grouped GEMMs](https://github.com/deepseek-ai/DeepGEMM#grouped-gemms-contiguous-layout) and their use in [SGLang](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/moe/moe_runner/deep_gemm.py) and [vLLM](https://github.com/vllm-project/vllm/blob/main/vllm/utils/deep_gemm.py).
[^megamoe]: DeepSeek AI. [Mega MoE inference](https://github.com/deepseek-ai/DeepGEMM#mega-moe-inference) and [fused dispatch, grouped GEMM, and combine over NVLink](https://github.com/deepseek-ai/DeepGEMM/blob/main/tests/test_mega_moe_inference.py).
