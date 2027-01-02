---
slug: accelerator-interconnect/tpu
title: "TPU"
author: "Yang Zhou and the UCCL community"
completed: "2027-01"
description: ""
part: 5
order: 1
---

## Introduction

In [Chapter 1](/distml/gpu-communication/nvlink/), we saw how NVIDIA connects 72 GPUs in a GB300 NVL72 rack [^nvl] via NVSwitch at 1.8 TB/s. In contrast, Google connects up to 9,216 Tensor Processing Units (TPUs) in an Ironwood Pod [^ironwood] via its Inter-Chip Interconnect (ICI) at 1.2 TB/s. That's 128 times as many chips in one scale-up domain!

Does that mean a TPU can talk to any of the other 9,215 TPUs at 1.2 TB/s? No. NVSwitch lets a GPU use all its NVLink bandwidth to talk to a single peer. An Ironwood chip [^ironwood] connects directly to six neighbors, one per ICI link. To reach **1.2 TB/s**, it has to send and receive at 100 GB/s simultaneously on **all six links**. That's `6 × 100 = 600 GB/s` in each direction. To reach most other TPUs, it has to go through intermediate chips.

In this chapter, we'll see how Google connects thousands of TPUs and runs collectives across them. We'll then see how TPU Sync moves the KV cache from prefill to decode, how to overlap AllGather with GEMM inside a TPU kernel and how PaLM and Gemini train across multiple ICI domains.

## Evolution of TPUs

**Google's first TPU didn't have ICI.** TPU v1 [^v1] was a PCIe inference accelerator with 8 GB of DDR3 memory, 34 GB/s of memory bandwidth and a peak throughput of 92 INT8 TOPS. Starting with v2, Google designed the chips and the network together for distributed training.

| **TPU** | **Peak TFLOP/s** | **HBM** | **HBM GB/s** | **ICI GB/s** | **DCN Gb/s** | **Topology** | **Chips per Pod** |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| v2 [^history] | 46 | 16 GiB | 700 | 496 | — | 2D torus | 256 |
| v3 [^history] | 123 | 32 GiB | 900 | 560 | — | 2D torus | 1,024 |
| v4 [^v4] | 275 | 32 GiB | 1,200 | 600 | TCP @ 12.5 or 25 | 3D torus | 4,096 |
| v5e [^v5e] | 197 | 16 GiB | 819 | 400 | TCP @ 25 | 2D torus | 256 |
| v5p [^history] | 459 | 96 GiB | 2,765 | 1,200 | TCP @ 50 | 3D torus | 8,960 |
| v6e (Trillium) [^v6e] | 918 | 32 GiB | 1,638 | 800 | TCP @ 100 | 2D torus | 256 |
| 7x (Ironwood) [^ironwood] | 2,307 | 192 GiB | 7,380 | 1,200 | TCP @ 100 | 3D torus | 9,216 |
| 8t [^eight] | 12,600 (FP4) | 216 GB | 6,528 | 2,400 | RDMA @ 400 | 3D torus | 9,600 |
| 8i [^eight] | 10,100 (FP4) | 288 GB | 8,601 | — | — | Boardfly | 1,024 active |

Compute, memory and bandwidth figures are per chip. Peak compute uses BF16 for v2 through 7x and FP4 for 8t and 8i. A dash means we couldn't verify a comparable figure.

**ICI bandwidth counts both directions across all links on a chip.** For v2 through v4, we use Google's per-link rates [^history]. For example, v4 has six links at 50 GB/s in each direction, giving us `6 × 50 × 2 = 600 GB/s`. Google reports twice Ironwood's bandwidth for 8t [^eight] and gives no comparable figure for 8i.

**Data center network (DCN) bandwidth** is each chip's share of the host's network bandwidth. The table pairs an example transport with the per-chip line rate [^dcn] in Gb/s. Actual throughput depends on the workload.

* <u>TCP.</u> For v4 through 7x, we show the host-staged TCP path [^tcp]. For v4, the Multislice guide [^multi] assumes four chips sharing 50 Gb/s, or 12.5 Gb/s each. Google's scaling example [^v4dcn] uses 25 Gb/s per chip.
* <u>RDMA.</u> TPU 8t supports TPUDirect RDMA [^eight]. Google reports up to 4× Ironwood's raw DCN bandwidth, giving us an estimated peak of `4 × 100 = 400 Gb/s` per chip.

**Compute can grow much faster than ICI bandwidth.** From v5p to 7x, peak BF16 throughput went up by `2,307 / 459 ≈ 5×`. Both chips have six ICI links with the same aggregate bidirectional bandwidth of 1,200 GB/s [^ironwood]. If our GEMM gets 5× faster but we still AllGather the same number of bytes, we have much less time to hide communication.

**Training and serving also favor different topologies.** TPU 8t keeps the 3D torus for large training jobs. TPU 8i shortens the path between chips for latency-sensitive inference. Google also paired 8t silicon with the 8i network in TPU 8tx [^variants] and put two 8i chips in one package in TPU 8i Max. For TPU v9, one question to watch is how much bandwidth each chip can sustain to a *single* peer. As of January 2027, we don't have public ICI specifications for v9.

## Inside a TPU Chip

**Two devices in JAX can sit on the same chip.** Take a VM with four Ironwood chips [^ironwood]. If we call `jax.devices()`, we'll see eight devices! Each chip consists of two *chiplets*, each with one TensorCore, two SparseCores and its own 96 GiB of high-bandwidth memory (HBM). The two chiplets communicate over a die-to-die (D2D) link with 6× the bandwidth of a single ICI link.

<figure>
<a href="/distml/05-accelerator-interconnect/images/21-chip.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/21-chip.png" width="3840" height="1600" loading="lazy" decoding="async" alt="Two Ironwood chiplets communicate over a die-to-die link. Each has a TensorCore with 64 MiB of VMEM, two SparseCores and 96 GiB of HBM. The chip connects to six ICI neighbors." />
</a>

<figcaption>

One Ironwood chip. JAX exposes each chiplet as a separate device.

</figcaption>
</figure>

**We can compute on a tile and forward it at the same time.** Take an AllGather + GEMM with one rank per chip in a ring `0 → 1 → 2 → 3 → 0`. Let's follow a `128 × 4096` BF16 activation tile (`1 MiB`) from TPU 3 to TPU 0.

* <u>Receive.</u> TPU 3 issues a remote DMA [^pallas] to write the tile over ICI into a slot in TPU 0's HBM. TPU 0 waits on a DMA semaphore before reading the slot.
* <u>Compute.</u> A local DMA loads the tile into the TensorCore's vector memory (VMEM) [^offload], a 64 MiB scratchpad. The two matrix multiply units (MXUs) [^core] multiply the tile by TPU 0's local weights. The vector processing unit (VPU) can then apply an activation function.
* <u>Forward.</u> TPU 0 issues a remote DMA from the same HBM slot to TPU 1. Both the local and outgoing DMAs [^pallas] only read the slot, so they can run in parallel.

**We can also offload collectives.** On Ironwood, the SparseCores [^offload] can drive AllGather and ReduceScatter over ICI while the TensorCores compute. TPU 8i has a dedicated Collectives Acceleration Engine (CAE) [^eight] for reductions and synchronization during decoding.

**Communication and computation still share HBM bandwidth.** In our example, TPU 0 writes the tile to HBM once and reads it twice, once for the GEMM and once for the outgoing DMA. That's 3 MiB of HBM traffic for a 1 MiB tile, even before we load the weights.

## Inter-Chip Interconnect

**What if only TPU 1 needs the tile from TPU 3?** Google's **interconnect architecture** includes a router [^history] on each chip. TPU 3 can issue a single remote DMA to TPU 1. Even if the route goes through TPU 0, its router can forward the traffic without writing the tile to TPU 0's HBM or running a kernel there.

<figure>
<a href="/distml/05-accelerator-interconnect/images/21-neighbors.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/21-neighbors.png" width="3840" height="1100" loading="lazy" decoding="async" alt="GPUs connect through NVSwitch. A TPU in a 2D torus has two neighbors along each of x and y. A 3D torus adds two along z." />
</a>

<figcaption>

NVSwitch connects the GPUs. The ICI diagrams show one TPU and its immediate neighbors.

</figcaption>
</figure>

To see how **topology and scaling** are related, take a grid of `16 × 16` chips. Connect the two ends of every row and column, and we have a *2D torus*. Adding a third axis with its own wraparound links gives us a *3D torus*. We call the chips allocated to a job within one ICI domain a *slice*. On v5e [^v5e], an `8 × 16` slice wraps around only along the 16-chip axis. A `4 × 4` slice has no wraparound links at all.

* <u>Link bandwidth.</u> Each TPU7x link [^ironwood] can send 100 GB/s and receive 100 GB/s simultaneously. To send at 600 GB/s, a chip has to use all six outgoing links.
* <u>Bisection bandwidth.</u> Cut a `4 × 4 × 8` torus in half along its longest axis. The cut crosses `4 × 4` links in the middle and another `4 × 4` wraparound links. At 100 GB/s per direction, the 64 chips on one side can send at most `32 × 100 = 3,200 GB/s` across this cut. That's only 50 GB/s per chip if they share it equally.

**Optical circuit switches (OCSs) let Google change the topology.** For v4, v5p and 7x, Google builds a `4 × 4 × 4` *cube* [^arch] out of 64 chips connected by copper links. At the faces of the cube, optical links go to OCSs. An OCS pairs optical ports to form circuits. It can connect a face back to the opposite face of the same cube or connect it to another cube.

<figure>
<a href="/distml/05-accelerator-interconnect/images/21-cubes.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/21-cubes.png" width="3840" height="1275" loading="lazy" decoding="async" alt="In two separate cubes, optical circuits close each four-chip row into its own ring. Reconnecting the ends creates one eight-chip ring spanning both cubes." />
</a>

<figcaption>

One row of chips along the long axis. Only the optical circuits [^arch] change.

</figcaption>
</figure>

**Twisting the torus shortens some of the longest paths.** Let's draw a `4 × 2` example [^v4] and show just the wraparound links along the short axis. In the regular torus, wrapping around from `(0,1)` takes us back to `(0,0)`. In the twisted torus, the same link takes us to `(2,0)`, halfway across the long axis. We've turned a three-hop path into a single hop without adding a link.

<figure>
<a href="/distml/05-accelerator-interconnect/images/21-twist.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/21-twist.png" width="3840" height="1190" loading="lazy" decoding="async" alt="The first row repeats at the bottom to show the wraparound. The regular torus returns to the same column. The twisted torus shifts the destination by two columns." />
</a>

<figcaption>

The bottom row repeats the top row. Adapted from the TPU v4 paper [^v4], Fig. 5.

</figcaption>
</figure>

**Boardfly reduces the number of hops for AlltoAll.** During MoE decoding, each token may need only a few KB sent to an expert on the other side of the Pod. On an `8 × 8 × 16` torus, the farthest chip is `4 + 4 + 8 = 16` hops away. TPU 8i's Boardfly [^eight] brings that down to at most seven hops for 1,024 active chips.

<figure>
<a href="/distml/05-accelerator-interconnect/images/21-boardfly.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/21-boardfly.png" width="3840" height="1150" loading="lazy" decoding="async" alt="Four chips form a fully connected board. Eight boards form a fully connected group. Optical circuits connect the 36 groups in a pod." />
</a>

<figcaption>

Boardfly [^eight] connects chips on a board, boards in a group and groups in a Pod.

</figcaption>
</figure>

Each board fully connects four chips. Eight boards form a fully connected group over copper. Optical circuits then connect 36 groups. Even when two groups have a direct link, a token may need several hops within each group to get to and from that link.

## Scaling Beyond ICI

**Crossing a host boundary doesn't necessarily mean leaving ICI.** On TPU7x [^ironwood], a host can have four chips, a cube has 16 such hosts, and a full Pod has 144 cubes. With Multislice [^multi], we connect multiple slices over the DCN.

**The bandwidth drops sharply at the slice boundary.** TPU7x [^ironwood] provides 100 **Gb/s** of DCN bandwidth per chip, i.e., 12.5 **GB/s**. Compare that with 100 GB/s in one direction on just one ICI link. To understand the latency gap, let's follow a tile from one slice to another.

<figure>
<a href="/distml/05-accelerator-interconnect/images/21-paths.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/21-paths.png" width="3840" height="990" loading="lazy" decoding="async" alt="On the host-staged path, data travels through both hosts’ DRAM between TPU memory and the NIC. With TPUDirect RDMA the NIC accesses TPU memory directly." />
</a>

<figcaption>

Multislice host staging [^multi] and TPUDirect RDMA on TPU 8t [^eight].

</figcaption>
</figure>

* <u>Host staging.</u> The sending TPU copies the tile to a pinned buffer in host DRAM. The host sends it over the DCN, and the receiving TPU copies it from the other host's DRAM into HBM. Megascale XLA [^tuning] premaps these buffers for DMA. Even if we avoid an extra CPU copy, the bytes still go through host memory.
* <u>TPUDirect RDMA.</u> Google introduced TPUDirect RDMA with TPU 8t [^eight]. As with [GPUDirect RDMA](/distml/gpu-communication/rdma/), the NIC can access device memory directly. Google uses its Virgo network [^eight] to connect over 134,000 TPU 8t chips across Pods.

**Does DCN mean TCP?** DCN is the network connecting the hosts. TCP is one transport we can run on it. For example, Megascale's debugging guide [^tcp] discusses TCP tuning for slow RPCs, and TPU Sync [^h2h] uses TCP streams for host-to-host transfers. Whether the NIC can directly access HBM is a separate question.

**How large a message do we need to reach line rate?** Suppose we send one message at a time. With a fixed startup cost `L`, message size `M` and sustained payload rate `R`, a transfer takes roughly `L + M / R`. To reach 90% of `R`, we need `M ≥ 9 × R × L`.

* <u>Startup latency.</u> Take a 200 Gb/s link (`25 GB/s`). Suppose a direct RDMA transfer takes 2 µs to start. We need 450 KB. If a host-staged TCP transfer takes 20 µs to start, we need 4.5 MB! These are illustrative latencies. Pipelining several smaller transfers can also keep the link busy.
* <u>Network congestion.</u> Even with plenty of data queued, TCP's congestion window [^window] limits the bytes in flight. At a 40 µs RTT, we need at least `25 GB/s × 40 µs = 1 MB` in flight. If loss cuts the window to 500 KB, that flow can sustain at most 12.5 GB/s until the window grows. One slow flow can now hold up the entire collective. RDMA can suffer from congestion too, as we saw in [Chapter 5](/distml/gpu-communication/congestion/).

## Collective Communication

Where do we find the **communication interfaces** we used in the [NCCL chapter](/distml/collective-communication/nccl/)? In JAX, we can call `jax.lax.all_gather` explicitly or specify how to shard the inputs and outputs and let the XLA compiler insert collectives for us. JAX accesses TPUs through `libtpu` [^runtime], which includes the XLA compiler, TPU runtime and driver.

**Mapping a ring to ICI matters even on four chips.** Take a `2 × 2` slice with chips 0 and 1 in the top row and 2 and 3 in the bottom row. In the ring `0 → 1 → 2 → 3 → 0`, both `1 → 2` and `3 → 0` cross the diagonal and take two hops. Change the ring to `0 → 1 → 3 → 2 → 0` and every transfer takes one hop. For each byte sent around the ring, the links carry a total of six bytes in the first case and four in the second.

**Megascale XLA (MXLA)** [^mxla] implements collectives across slices. Let's take an AllReduce of a 1 GB gradient buffer on each of eight chips, four per slice. How much data do we need to send over the DCN?

* <u>ReduceScatter over ICI.</u> Each slice adds up its four gradients and splits the sum into four 250 MB shards. Chip 0 owns `a₀` in slice a and `b₀` in slice b.
* <u>AllReduce over the DCN.</u> The two chips numbered 0 exchange their shards and both compute `s₀ = a₀ + b₀`. The other three pairs compute `s₁`, `s₂` and `s₃` in parallel. Each slice sends a total of 1 GB across the DCN. Exchanging the full sum from all four chips would cost 4 GB.
* <u>AllGather over ICI.</u> Each chip gathers the other three sums. If the optimizer only needs its own shard, as in [Chapter 11](/distml/ml-parallelism/data-parallelism/), we can skip this AllGather.

<figure>
<a href="/distml/05-accelerator-interconnect/images/21-multislice.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/21-multislice.png" width="3840" height="1255" loading="lazy" decoding="async" alt="Four pairs of chips exchange matching gradient shards across two slices. Each pair computes the sum of its two local shards." />
</a>

<figcaption>

One possible AllReduce schedule. Only matching shards cross the DCN.

</figcaption>
</figure>

**Pipelining a large transfer** lets the NIC start sending before the entire 250 MB shard reaches host memory. MXLA [^tuning] can split large DMA transfers and coalesce small ones. Its default DMA target is 8 MB. If we see a long gap between the first TPU DMA and the first network send in a trace, a smaller DMA target is worth trying.

**Ragged AlltoAll handles uneven token counts.** Recall [DeepEP](/distml/collective-communication/deepep/). Suppose TPU 0 has seven token assignments for experts on TPUs 1, 2 and 3, with four, one and two assignments, respectively. Padding every message to four would send 12 activation vectors.

* <u>Send.</u> Pack the vectors by destination. For TPUs 0 through 3, we pass input offsets `[0, 0, 4, 5]` and send sizes `[0, 4, 1, 2]` to `jax.lax.ragged_all_to_all` [^ragged]. The first size is zero because TPU 0 has no assignments for itself. TPU 2 gets just the vector at offset 4.
* <u>Receive.</u> The senders specify where to write in each destination's output buffer. For example, if TPU 2 reserves its first three entries for another sender, TPU 0 can write its vector at offset 3. TPU 2 supplies the receive counts and needs enough buffer space for all the arrivals.

This saves us from sending padding. It doesn't balance the expert GEMMs. The busiest expert can still slow down the whole MoE layer, as we saw in [Chapter 13](/distml/ml-parallelism/expert-hybrid-parallelism/).

## TPU Sync

**KV cache transfer is a little different from a collective.** Suppose we use one TPU slice for prefill and another for decode. The prefill worker produces the keys and values for every prompt token. The decode worker needs them to continue that request. The two workers may be running different programs and serving other requests at the same time.

**Moving the KV cache one block at a time** lets us overlap three transfers. On TPU7x, TPU Sync [^sync] uses the PJRT raw-buffer interface to copy blocks to pinned host memory while preserving the TPU's physical tile layout. With matching layouts, the receiving worker can copy the bytes straight into the destination cache.

<figure>
<a href="/distml/05-accelerator-interconnect/images/21-kv.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/21-kv.png" width="3840" height="910" loading="lazy" decoding="async" alt="When the first block moves to the decode TPU, the network transfers the second block and the prefill TPU copies the third block to host memory." />
</a>

<figcaption>

TPU Sync can pipeline the two PCIe copies with the network transfer. Times are illustrative.

</figcaption>
</figure>

**Host memory also gives us a place to cache prefixes.** If a user continues a long conversation, we may be able to reload KV blocks from host DRAM and avoid recomputing the prefix. TPU Sync [^sync] also supports experimental storage tiers and weight transfers from a trainer to inference workers for reinforcement learning.

## Fine-Grained Kernel Fusion

**Can we implement AllGather + GEMM on TPUs as we did in [Chapter 17](/distml/kernel-fusion/tile-level-overlapping/)?** Yes. JAX's Pallas [^pallas] lets us issue a remote DMA from inside a TPU kernel and compute on one tile while another tile arrives. Pallas uses the Mosaic compiler backend [^mosaic] on TPUs.

**AllGather + GEMM.** Take a BF16 input `A[8192, 4096]` and weight `B[4096, 8192]`. We split `A` by rows and `B` by columns across four chips. Number the chips clockwise so that `0 → 1 → 2 → 3 → 0` follows the physical links. Each TPU starts with 16 MiB of `A` and keeps its own weight shard throughout the GEMM.

<figure>
<a href="/distml/05-accelerator-interconnect/images/21-pipeline.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/21-pipeline.png" width="3840" height="1165" loading="lazy" decoding="async" alt="TPU 0 sends A0, A3 and A2 to TPU 1. It receives A3, A2 and A1 from TPU 3. Its MXU multiplies A0, A3, A2 and A1 by B0 using alternating slots." />
</a>

<figcaption>

TPU 0 forwards the first three shards to TPU 1 while multiplying them by `B₀`.

</figcaption>
</figure>

* <u>Step 1.</u> TPU 0 multiplies `A₀` from slot 0 by `B₀` and sends `A₀` to TPU 1. Meanwhile, TPU 3 writes `A₃` to slot 1 on TPU 0.
* <u>Step 2.</u> TPU 0 can now multiply `A₃` by `B₀` and forward `A₃` to TPU 1. TPU 3 can write `A₂` into slot 0 once TPU 0 has finished both reading and sending `A₀`.
* <u>Steps 3 and 4.</u> TPU 0 computes `A₂ @ B₀` and then `A₁ @ B₀`. TPU 1 already had `A₁` at the beginning, so there's no need to send it back.

**Signaling and buffer reuse** work much like the [double buffering](/distml/kernel-fusion/buffer-management/) we used on GPUs. In Pallas [^pallas], `pltpu.make_async_remote_copy` takes two DMA semaphores. After we call `start()`, the sender can use `wait_send()` to wait until the DMA has finished reading the source. The receiver uses `wait_recv()` before consuming the destination. Neither tells TPU 3 when TPU 0 has finished computing on slot 0. Once TPU 0 finishes reading `A₀` for both GEMM and the outgoing DMA, TPU 0 signals a separate semaphore on TPU 3 to release slot 0.

**Going from shards to tiles** lets us start even earlier. We can split `A₃` into 16 tiles of [1 MiB each](#inside-a-tpu-chip). As soon as the first tile arrives, TPU 0 can start computing its 128 output rows and forwarding the tile to TPU 1. Using smaller tiles gives us more opportunities to overlap at the cost of more DMAs and synchronization.

**GEMM + ReduceScatter reverses the dependency.** In a row-parallel projection, all four chips contribute to the same output rows. As soon as a chip computes a tile of partial sums, it can start reducing that tile over ICI while the MXU computes the next one. Sail Research [^sail] implemented both fused operations for Gemma on four TPU v6e chips.

| **Problem** | **GPU examples in Chapters 17–20** | **TPU example** |
| --- | --- | --- |
| Moving a tile | Peer stores over NVLink | Remote DMA over ICI |
| Knowing when to read | Poll a ready flag | Wait on a receive semaphore |
| Reusing a slot | Signal the slot is free | Signal a peer semaphore |
| Overlapping with GEMM | Dedicate SMs or warps to communication | Issue asynchronous DMAs alongside MXU work |

## Large-Scale LLM Pre-training

**PaLM 540B kept the per-layer communication within each Pod.** Pathways [^palm] split the training batch in half and gave each half to a separate TPU v4 Pod. Let's follow one training step.

* <u>Within a Pod.</u> Each Pod used `12 × 256 = 3,072` chips for 12-way model parallelism and 256-way fully sharded data parallelism. The chips used ICI to gather weights during forward and reduce gradients during backward.
* <u>Across Pods.</u> After backward, each of the 768 hosts in one Pod exchanged about 1.3 GB of gradients with the corresponding host in the other Pod. Each Pod added the remote gradients to its own and applied the same optimizer update.
* <u>Congestion.</u> All 768 pairs started at about the same time, generating an aggregate burst of 81 Tb/s [^palm]. Pathways split each transfer into smaller flows and spread them across multiple network paths. This is exactly the [multi-pathing problem](/distml/gpu-communication/congestion/#multi-pathing) we discussed earlier!

**Gemini Ultra extended this idea across data centers.** Google used model parallelism within each 4,096-chip TPU v4 SuperPod and synchronous data parallelism across SuperPods [^gemini]. Every step still had to wait for the slowest participating group.

* <u>Scheduling.</u> A single Python process orchestrated training via JAX and Pathways. XLA's GSPMD partitioner split the computation across chips, and MXLA scheduled collectives to overlap with computation. The gradients didn't have to pass through that Python process.
* <u>Failure recovery.</u> Google reserved spare cubes in each SuperPod. The OCSs could reconfigure the torus in about ten seconds [^gemini]. Restoring a training job also requires recovering its state. Gemini kept redundant copies of model state in memory to reduce the time spent on this step.

## Performance Evaluation

**Performance measurement.** How can a TPU AllGather at 90 GB/s over 45 GB/s links? Let's revisit the `8 × 16` TPU v5e slice measured in *How To Scale Your Model* [^book]. Each row of 16 chips runs a bidirectional ring AllGather.

<figure>
<a href="/distml/05-accelerator-interconnect/images/21-allgather.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/21-allgather.png" width="3840" height="1845" loading="lazy" decoding="async" alt="On a 16-chip ring, the effective AllGather rate approaches 90 GB/s as output size grows. The implied one-way link rate approaches 42 GB/s." />
</a>

<figcaption>

Approximate [data points](https://github.com/uccl-project/uccl/blob/main/distml-course/05-accelerator-interconnect/code/21-allgather.csv) read from the published v5e AllGather plot [^book].

</figcaption>
</figure>

* <u>AllGather bandwidth.</u> Divide the final tensor size on one chip by elapsed time. Increasing the output from 128 KiB to 16 MiB raises this rate from about 8.5 GB/s to 86.5 GB/s. It levels off around 90 GB/s.
* <u>Link bandwidth.</u> Each chip already has 1/16 of the output. The other 15/16 arrives over two links. Assuming an even split, each incoming link carries `90 × 15 / 16 / 2 ≈ 42 GB/s`, close to the 45 GB/s reference used by the authors [^book].

**A large message alone doesn't guarantee high TCP throughput.** In a separate two-host TPU7x benchmark [^h2h], Google transferred 1,024 KV blocks of 16 MB each. The timer included both host copies. With one NIC, increasing the number of parallel TCP streams from 1 to 16 raised end-to-end throughput from 22.24 to 186.87 Gb/s without changing the block size.

<figure>
<a href="/distml/05-accelerator-interconnect/images/21-tpu-sync.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/21-tpu-sync.png" width="3840" height="1845" loading="lazy" decoding="async" alt="Single-NIC throughput increases from 22.24 to 186.87 Gb/s. With multiple NICs and NUMA nodes enabled, it rises from 46.52 to 369.19 Gb/s." />
</a>

<figcaption>

TPU Sync [^h2h] end-to-end [measurements](https://github.com/uccl-project/uccl/blob/main/distml-course/05-accelerator-interconnect/code/21-tpu-sync.csv) with 16 MB KV blocks.

</figcaption>
</figure>

The multi-NIC run also enabled multiple NUMA nodes. We can't attribute the entire speedup to adding a NIC. And since many blocks were in flight, the throughput tells us little about how long the decode worker waited for its first block.

**Other published measurements** put these numbers in context. The last two rows report the PCIe and network rates separately.

| **Measurement** | **Setup** | **Reported result** |
| --- | --- | --- |
| AlltoAll [^v4] | TPU v4, twisted vs. regular torus, 4 KiB DMAs | 1.63× on `4 × 4 × 8`, 1.31× on `4 × 8 × 8` |
| AllReduce [^sail] | Four v6e chips, BF16 `[8192, 5376]`, after the MLP | 788 µs |
| PaLM 540B [^palm] | 3,072 → 6,144 v4 chips, doubled batch size | 1.95× training throughput |
| TPU Sync [^sync] | Four TPU7x chips per host, PCIe Gen5 | Up to 223 GB/s aggregate host–device throughput |
| TPU Sync [^sync] | One or two 200 Gb/s NICs per host | About 192 or 350 Gb/s, respectively |

## Remark

What I find most interesting about PaLM is how little the individual layers knew about the second Pod. The chips still gathered weights and reduced gradients over ICI. Only after backward did the two Pods exchange gradient shards. If you're trying to scale a job across two slices, I'd first check which collectives cross the DCN and how often. Moving a per-layer AllGather back onto ICI may save you much more time than tuning the TCP stack.

## References

[^nvl]: NVIDIA, [GB300 NVL72](https://www.nvidia.com/en-us/data-center/gb300-nvl72/), rack-scale NVLink domain.
[^ironwood]: Google Cloud, [TPU7x (Ironwood)](https://docs.cloud.google.com/tpu/docs/tpu7x), system specifications and ICI topology.
[^v1]: Norman P. Jouppi et al., [In-Datacenter Performance Analysis of a Tensor Processing Unit](https://arxiv.org/pdf/1704.04760), ISCA 2017.
[^history]: [Google's Training Supercomputers from TPU v2 to Ironwood](https://arxiv.org/pdf/2606.15870#page=2), Table 1 and chip architecture.
[^v4]: Norman P. Jouppi et al., [TPU v4](https://arxiv.org/pdf/2304.01433#page=4), Section 2.8 and Figs. 5–6, ISCA 2023.
[^v5e]: Google Cloud, [TPU v5e](https://docs.cloud.google.com/tpu/docs/v5e), specifications and slice topologies.
[^v6e]: Google Cloud, [TPU v6e (Trillium)](https://docs.cloud.google.com/tpu/docs/v6e), specifications and topology.
[^eight]: Google Cloud, [TPU 8t and TPU 8i technical deep dive](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive), Virgo, TPUDirect RDMA, Boardfly and CAE.
[^dcn]: Google Cloud, [Supported TPU machines for Cluster Director](https://docs.cloud.google.com/cluster-director/docs/tpu-machines), ICI and DCN bandwidth per chip.
[^v4dcn]: Google Cloud, [Using Cloud TPU Multislice to scale AI workloads](https://cloud.google.com/blog/products/compute/using-cloud-tpu-multislice-to-scale-ai-workloads), 3,072-chip TPU v4 example.
[^variants]: Google Cloud, [Introducing TPU 8tx and TPU 8i Max](https://cloud.google.com/blog/topics/ai-infrastructure/tpu-8tx-and-tpu-8i-max).
[^core]: *How To Scale Your Model*, [How to Think About TPUs](https://jax-ml.github.io/scaling-book/tpus/) and JAX, [TPU pipelining](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html).
[^pallas]: JAX, [Distributed Computing in Pallas for TPUs](https://docs.jax.dev/en/latest/pallas/tpu/distributed.html), remote DMAs, semaphores and collective kernels.
[^arch]: Google Cloud, [TPU architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm), cubes, optical links and ICI resiliency.
[^multi]: Google Cloud, [Cloud TPU Multislice Overview](https://docs.cloud.google.com/tpu/docs/multislice-introduction), communication within and across slices.
[^tuning]: OpenXLA, [Tuning Megascale XLA Flags](https://openxla.org/xla/megascale/performance_tuning), DMA sizes and pinned host memory.
[^tcp]: OpenXLA, [Megascale XLA Debugging Workflow](https://openxla.org/xla/megascale/debugging_workflow), high RPC latency and TCP parameters.
[^h2h]: Google TPU Sync, [Multi-Node GKE Multi-NIC H2H Benchmark](https://github.com/google/tpu-sync/blob/76ead22751c07b9f31ebd969436ca666a102044f/examples/microbenchmarks/H2H.md).
[^window]: IETF, [RFC 5681, TCP Congestion Control](https://www.rfc-editor.org/rfc/rfc5681.html#section-3.1), congestion window and slow start.
[^runtime]: JAX, [Distributed arrays and automatic parallelization](https://docs.jax.dev/en/latest/201/sharding.html) and Google Cloud, [TPU software stack](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/tpus).
[^mxla]: OpenXLA, [Megascale XLA](https://openxla.org/xla/megascale/overview), cross-slice collective communication.
[^ragged]: JAX, [`jax.lax.ragged_all_to_all`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.ragged_all_to_all.html), offsets and sizes.
[^palm]: Aakanksha Chowdhery et al., [PaLM: Scaling Language Modeling with Pathways](https://www.jmlr.org/papers/volume24/22-1144/22-1144.pdf#page=10), Section 4 and Fig. 2, JMLR 2023.
[^gemini]: Gemini Team, [Gemini: A Family of Highly Capable Multimodal Models](https://arxiv.org/html/2312.11805v1), Section 3, Training Infrastructure.
[^mosaic]: JAX, [Pallas Design](https://docs.jax.dev/en/latest/pallas/design/design.html), lowering Pallas kernels to Mosaic.
[^sail]: Sail Research, [Chasing Speed of Light on TPU v6e](https://sail.computer/blog/tpu-v6e-gemma), Gemma prefill and Pallas collective matmuls.
[^offload]: Google Cloud, [TPU7x performance optimizations](https://docs.cloud.google.com/tpu/docs/ironwood-performance), SparseCore collective offloading.
[^sync]: Google Cloud, [Introducing TPU Sync](https://cloud.google.com/blog/topics/ai-infrastructure/introducing-tpu-sync-fast-kv-cache-and-weight-transfer-on-tpu), KV cache and weight transfers, Ironwood benchmark configuration in footnote 1.
[^book]: *How To Scale Your Model*, [Sharded Matrices and How to Multiply Them](https://jax-ml.github.io/scaling-book/sharding/), [original AllGather plot](https://jax-ml.github.io/scaling-book/assets/img/all-gather-bandwidth.png).
