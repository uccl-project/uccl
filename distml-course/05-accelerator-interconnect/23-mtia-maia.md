---
slug: accelerator-interconnect/mtia-maia
title: "MTIA & MAIA"
author: "Yang Zhou and the UCCL community"
completed: "2027-01"
description: ""
part: 5
order: 3
---

## Introduction

Meta ran an AllGather on 128 Meta Training and Inference Accelerators (MTIAs) across eight racks. Each MTIA 300 had 200 GB/s of bandwidth to reach the other seven racks. How much bandwidth did Meta's Hoot Collective Communication Library (HCCL) [^hccl] achieve per rank? **838 GB/s!**

Recall how [AllGather](/distml/collective-communication/primitives/) works. All 16 ranks in rack 1 need the same shard from rank 0 in rack 0. Do we have to send it across racks 16 times? We can send it to one rank in rack 1 and let that rank distribute it to the other 15. How much bandwidth do we need inside the rack to pull this off?

In this chapter, we'll look at how Meta and Microsoft use Ethernet for scale-up, work out where the 838 GB/s comes from and see how MTIA and Azure Maia overlap communication with computation. We'll wrap up Part 5 by comparing the communication paths on GPUs, TPUs, Trainium, MTIA and Maia.

## Evolution of MTIA and Maia

**MTIA started with recommendation inference.** MTIA 100 and 200 [^early] used an `8 × 8` grid of processing elements (PEs) and LPDDR5 memory. With MTIA 300, Meta started training recommendation models. Now the chips had to exchange embedding vectors in the forward pass and send their gradients back in the backward pass. Meta put RDMA NICs right on the package [^mtia300].

| **Specification** [^mtia] | **MTIA 300** | **MTIA 400** | **MTIA 450** | **MTIA 500** |
| --- | ---: | ---: | ---: | ---: |
| Peak BF16 (PFLOP/s) | 0.6 | 3 | 3.5 | 5 |
| HBM (GB) | 216 | 288 | 288 | 384–512 |
| HBM bandwidth (TB/s) | 6.1 | 9.2 | 18.4 | 27.6 |
| Scale-up (GB/s per direction) | 1,000 | 1,200 | 1,200 | 1,200 |
| Scale-out (GB/s per direction) | 200 | 100 | 100 | 100 |
| Chips per scale-up domain | 16 | 72 | 72 | 72 |

**MTIA 400 expanded the scale-up domain to 72 chips.** A switched backplane connects 18 trays with four chips each [^mtia400]. Meta kept this rack design for MTIA 450 and 500 [^mtia]. From 400 to 500, HBM bandwidth triples while scale-up bandwidth stays the same. If we spend less time reading weights during decoding, we have less time to hide the same AllReduce.

**Maia scales up across racks.** Maia 100 [^maia100] had 64 GB of HBM and 12 Ethernet links at 400 Gb/s each. That's `12 × 400 / 8 = 600 GB/s` in each direction. By Maia 300, Microsoft had more than doubled the bandwidth per chip and connected up to 128 racks in one scale-up domain.

| **Specification** | **Maia 200** [^maia200] | **Maia 300** [^maia300] |
| --- | ---: | ---: |
| Peak FP8 (PFLOP/s) | 5.1 | 6.9 |
| Peak FP4 (PFLOP/s) | 10.1 | 13.8 |
| HBM (GB) | 216 | 288 |
| HBM bandwidth (TB/s) | 7.1 | 18 |
| Scale-up (GB/s per direction) | 1,400 | 1,600 |
| Chips per rack | 48 | 96 |
| Chips per scale-up domain | 6,144 | 12,288 |

Both tables give peak compute, memory capacity and bandwidth per chip, including Meta's roadmap specifications for MTIA 450 and 500. We count network bandwidth in **one direction** across all links. For example, Microsoft's 3.2 TB/s for Maia 300 counts both directions, giving us 1,600 GB/s each way.

## Inside an MTIA or Maia Chip

**Who adds two vectors in an AllReduce?** In [Chapter 8](/distml/collective-communication/nccl/), we saw how an NCCL kernel can receive, reduce and forward a chunk. On MTIA 300 [^hccl], we can do all three without running a kernel on the `12 × 6` PE grid.

<figure>
<a href="/distml/05-accelerator-interconnect/images/23-mtia-chip.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/23-mtia-chip.png" width="3840" height="1185" loading="lazy" decoding="async" alt="MTIA 300 has a PE grid, 16 message engines and two network chiplets with six RDMA NICs each. The message engines issue work to the NICs and the reduction hardware." />
</a>

<figcaption>

MTIA 300 separates the PE grid from the hardware that moves and adds tensors [^hccl].

</figcaption>
</figure>

* <u>Move.</u> Two network chiplets have six 800 Gb/s RDMA NICs each. The NICs can read and write accelerator memory without sending the payload over PCIe to an external NIC.
* <u>Reduce.</u> Each of the 16 message engines (MEs) has a near-memory compute unit. Given two BF16 buffers `A` and `B`, it can compute `A = A + B` in FP32 and round the result back to BF16.
* <u>Coordinate.</u> A RISC-V core in each ME tells the NIC and the reduction unit what to do. For example, it can wait for the receive to complete before starting the addition.

MTIA 400 [^mtia400] has two compute chiplets with six MEs each. It can also reduce data right in the SRAM of the last-level cache. A cache update can read the old value, add the incoming value and write back the sum.

**On Maia, let's follow the buffers.** Maia 200 [^maia200] has 272 MB of software-managed SRAM. A *tile* here is a hardware unit with a tensor engine, a vector processor and its own tile SRAM (TSRAM). Several tiles share a larger cluster SRAM (CSRAM).

<figure>
<a href="/distml/05-accelerator-interconnect/images/23-maia-chip.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/23-maia-chip.png" width="3840" height="1320" loading="lazy" decoding="async" alt="Two Maia tiles each have local TSRAM and a tile DMA engine. They share CSRAM, which connects to HBM through cluster DMA and to the network through network DMA." />
</a>

<figcaption>

Maia 200 can buffer a message in CSRAM and accumulate partial sums in TSRAM [^maia200].

</figcaption>
</figure>

* <u>Within a cluster.</u> A tile's DMA engine can fetch a block from CSRAM or read a neighboring tile's TSRAM. Neither transfer has to go through HBM.
* <u>Across chips.</u> The on-chip NIC and network DMA can bring activations into CSRAM. Meanwhile, cluster DMA can fetch weights from HBM. Once a tile has both inputs, it can start the GEMM and keep the partial sum in TSRAM.

On Maia 300 [^maia300], even the choice of HBM matters. With non-uniform memory access (NUMA) across chiplets, we can place the weights close to the compute units that repeatedly read them.

## Ethernet for Scale-Up

**Interconnect architecture.** MTIA 300 uses RoCE even within a rack. Meta connects 16 chips through four Tahan switches [^tahan]. Each switch uses 32 of its 64 ports for the accelerators. That gives each chip `4 × 32 / 16 = 8` ports. At 800 Gb/s per port, we get `8 × 800 / 8 = 800 GB/s` for scale-up.

**Why did the table say 1,000 GB/s?** Meta can wire ten NICs for scale-up [^mtia300]. The configuration in the HCCL paper [^hccl] uses eight for scale-up and two for scale-out, leaving two spare. Both networks use the lossless RoCE transport we discussed in the [congestion chapter](/distml/gpu-communication/congestion/). MTIA 400 [^mtia400] uses its integrated NICs for scale-up and goes through a PCIe switch for scale-out.

<figure>
<a href="/distml/05-accelerator-interconnect/images/23-scale-up.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/23-scale-up.png" width="3840" height="1225" loading="lazy" decoding="async" alt="An MTIA 300 has eight links shown evenly distributed over four Tahan switches. Each of four Maia 200 chips has a direct link to every other chip in its quad." />
</a>

<figcaption>

One MTIA 300's eight switch links and one fully connected quad of Maia 200s.

</figcaption>
</figure>

**Maia 200 gives each chip three direct neighbors.** Microsoft groups four accelerators into a *fully connected quad* (FCQ) [^maia200]. With four-way tensor parallelism (TP), we can run an AllReduce after every attention output projection without going through a switch. To reach a chip in another quad, we use the switched network.

Microsoft's AI Transport Layer (ATL) [^maia200] runs over Ethernet. With [packet spraying](/distml/gpu-communication/congestion/#multi-pathing), packets from one transfer can take different paths through the switches. This lets a single large transfer use several paths even when there are few other flows to balance the load.

## Scaling Beyond a Rack

**Topology and scaling.** In our 128-rank AllGather, let's give each rank a 1 MiB shard. Rank 16 needs another 127 MiB. If it fetches every shard directly from its owner, `7 × 16 = 112 MiB` have to come from other racks.

HCCL [^hccl] reduces cross-rack traffic by reusing data within a rack. Let's work through one way to do this. We'll number the ranks in row-major order, with one rack per row.

<figure>
<a href="/distml/05-accelerator-interconnect/images/23-allgather.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/23-allgather.png" width="3840" height="1550" loading="lazy" decoding="async" alt="Eight rows of 16 ranks. Rank 16 first gathers the shards from ranks 0, 32, 48, 64, 80, 96 and 112. Ranks 16 through 31 then exchange their bundles." />
</a>

<figcaption>

Rank 16 gathers down its column and then across its row.

</figcaption>
</figure>

* <u>Across racks.</u> Ranks `0, 16, …, 112` AllGather their shards. Rank 16 receives **7 MiB** and now has eight shards, one from each rack. The other 15 columns do the same in parallel.
* <u>Within rack 1.</u> Ranks 16 through 31 AllGather their eight-shard bundles. Rank 16 receives **120 MiB** from its 15 neighbors. All 16 ranks now have all 128 shards.

**We need to overlap the two AllGathers.** Even at line rate, running them back to back would give us only `127 / (7 / 200 + 120 / 800) ≈ 686 GB/s`. But rank 16 already has its own shard to share. As soon as rank 0's shard arrives, rank 16 can forward it while waiting for rank 32's shard. This is the same [pipelining idea](/distml/kernel-fusion/buffer-management/) we saw in Chapter 19.

Now we can answer our opening question. At 838 GB/s of AllGather bandwidth, our example would need `838 × 7 / 127 ≈ 46 GB/s` across racks and `838 × 120 / 127 ≈ 792 GB/s` within a rack. Both fit, although we're very close to the 800 GB/s scale-up limit! These are the rates implied by our example. Meta measured the collective as a whole.

**Maia 300 extends the scale-up network across racks.** Two chips share a tray, 48 trays form a 96-chip pod and an optical switch tier connects up to 128 pods in a superpod [^maia300]. A chip can initiate a transfer to any of the `96 × 128 = 12,288` chips without staging the data on the host or going through a separate scale-out NIC.

<figure>
<a href="/distml/05-accelerator-interconnect/images/23-maia-network.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/23-maia-network.png" width="3840" height="1015" loading="lazy" decoding="async" alt="Chip 0 connects directly to chip 1, reaches chip 2 through a rack switch and reaches chip 96 through two rack switches and a second-tier switch." />
</a>

<figcaption>

Maia 300 takes zero, one or three switch hops to reach a peer [^maia300].

</figcaption>
</figure>

**Placement still matters.** Suppose we run a mixture-of-experts model across two racks. We can keep each TP group in one rack and spread the experts across both. Dispatch and combine can then cross racks, while the frequent TP AllReduces stay local. Microsoft [^maia300] reports that a chip can drive up to 750 GB/s to one peer when only a subset of the chips send across racks. We can't budget 750 GB/s for every chip simultaneously.

The same fabric can also move the KV cache. Recall [TPU Sync](/distml/accelerator-interconnect/tpu/#tpu-sync) from Chapter 21. On Maia 300 [^maia300], we can place prefill and decode workers in different racks and transfer the KV cache directly to the selected decode worker.

## Collective Communication

**Communication interfaces.** HCCL [^mtia300] lets us call a collective through PyTorch's `c10d` or `torchcomms` and capture it together with the compute operators via `torch.compile`. How does a single call turn into work for the MEs? Let's follow one shard of a [Ring AllReduce](/distml/collective-communication/algorithms/#allreduce-algorithms) on four MTIA 300s.

<figure>
<a href="/distml/05-accelerator-interconnect/images/23-reduction.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/23-reduction.png" width="3840" height="1155" loading="lazy" decoding="async" alt="Rank 0 sends a₀ to rank 1, which adds b₀ and sends the sum to rank 2. Rank 2 adds c₀ and rank 3 adds d₀. At rank 1 the two NIC operations surround one local addition." />
</a>

<figcaption>

The ME on rank 1 coordinates two transfers and one addition for shard 0.

</figcaption>
</figure>

* <u>Receive.</u> Rank 0 sends `a₀` to rank 1. The ME on rank 1 waits for the NIC to finish writing `a₀`.
* <u>Reduce.</u> The ME asks its near-memory compute unit to add `b₀`. Sending the buffer before this addition finishes would forward the wrong sum.
* <u>Forward.</u> Rank 1 sends `a₀ + b₀` to rank 2. After two more additions, rank 3 has `s₀ = a₀ + b₀ + c₀ + d₀`. In the AllGather phase, `s₀` travels along `3 → 0 → 1 → 2`.

**HCCL encodes these dependencies in the work queue.** In [Chapter 2](/distml/gpu-communication/rdma/), a work queue element (WQE) described a NIC operation. HCCL [^hccl] also has WQEs for local additions, waits and signals. With a `WQE Sync` dependency, the addition on rank 1 waits for the receive of `a₀` alone. Other shards can still be in flight.

The host groups these WQEs into subgraphs and submits a work packet. The chip's control core distributes independent subgraphs to the MEs. Each ME can advance from receive to add to send without going back to the host.

**Microsoft's Collective Communication Library (MCCL) exploits the quad topology.** MCCL [^maia200] picks algorithms based on the message size and communication pattern. For example, consider an AllReduce across two Maia 200 quads. We could reduce four vectors in each quad, exchange the two sums through the switches and distribute the result over the direct links. Only one vector per quad has to cross the switches. We can also split the vectors into chunks so that different chips exchange different chunks in parallel.

## Fine-Grained Kernel Fusion

**Can a running kernel initiate communication on MTIA?** Recall [expert parallelism](/distml/ml-parallelism/expert-hybrid-parallelism/). Until the router selects the experts, we don't know how many token assignments to send to each rank. If we copy these counts back to the CPU to set up AllToAllv, the experts have to wait for a CPU round trip.

HCCL's `AllToAllvDynamic` [^hccl] takes pointers to the counts and offsets in device memory. The host can prepare the collective ahead of time and the MEs can fill in the missing information on the device. We still have to tell the MEs when the router has finished writing the counts.

<figure>
<a href="/distml/05-accelerator-interconnect/images/23-trigger.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/23-trigger.png" width="3840" height="1335" loading="lazy" decoding="async" alt="On MTIA 300 an ME can start after a kernel finishes or wait for a signal inside the kernel. A PE can also submit work directly to the NIC and let the ME count completions." />
</a>

<figcaption>

Three ways to start a transfer on MTIA 300 [^hccl].

</figcaption>
</figure>

* <u>Offloaded.</u> Queue the collective after the router kernel on the same stream. Even if the counts and the data are ready halfway through the kernel, we have to wait for the kernel to finish.
* <u>Device-triggered.</u> Queue the collective on another stream. The ME waits on a [flag](/distml/kernel-fusion/signaling/) that the PE sets as soon as the data and metadata are ready. The PE can keep working and check a completion flag when it needs the result.
* <u>PE-initiated.</u> For a small `put`, a PE can write the WQE directly to the NIC's *express doorbell*. This write also rings the doorbell, saving the NIC a separate read to fetch the WQE. The ME counts completion queue entries (CQEs) and the PE checks the counter. This should remind us of [IBGDA](/distml/gpu-communication/ibgda/).

**On Maia, we can fuse AllGather with GEMM.** Let's work through the gather-based GEMM from Microsoft's Maia 100 talk [^maia100]. We compute `Y = X @ W`, where `X` is `2,048 × 12,288` and `W` is `12,288 × 12,288`. We split both matrices by columns across four chips.

* <u>Activations.</u> Chip 0 has `X₀`, the first 3,072 columns of `X`. It needs `X₁`, `X₂` and `X₃` from the other three chips.
* <u>Weights.</u> Chip 0 owns the first 3,072 columns of `W`. Each column of `X` multiplies the corresponding row of `W`. So we split chip 0's weights by rows into four `3,072 × 3,072` blocks. We pair `X₀` with the first block `W₀₀`, `X₁` with the second block `W₁₀`, and so on.

<figure>
<a href="/distml/05-accelerator-interconnect/images/23-gemm.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/23-gemm.png" width="3840" height="1010" loading="lazy" decoding="async" alt="Chip 0 receives X₁ while computing X₀ times W₀₀, then receives X₂ and X₃ during the next two products. It accumulates all four products into Y₀." />
</a>

<figcaption>

One possible schedule for chip 0, with Pᵢ = Xᵢ @ Wᵢ₀.

</figcaption>
</figure>

Chip 0 can start with `X₀ @ W₀₀` while receiving `X₁` into CSRAM. It loads the weights from local HBM and accumulates the four partial products to get `Y₀`. Just as in [Chapter 17](/distml/kernel-fusion/tile-level-overlapping/), we can start computing as soon as the inputs for one product are ready. We don't have to wait for the whole AllGather.

## Performance Evaluation

**Performance measurement.** Meta [^hccl] ran 100 warm-up iterations followed by 1,000 timed iterations on MTIA 300. The timers exclude copying metadata to the device and scheduling work on the control core. Let's compare the [bus bandwidth](/distml/collective-communication/primitives/#busbw-and-algobw) of three collectives at the 2 GB point.

<figure>
<a href="/distml/05-accelerator-interconnect/images/23-bandwidth.png" aria-label="Open the plot at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/23-bandwidth.png" width="3840" height="1684" loading="lazy" decoding="async" alt="At 2 GB, AllGather sustains 838 GB/s across 128 ranks. AllReduce reaches about 380 GB/s and AllToAllv about 210 GB/s." />
</a>

<figcaption>

Approximate [bandwidth measurements](https://github.com/uccl-project/uccl/blob/main/distml-course/05-accelerator-interconnect/code/23-bandwidth.csv) from Fig. 11 of the HCCL paper [^hccl].

</figcaption>
</figure>

**Large messages.** HCCL reaches 940 GB/s on 16 ranks in one rack. The paper [^hccl] compares this result with the combined 1,000 GB/s of the ten active NICs. We can't attribute all 940 GB/s to the eight Tahan links alone.

**Why does AllToAllv drop so much faster than AllGather?** Suppose each rank sends a different 1 MiB shard to every other rank. Of the 127 MiB it sends, 112 MiB have to leave its rack. Rank 16 can't forward rank 0's shard to rank 17 because rank 17 needs a different shard! Even at line rate, we get at most `200 × 127 / 112 ≈ 227 GB/s` in this example. Meta measured about 210 GB/s at 128 ranks.

**Small messages.** For inference, Meta also implemented AllReduce directly on the PE grid [^hccl]. Each rank writes to all peers in the rack. With both 8 and 16 ranks, AllReduce takes less than 6 µs for the 4–32 KB messages below. At 128 KB, going from 8 to 16 ranks increases latency from about 6.6 to 8.4 µs.

<figure>
<a href="/distml/05-accelerator-interconnect/images/23-latency.png" aria-label="Open the plot at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/23-latency.png" width="3840" height="1684" loading="lazy" decoding="async" alt="PE-initiated AllReduce takes under six microseconds for 4 to 32 KB. At 128 KB it takes about 6.6 microseconds on eight ranks and 8.4 on sixteen." />
</a>

<figcaption>

Approximate [AllReduce latencies](https://github.com/uccl-project/uccl/blob/main/distml-course/05-accelerator-interconnect/code/23-latency.csv) from Fig. 16 of the HCCL paper [^hccl].

</figcaption>
</figure>

**Overlapping communication with GEMM.** With 16 ranks, Meta [^hccl] ran 100 back-to-back collectives on the MEs while a large GEMM occupied the PE grid. GEMM throughput varied by only about 0.5%. The MEs save compute resources, though the NICs and the GEMM still share memory bandwidth.

## Remark

We started Part 5 by asking whether one TPU can use all its ICI bandwidth to talk to one peer. We ended up asking almost the opposite question. How can an AllGather deliver 838 GB/s per rank with only 200 GB/s of bandwidth across racks?

| **System** | **Scale-up domain** | **How does a shard reach its peers?** |
| --- | ---: | --- |
| [GB300 NVL72](/distml/gpu-communication/nvlink/) | 72 GPUs | NVSwitch can direct all of one GPU's NVLink bandwidth to one peer. |
| [TPU Ironwood](/distml/accelerator-interconnect/tpu/) | 9,216 chips | Six ICI links lead to six neighbors. Other TPUs forward the shard to more distant peers. |
| [Trainium3](/distml/accelerator-interconnect/trainium/) | Up to 144 chips | NeuronLink connects direct peers and NeuronSwitch routes transfers to other chips. |
| MTIA 300 [^tahan] | 16 chips | Tahan switches connect the rack. Separate RoCE links reach other racks. |
| Maia 300 [^maia300] | Up to 12,288 chips | Direct links connect pairs. One or three switches connect more distant peers. |

**I find it useful to follow one shard before counting bandwidth.** Which ranks need it? Can they share a single transfer across the slowest link? Who forwards it, and can we compute on it while the next shard is in flight? The same questions we asked about GPUs in Part 1 still apply to all four families of accelerators.

## References

[^hccl]: Wesley Bland et al., [HCCL: Collective Communication for Meta Training and Inference Accelerators](https://arxiv.org/pdf/2608.00358v1), 2026. Sections II–IV describe MTIA 300 and the communication interfaces. Figures 11, 12 and 16 report the measurements.

[^early]: Meta AI, [Our next generation Meta Training and Inference Accelerator](https://ai.meta.com/blog/next-generation-meta-training-inference-accelerator-AI-MTIA/), 2024.

[^mtia300]: Engineering at Meta, [MTIA 300: Meta's First Training Chip with Built-in NICs and Communication-Offloading Engines](https://engineering.fb.com/2026/08/24/networking-traffic/mtia-300-meta-training-chip-built-in-nics/), 2026. See also the [MTIA 300 architecture paper](https://doi.org/10.1109/ISCA66397.2026.00085), ISCA 2026.

[^mtia]: Meta AI, [Four MTIA Chips in Two Years: Scaling AI Experiences for Billions](https://ai.meta.com/blog/meta-mtia-scale-ai-chips-for-billions/), 2026. Chip specifications and deployment roadmap.

[^maia100]: Sherry Xu and Chandru Ramakrishnan, Microsoft, [Inside Maia 100](https://hc2024.hotchips.org/assets/program/conference/day2/81_HC2024.Microsoft.Xu.Ramakrishnan.final.v2.pdf), Hot Chips 2024. Slides 11–12 cover GEMM partitioning and scheduling.

[^maia200]: Microsoft Azure Infrastructure Blog, [Deep dive into the Maia 200 architecture](https://techcommunity.microsoft.com/blog/azureinfrastructureblog/deep-dive-into-the-maia-200-architecture/4489312), 2026. SRAM, DMA engines, Ethernet transport and MCCL.

[^maia300]: Microsoft Azure Blog, [Deep dive into Azure Maia 300 architecture](https://azure.microsoft.com/en-us/blog/deep-dive-into-azure-maia-300-architecture/), 2026. Maia 200 and 300 specifications, rack topology and KV cache transfers.

[^mtia400]: Srinagesh Loke, Xing Cindy Chen and Jatinder Singh, Meta, [Meta's Custom AI Silicon: From Recommendation to Dual-Mandate with GenAI](https://hc2026.hotchips.org/assets/program/conference/day2/HC2026.Meta.LokeChenSingh.V06.pdf#page=18), Hot Chips 2026. Slides 18–19 cover message engines and in-cache reduction.

[^tahan]: Engineering at Meta, [OCP Summit 2026: Powering AI with Open Innovations in Scale-Up, Scale-Out, and Scale-Across Networks](https://engineering.fb.com/2026/10/12/open-source/ocp-summit-2026-powering-ai-with-open-innovations-in-scale-up-scale-out-and-scale-across-networks/), 2026. Tahan port configuration and RoCE transport.
