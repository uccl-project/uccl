---
slug: accelerator-interconnect/trainium
title: "Trainium"
author: "Yang Zhou and the UCCL community"
completed: "2027-01"
description: ""
part: 5
order: 2
---

## Introduction

In [Chapter 12](/distml/ml-parallelism/tensor-parallelism/#tp-in-a-transformer-layer), we used an AllReduce after the output projection of multi-head attention. Each tensor-parallel (TP) rank contributes a partial sum and gets back the full sum. So why does AWS's Transformer kernel [^transformer] call `sendrecv` right after AllReduce? What else is there to exchange?

On Trainium3, we can run four TP ranks on a single chip. Each rank can use two physical NeuronCores. After AllReduce, rank 0 has the full sum, but one core has the first half and the other core has the second half. If both cores need the full vector, we still have some communication to do!

In this chapter, we'll look inside a Trainium chip, see how AWS connects up to 144 chips in an UltraServer and follow the data across UltraServers over EFA. We'll then see how two cores exchange as little as 512 bytes and how we can keep the output of a GEMM on chip through AllReduce and residual addition.

## Evolution of Trainium

**AWS changed how it connects the chips twice in three generations.** A Trn1 server connected 16 chips in a 2D torus. Trainium2 added a third dimension across four servers. Trainium3 introduced NeuronSwitch. As in the [TPU chapter](/distml/accelerator-interconnect/tpu/), let's first look at what each chip can deliver.

| **Specification** | **Trainium1** [^t1] | **Trainium2** [^t2] | **Trainium3** [^t3] |
| --- | ---: | ---: | ---: |
| Physical NeuronCores | 2 × v2 | 8 × v3 | 8 × v4 |
| Dense BF16 TFLOP/s | 190 | 667 | 671 |
| HBM capacity | 32 GiB | 96 GiB | 144 GiB |
| HBM bandwidth | ≈ 0.8 TB/s | 2.9 TB/s | 4.9 TB/s |
| NeuronLink | v2 | v3 | v4 |
| NeuronLink GB/s | 384 | 1,280 | 2,560 |
| EFA Gb/s | 50 or 100 | 200 | 200 or 400 |
| Chips per scale-up domain | 16 | 64 | 64 or 144 |

**The compute, memory and bandwidth numbers are per chip.** NeuronLink bandwidth adds up the links on a chip in both directions. For the Elastic Fabric Adapter (EFA), we divide the one-way network bandwidth by the number of chips. We use the 16-chip Trn1 and Trn1n instances [^efa1], the Trn2 UltraServer [^top2] and both generations of Trn3 UltraServers [^top3].

## Inside a Trainium Chip

**One chip can run several ranks.** With `LNC=2` [^lnc], we group the eight physical NeuronCores on a Trainium3 chip into four *Logical NeuronCores* (LNCs). Each pair shares one HBM stack. We'll run one TP rank per LNC and number the cores within each pair 0 and 1. With `LNC=1`, we could expose all eight cores as separate ranks.

<figure>
<a href="/distml/05-accelerator-interconnect/images/22-chip.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/22-chip.png" width="3840" height="1550" loading="lazy" decoding="async" alt="Each of four logical ranks has two cores with private PSUM and SBUF and a shared HBM stack. CC-Cores direct the DMA engines." />
</a>

<figcaption>

One Trainium3 chip with LNC=2. Core IDs are local to each pair.

</figcaption>
</figure>

**Let's follow a GEMM on core 0.** Each NeuronCore-v4 [^core] has four compute engines and two software-managed SRAM buffers [^nki3].

* <u>Load.</u> DMA engines move tiles of activations and weights from HBM into the 32 MiB state buffer (SBUF).
* <u>Compute.</u> The Tensor Engine multiplies the tiles and accumulates partial sums in the 2 MiB partial sum buffer (PSUM). We can then move the result to SBUF. The Vector Engine can add a residual, and the Scalar Engine can apply an elementwise function.
* <u>Exchange.</u> Core 1 has its own SBUF. Even though the two cores share HBM, storing a result in core 0's SBUF doesn't put it in core 1's SBUF. We can use the main DMA engines or the DMA engines inside the general-purpose SIMD (GPSIMD) engine [^nki2] to exchange tiles. These two sets of DMA engines can work in parallel.

**Who coordinates a transfer across ranks?** Trainium also has dedicated collective communication cores (CC-Cores) [^cc]. They tell the data movement engines when to transfer each chunk and coordinate the steps of a collective. If the ranks span multiple chips, these transfers can go over NeuronLink.

## NeuronLink and NeuronSwitch

**From Trainium2 to Trainium3, NeuronLink bandwidth doubled while peak BF16 throughput barely changed.** Suppose the GEMM in our attention output projection takes the same time on both chips. We now have twice the aggregate link bandwidth for AllReduce. How much of it can we use to talk to one peer?

**A torus gives each chip a few direct neighbors.** The **interconnect architecture** of a 16-chip Trn1 [^top1] or Trn2 [^top2] server should look familiar from the TPU chapter. The chips form a `4 × 4` grid with wraparound links along both axes.

* <u>One hop.</u> Chip `(3, 0)` can send directly to `(0, 0)` via a wraparound link.
* <u>Four hops.</u> To reach `(2, 2)` from `(0, 0)`, we need two hops along each axis. The hardware forwards the data [^algorithms] through the intermediate chips. Each hop consumes link bandwidth that another transfer may also need.

<figure>
<a href="/distml/05-accelerator-interconnect/images/22-torus.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/22-torus.png" width="3840" height="1225" loading="lazy" decoding="async" alt="One wraparound hop from (3, 0) to (0, 0) and four neighbor hops from (0, 0) to (2, 2)." />
</a>

<figcaption>

Two paths on a Trn1 or Trn2 torus. Only one wraparound link is shown.

</figcaption>
</figure>

**Trainium2 extends NeuronLink across servers.** To see how **topology and scaling** are related, take four Trn2 servers and connect the chips at `(2, 3)` in a ring. Repeat this for all 16 positions. We now have a `4 × 4 × 4` torus [^top2] with 64 chips. AWS calls the whole system an *UltraServer*.

<figure>
<a href="/distml/05-accelerator-interconnect/images/22-servers.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/22-servers.png" width="3840" height="1110" loading="lazy" decoding="async" alt="Four grids of 16 chips each, with a ring connecting the four chips at position (2, 3)." />
</a>

<figcaption>

One of the 16 rings across Trn2 servers. The other wraparound links are omitted.

</figcaption>
</figure>

**The third dimension has less bandwidth.** On Trn2 [^top2], the combined bandwidth to the four neighbors in the same server is 4× the combined bandwidth to the two neighbors in other servers. Cut the UltraServer between servers 1 and 2 and between servers 3 and 0. All NeuronLink traffic between the two halves has to share `16 × 2 = 32` links. The other links can help us reach the cut, but they can't increase its [bisection bandwidth](/distml/gpu-communication/topology/).

**Trainium3 combines direct links with switches.** As in an [NVSwitch domain](/distml/gpu-communication/nvlink/), every chip can access memory on every other chip. NeuronSwitch [^top3] uses the destination address to route the transfer. Let's follow chip 0 in each of the two Trn3 UltraServers.

<figure>
<a href="/distml/05-accelerator-interconnect/images/22-neuronlink.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/22-neuronlink.png" width="3840" height="1160" loading="lazy" decoding="async" alt="In Gen1, chip 0 has 1,024 GB/s to chip 1, 1,024 to the rack switch and 512 to its peer across racks. Gen2 splits the same total into 1,024, 1,280 and 256 GB/s." />
</a>

<figcaption>

NeuronLink bandwidth per chip, counting both directions [^top3].

</figcaption>
</figure>

* <u>Gen1.</u> Four servers have 16 chips each. Chip 0 has a direct link to chip 1, a connection to a switch for communication with the other server in its rack, and a direct link to its peer in the other rack.
* <u>Gen2.</u> Each of 36 servers has four chips behind a local switch. Two more switches connect the 18 servers in each rack. Chips 0 and 1 of each server connect to one rack switch, and chips 2 and 3 connect to the other.

<figure>
<a href="/distml/05-accelerator-interconnect/images/22-rack.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/22-rack.png" width="3840" height="1200" loading="lazy" decoding="async" alt="Two four-chip servers with one switch per server. Chips 0 and 1 reach rack switch 0, and chips 2 and 3 reach rack switch 1. Chip 0 in server 0 sends to chip 1 in server 1." />
</a>

<figcaption>

Two of the 18 servers in a Gen2 rack [^top3]. The cross-rack links are omitted.

</figcaption>
</figure>

**The same 2,560 GB/s gives us very different rates to different peers.** In Gen1, the direct link to chip 1 gives us up to `1,024 / 2 = 512 GB/s` in one direction. The direct link to the peer across racks gives us `512 / 2 = 256 GB/s`. In an [MoE AlltoAll](/distml/collective-communication/deepep/), we may use all three sets of links at once. Sending every token to the same remote expert gives us much less opportunity to do so.

**Two newer designs take different approaches to scale-up.**

* <u>Trainium3SR.</u> For memory-bound decoding, AWS gives each chip 4 GiB of SRAM at 320 TB/s [^sr]. Eight chips form a mesh within a tray, and NeuronSwitch connects 16 trays. Recall [TPU Sync](/distml/accelerator-interconnect/tpu/#tpu-sync). Here, a prefill server can send the KV cache into the tray's shared DRAM while the decode chips work on another request.
* <u>Trainium4.</u> AWS has announced plans to support NVIDIA NVLink Fusion [^fusion] and projects twice Trainium3's memory capacity and 5× its memory bandwidth [^t4]. As of January 2027, AWS hasn't published a comparable per-link breakdown.

## Scaling Beyond NeuronLink and NeuronSwitch

**Two chips in different servers can still communicate over NeuronLink.** Once we cross the UltraServer boundary, we use EFA. As we saw in [Chapter 5](/distml/gpu-communication/congestion/#multi-pathing), EFA's Scalable Reliable Datagram (SRD) transport [^efa] can spread packets from one transfer across multiple network paths.

**Can EFA read and write Trainium memory directly?** Yes, on instances that support *Neuron Direct RDMA* [^efa]. Take two [pipeline stages](/distml/ml-parallelism/pipeline-parallelism/) on separate `trn2.48xlarge` instances. Here's how AWS's TorchTitan example [^pp] sends activations from stage 0 to stage 1.

* <u>Set up the transfer.</u> The Neuron backend registers the HBM buffers with EFA. Stage 1 tells stage 0 where to write the activations by sending a small buffer descriptor.
* <u>Move the activations.</u> The sender issues an RDMA write. EFA reads the activations from stage 0's HBM and writes them into stage 1's HBM. Neither server needs to stage the activations in host memory.

**RDMA support alone doesn't tell us whether EFA can access HBM.** Check the *Accelerator Data Transfer* (ADT) column in the EC2 support table [^efa]. For example, `trn3.48xlarge` supports RDMA reads and writes, but AWS lists ADT as unsupported on this instance type.

**We have much less bandwidth across UltraServers.** A Trn3 Gen2 UltraServer [^top3] has 57.6 Tb/s of EFA bandwidth in each direction, or `57,600 / 144 = 400 Gb/s` per chip. That's 50 GB/s, compared with up to `2,560 / 2 = 1,280 GB/s` of one-way NeuronLink bandwidth per chip.

**We can reduce the data before sending it over EFA.** Recall how [PaLM](/distml/accelerator-interconnect/tpu/#large-scale-llm-pre-training) kept most communication within each TPU Pod. Suppose we run a hierarchical AllReduce [^hierarchy] on two UltraServers with 64 ranks each and a 64 MiB gradient per rank. We first run ReduceScatter within each UltraServer. Each rank now exchanges just 1 MiB with its counterpart over EFA and adds the two shards. A local AllGather puts the 64 MiB result back together.

## Intra-LNC Communication

**How much data do we need to exchange for root mean square normalization (RMSNorm)?** Take 128 tokens with hidden dimension `H = 4096`. Following the hidden-dimension sharding in AWS's RMSNorm kernel [^norm], core 0 loads `X[:, :2048]` and core 1 loads `X[:, 2048:]`. Each core has 512 KiB of BF16 activations.

To normalize the first token, we need the sum of squares of all 4,096 elements. Core 0 sums the squares of the first 2,048 and core 1 does the same for the remaining 2,048. Once they exchange these two numbers, both can compute `1 / sqrt((sum₀ + sum₁) / 4096 + ε)` and scale their own elements. For all 128 tokens, each core sends only `128 × 4 = 512 bytes` of FP32 partial sums.

**We have three ways to exchange these 512 bytes.**

<figure>
<a href="/distml/05-accelerator-interconnect/images/22-exchange.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/22-exchange.png" width="3840" height="1170" loading="lazy" decoding="async" alt="A shared HBM exchange requires a write, a barrier and a read. Main and GPSIMD DMA can transfer directly from SBUF to SBUF." />
</a>

<figcaption>

Core 0 sends to core 1. The same exchange runs in the reverse direction.

</figcaption>
</figure>

* <u>Shared HBM.</u> Each core writes its 128 numbers to a different region in shared HBM. A `core_barrier` [^barrier] lets each core wait for the other core's write before reading the other region. We pay for a write to HBM and a read back into SBUF on each core.
* <u>Main DMA.</u> With `sendrecv` [^swap], the two cores exchange tiles directly between their SBUFs. The default DMA path uses a CoreBarrier to coordinate the two sides. For such a small message, the time spent coordinating the transfer can dominate.
* <u>GPSIMD DMA.</u> The GPSIMD engine can trigger the transfer on its own DMA engines. AWS's implementation [^helper] avoids the `PSEUDO_CORE_BARRIER` stall on this path. Both cores still have to issue matching exchanges in the same order.

**Here's the exchange in the Neuron Kernel Interface (NKI).** We've adapted AWS's code [^norm] to the current `nki.lnc` API [^lncapi]. Both cores run the same code. Each already has a `[128, 1]` FP32 tile called `local_sum` in SBUF.

```python
import nki.isa as nisa
import nki.language as nl
import nki.lnc as lnc

peer = 1 - nl.program_id(0)
peer_sum = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
lnc.sendrecv(
    src=local_sum,
    dst=peer_sum,
    send_to_rank=peer,
    recv_from_rank=peer,
    dma_engine=nisa.dma_engine.gpsimd_dma,
)
nisa.tensor_tensor(dst=local_sum, data1=local_sum, data2=peer_sum, op=nl.add)
```

**The GPSIMD limit applies to each SBUF partition.** Think of a `[128, 1]` tile as 128 rows placed in 128 different partitions, with one element per partition. GPSIMD `sendrecv` [^swap] supports up to 256 elements per partition for FP32, BF16 and 8-bit data. A BF16 `[128, 256]` tile fits. A `[64, 512]` tile has the same 64 KiB of data but twice as many elements per partition, so we'll need to split it or use the main DMA path.

**We can also fuse the addition into the transfer.** With `nki.lnc.sendrecv_compute` [^fused] and `reduce_op=nl.add`, the DMA engine writes the sum of the two tiles to the destination. We save the separate `tensor_tensor` instruction. Whether we save time depends on the message size.

## Inter-LNC Communication

**Can we change `peer` to 2 to reach another LNC?** No. On both Trainium2 and Trainium3, `nki.lnc.sendrecv` [^swap] addresses only cores 0 and 1 of the same LNC, even with `gpsimd_dma`. AWS documents off-chip access to SBUF and HBM for Trainium2's GPSIMD DMA engines [^nki2]. We couldn't verify the same hardware capability for Trainium3 [^nki3].

**To communicate across LNCs, we use `nki.collectives` [^collectives].** For our four-rank AllReduce [^ar], we specify the *replica group* `[[0, 1, 2, 3]]`. There's no `gpsimd_dma` option here. The CC-Cores [^cc] coordinate the transfers on the chip. If we extend the group across chips, they can also coordinate transfers over NeuronLink.

**The Neuron runtime** uses the Neuron Collective Communication Library (`libnccom`) [^runtime] to coordinate the workers. When the transfer goes over EFA, it also uses [`libfabric`](/distml/gpu-communication/rdma/) and the EFA driver.

**We can run an AllReduce directly in SBUF.** The input and output of `all_reduce` can both reside in HBM or both in SBUF. With SBUF, the next instruction can consume the reduced tile without a load from HBM. Support varies by operation. For example, `collective_permute` [^permute] takes explicit source and destination ranks but requires HBM buffers.

**The collective algorithm determines which transfers the CC-Cores need to schedule.** Recall [Chapter 7](/distml/collective-communication/algorithms/). For a small message, we'd like to minimize the number of rounds. For a large one, we care more about how many bytes we transfer. Let's look at three choices in AWS's Neuron collective library [^algorithms].

* <u>Mesh.</u> Suppose we have four ranks, each with four equal-sized input chunks. Each rank sends chunk 0 to rank 0, chunk 1 to rank 1, and so on, keeping its own chunk. Each rank now sums the four contributions to its chunk. One more round of AllGather gives everyone the result. In *single-step Mesh*, each rank sends its entire input to all three peers and reduces locally. For a 1 MiB input, we send 3 MiB per rank instead of `2 × 3/4 = 1.5 MiB`, but save one round.
* <u>Recursive doubling and halving (RDH).</u> Take 16 Trainium2 chips with four ranks each. For AllGather, group the first rank on each chip with its 15 counterparts. In each round, a rank exchanges all the shards it has so far with a new peer. Its shard count doubles from 1 to 2, 4, 8 and finally 16. The other three groups do the same in parallel. An on-chip exchange gives each rank all 64 shards. ReduceScatter reverses the process.
* <u>KangaRing.</u> Pair up ranks on the same chip and put only one rank of each pair on the ring. For AllGather, that rank can forward a chunk to its local partner and the next rank on the ring with a single read.

<figure>
<a href="/distml/05-accelerator-interconnect/images/22-kangaring.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/22-kangaring.png" width="3840" height="1110" loading="lazy" decoding="async" alt="Rank 0 writes a chunk to rank 1, which reads and forwards it to rank 2. In KangaRing, rank 0 writes to both from one read." />
</a>

<figcaption>

Forwarding one AllGather chunk through two ranks. Each box is one HBM access.

</figcaption>
</figure>

**Why does one fewer read matter?** In a regular ring, rank 0 reads a chunk and writes it to rank 1. Rank 1 reads the same chunk and writes it to rank 2. KangaRing [^algorithms] lets rank 0 duplicate the write in hardware. For this part of AllGather, we go from four HBM accesses to three, saving 25% of the memory traffic. Other rings can reverse the roles of the two local ranks.

## Fine-Grained Kernel Fusion

**Let's go back to the `sendrecv` after AllReduce.** AWS's experimental Transformer decoding kernel [^layer] has two implementations of the same layer. By default, it runs AllReduce in HBM. Setting `sbuf_residual_and_cc=True` keeps the intermediate activations in SBUF through AllReduce and residual addition.

<figure>
<a href="/distml/05-accelerator-interconnect/images/22-residual.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/22-residual.png" width="3840" height="1230" loading="lazy" decoding="async" alt="The HBM path stores the projection, runs AllReduce and reloads the result before adding the residual. The second path uses SBUF through the MLP input." />
</a>

<figcaption>

Following the attention output from the projection to the MLP in AWS's kernel [^layer].

</figcaption>
</figure>

**Take the attention output projection for one token.** We split the attention heads across four TP ranks. Each rank multiplies its heads' outputs by the corresponding rows of the projection weight. For `H = 4096`, every rank produces 4,096 partial sums. Within rank `i`, let core 0 compute the first 2,048, denoted by `aᵢ`, and core 1 compute the remaining 2,048, denoted by `bᵢ`.

<figure>
<a href="/distml/05-accelerator-interconnect/images/22-shards.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/22-shards.png" width="3840" height="1545" loading="lazy" decoding="async" alt="In rank i, cores 0 and 1 compute aᵢ and bᵢ. AllReduce sums each color across the four ranks. A local exchange gives both cores the two sums." />
</a>

<figcaption>

AllReduce sums the shards of each color. A local exchange gives both halves to each core.

</figcaption>
</figure>

* <u>Across ranks.</u> Core 0 on each of the four ranks contributes a blue shard to AllReduce and gets back `a = a₀ + a₁ + a₂ + a₃`. Core 1 on each rank does the same for the orange shards and gets `b`. Each rank now has the entire result `[a, b]`.
* <u>Within a rank.</u> Core 0 has only `a` in its SBUF. Core 1 has only `b`. They exchange the two halves with `sendrecv`. Now each core has `[a, b]` and can add the residual and start the MLP.

**The local gather only fills the missing half.** Below is the one-token case of `_sb2sb_all_reduce_gather` [^transformer], with the layout conversions omitted. Here, `partial` holds the core's 2,048 BF16 partial sums in a `[128, 16]` SBUF tile. We use the same NKI imports as in the RMSNorm example.

```python
import nki.collectives as ncc

group = ncc.ReplicaGroup([[0, 1, 2, 3]])
reduced = nl.ndarray((128, 16), dtype=nl.bfloat16, buffer=nl.sbuf)
ncc.all_reduce(srcs=[partial], dsts=[reduced], op=nl.add, replica_group=group)

core = nl.program_id(0)
peer = 1 - core
full = nl.ndarray((128, 32), dtype=nl.bfloat16, buffer=nl.sbuf)
nisa.tensor_copy(dst=full[:, nl.ds(core * 16, 16)], src=reduced)
lnc.sendrecv(
    src=reduced,
    dst=full[:, nl.ds(peer * 16, 16)],
    send_to_rank=peer,
    recv_from_rank=peer,
)
```

On core 0, `tensor_copy` puts `a` in columns 0–15 of `full`. The `sendrecv` writes `b` directly into columns 16–31. Core 1 does the reverse. Each core sends `2,048 × 2 = 4 KiB` to its peer.

**The two AWS kernels make different DMA choices.** RMSNorm explicitly selects GPSIMD DMA. The Transformer helper [^transformer] uses the default DMA path. After the MLP's down projection, the kernel repeats the same AllReduce and local exchange, adds the residual and writes the layer output back to HBM [^layer].

**Keeping a tile in SBUF saves memory traffic.** The residual addition above depends on the result of AllReduce. To overlap AllReduce with GEMM, we'd need to change the schedule. Here's one way to do it for a larger batch.

* <u>Tile the output.</u> As in [Chapter 17](/distml/kernel-fusion/tile-level-overlapping/), we could split the output by token. Once the first tile has accumulated all its contributions from the local GEMM, the CC-Cores can coordinate its AllReduce while the Tensor Engine computes the next tile.
* <u>Keep both tiles alive.</u> With [double buffering](/distml/kernel-fusion/buffer-management/), the next GEMM can use a different slot. We can reuse the first slot only after its last reader finishes. Smaller tiles save SBUF space but require more collective launches.
* <u>Watch the DMA engines.</u> In [Chapter 20](/distml/kernel-fusion/sm-scheduling/), we set aside SMs or warps for communication. Here the CC-Cores already handle coordination, but loading the next GEMM's inputs and moving the previous tile can still contend for DMA bandwidth [^nki3].

## Performance Evaluation

**The 512-byte RMSNorm exchange favors GPSIMD DMA.** In SemiAnalysis's Trainium3 measurements [^bench], GPSIMD DMA was up to 2.6× as fast as main DMA at 512 bytes. The two paths broke even around 32 KiB. Our 64 KiB `[128, 256]` BF16 tile fits the GPSIMD limit, but it's already past that crossover point.

**Shared HBM adds synchronization to the two copies.** SemiAnalysis [^bench] measured a 10–20% latency overhead for the semaphore barrier relative to their local copy baseline. Direct `sendrecv` was faster than exchanging the tiles through HBM.

**The largest drop in collective bandwidth comes when we leave the chip.** SemiAnalysis [^bench] measured four ranks on one chip, 64 in one server, 128 in one rack and 256 in a Gen1 UltraServer. Here are a few results I'd keep in mind when choosing where to place the TP ranks.

| **What changes?** | **Trainium3 measurement** |
| --- | --- |
| Main DMA message size | Bandwidth reached 572 GB/s at 14 MiB within one LNC. |
| SBUF vs. HBM | On one chip, AllReduce bandwidth was similar up to about 2 MiB. HBM pulled ahead for larger messages. |
| One chip vs. larger groups | Below 16 MiB, the four-rank group achieved roughly 1.5–3× the bandwidth of the larger groups for AllGather, ReduceScatter and AllReduce. |
| NeuronLink vs. EFA | In the two-server tests, NeuronLink achieved about 1.65× the bandwidth of EFA for AllGather, ReduceScatter and AllReduce. |

**Why keep the result in SBUF if the two AllReduces take about the same time?** In the HBM path, the output projection first stores its partial sums to HBM. After AllReduce, we load the result into SBUF for the residual addition. Timing only AllReduce misses both transfers. I'd time the whole layer with `sbuf_residual_and_cc` on and off, including the extra local `sendrecv`.

**Performance measurement is more useful when we know which algorithm ran.** AWS's `nccom-test` [^test] can print the algorithm selected for each message size with `--show-algorithm`. The figure uses AWS's 16-rank FP32 AllReduce example. AWS doesn't specify the chip in this example, so we use it only to illustrate algorithm selection.

<figure>
<a href="/distml/05-accelerator-interconnect/images/22-allreduce.png" aria-label="Open the plot at full resolution">
  <img class="course-diagram" src="/distml/05-accelerator-interconnect/images/22-allreduce.png" width="3840" height="1725" loading="lazy" decoding="async" alt="Mean AllReduce time is near 0.3 ms from 4 bytes through 8 KiB. It rises to 0.69 ms for 2 MiB with RDH and 9.69 ms for 512 MiB with KangaRing." />
</a>

<figcaption>

AWS's 16-rank FP32 AllReduce [timings](https://github.com/uccl-project/uccl/blob/main/distml-course/05-accelerator-interconnect/code/22-allreduce.csv) [^test]. Both axes use a log scale.

</figcaption>
</figure>

Increasing the message size from 4 bytes to 8 KiB changes the time by less than 1 µs. At 2 MiB, we see RDH, and at 32 MiB, we see KangaRing. These are sampled sizes. On a single Trainium3 chip, SemiAnalysis [^bench] saw Mesh for AllReduce at every size they tested.

## Remark

What I find interesting about Trainium is that we can finish an AllReduce and still have to do a local AllGather. In [Chapter 12](/distml/ml-parallelism/tensor-parallelism/), we asked which rank needs which part of a tensor. Here we have to ask the same question again within a rank.

| | NVIDIA GPU | Google TPU | AWS Trainium |
| --- | --- | --- | --- |
| Scale-up | NVLink | ICI | NeuronLink |
| Topology | NVSwitch on GB300 | 3D torus on TPU7x | NeuronSwitch and direct links on Trn3 |
| Kernels | CUDA | Pallas | NKI |
| Offload | Copy engines, NVLS [^nvls] | DMA, SparseCore [^sparse] | DMA, CC-Cores |
| Scale-out | InfiniBand or RoCE | Data center network | EFA |

Before trying to speed up the 4 KiB `sendrecv`, I'd first look at the next operation. Adding a residual is elementwise. Each core could add its own half. If we can also split the next RMSNorm along the hidden dimension, we're back to exchanging just one FP32 number per token! Whether we save the AllGather depends on which columns the next GEMM needs.

## References

[^transformer]: AWS Neuron NKI Library, [Transformer token generation](https://github.com/aws-neuron/nki-library/blob/7c9c5314a94c4e78c706d62c0237f6bfbcd8df3e/src/nkilib_src/nkilib/experimental/transformer/transformer_tkg.py#L61-L87), `_sb2sb_all_reduce_gather` at revision `7c9c531`.
[^t1]: AWS Neuron, [Trainium Architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium.html), first-generation chip specifications.
[^t2]: AWS Neuron, [Trainium2 Architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html), including the Trainium1 and Trainium2 interconnect comparison.
[^t3]: AWS Neuron, [Trainium3 Architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium3.html), compute, memory and NeuronLink bandwidth.
[^efa1]: AWS, [Amazon EC2 Trn1 Instances](https://aws.amazon.com/ec2/instance-types/trn1/), Trn1 and Trn1n network specifications.
[^efa]: Amazon EC2 User Guide, [Elastic Fabric Adapter for AI/ML and HPC workloads on Amazon EC2](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/efa.html), SRD, Neuron Direct RDMA and the per-instance support table.
[^pp]: AWS Neuron, [Train Llama 3 with pipeline parallelism on TorchTitan](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/training/torchtitan/tutorials/tutorial-pipeline-parallel-training.html#how-pipeline-parallelism-works-on-neuron), HBM registration and the receiver-driven handshake.
[^top2]: AWS Neuron, [Amazon EC2 Trn2 Architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trn2-arch.html), intra-instance and inter-instance topology.
[^top3]: AWS Neuron, [Amazon EC2 Trn3 Architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trn3-arch.html), Gen1 and Gen2 connectivity and bandwidth per direction.
[^top1]: AWS Neuron, [Amazon EC2 Trn1/Trn1n Architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trn1-arch.html), 2D torus.
[^algorithms]: AWS Neuron, [Intra-node Collective Communications with AWS Neuron](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/neuron-runtime/explore/intranode-collective-comm.html), Mesh, KangaRing and RDH.
[^cc]: AWS Neuron, [What is Neuron Collective Communication?](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/neuron-runtime/about/collectives.html), CC-Cores, EFA and device RDMA.
[^sr]: AWS Neuron, [Amazon EC2 Trn3SR Architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trn3sr-arch.html), SRAM, tray topology and KV cache transfers.
[^fusion]: Amazon, [Trainium3 UltraServer delivers faster AI training at lower cost](https://www.aboutamazon.com/news/aws/trainium-3-ultraserver-faster-ai-training-lower-cost), Trainium4 and NVLink Fusion.
[^t4]: AWS, [AWS Trainium](https://aws.amazon.com/ai/machine-learning/trainium/), announced Trainium4 targets.
[^lnc]: AWS Neuron, [Logical NeuronCore configuration](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-features/logical-neuroncore-config.html), physical and logical cores.
[^core]: AWS Neuron, [NeuronCore-v4 Architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/neuron-core-v4.html), compute engines.
[^nki3]: AWS Neuron, [Trainium3 Architecture Guide for NKI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium3_arch.html), SBUF, PSUM and DMA traffic shaping.
[^nki2]: AWS Neuron, [Trainium2 Architecture Guide for NKI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html#gpsimd-engine), GPSIMD processors and their integrated DMA engines.
[^norm]: AWS Neuron NKI Library, [RMSNorm for token generation](https://github.com/aws-neuron/nki-library/blob/7c9c5314a94c4e78c706d62c0237f6bfbcd8df3e/src/nkilib_src/nkilib/core/mlp/mlp_tkg/mlp_tkg_rmsnorm.py#L249-L349), hidden-dimension sharding and the GPSIMD exchange.
[^barrier]: AWS Neuron, [`nki.lnc.core_barrier`](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.lnc.core_barrier.html), semaphore synchronization.
[^swap]: AWS Neuron, [`nki.lnc.sendrecv`](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.lnc.sendrecv.html), matching, DMA engines and per-partition limits.
[^helper]: AWS Neuron NKI Library, [`lnc_sendrecv`](https://github.com/aws-neuron/nki-library/blob/7c9c5314a94c4e78c706d62c0237f6bfbcd8df3e/src/nkilib_src/nkilib/core/utils/lnc_sendrecv.py#L23-L60), DMA selection and barrier stalls.
[^lncapi]: AWS Neuron, [`nki.lnc`](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/nki.lnc.html), migration from `nki.isa`.
[^fused]: AWS Neuron, [`nki.lnc.sendrecv_compute`](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.lnc.sendrecv_compute.html), DMA reduction.
[^collectives]: AWS Neuron, [`nki.collectives`](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/nki.collectives.html), multi-rank communication.
[^runtime]: AWS Neuron, [NeuronX Runtime Developer Guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/neuron-runtime/guides/nrt-developer-guide.html), distributed execution with `libnccom` and `libfabric`.
[^ar]: AWS Neuron, [`nki.collectives.all_reduce`](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.collectives.all_reduce.html), HBM and SBUF operands.
[^permute]: AWS Neuron, [`nki.collectives.collective_permute`](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.collectives.collective_permute.html), source and destination pairs.
[^hierarchy]: AWS Neuron, [Inter-node Collective Communications with AWS Neuron](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/neuron-runtime/explore/internode-collective-comm.html), hierarchical AllReduce.
[^layer]: AWS Neuron NKI Library, [Transformer decoding layer](https://github.com/aws-neuron/nki-library/blob/7c9c5314a94c4e78c706d62c0237f6bfbcd8df3e/src/nkilib_src/nkilib/experimental/transformer/transformer_tkg.py#L226-L445), SBUF and HBM implementations of attention, MLP and residual addition.
[^bench]: Kimbo Chen et al., SemiAnalysis, [AWS Challenger: Trainium3 Inference and Microarchitecture Deep Dive](https://newsletter.semianalysis.com/p/trainium3-inferencex), intra-LNC and inter-LNC microbenchmarks, November 2026.
[^test]: AWS Neuron, [NCCOM-TEST User Guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-sys-tools/nccom-test.html), example results with `--show-algorithm`.
[^nvls]: NVIDIA, [NCCL User Guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-nvls-enable), NVLink SHARP (NVLS) offload.
[^sparse]: Google Cloud, [TPU7x performance optimizations](https://docs.cloud.google.com/tpu/docs/ironwood-performance), SparseCore collective offloading.
