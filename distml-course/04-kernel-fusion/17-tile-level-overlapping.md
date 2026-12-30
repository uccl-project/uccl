---
slug: kernel-fusion/tile-level-overlapping
title: "Tile-Level Overlapping"
author: "Dezhen Lu and the UCCL community"
completed: "2026-12"
description: ""
part: 4
order: 2
---

## Introduction

[Two-batch overlapping](/distml/kernel-fusion/two-batch-overlapping/) hides communication behind the computation of another microbatch. That only works when there is a second microbatch, and each kernel still waits for a whole transfer to finish. Tile-level overlapping drops both requirements. Kernels already process matrices in small blocks called **tiles**, so a kernel can start on the first tile that arrives while the rest are still in flight.

Our example is the AllGather followed by a GEMM from [tensor parallelism](/distml/ml-parallelism/tensor-parallelism/). We'll follow it through mKernel [^paper], a library of fused kernels that run computation, NVLink transfers, and RDMA transfers at the same time inside one kernel. FLUX [^flux] and several other libraries use the same idea.

## Tensor tiling and data readiness

Suppose 16 GPUs, 8 on each of two nodes, compute `C = A @ B`. `A` has 32,768 rows and 32,768 columns in BF16. Each GPU starts with 2,048 rows of `A` (128 MiB) and its own 32,768 × 2,048 matrix `B`. It needs all of `A`, so an unfused program runs an AllGather and launches the GEMM afterwards.

The GEMM doesn't need all of `A` at once, though. mKernel divides `C` into tiles of 128 × 256 elements [^tiles], and computing one of them reads just 128 rows of `A` and 256 columns of `B`. Even those rows aren't needed all at once: the kernel moves along the shared dimension 64 columns at a time, and each step multiplies a 128 × 64 block of `A` by a 64 × 256 block of `B` and adds the result to the output tile. In principle, the first step can therefore run as soon as 16 KiB of `A` is ready, instead of the full 2 GiB. In practice, data arrives in somewhat larger blocks, as we'll see under [tile size](#tile-size-and-scheduling).

<figure>
<a href="/distml/04-kernel-fusion/images/17-timeline.png" aria-label="Open the kernel-level and tile-level timelines at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-timeline.png" width="3840" height="1640" loading="lazy" decoding="async" alt="Two timelines. With separate kernels, GEMM starts after the whole AllGather. With tile-level overlapping, compute starts on local tiles right after the first tile arrives, while the remaining NVLink and RDMA transfers continue, and then moves to remote tiles." />
</a>

<figcaption>

AllGather + GEMM with separate kernels and with one fused kernel. Box widths are not to scale.

</figcaption>
</figure>

How the overlap works depends on the direction of the dependency:

* <u>Communication feeds computation:</u> In AllGather + GEMM, the GEMM consumes tiles as they arrive.
* <u>Computation feeds communication:</u> In GEMM + ReduceScatter or GEMM + AllReduce, the transfer consumes output tiles as they are finished.

In both cases, one side produces tiles and the other side consumes them. The GEMM is a good fit because its output tiles are independent and can be computed in any order.

## Producer–consumer pipelines

A fused kernel gives its SMs different jobs. In mKernel's AllGather + GEMM, a few SMs communicate and the others compute [^aggemm]. They run at the same time and share GPU memory. How to choose the split is the topic of the [SM scheduling chapter](/distml/kernel-fusion/sm-scheduling/).

### Receiving tiles

`A` reaches each GPU in two parts. Half of it comes from the 8 GPUs on the same node, the other half from the other node:

1. **Start the network early.** A tiny kernel runs first and asks the CPU proxy to send this GPU's 2,048 rows to one GPU on the other node [^prologue]. The NIC reads the rows directly from `A`, so nothing has to be gathered first.
2. **Gather over NVLink.** Communication SMs copy this GPU's rows to all 8 GPUs of the node with multicast writes.
3. **Republish.** Rows arriving from the other node are multicast to the 8 local GPUs in the same way [^phase2]. Each row crosses the slow network once per node rather than once per GPU.

Meanwhile, the compute SMs run the GEMM. Inside each of them, one warp loads tiles into shared memory while two groups of four warps multiply the tiles loaded earlier. Shared memory holds three input stages [^tiles], so loading can run ahead of the multiplication, and a short delay in arrival doesn't immediately stop the math.

### Sending tiles

GEMM + ReduceScatter reverses the roles. When a compute SM finishes an output tile, it adds the tile directly into the buffer of the GPU that owns those rows [^add]. Several neighboring tiles form a **chunk**. Once all 8 GPUs of the node have added their tiles for a chunk, the owner sends the sum to the other node. The network can thus start long before the last output tile is computed.

## Fine-grained synchronization

With separate kernels, the stream order guarantees that the AllGather is done before the GEMM starts. Inside one kernel nothing does, so every tile needs its own signal. This is the producer side of the NVLink gather, slightly shortened [^gather]:

```cpp
// Communication SM: one 256 × 128 tile of A
tma::load_async(A_smem[warp_id], G.A[G.dev_idx], {global_row_idx, col_idx}, ...);
// ... wait for the load ...
tma::store_async(G.A, A_smem[warp_id], {global_row_idx, col_idx});  // to all 8 GPUs
tma::store_async_wait();
__threadfence_system();
signal_all(G.barrier, {0, global_row_idx, col_idx}, 1);
```

`G.A` is a multicast address, so one store writes the tile to all 8 GPUs, and `signal_all` increments a counter for this tile on all of them. The two lines in between matter. `store_async` returns before the data is written, so the kernel first waits for the store and then issues a system-wide fence. Without them, another GPU could see the counter change and read old data. The consumer waits on the same counter [^load]:

```cpp
// Compute SM: load warp, one 128 × 256 tile of C
for (int red_idx = 0; red_idx < num_iters; red_idx++) {
    if (!is_remote && (red_idx & 1) == 0)
        wait(G.barrier, {0, row_idx / 2, red_idx / 2}, G.dev_idx, 1);
    // ... wait for a free pipeline stage ...
    // ... start loading A[row_idx, red_idx] and B[red_idx, col_idx] ...
    stage = (stage + 1) % globals::PIPELINE_STAGES;
}
```

A communication tile covers 128 columns, or two compute steps, so the loop checks the counter every other step. Each tile is only awaited right before it is used: if column 0 is ready and column 128 isn't, the first two steps proceed.

RDMA writes can't increment these counters with a multicast instruction. Instead, each write has an **arrival flag** in memory that the GPU can poll. How the flag is kept from overtaking its data depends on the [network's ordering guarantees](/distml/gpu-communication/rdma/#ordering-and-completion):

* <u>InfiniBand:</u> The proxy posts the data write and then the flag write on the same connection and relies on the connection to keep them in order [^ibflag]. mKernel also requests PCIe relaxed ordering when it registers its buffers [^relaxed]; the RDMA chapter explains why polling a flag needs extra care in that case.
* <u>AWS EFA:</u> Writes may land out of order, so the sender attaches a number to the data write itself. The receiving proxy sets the flag only after it sees the completion of that write [^efaflag].

Flags also have to be reset between launches, or the next GEMM would mistake old data for new data. The arrival flags store a launch number, the **epoch**, and the kernel waits until a flag equals the current one [^epoch], so they never need to be cleared. The NVLink counters are set back to zero at the end of each launch, after all SMs have finished using them. The [next chapter](/distml/kernel-fusion/signaling/) looks at signaling in more detail.

## Tile size and scheduling

### One size does not fit all

Smaller tiles let the consumer start earlier, but every tile also costs a signal, a wait, and a transfer request. These costs differ widely between shared memory, NVLink, and the network, so mKernel uses a different size at each level. For our example [^tiles][^writes]:

| Step | Block of `A` | Size | Why |
| --- | ---: | ---: | --- |
| Compute load | 128 × 64 | 16 KiB | One step of the GEMM |
| NVLink copy | 256 × 128 | 64 KiB | Four compute loads per signal |
| RDMA write | 128 × 32,768 | 8 MiB | One request per 128 rows |

<figure>
<a href="/distml/04-kernel-fusion/images/17-tiles.png" aria-label="Open the three tile sizes at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-tiles.png" width="3840" height="1280" loading="lazy" decoding="async" alt="A block of 256 rows of A. One RDMA write covers 128 full rows. One NVLink tile covers 256 rows and 128 columns. One compute load covers 128 rows and 64 columns, a quarter of the NVLink tile." />
</a>

<figcaption>

Three tile sizes over the same 256 rows of `A`. Column widths are not to scale.

</figcaption>
</figure>

On a 400 Gb/s NIC, 8 MiB takes about 168 µs, while one compute step takes about 0.6 µs at the peak speed of an H200 SM. Sending each 16 KiB block separately would let the remote tiles start sooner, but would also turn 16 RDMA writes per GPU into 8,192. For remote rows, the compute SMs by default wait until all columns of a 256-row block have been republished, then run through the block without further checks. An optional mode signals every 128 columns instead.

When the producer is the GEMM, tiles have to be combined into larger messages. GEMM + ReduceScatter does this with two shared counters and no central coordinator. Slightly shortened [^rs]:

```cpp
// Compute SM: this tile has been added into the owner GPU's buffer
uint32_t prev = atomicAdd(Rt.comp_gemm_done + flat_chunk, 1u);
if (prev == (uint32_t)(tiles_this_chunk - 1)) {   // last tile on this GPU
    __threadfence_system();
    uint32_t ready_prev = atomicAdd(owner_ready_count, 1u);
    if (ready_prev == (uint32_t)(NUM_DEVICES - 1))  // last of the 8 GPUs
        atomicOr(owner_ready_word, bit);            // the owner may send
}
```

`atomicAdd` returns the value before the increment, so exactly one SM sees `tiles_this_chunk - 1`. That SM finished this GPU's last tile of the chunk, so it increments a second counter on the owner GPU. Whoever brings the second counter to 8 sets a bit that tells the owner's sending SM that the chunk is complete.

### Tile order

Since output tiles are independent, the kernel is free to choose which ones to compute first. mKernel starts with the tiles that use rows from the same node and leaves the rows from the other node for later [^order]. This gives the network time to deliver. On the second node, a loop that simply started at row 0 would do the opposite: it would begin with the remote rows and wait on RDMA while local tiles were ready.

In GEMM + ReduceScatter, the order matters for the same reason. Finishing neighboring tiles together completes a chunk early, while spreading the SMs over the whole matrix would leave every chunk almost done and nothing to send.

## Performance measurement

### How much can be hidden?

Overlap can at best reduce the total from the sum of the two parts to the longer one, so the gain never exceeds 2×, and it is largest when both take the same time. We can estimate both parts for our example, with `M` rows and columns in `A` and `N = M / 16`. Each GPU computes `2 × M × M × N = M³ / 8` floating-point operations and sends `M² / 8` bytes to the other node. Using 989 TFLOPS and 50 GB/s per GPU [^model]:

| M | Network | GEMM, local rows | GEMM, all rows | Best possible speedup | Measured |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 42 µs | 4 µs | 9 µs | 1.21× | 1.04× |
| 8,192 | 168 µs | 35 µs | 69 µs | 1.41× | 1.13× |
| 16,384 | 671 µs | 278 µs | 556 µs | 1.83× | 1.13× |
| 32,768 | 2,684 µs | 2,224 µs | 4,447 µs | 1.60× | 1.34× |

The best possible speedup is (network + GEMM) / max(network, GEMM). It leaves out NVLink time, synchronization, and the SMs given up for communication, and no GEMM reaches the peak rate, so treat it as a guide only.

The model explains why small matrices gain little. Doubling `M` multiplies the computation by eight and the network traffic by four. At `M = 4,096`, the local rows keep the GPU busy for a tenth of the transfer, and tile-level overlapping has almost nothing to hide the network behind. At `M = 32,768`, they cover most of it. For the communication to be hidden completely, the GEMM has to take longer than the transfer, which in this model happens above `M ≈ 19,800`. The model does not explain everything, though: it predicts the largest gain at `M = 16,384`, where the measured result is furthest from the limit.

### Measured results

The last column comes from the mKernel team's measurements on two nodes with eight H200 GPUs each and one 400 Gb/s ConnectX-7 NIC per GPU [^plot]. We did not rerun them for this chapter.

<figure>
<a href="/distml/04-kernel-fusion/images/17-throughput.png" aria-label="Open the AllGather + GEMM throughput chart at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-throughput.png" width="3840" height="1700" loading="lazy" decoding="async" alt="Throughput in TFLOPS per GPU for M of 4,096, 8,192, 16,384 and 32,768. cuBLAS + NCCL: 24, 93, 233, 367. Triton-distributed: 12, 106, 294, 459. FLUX: 21, 75, 186, failed. mKernel: 25, 105, 264, 492." />
</a>

<figcaption>

AllGather + GEMM throughput per GPU. FLUX failed at the largest size. Data: mKernel repository.

</figcaption>
</figure>

mKernel beats separate cuBLAS and NCCL calls at every size, by up to 1.34×. Fusing the kernels isn't enough by itself, though. Triton-distributed also overlaps at the tile level and is slightly faster than mKernel at `M = 8,192` and 11% faster at `M = 16,384`, while FLUX is slower than the separate calls at all three sizes it completed. The implementation matters as much as the idea.

### Finding the bottleneck

A profiler shows a fused kernel as one long box, so it can't tell us whether the SMs were computing or waiting. mKernel provides environment variables that turn off one part at a time [^skip]:

* `AG_GEMM_SKIP_COMPUTE=1` leaves only the communication.
* `AG_GEMM_SKIP_REMOTE_COMPUTE=1` computes only the tiles that don't need the network.
* `AG_GEMM_SKIP_PHASE2=1` skips republishing the remote rows. It has to be combined with the previous switch, since the remote tiles would otherwise wait forever.

The results of these runs are wrong, but their times are useful. If the full kernel takes about as long as communication alone, communication is the bottleneck, and larger transfers or more communication SMs may help. If it takes much longer than both the communication-only run and a plain GEMM, tiles are probably arriving in the wrong order or too late.

## Remark

Tile-level overlapping turns a collective and a GEMM into one pipeline: a tile is used as soon as it is ready, and a signal per tile replaces the kernel boundary. It needs no second microbatch, unlike TBO, but it requires writing a new kernel for every pair of operations, and it helps little when the matrix is small. The next three chapters look at the parts of this pipeline: [signaling](/distml/kernel-fusion/signaling/), [buffer management](/distml/kernel-fusion/buffer-management/), and [SM scheduling](/distml/kernel-fusion/sm-scheduling/).

## References

[^aggemm]: mKernel, `760bbd8`, [AllGather + GEMM kernel](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu).
[^tiles]: mKernel, `760bbd8`, [tile shapes and pipeline depth](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/operators/ag_gemm/ag_gemm.cuh#L81-L97).
[^gather]: mKernel, `760bbd8`, [NVLink gather loop](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L52-L83).
[^load]: mKernel, `760bbd8`, [compute load loop](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L370-L401).
[^phase2]: mKernel, `760bbd8`, [republishing tiles received over RDMA](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L115-L179).
[^order]: mKernel, `760bbd8`, [local tiles before remote tiles](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L217-L259).
[^writes]: mKernel, `760bbd8`, [one RDMA write per 128-row block](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/operators/ag_gemm/ag_gemm.cuh#L208-L290).
[^prologue]: mKernel, `760bbd8`, [posting the RDMA writes before the fused kernel](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L555-L642).
[^rs]: mKernel, `760bbd8`, [per-chunk completion counters in GEMM + ReduceScatter](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/gemm_rs.cu#L903-L947).
[^ibflag]: mKernel, `760bbd8`, [data write followed by a flag write](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/comm/internode/proxy.h#L1032-L1037).
[^efaflag]: mKernel, `760bbd8`, [flag set by the receiving proxy on EFA](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/comm/internode/proxy_efa.h#L1040-L1070).
[^epoch]: mKernel, `760bbd8`, [waiting for the current epoch](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/operators/ag_gemm/ag_gemm.cuh#L157-L173).
[^skip]: mKernel, `760bbd8`, [switches that skip one phase](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/operators/ag_gemm/ag_gemm.cuh#L476-L499).
[^model]: mKernel, `760bbd8`, [cost model used to label the plots](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/plots/plot_tflops_efa.py#L55-L126).
[^relaxed]: mKernel, `760bbd8`, [buffer registration with relaxed ordering](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/comm/internode/session.h#L378-L385).
[^add]: mKernel, `760bbd8`, [adding an output tile into the owner GPU's buffer](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/gemm_rs.cu#L70-L97).
[^plot]: mKernel, `760bbd8`, [AllGather + GEMM on ConnectX-7](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/plots/ag_gemm_cx7.png).
[^paper]: Ziming Mao et al., [mKernel: Fast Multi-GPU, Multi-Node Fused Kernels](https://arxiv.org/abs/2609.13585), 2026.
[^flux]: Li-Wen Chang et al., [FLUX: Fast Software-based Communication Overlap On GPUs Through Kernel Fusion](https://arxiv.org/abs/2406.06858), 2024.
