---
slug: zh/kernel-fusion/tile-level-overlapping
title: "Tile 级重叠"
author: "Dezhen Lu 与 UCCL 社区"
completed: "2026-12"
description: ""
language: zh
part: 4
order: 2
---

## 简介

[双批次重叠（TBO）](/distml/zh/kernel-fusion/two-batch-overlapping/) 用另一个 microbatch 的计算来掩盖通信。它要求有第二个 microbatch，而且每个 kernel 仍要等整次传输结束。Tile 级重叠去掉了这两个限制。kernel 本来就把矩阵分成叫做 **tile** 的小块来处理，所以第一个 tile 一到就可以开始计算，其余的 tile 继续传输。

本章的例子是 [tensor parallelism](/distml/zh/ml-parallelism/tensor-parallelism/) 里的 AllGather 加 GEMM。我们跟着 mKernel [^paper] 的实现来看。mKernel 是一个融合 kernel 库，让计算、NVLink 传输和 RDMA 传输在同一个 kernel 里同时进行。FLUX [^flux] 和其他一些库也用了同样的思路。

## 张量切分与数据就绪

假设有 16 张 GPU，分在两个节点上，每个节点 8 张，一起计算 `C = A @ B`。`A` 有 32,768 行、32,768 列，数据类型是 BF16。每张 GPU 一开始持有 `A` 的 2,048 行（128 MiB），以及自己的一份 32,768 × 2,048 的矩阵 `B`。它需要完整的 `A`，所以不融合的程序会先跑 AllGather，再启动 GEMM。

但 GEMM 并不是一开始就需要整个 `A`。mKernel 把 `C` 分成 128 × 256 的 tile [^tiles]，计算其中一个只要读 `A` 的 128 行和 `B` 的 256 列。这些行也不必一次到齐：kernel 沿着公共维度每次前进 64 列，每一步把 `A` 的一个 128 × 64 的块和 `B` 的一个 64 × 256 的块相乘，再累加到输出 tile 上。因此原则上，只要 `A` 有 16 KiB 就绪，第一步就能开始，不用等全部 2 GiB。实际到达的数据块会大一些，[tile 大小](#tile-大小与调度)一节会讲到。

<figure>
<a href="/distml/04-kernel-fusion/images/17-timeline.png" aria-label="查看 kernel 级与 tile 级时间线的完整大图">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-timeline.png" width="3840" height="1640" loading="lazy" decoding="async" alt="两条时间线。分开的 kernel 要等整个 AllGather 结束才开始 GEMM。Tile 级重叠时，第一个 tile 到达后就开始计算本节点的 tile，其余的 NVLink 和 RDMA 传输同时进行，之后再计算远端的 tile。" />
</a>

<figcaption>

分开的 kernel 与单个融合 kernel 执行 AllGather + GEMM。方框宽度不按比例。

</figcaption>
</figure>

重叠的方式取决于依赖的方向：

* <u>通信供给计算：</u>在 AllGather + GEMM 中，tile 到一个，GEMM 就用一个。
* <u>计算供给通信：</u>在 GEMM + ReduceScatter 或 GEMM + AllReduce 中，输出 tile 算完一个，就可以传一个。

两种情况都是一方生产 tile，另一方消费 tile。GEMM 很适合这样做，因为它的输出 tile 互相独立，按什么顺序算都可以。

## 生产者—消费者流水线

融合 kernel 会给 SM 分配不同的工作。在 mKernel 的 AllGather + GEMM 里，少数 SM 负责通信，其余的负责计算 [^aggemm]。它们同时运行，共享 GPU 显存。两边各分多少 SM，留到 [SM 调度一章](/distml/zh/kernel-fusion/sm-scheduling/)再讲。

### 接收 tile

`A` 分两部分到达每张 GPU：一半来自同节点的 8 张 GPU，另一半来自另一个节点。

1. **尽早启动网络传输。** 先运行一个很小的 kernel，让 CPU proxy 把这张 GPU 的 2,048 行发给另一个节点上的一张 GPU [^prologue]。网卡直接从 `A` 里读数据，不用先做汇集。
2. **通过 NVLink 汇集。** 通信 SM 用 multicast 写，把这张 GPU 的行复制到本节点的 8 张 GPU 上。
3. **再次分发。** 从另一个节点收到的行，也用同样的方式 multicast 给本节点的 8 张 GPU [^phase2]。这样，每一行只为每个节点走一次较慢的网络，而不是为每张 GPU 走一次。

与此同时，计算 SM 在执行 GEMM。在每个计算 SM 里，一个 warp 把 tile 读进共享内存，另外两组、每组四个 warp，负责把之前读好的 tile 相乘。共享内存能放三级输入 [^tiles]，所以读取可以跑在乘法前面，tile 稍微晚到一点也不会马上让计算停下来。

### 发送 tile

GEMM + ReduceScatter 的角色正好相反。计算 SM 算完一个输出 tile 后，直接把它累加到拥有这些行的 GPU 的缓冲区里 [^add]。相邻的几个 tile 组成一个 **chunk**。等本节点的 8 张 GPU 都累加完自己在这个 chunk 里的 tile，拥有它的 GPU 就把总和发往另一个节点。这样，网络传输远在最后一个输出 tile 算完之前就能开始。

## 细粒度同步

使用分开的 kernel 时，stream 的顺序保证 AllGather 完成之后 GEMM 才开始。在同一个 kernel 内部没有这种保证，所以每个 tile 都需要自己的信号。下面是 NVLink 汇集的生产者一侧，略有删减 [^gather]：

```cpp
// Communication SM: one 256 × 128 tile of A
tma::load_async(A_smem[warp_id], G.A[G.dev_idx], {global_row_idx, col_idx}, ...);
// ... wait for the load ...
tma::store_async(G.A, A_smem[warp_id], {global_row_idx, col_idx});  // to all 8 GPUs
tma::store_async_wait();
__threadfence_system();
signal_all(G.barrier, {0, global_row_idx, col_idx}, 1);
```

`G.A` 是一个 multicast 地址，所以一次写入就把 tile 写到 8 张 GPU 上；`signal_all` 则在这 8 张 GPU 上把这个 tile 的计数器加一。中间的两行很重要。`store_async` 返回时数据还没有写完，所以 kernel 要先等写入完成，再执行一次系统级 fence。少了它们，别的 GPU 可能已经看到计数器变化，读到的却是旧数据。消费者等的是同一个计数器 [^load]：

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

一个通信 tile 有 128 列，对应两个计算步，所以循环每隔一步检查一次计数器。每个 tile 都是临到使用时才等：如果第 0 列开始的 tile 已就绪，而第 128 列开始的还没有，前两步照样可以执行。

RDMA 写入没法用 multicast 指令去增加这些计数器。每次写入都对应一个**到达标志**，放在 GPU 能轮询的内存里。怎样保证标志不会早于数据，取决于[网络的顺序保证](/distml/zh/gpu-communication/rdma/#操作顺序与完成通知)：

* <u>InfiniBand：</u>proxy 在同一个连接上先提交数据写入，再提交标志写入，依靠连接来保持它们的顺序 [^ibflag]。mKernel 注册缓冲区时还请求了 PCIe 宽松排序 [^relaxed]；RDMA 一章解释过，为什么这时轮询标志需要格外小心。
* <u>AWS EFA：</u>写入可能乱序到达，所以发送方在数据写入本身附带一个编号。接收方的 proxy 看到这次写入完成之后，才设置标志 [^efaflag]。

两次启动之间还要重置标志，否则下一次 GEMM 会把旧数据当成新数据。到达标志里存的是启动编号，叫做 **epoch**，kernel 会一直等到标志等于当前的编号 [^epoch]，所以这些标志不用清零。NVLink 计数器则在每次启动的末尾、所有 SM 都用完之后清零。[下一章](/distml/zh/kernel-fusion/signaling/)会更详细地讲信号机制。

## Tile 大小与调度

### 不同环节用不同大小

Tile 越小，消费者就能越早开始，但每个 tile 都要付出一次信号、一次等待和一次传输请求的代价。这些代价在共享内存、NVLink 和网络上相差很大，所以 mKernel 在每一层用不同的大小。在我们的例子里 [^tiles][^writes]：

| 环节 | `A` 的块 | 大小 | 原因 |
| --- | ---: | ---: | --- |
| 计算读取 | 128 × 64 | 16 KiB | GEMM 的一步 |
| NVLink 复制 | 256 × 128 | 64 KiB | 每个信号对应四次计算读取 |
| RDMA 写入 | 128 × 32,768 | 8 MiB | 每 128 行一个请求 |

<figure>
<a href="/distml/04-kernel-fusion/images/17-tiles.png" aria-label="查看三种 tile 大小的完整大图">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-tiles.png" width="3840" height="1280" loading="lazy" decoding="async" alt="A 的 256 行。一次 RDMA 写入覆盖完整的 128 行。一个 NVLink tile 覆盖 256 行、128 列。一次计算读取覆盖 128 行、64 列，是 NVLink tile 的四分之一。" />
</a>

<figcaption>

同样的 256 行 `A` 上的三种 tile 大小。列宽不按比例。

</figcaption>
</figure>

在 400 Gb/s 的网卡上，传 8 MiB 大约要 168 µs；按 H200 单个 SM 的峰值速度，一个计算步大约只要 0.6 µs。如果把每个 16 KiB 的块单独发送，远端 tile 能更早开始，但每张 GPU 的 RDMA 写入也会从 16 次变成 8,192 次。对于远端的行，计算 SM 默认等一个 256 行的块全部重新分发完，再一口气算完这一块，中间不再检查。另有一个可选模式，每 128 列发一次信号。

当生产者是 GEMM 时，要把多个 tile 合并成更大的消息。GEMM + ReduceScatter 用两个共享计数器来做，不需要专门的协调者。下面的代码略有删减 [^rs]：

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

`atomicAdd` 返回加一之前的值，所以恰好只有一个 SM 会看到 `tiles_this_chunk - 1`。它完成的是这张 GPU 在该 chunk 里的最后一个 tile，于是由它把拥有者 GPU 上的第二个计数器加一。谁让第二个计数器达到 8，谁就设置一个比特，告诉拥有者的发送 SM：这个 chunk 已经完整。

### Tile 的顺序

输出 tile 互相独立，所以先算哪些可以由 kernel 自己决定。mKernel 先算用到本节点数据的 tile，把用到另一个节点数据的留到后面 [^order]，给网络留出传输时间。在第二个节点上，如果循环简单地从第 0 行开始，结果会正好相反：它会先算远端的行，本地 tile 明明已经就绪，却在等 RDMA。

在 GEMM + ReduceScatter 中，顺序同样重要。把相邻的 tile 一起算完，就能早点凑齐一个 chunk；如果让 SM 分散到整个矩阵上，每个 chunk 都会只差一点，却没有一个可以发送。

## 性能测量

### 最多能掩盖多少

重叠最多能把总时间从两部分之和降到较长的那一部分，所以收益不会超过 2 倍，并且在两部分时间相等时最大。我们可以为上面的例子估算这两部分，设 `A` 有 `M` 行 `M` 列，`N = M / 16`。每张 GPU 要做 `2 × M × M × N = M³ / 8` 次浮点运算，并向另一个节点发送 `M² / 8` 字节。按每张 GPU 989 TFLOPS 和 50 GB/s 计算 [^model]：

| M | 网络 | GEMM，本节点的行 | GEMM，全部行 | 理论最大加速 | 实测 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 42 µs | 4 µs | 9 µs | 1.21× | 1.04× |
| 8,192 | 168 µs | 35 µs | 69 µs | 1.41× | 1.13× |
| 16,384 | 671 µs | 278 µs | 556 µs | 1.83× | 1.13× |
| 32,768 | 2,684 µs | 2,224 µs | 4,447 µs | 1.60× | 1.34× |

理论最大加速等于（网络 + GEMM）/ max（网络, GEMM）。它没有计入 NVLink 时间、同步开销和让给通信的 SM，而且实际的 GEMM 也达不到峰值速度，所以只能当作参考。

这个模型能解释为什么小矩阵收益小。`M` 翻倍时，计算量变成 8 倍，网络流量变成 4 倍。`M = 4,096` 时，本节点的行只够 GPU 忙完传输时间的十分之一，几乎没有计算可以用来掩盖网络。到了 `M = 32,768`，它们已经能盖住大部分传输。要完全掩盖通信，GEMM 的时间必须比传输更长，在这个模型里，这发生在 `M ≈ 19,800` 以上。不过模型解释不了全部结果：它预测 `M = 16,384` 时收益最大，而这一行的实测离上限最远。

### 实测结果

表中最后一列来自 mKernel 团队的测量，环境是两个节点，每个节点 8 张 H200，每张 GPU 配一块 400 Gb/s 的 ConnectX-7 网卡 [^plot]。我们没有为本章重新测量。

<figure>
<a href="/distml/04-kernel-fusion/images/17-throughput.png" aria-label="查看 AllGather + GEMM 吞吐图的完整大图">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-throughput.png" width="3840" height="1700" loading="lazy" decoding="async" alt="M 为 4,096、8,192、16,384 和 32,768 时每张 GPU 的吞吐，单位 TFLOPS。cuBLAS + NCCL：24、93、233、367。Triton-distributed：12、106、294、459。FLUX：21、75、186、失败。mKernel：25、105、264、492。" />
</a>

<figcaption>

AllGather + GEMM 每张 GPU 的吞吐。FLUX 在最大尺寸上运行失败。数据来自 mKernel 仓库。

</figcaption>
</figure>

mKernel 在每个尺寸上都比分开调用 cuBLAS 和 NCCL 快，最多快到 1.34 倍。但只把 kernel 融合起来还不够。Triton-distributed 同样做 tile 级重叠，它在 `M = 8,192` 时比 mKernel 略快，在 `M = 16,384` 时快 11%；FLUX 在它跑完的三个尺寸上都比分开调用慢。具体实现和思路一样重要。

### 找出瓶颈

在 profiler 里，融合 kernel 只是一个长方框，看不出 SM 是在计算还是在等待。mKernel 提供了一些环境变量，可以每次关掉一部分 [^skip]：

* `AG_GEMM_SKIP_COMPUTE=1` 只保留通信。
* `AG_GEMM_SKIP_REMOTE_COMPUTE=1` 只计算不需要网络数据的 tile。
* `AG_GEMM_SKIP_PHASE2=1` 跳过远端行的重新分发。它必须和上一个开关一起用，否则远端 tile 会永远等下去。

这样跑出来的计算结果是错的，但时间很有用。如果完整 kernel 的时间和只做通信差不多，瓶颈就是通信，可以试试更大的传输块或更多的通信 SM。如果它比只做通信和单独的 GEMM 都慢很多，多半是 tile 到达的顺序不对，或者到得太晚。

## 小结

Tile 级重叠把一个集合通信和一个 GEMM 变成了一条流水线：tile 一就绪就被使用，每个 tile 的信号取代了 kernel 之间的边界。和 TBO 不同，它不需要第二个 microbatch，但每一对操作都要专门写一个新的 kernel，而且矩阵较小时收益不大。接下来的三章会分别介绍这条流水线的各个部分：[信号机制](/distml/zh/kernel-fusion/signaling/)、[缓冲区管理](/distml/zh/kernel-fusion/buffer-management/)和 [SM 调度](/distml/zh/kernel-fusion/sm-scheduling/)。

## 参考资料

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
