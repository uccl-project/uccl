---
slug: zh/kernel-fusion/tile-level-overlapping
title: "Tile 级重叠"
author: "Dezhen Lu、Yang Zhou 与 UCCL 社区"
completed: "2026-12"
description: ""
language: zh
part: 4
order: 2
---

## 简介

回顾第 16 章的[双批次重叠（TBO）](/distml/zh/kernel-fusion/two-batch-overlapping/) [^tbo]。我们一边分发 microbatch A 的 token，一边计算 microbatch B 的 attention。这样就能让不同 microbatch 的计算和通信重叠。
不过，随着 GPU 算力和 HBM 带宽的提升，kernel 启动和跨 microbatch 同步的开销变得更加明显。TBO 的粒度较粗，每个 microbatch 可能需要几百个 token 才能抵消这些开销。

现在我们来看看单个 microbatch 内部。假设分给某个专家的前 128 个 token 已经到了，我们就可以先计算这 128 个 token。
GEMM 本来就会把输出矩阵分成许多小块，每一块叫作一个 *tile*。只要计算一个 tile 所需的输入就绪了，我们就可以开始计算，同时继续接收其他 tile 的输入。这就是 *tile 级重叠* [^flux]。即使只有一个 microbatch，我们也能让计算和通信重叠。
在这么细的粒度下，为每个 tile 单独启动和同步 kernel 的开销往往太大。需要跨 NVLink 域通信时，我们通常用 [IBGDA](/distml/zh/gpu-communication/ibgda/) 让 GPU 主动发起传输。

我还想澄清一点，tile 级重叠并不一定需要用到 megakernel。例如，megakernel 可以将整个前向过程 [^together] 融合到一个 kernel 中，但也可能给 GPU 的指令缓存 [^muse] 带来压力。tile 级重叠是一种 kernel 编程方式，让计算和通信重叠，从而隐藏通信开销。

我们以[第 12 章](/distml/zh/ml-parallelism/tensor-parallelism/)的 MLP 为例，看看融合 kernel 库 mKernel [^paper] 如何将 AllGather 与列并行 GEMM 重叠。对于行并行 GEMM，我们会介绍两种情况：在 Megatron SP 中与 ReduceScatter 重叠，在常规 TP 中与 AllReduce 重叠。最后，我们会比较 mKernel 和 cuBLAS + NCCL 在这三个算子上的性能。

## AllGather + GEMM

Megatron SP 按行切分激活矩阵 `A`，列并行 GEMM 则按列切分权重矩阵 `B`。要计算 `C = A @ B`，每张 GPU 都需要完整的 `A`，但只需要 `B` 中自己负责的那些列。

**硬件配置与矩阵形状：** 假设我们有两个节点，每个节点有 8 张 GPU，编号从 0 到 7。`A`、`B` 和 `C` 的完整形状都是 `32,768 × 32,768`（行数 × 列数），两个输入矩阵都用 BF16。

* <u>激活：</u> `A` 的每一行对应一个 token。每张 GPU 一开始持有连续的 `32,768 / 16 = 2,048` 行（128 MiB），AllGather 后就有了完整的 `A`（2 GiB）。
* <u>权重和输出：</u> 每张 GPU 持有 `B` 中连续的 2,048 列，并计算 `C` 中对应的 2,048 列。图中每个竖条代表一张 GPU 负责的 `32,768 × 2,048` 分片。

<figure>
<a href="/distml/04-kernel-fusion/images/17-tiles.png" aria-label="查看 AllGather + GEMM 高清大图">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-tiles.png" width="3840" height="2150" loading="lazy" decoding="async" alt="AllGather 让 16 张 GPU 都拿到完整的 A。每张 GPU 负责 B 和 C 中对应的列。虚线将完整矩阵中的位置与下方的放大图相连。GPU 1 从 GPU 0 发来的 NVLink tile 中加载一个 128 × 64 的输入块，与 64 × 256 的权重块相乘，累加 512 步得到一个 128 × 256 的输出 tile。" />
</a>

<figcaption>

AllGather + GEMM：节点 0 的 GPU 1 用 GPU 0 发来的激活与自己的权重分片相乘。

</figcaption>
</figure>

**计算第一个输出 tile：** 我们来看节点 0 的 GPU 1。它负责 `B` 和 `C` 的第 2,048 到 4,095 列。要计算自己的第一个输出 tile `C[:128, 2048:2304]`，它已经有了对应的权重，但 `A` 的前 128 行在 GPU 0 上，需要通过 NVLink 传过来。

* <u>第一步：</u> 图中 `256 × 128` 的 NVLink tile 包含 4 个输入块，每个块覆盖 128 个 token，每个 token 取 64 个特征。GPU 1 加载左上角的 `128 × 64` 输入块 [^tiles]（16 KiB），与本地的 `64 × 256` 权重块 `B[:64, 2048:2304]` 相乘。
* <u>后续步骤：</u> 每一步在 `A` 中向右移动 64 列，在 `B` 中向下移动 64 行。把 `32,768 / 64 = 512` 次矩阵乘法的结果累加起来，就得到一个完整的 `128 × 256` 输出 tile。

**两个节点之间的 AllGather：** `A` 的前 256 行一开始在节点 0 的 GPU 0 上，16 张 GPU 都需要这些行。

* <u>跨节点：</u> mKernel 每次通过 RDMA 写 [^writes] 发送完整的 128 行，即 `128 × 32,768 × 2 = 8 MiB`。因此，节点 0 的 GPU 0 分两次把前 256 行发给节点 1 的 GPU 0。
* <u>节点 0 内：</u> 与此同时，GPU 0 通过 NVLink [^gather] 将这些行组播给节点 0 的 8 张 GPU，每次发送一个 `256 × 128` 的 tile（64 KiB）。GPU 1 收到第一个 tile 就能开始计算。
* <u>节点 1 内：</u> 两次写入的数据都到达后，节点 1 的 GPU 0 再把同样的 tile 组播 [^phase2] 给本节点的 8 张 GPU。这样就不用再为另外 7 张 GPU 单独发起 RDMA 写了。

**为什么一次发 8 MiB？** 如果把每个 16 KiB 的块单独发送，每张 GPU 就要发起 `128 MiB / 16 KiB = 8,192` 次 RDMA 写。改成一次发 8 MiB，只要 16 次就能写完这些数据。这样能减少 proxy 和网卡的工作量，代价是接收方要等更久才能拿到第一个块。

**重叠 AllGather 和 GEMM：** 如果在同一条 CUDA stream 上先后启动两个独立的 kernel，GEMM 就得等整个 AllGather 结束。使用 mKernel 时，两个节点一边通过网卡交换各自持有的那一半 `A`，一边用本地的行做计算。

* <u>尽早启动 RDMA：</u> mKernel 采用基于 proxy 的 IBGDA，先用一个小 kernel [^prologue] 把 RDMA 写请求放进 CPU proxy 的队列，无需等待 NVLink 传输。网卡传输数据时，主 kernel [^aggemm] 让一部分 SM 负责 NVLink 通信，其余 SM 负责 GEMM。
* <u>先算本地的行：</u> 如果两个节点都从第 0 行开始算，节点 1 就得等节点 0 发来数据。由于输出 tile 之间相互独立，mKernel [^order] 在节点 0 上先算 `C` 的第 0 到 16,383 行，在节点 1 上先算第 16,384 到 32,767 行，给 RDMA 留出传输另一半 `A` 的时间。

<figure>
<a href="/distml/04-kernel-fusion/images/17-timeline.png" aria-label="查看 AllGather + GEMM 时间线高清大图">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-timeline.png" width="3840" height="1440" loading="lazy" decoding="async" alt="一个小的 GPU kernel 将 RDMA 写请求放入队列。CPU proxy 在融合 kernel 启动前就开始向网卡提交请求。NVLink 先分发本地的行，GPU 在接收远端行的同时计算本地的行。" />
</a>

<figcaption>

AllGather + GEMM：RDMA 可以先于 NVLink 启动，与本地行的计算重叠。

</figcaption>
</figure>

### 依赖与同步

**GPU 1 什么时候能读一个 tile？** 回到节点 0 上 GPU 1 的第一个输出 tile。GPU 0 是第一个 NVLink tile 的*生产者*，GPU 1 上的 GEMM 是*消费者*。GPU 1 得等 GPU 0 发出信号后才能读取这个 tile。

* <u>生产者：</u> GPU 0 上的通信 SM [^gather] 通过 Tensor Memory Accelerator（TMA）将共享内存中的 tile 组播给 8 张 GPU。由于写入是异步的，通信 SM 需要先等写入完成，再执行系统级内存栅栏，最后将 8 张 GPU 上这个 tile 的计数器各加一。

```cpp
tma::store_async(G.A, A_smem[warp_id], {global_row_idx, col_idx});
tma::store_async_wait();
__threadfence_system();
signal_all(G.barrier, {0, global_row_idx, col_idx}, 1);
```

* <u>消费者：</u> GPU 1 上负责加载数据的 warp [^load] 等对应的计数器变成 1 后才读取输入。一个 NVLink tile 在行方向上覆盖两个 128 行的块，在列方向上覆盖两个 64 列的计算步。这就是下面简化后的循环中两次除以 2 的原因。

```cpp
// Local rows only. row_idx counts 128-row blocks of A.
for (int red_idx = 0; red_idx < num_iters; ++red_idx) {
    if (red_idx % 2 == 0)
        wait(G.barrier, {0, row_idx / 2, red_idx / 2}, G.dev_idx, 1);
    // Load the next 64 columns of A and 64 rows of B into shared memory.
}
```

**远端的行什么时候就绪？** 现在来看节点 1 上 `A` 的前 256 行。GPU 0 等到两个 RDMA 到达标志 [^phase2] 都等于本次 kernel 的启动编号，即 *epoch* [^epoch]，再把这 256 行分成 `32,768 / 128 = 256` 个 tile，通过 NVLink 组播。GPU 1 什么时候可以开始用这些行做计算呢？

* <u>默认设置：</u> 这 256 个 tile 共用一个计数器 [^remote]。GPU 1 要等全部 256 个 tile 到齐，才能开始用这 256 行做计算。
* <u>按 tile 等待：</u> 设置 `AG_GEMM_REMOTE_READY_PER_COL=1` [^skip] 后，每个 NVLink tile 都有自己的计数器。`A[:256, :128]` 一到，GPU 1 就可以将它与本地 `B` 分片的前 128 行相乘。与此同时，GPU 0 可以继续组播其余的 tile。

**数据和信号的顺序：** 节点 1 上的 GPU 0 怎么知道每个 128 行的数据块已经可以组播了呢？

* <u>InfiniBand：</u> 发送端的 CPU proxy [^ibflag] 在同一条 RC QP 上依次提交两次 RDMA 写，先写 8 MiB 的数据，再写 4 字节的到达标志。
* <u>AWS EFA：</u> 两次写入可能乱序到达。发送方用 `write-with-imm` 携带数据块的编号，接收方的 proxy [^efaflag] 轮询到这次写入的完成通知后再设置对应的标志。

## GEMM + ReduceScatter

第 12 章介绍的行并行下投影与 AllGather + GEMM 的依赖关系正好相反。GEMM 每算出一个 tile 的部分和，ReduceScatter 就可以开始归约这个 tile。

**硬件配置与矩阵形状：** 我们仍然用这 16 张 GPU，这次按列切分 `A`，按行切分 `B`。

* <u>输入：</u> 每张 GPU 持有 `A` 的一个 `32,768 × 2,048` 分片和 `B` 中对应的 `2,048 × 32,768` 分片。
* <u>输出：</u> 每张 GPU 为 `C` 的每个元素算出一个部分和。ReduceScatter 将 16 张 GPU 的部分和逐元素相加，再让每张 GPU 只保留自己负责的那部分 `C`。

<figure>
<a href="/distml/04-kernel-fusion/images/17-row-parallel.png" aria-label="查看 GEMM + ReduceScatter 高清大图">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-row-parallel.png" width="3840" height="1940" loading="lazy" decoding="async" alt="节点 0 的 GPU 1 持有 A 的第二个列分片和 B 的第二个行分片，两者相乘得到 C 中每个元素的部分和。下方的放大图展示了 4 个相邻的 tile 如何组成一个 chunk。" />
</a>

<figcaption>

GEMM + ReduceScatter：GPU 1 为每个输出 tile 计算部分和。

</figcaption>
</figure>

**从 tile 到 chunk：** 我们来看节点 0 上的 GPU 1。

* <u>计算一个 tile：</u> GPU 1 每次将一个 `128 × 64` 的输入块与一个 `64 × 256` 的权重块相乘。由于它只持有 2,048 列输入，累加 `2,048 / 64 = 32` 步就能算出一个 `128 × 256` 的部分和 tile [^chunks]。
* <u>合并 tile：</u> 为了减少 RDMA 请求数，mKernel 将同一行块中相邻的 tile 合成一个 *chunk*。在这个例子中，4 个 tile 组成一个 `128 × 1,024` 的 chunk，用 BF16 存储时占 `128 × 1,024 × 2 = 256 KiB`。

**两个节点之间的 ReduceScatter：** 假设这个 chunk 的最终结果由节点 1 上的 GPU 0 保留。在每个节点内，GPU 0 负责汇总本节点上各张 GPU 为这个 chunk 算出的部分和。我们把 GPU 0 称为这个 chunk 在本节点的 *owner*。

* <u>节点内：</u> 每张 GPU 算完一个 tile，就把自己的部分和 [^add] 累加到 GPU 0 的缓冲区。等 8 张 GPU 都贡献了这 4 个 tile，GPU 0 就得到了本节点的部分和。
* <u>跨节点：</u> 节点 0 上的 GPU 0 通过 RDMA 将本节点的部分和 `s₀` [^send] 发给节点 1 上的 GPU 0。接收方将 `s₀` 与本节点的部分和 `s₁` [^reduce] 相加得到 `y`，与此同时，其他 SM 可以继续计算后面的 tile。

<figure>
<a href="/distml/04-kernel-fusion/images/17-reducescatter.png" aria-label="查看 GEMM + ReduceScatter 高清大图">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-reducescatter.png" width="3840" height="1390" loading="lazy" decoding="async" alt="每个节点把 8 张 GPU 的部分和累加到 GPU 0 的缓冲区。节点 0 将 256 KiB 的部分和发给节点 1，后者的 GPU 0 将两者相加。" />
</a>

<figcaption>

GEMM + ReduceScatter：只有节点 1 上的 GPU 0 保留这个 chunk 的最终结果。

</figcaption>
</figure>

**为什么要用两级计数器？** 只有当 8 张 GPU 都贡献了各自的 4 个 tile 后，GPU 0 才能发送这个 chunk。如果每算完一个 tile 就给 GPU 0 上的计数器加一，另外 7 张 GPU 合计要通过 NVLink 更新这个计数器 `7 × 4 = 28` 次。mKernel [^rs] 先在每张 GPU 上统计 tile 数，这样每个 chunk 只需跨 GPU 更新计数器 7 次。

```cpp
// Each GPU counts its own tiles. The owner counts GPUs.
if (atomicAdd(local_tiles_done, 1) == tiles_per_chunk - 1) {
    __threadfence_system();
    if (atomicAdd(owner_gpus_done, 1) == gpus_per_node - 1)
        atomicOr(owner_ready_word, bit);
}
```

* <u>统计 tile 数：</u> 每张 GPU 每算完一个 tile，就给自己的 `local_tiles_done` 加一。由于 `atomicAdd` 返回加一之前的值，只有第 4 次调用才会返回 3，触发对 GPU 0 上计数器的更新。
* <u>统计 GPU 数：</u> 包括 GPU 0 在内，8 张 GPU 各给 `owner_gpus_done` 加一次。最后一张 GPU 读到 7，设置就绪位。此时 GPU 0 就可以发送这个 chunk。

**先算哪些 tile？** 如果我们先算完 GPU 0 负责的所有行，其他 7 个 owner 在这段时间里就没有数据可发。为了让 8 张网卡都尽早忙起来，mKernel [^rs-order] 先为每个 owner 调度第一个 128 行的块，再为它们调度第二个块。每张 GPU 都从自己负责的行开始，再轮流为其他 owner 计算部分和。这样就能把 NVLink 写入分散到不同的 GPU 上。在每个行块内，mKernel 连续调度同一个 chunk 的 4 个 tile，这样一旦 8 张 GPU 都贡献了各自的部分和，owner 就可以发送这个 chunk。

## GEMM + AllReduce

在常规 TP 中，每张 GPU 都需要所有 token 的下投影结果。每个节点上的 8 张 GPU 各自负责归约八分之一的输出。每张 GPU 将自己负责的结果组播给本节点的所有 GPU，这样就完成了节点内的 AllGather。

<figure>
<a href="/distml/04-kernel-fusion/images/17-allreduce-layout.png" aria-label="查看 GEMM + AllReduce 高清大图">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-allreduce-layout.png" width="3840" height="1684" loading="lazy" decoding="async" alt="节点 0 上的 GPU 1 算出一个 chunk 的部分和。GPU 0 对它负责的 4,096 行做节点内归约，与对端交换部分和，再组播最终结果。每张 GPU 最终都有完整的 32,768 行。" />
</a>

<figcaption>

GEMM + AllReduce：每张 GPU 负责归约八分之一的输出，最终拿到完整的结果。

</figcaption>
</figure>

**两个节点之间的 AllReduce：** 我们继续看由两个节点上的 GPU 0 各自负责的那个 chunk。GEMM 还在计算后面的 chunk 时，我们就可以开始归约这个 chunk。

* <u>节点内：</u> 节点 0 上的 8 张 GPU 将各自的部分和 `a₀` 到 `a₇` 写入自己的缓冲区。GPU 0 通过 `multimem.ld_reduce` [^nvls] 读取这个 chunk 时，NVSwitch 将 8 个部分和相加，返回 `s₀ = a₀ + … + a₇`。同理，节点 1 上的 GPU 0 得到 `s₁ = b₀ + … + b₇`。
* <u>跨节点：</u> 两个 owner 通过 RDMA 交换 `s₀` 和 `s₁`，再各自算出 `y = s₀ + s₁`。
* <u>组播结果：</u> 每个节点上的 8 张 GPU 需要的都是 `y`，所以每个 owner 只需通过 NVSwitch 组播最终结果 [^publish]。

<figure>
<a href="/distml/04-kernel-fusion/images/17-allreduce.png" aria-label="查看 GEMM + AllReduce 高清大图">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-allreduce.png" width="3840" height="1630" loading="lazy" decoding="async" alt="两个节点上的 GPU 0 各自通过 NVSwitch 对 8 张 GPU 的部分和做归约，再通过 RDMA 交换结果。两张 GPU 分别把最终结果组播给本节点的 8 张 GPU。" />
</a>

<figcaption>

GEMM + AllReduce：两个节点算出相同的结果，再各自在节点内组播。

</figcaption>
</figure>

## 性能测量

**实验设置：** mKernel 团队 [^paper] 在两个节点上测试了这三个算子，每个节点有 8 张 H200 GPU 和 8 块 400 Gb/s 的 ConnectX-7 网卡。我们将 mKernel 的融合 kernel 与 cuBLAS + NCCL 基线 [^baseline] 进行比较。在基线中，GEMM 和集合通信串行执行。图中的单卡吞吐量 [^plot] 等于每张 GPU 上 BF16 GEMM 的浮点运算量除以总耗时，其中包括通信时间。

**矩阵形状：** 用 `M` 表示 token 数。测试中，隐藏层维度也设为 `M`，因此三个算子在每张 GPU 上的 GEMM 计算量都是 `2 × M × M × (M / 16)` FLOPs。

* <u>AllGather + GEMM：</u> 每张 GPU 收齐全部 `M` 行激活值，计算输出的 `M / 16` 列。GEMM 的形状为 `[M × M] @ [M × (M / 16)]`。
* <u>GEMM + ReduceScatter 或 AllReduce：</u> 每张 GPU 为每个输出元素计算一个部分和。GEMM 的形状为 `[M × (M / 16)] @ [(M / 16) × M]`。

<figure>
<a href="/distml/04-kernel-fusion/images/17-throughput.png" aria-label="查看三个算子的吞吐量对比大图">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/17-throughput.png" width="3840" height="3190" loading="lazy" decoding="async" alt="当 M = 32,768 时，cuBLAS + NCCL 和 mKernel 在 AllGather + GEMM 上的单卡吞吐量分别为 367 和 492 TFLOPS，在 GEMM + ReduceScatter 上为 364 和 461 TFLOPS，在 GEMM + AllReduce 上为 300 和 409 TFLOPS。" />
</a>

<figcaption>

16 张 H200 上的单卡吞吐量。短横线表示该矩阵尺寸没有公布的测量结果。

</figcaption>
</figure>

**融合什么时候能加速？** 当 `M = 32,768` 时，mKernel 在 AllGather + GEMM、GEMM + ReduceScatter 和 GEMM + AllReduce 上的加速比分别为 1.34×、1.27× 和 1.36×。当 `M = 8,192` 时，同一个行并行 GEMM 搭配不同的集合通信，结果却截然不同。

* <u>ReduceScatter：</u> 单卡吞吐量从 89 TFLOPS 降到 81 TFLOPS。
* <u>AllReduce：</u> 单卡吞吐量从 73 TFLOPS 升到 101 TFLOPS。

因此，选择融合 kernel 时，我们应该用模型实际运行时的矩阵尺寸，把 GEMM 和对应的集合通信放在一起测。

## 小结

在第 16 章里，我们利用另一个 microbatch 的计算让 GPU 忙起来。这里即使只有一个 microbatch，节点 0 上的 GPU 1 也能在网卡接收 `A` 的远端行时，计算 `C` 的前 128 行中自己负责的那部分。难点在于如何让每个 SM 知道哪些输入已经可以安全地读取，以及如何调度计算和通信，让每张 GPU 都忙起来。

接下来的三章会分别讨论如何[通知其他 SM 一个 tile 已经就绪](/distml/zh/kernel-fusion/signaling/)、何时可以[复用它的缓冲区](/distml/zh/kernel-fusion/buffer-management/)，以及应该[分配多少个 SM 来做通信](/distml/zh/kernel-fusion/sm-scheduling/)。

## 参考资料

[^tbo]: The SGLang Team, [Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism on 96 H100 GPUs](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/), LMSYS Org, May 2025. See “Ablation Study: Two-batch Overlap.”
[^flux]: Li-Wen Chang et al., [FLUX: Fast Software-based Communication Overlap On GPUs Through Kernel Fusion](https://arxiv.org/abs/2406.06858), 2024.
[^together]: Dylan Lim, Reyna Abhyankar, and Simran Arora, [Last year we built megakernels. This year we deleted them: The road to Together Compiler](https://www.together.ai/blog/road-to-together-compiler), Together AI, November 2026. See Part 2.
[^muse]: Pranjal Shankhdhar, [Muse Spark Open Ultrafast: Pushing beyond 1,000 Tokens per second](https://www.lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast/), LMSYS Org, November 2026. See Figures 2 and 3.
[^paper]: Ziming Mao et al., [mKernel: Fast Multi-GPU, Multi-Node Fused Kernels](https://arxiv.org/abs/2609.13585), 2026.
[^tiles]: mKernel, `760bbd8`, [GEMM and NVLink tile shapes](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/operators/ag_gemm/ag_gemm.cuh#L81-L97).
[^prologue]: mKernel, `760bbd8`, [posting the RDMA writes before the fused kernel](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L555-L642).
[^aggemm]: mKernel, `760bbd8`, [AllGather + GEMM kernel](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L489-L505).
[^gather]: mKernel, `760bbd8`, [NVLink gather loop](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L52-L83).
[^writes]: mKernel, `760bbd8`, [one RDMA write per 128-row block](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/operators/ag_gemm/ag_gemm.cuh#L208-L290).
[^phase2]: mKernel, `760bbd8`, [republishing tiles received over RDMA](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L115-L179).
[^order]: mKernel, `760bbd8`, [local tiles before remote tiles](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L217-L259).
[^load]: mKernel, `760bbd8`, [compute load loop](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L370-L401).
[^epoch]: mKernel, `760bbd8`, [waiting for the current epoch](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/operators/ag_gemm/ag_gemm.cuh#L157-L173).
[^remote]: mKernel, `760bbd8`, [waiting for remote rows or individual tiles](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/ag_gemm.cu#L345-L382).
[^skip]: mKernel, `760bbd8`, [profiling and readiness options](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/operators/ag_gemm/ag_gemm.cuh#L476-L499).
[^ibflag]: mKernel, `760bbd8`, [data write followed by a flag write](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/comm/internode/proxy.h#L1032-L1104).
[^efaflag]: mKernel, `760bbd8`, [flag set by the receiving proxy on EFA](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/comm/internode/proxy_efa.h#L1040-L1070).
[^chunks]: mKernel, `760bbd8`, tile and chunk sizes for [GEMM + ReduceScatter](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/operators/gemm_rs/gemm_rs.cuh#L117-L175) and [GEMM + AllReduce](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/operators/gemm_ar/gemm_ar.cuh#L170-L211).
[^add]: mKernel, `760bbd8`, [adding an output tile into the owner GPU's buffer](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/gemm_rs.cu#L70-L97).
[^send]: mKernel, `760bbd8`, [selecting and sending a ready chunk](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/gemm_rs.cu#L236-L338).
[^reduce]: mKernel, `760bbd8`, [adding a remote contribution to the local sum](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/gemm_rs.cu#L528-L599).
[^rs]: mKernel, `760bbd8`, [per-chunk completion counters in GEMM + ReduceScatter](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/gemm_rs.cu#L903-L947).
[^rs-order]: mKernel, `760bbd8`, [assigning GEMM tasks](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/gemm_rs.cu#L888-L902) and [mapping tasks to row blocks and column tiles](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/include/operators/gemm_rs/gemm_rs.cuh#L304-L353).
[^nvls]: mKernel, `760bbd8`, [intra-node ReduceScatter with NVSwitch](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/gemm_ar.cu#L263-L342).
[^publish]: mKernel, `760bbd8`, [adding the remote sum and multicasting the result](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/src/gemm_ar.cu#L1142-L1173).
[^baseline]: mKernel, `760bbd8`, [sequential cuBLAS + NCCL benchmarks](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/bench/nccl_baseline_bench.py#L108-L148).
[^plot]: mKernel, `760bbd8`, ConnectX-7 measurements for [AllGather + GEMM](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/plots/ag_gemm_cx7.png), [GEMM + ReduceScatter](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/plots/gemm_rs_cx7.png), and [GEMM + AllReduce](https://github.com/uccl-project/mKernel/blob/760bbd8534592aa5b6ea7f015ce7526c828ba68b/plots/gemm_ar_cx7.png).
