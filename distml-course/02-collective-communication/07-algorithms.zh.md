---
slug: zh/collective-communication/algorithms
title: "集合通信算法"
author: "Yang Zhou 与 UCCL 社区 · 翻译：Yulong Tang"
completed: "2026-12"
description: ""
language: zh
part: 2
order: 2
---

## 简介

集合通信原语定义了如何调用这些集合通信操作，而集合通信算法则决定了数据在 GPU 之间究竟如何移动。
常用的集合通信算法包括 Ring、Tree、PAT 以及直接 AlltoAll（Direct AlltoAll）。
此外，在低精度浮点数上进行归约类集合通信时，集合通信算法还会对数值误差产生重大影响。其根本原因在于浮点运算不满足结合律（non-associativity）。这在长时间的预训练任务中尤为关键。

## AllReduce 算法

AllReduce 可以看作一次 ReduceScatter 接一次 AllGather，也可以看作一次 Reduce 接一次 Broadcast。因此，本章主要聚焦于如何高效实现 AllReduce，而 ReduceScatter、AllGather、Reduce 和 Broadcast 都可以由此推导得出。
本章将全程使用同一组 4 块 GPU 作为示例。每块 GPU 上都有一个 4 MB 的张量，我们将其切分为 4 个 1 MB 的分片：GPU a 持有 `[a₀, a₁, a₂, a₃]`，GPU b 持有 `[b₀, b₁, b₂, b₃]`，以此类推。
经过一次求和（sum）AllReduce 后，每块 GPU 都应得到 `[s₀, s₁, s₂, s₃]`，其中 `s₀ = a₀ + b₀ + c₀ + d₀`，其余分片同理。

### Ring

从整体来看，在 ReduceScatter 阶段每块 GPU 负责一个分片的归约。例如，GPU a 负责计算得到 `s₀`，随后在 AllGather 阶段将其分享给其余三块 GPU。
在环（Ring）中，每块 GPU 向其下一个邻居发送数据，并从其上一个邻居接收数据。
我们按 `a → b → c → d → a` 的顺序将这 4 块 GPU 连接成环。所有 4 块 GPU 同时各自发送一个分片。

* 在 <u>ReduceScatter</u> 阶段，GPU a、b、c 和 d 首先分别发送 `a₃`、`b₀`、`c₁` 和 `d₂`。每块 GPU 将本地对应的分片累加到收到的分片上，并在下一步转发该部分和。例如，GPU a 从 GPU d 收到 `d₂`，在第 2 步将 `a₂ + d₂` 发送给 GPU b。经过 3 步后，GPU a、b、c 和 d 分别得到 `s₀`、`s₁`、`s₂` 和 `s₃`。
* 在 <u>AllGather</u> 阶段，每块 GPU 先发送一次自己计算完成的最终和，随后依次转发收到的其他最终和。例如，GPU a 在这 3 步中依次向 GPU b 发送 `s₀`、`s₃` 和 `s₂`；与此同时，它从 GPU d 依次收到 `s₃`、`s₂` 和 `s₁`。在 NCCL 的 Ring 实现中[^ring]，每块 GPU 一旦完成最后一次加法，就可以立即开始转发自己的最终和。

<figure>
<a href="/distml/02-collective-communication/images/07-ring.png" aria-label="打开全分辨率的 Ring AllReduce 示意图">
  <img class="course-diagram" src="/distml/02-collective-communication/images/07-ring.png" width="3840" height="4843" loading="lazy" decoding="async" alt="在每一步中，每块 GPU 向其下一个邻居发送一个分片。经过 3 步 ReduceScatter 后每块 GPU 得到一个最终和，再经过 3 步 AllGather 将这些最终和复制到每块 GPU。" />
</a>

<figcaption>

Ring AllReduce：每块 GPU 每步发送一个分片。

</figcaption>
</figure>

Ring 算法的带宽利用率很高，但其延迟会随 GPU 数量呈线性增长。对于 `n` 块 GPU 且每块 GPU 输入为 `M` 字节的情况，每块 GPU 需要在 `2(n − 1)` 步中每步发送 `M/n` 字节，总计 `2(n − 1)M/n` 字节——这正是我们在[上一章](/distml/zh/collective-communication/primitives/)计算 AllReduce BusBw 时使用的通信量。在我们的示例中，每块 GPU 总共发送 6 MB 并接收 6 MB。

对于小消息而言，由于固定的小消息延迟和网络中的慢节点（straggler），等待下一个部分和所花的时间往往远大于实际传输数据的时间。例如，在 1,024 块 GPU 的规模下，单个分片需要经过 1,023 跳才能完成归约，再经过 1,023 跳才能到达最后一块 GPU，而每一跳都会叠加固定延迟以及由慢节点引入的额外等待。那么，我们能否让不同组的 GPU 同时对各自的输入进行归约呢？

### Tree

在树（Tree）结构中，多块 GPU 可以并行地将各自的输入发送给同一个父节点。我们先尝试用一棵单树来处理整个 4 MB 的张量，并以 GPU a 作为根节点。

* 在 <u>Reduce</u> 阶段，GPU b 和 GPU d 同时将各自的张量发送给 GPU c。GPU c 将这两个张量与自身张量相加，并把部分和发送给 GPU a。GPU a 再加上自己的张量，得到最终结果。
* 在 <u>Broadcast</u> 阶段，数据沿着同一棵树自上而下回传。GPU a 将 4 MB 的结果发送给 GPU c，随后 GPU c 分别向 GPU b 和 GPU d 各发送一份拷贝。

可以看到，Broadcast 阶段的流量非常不均衡：GPU c 需要发送 `2 × 4 MB = 8 MB`，而 GPU b 和 GPU d 只接收数据而不发送。我们能否让 GPU b 分担一半原本由 GPU c 承担的转发工作呢？

<figure>
<a href="/distml/02-collective-communication/images/07-single-tree.png" aria-label="打开全分辨率的单树 AllReduce 示意图">
  <img class="course-diagram" src="/distml/02-collective-communication/images/07-single-tree.png" width="3840" height="4171" loading="lazy" decoding="async" alt="GPU b 和 GPU d 通过 GPU c 将全部 4 个分片发送到根节点 GPU a。在 Broadcast 阶段，GPU a 向 GPU c 发送 4 MB，GPU c 再分别向 GPU b 和 GPU d 各转发 4 MB，而 GPU b 和 GPU d 发送量为 0 MB。" />
</a>

<figcaption>

单树 AllReduce（朴素方案）会导致严重的流量不均衡。

</figcaption>
</figure>

NCCL 的双二叉树（double binary trees）[^trees] 正是为此设计的。我们将张量拆分为两半（各 2 MB），并行运行两棵树，如下图所示。

* 对于<u>分片 0 和 1</u>，我们沿用原来的树。GPU a 计算出 `s₀` 和 `s₁`，并通过 GPU c 将它们回传给 GPU b 和 GPU d。
* 对于<u>分片 2 和 3</u>，GPU a 和 GPU c 将各自的分片发送给 GPU b。GPU b 累加自身数据后，将部分和转发给 GPU d。GPU d 完成 `s₂` 和 `s₃` 的计算，并通过 GPU b 回传给 GPU a 和 GPU c。

在 Broadcast 阶段，GPU b 和 GPU c 现在各自发送 `2 × 2 MB = 4 MB`，从而将 GPU c 的出向流量减半。

<figure>
<a href="/distml/02-collective-communication/images/07-tree.png" aria-label="打开全分辨率的 Tree AllReduce 示意图">
  <img class="course-diagram" src="/distml/02-collective-communication/images/07-tree.png" width="3840" height="4171" loading="lazy" decoding="async" alt="GPU b 和 GPU d 通过 GPU c 将分片 0 和 1 发送至 GPU a；GPU a 和 GPU c 通过 GPU b 将分片 2 和 3 发送至 GPU d。在 Broadcast 阶段，GPU a 和 GPU d 各发送 2 MB，GPU b 和 GPU c 各发送 4 MB。" />
</a>

<figcaption>

双二叉树 AllReduce：每棵树负责处理两个分片。

</figcaption>
</figure>

一棵平衡树可以将相互依赖的通信步数从线性级降为对数级。例如，一棵深度为 10 的树只需上行 10 步、下行 10 步就能连接 1,024 块 GPU。这也是在大规模小消息场景下 Tree 算法能够优于 Ring 算法的原因[^tree]。需要注意的是，这里的单一步骤可能涉及同时从两个子节点接收数据，因此其耗时未必等同于 Ring 中的一步。

### PAT

如果我们只需要执行 ReduceScatter（例如在 FSDP 中切分梯度）该怎么办？此时每块 GPU 最终只需要保留一个归约后的分片。并行聚合树（Parallel Aggregated Trees，PAT）算法[^pat] 为每个分片构造各自独立的树，并以最终需要该分片的 GPU 作为根节点。

* 在 <u>ReduceScatter 第 1 步</u>中，每块 GPU 向其上一个邻居发送两个分片：GPU b 和 GPU d 分别向 GPU a 和 GPU c 发送分片 0 和 2；GPU a 和 GPU c 分别向 GPU d 和 GPU b 发送分片 1 和 3。此时，每个分片都在环上对面的两块 GPU 上各自形成了一份部分和。
* 在 <u>ReduceScatter 第 2 步</u>中，环上对面的两块 GPU 彼此交换一份部分和：GPU c 将 `c₀ + d₀` 发送给 GPU a，GPU a 将 `a₂ + b₂` 发送给 GPU c；类似地，GPU d 将 `a₁ + d₁` 发送给 GPU b，GPU b 将 `b₃ + c₃` 发送给 GPU d。此时每块 GPU 都得到了一个完整的最终和。
* 在 <u>AllGather</u> 阶段，我们按相反顺序执行这两步：GPU a 和 GPU c 交换 `s₀` 和 `s₂`，GPU b 和 GPU d 交换 `s₁` 和 `s₃`；随后每块 GPU 将自己持有的两个最终和一并发送给下一个邻居。

<figure>
<a href="/distml/02-collective-communication/images/07-pat.png" aria-label="打开全分辨率的 PAT 示意图">
  <img class="course-diagram" src="/distml/02-collective-communication/images/07-pat.png" width="3840" height="3931" loading="lazy" decoding="async" alt="每块 GPU 先向其上一个邻居发送两个分片，再与环上对面的 GPU 交换一个部分和。AllGather 阶段则逆向执行这两次交换。" />
</a>

<figcaption>

PAT AllReduce：先发送两个分片，再发送一个分片。

</figcaption>
</figure>

通过这种聚合方式，每块 GPU 在 ReduceScatter 期间先发送 2 MB、再发送 1 MB，而 Ring 算法则需要分三次各发送 1 MB。注意，这里较大的消息是发往距离更近的对等节点的。如果按物理拓扑顺序排列 rank，就能把更多流量留在单台服务器内部。在我们的示例中，如果将 GPU a 和 b 放在一台服务器上、GPU c 和 d 放在另一台服务器上，偶数分片的两次 2 MB 传输就都保持在服务器内部。

对于 `n` 块 GPU，PAT 可以在 `O(log n)` 个通信步骤内分别完成 ReduceScatter 和 AllGather。
PAT 在多 GPU 规模下的中小消息场景中尤为有效[^nccl-pat]。NCCL 已在 `ncclReduceScatter` 和 `ncclAllGather` 中实现了 PAT 算法。

### 直接 AlltoAll

我们能否只用一轮通信就完成 ReduceScatter？这就是以直接 AlltoAll（Direct AlltoAll）方式实现的**两阶段（two-shot）AllReduce**：在两轮通信中，每块 GPU 都直接与其余三块对等 GPU 通信，两轮之间的区别仅在于发送的分片不同。

* 在 <u>ReduceScatter</u> 阶段，每块 GPU 向不同的对等节点发送不同的分片。例如，GPU a 保留 `a₀`，并分别向 GPU b、c 和 d 发送 `a₁`、`a₂` 和 `a₃`；与此同时，它接收 `b₀`、`c₀` 和 `d₀`，并在本地计算出 `s₀`。GPU b、c 和 d 以同样的方式分别计算出 `s₁`、`s₂` 和 `s₃`。
* 在 <u>AllGather</u> 阶段，每块 GPU 将自己计算完成的同一个最终和发送给其余三块对等 GPU。GPU a 将 `s₀` 发送三次，并直接从各自持有者处接收 `s₁`、`s₂` 和 `s₃`。

一个实际工程案例是 vLLM 中的 `cross_device_reduce_2stage`[^direct]，它在 NVLink 域内通过对等显存读取（peer memory reads）实现了这两轮通信。

<figure>
<a href="/distml/02-collective-communication/images/07-direct.png" aria-label="打开全分辨率的直接 AlltoAll 示意图">
  <img class="course-diagram" src="/distml/02-collective-communication/images/07-direct.png" width="3840" height="2596" loading="lazy" decoding="async" alt="在第一轮中，每块 GPU 向每个对等节点发送一个不同的分片；在第二轮中，每块 GPU 将计算完成的最终和发送给全部三个对等节点。" />
</a>

<figcaption>

直接 AlltoAll 模式的 AllReduce：每块 GPU 每轮发送三个分片。

</figcaption>
</figure>

在大规模集群中，直接 AlltoAll 也会给网络带来更大的压力，因为每块 GPU 都要与所有远端 GPU 通信，多条流量很容易在同一条交换机链路上发生冲突。不过，它在数值精度方面具备优势，我们将在下一节展开讨论。
在实际部署中，为了高效运行直接 AlltoAll，通常需要借助 MRC[^mrc] 和 UCCL-Tran[^uccl] 这类多路径传输层，将流量分散到多条路径上以避免网络拥塞。

### 数值精度

由于浮点运算不满足结合律，改变浮点加法的顺序[^fp] 可能会改变 AllReduce 的最终结果。举个例子，我们从分片 0 中取一个元素，令 `a₀ = 2²⁴`、`b₀ = 1`、`c₀ = −2²⁴`、`d₀ = 1`。其精确和为 2。那么在 FP32 下会得到什么结果呢？

* 在 <u>Ring</u> 中，GPU c 首先计算 `1 − 2²⁴`。该中间结果以及随后加上 `d₀` 后的结果都可以被 FP32 精确表示。最后 GPU a 加上 `2²⁴`，得到 2。
* 在 <u>PAT</u> 中，GPU a 首先计算 `2²⁴ + 1`。该值恰好位于两个可表示的 FP32 数值正中间，按四舍六入五成双（round-to-nearest-even）规则会舍入为 `2²⁴`。而 GPU c 计算得到 `−2²⁴ + 1`。将这两个部分和相加，最终结果是 1。

这是否意味着 Ring 算法的数值精度通常更好？让我们通过一个简单的[仿真实验](https://github.com/uccl-project/uccl/blob/main/distml-course/02-collective-communication/code/07-simulate.py)来对比 Ring、双二叉树、PAT 和直接 AlltoAll。
我们将 rank 数量从 4 变化到 1,024，每个 rank 提供 32,768 个独立的 FP32 标准正态分布样本。
我们以 FP64 对同一批输入求和作为参考基准，并报告整个输出张量上的[相对 L₂ 误差](https://github.com/uccl-project/uccl/blob/main/distml-course/02-collective-communication/code/07-error.csv) `‖S₃₂ − S₆₄‖₂ / ‖S₆₄‖₂`。

在直接 AlltoAll 中，每个分片的持有者在本地拥有全部输入，因此可以自由选择求和方式。这里我们采用补偿求和（compensated summation，Sum2）[^sum2]：每次加法时，我们都会提取出舍入误差并累加到一个独立的 FP32 变量中，最后再将该修正项加回结果。这仅增加了一点本地算术计算量，而不会增加通信量。

<figure>
<a href="/distml/02-collective-communication/images/07-error.png" aria-label="打开全分辨率的数值误差对比图">
  <img class="course-diagram" src="/distml/02-collective-communication/images/07-error.png" width="3840" height="1770" loading="lazy" decoding="async" alt="FP32 误差在 Ring 中增长最快，在 Tree 和 PAT 中增长较慢。采用 Sum2 的直接 AlltoAll 在 4 到 1,024 个 rank 范围内始终保持在 2.5 × 10⁻⁸ 附近。" />
</a>

<figcaption>

FP32 AllReduce 相对于 FP64 的误差。

</figcaption>
</figure>

在 1,024 个 rank 的规模下，求和顺序的影响究竟有多大？

* <u>Ring</u> 的误差最大，因为最先加入的数值需要经历 1,023 次连续累加。
* <u>Tree</u> 和 <u>PAT</u> 并行地合并部分和。在 PAT 中，每个输入仅需经历 10 次两两相加。Ring 的误差大约是 Tree 的 5.7 倍、PAT 的 6.7 倍。
* <u>采用 Sum2 的直接 AlltoAll</u> 具有最小的相对 L₂ 误差，仅为 `2.54 × 10⁻⁸`，大约只有 Ring 的 1/23。这一精度提升来源于对舍入误差的补偿，而直接数据交换赋予了每个分片持有者自主选择求和算法的自由。

## Reduce 与 Broadcast

在双二叉树的示例中，张量的每一半都先经历一次向根节点的 Reduce，再经历一次从根节点出发的 Broadcast。如果我们只需要这两个操作中的其中一个呢？

### Reduce

在 Reduce 中，只有根节点需要最终结果。在 1,024 个 rank 下，根节点将独自接收并归约 1,023 份输入。
**蝶形 shuffle 树（butterfly shuffle tree）**每一步都将活跃 rank 的数量减半。我们将 rank 两两配对，让每对中编号较大的 rank 将数据发送给编号较小的 rank；接收方将两个值合并后进入下一步。同样的配对方式可用于求和（sum）、最小值（min）或最大值（max）。
下面仍以 GPU a、b、c 和 d 分别作为 rank 0、1、2 和 3，并以 GPU a 作为根节点。全部 4 个分片都遵循相同的路径。

* 在<u>第 1 步</u>中，GPU b 发送给 GPU a，GPU d 发送给 GPU c。以分片 0 为例，GPU a 和 GPU c 此时分别持有 `a₀ + b₀` 和 `c₀ + d₀`。
* 在<u>第 2 步</u>中，GPU c 将其 4 个部分和发送给 GPU a。GPU a 将它们累加到自身的部分和上，得到 `[s₀, s₁, s₂, s₃]`。由于只有 GPU a 需要结果，操作至此完成。

<figure>
<a href="/distml/02-collective-communication/images/07-reduce.png" aria-label="打开全分辨率的 Reduce 示意图">
  <img class="course-diagram" src="/distml/02-collective-communication/images/07-reduce.png" width="3840" height="2020" loading="lazy" decoding="async" alt="GPU b 和 GPU d 分别将全部 4 个分片发送给 GPU a 和 GPU c。随后 GPU c 将其部分和发送给 GPU a。最终只有 GPU a 持有这 4 个最终和。" />
</a>

<figcaption>

向 GPU a 执行蝶形归约。

</figcaption>
</figure>

每一步中配对节点之间的距离都会翻倍。对于归约到 rank 0 的 Reduce，每个活跃的 rank `i` 会与 rank `i ^ mask` 配对，其中 `mask` 初始为 1，每步之后翻倍。当 rank 数 `n` 为 2 的幂时，这棵二项树（binomial tree）[^binomial] 共需 `log₂ n` 步。在 1,024 个 rank 的规模下，根节点只需接收 10 个张量。

这种配对方式在 GPU 上的一个典型例子是 CUDA warp 内部归约。32 个 lane 各自在寄存器中持有一个值，`shfl.sync`[^shuffle] 的蝶形（butterfly）模式允许每个 lane 直接读取其配对 lane 的值。

```cpp
// One full warp in a 1D block. Each lane starts with one float x.
int lane = threadIdx.x % warpSize;
for (int mask = 1; mask < warpSize; mask <<= 1) {
    float peer = __shfl_xor_sync(0xffffffffu, x, mask);
    if (lane % (2 * mask) == 0) x += peer;
}
```

全部 32 个 lane 都会执行每一次 shuffle。`if` 条件使得第 1 步中只有偶数号 lane 执行加法，第 2 步中只有 0、4、8 等编号的 lane 执行加法。到第 2 步时，lane 2 已经加上了 lane 3 的值，因此 lane 0 仅用两步就得到了前 4 个值的和。经过 5 步后，lane 0 便得到了全部 32 个值的总和。

### Broadcast

Broadcast 面临的是相反的问题：GPU a 已经持有完整张量 `[a₀, a₁, a₂, a₃]`，而其他所有 GPU 都需要一份拷贝。在单个 warp 内，所有 lane 只需一次 shuffle `__shfl_sync(0xffffffffu, x, 0)` 就能读取 lane 0 的值。然而在多块 GPU 之间，如果由 GPU a 直接将整个张量分别发给其余三块 GPU，4 MB 的输入就需要 GPU a 发送 12 MB，代价过高。

**双树广播（Two-tree broadcast）**[^two-tree] 可以让 GPU a 对每个分片只发送一次。GPU a 在两棵转发树之间交替发送，从而让 GPU b 和 GPU c 协助分发数据。

* 对于<u>偶数分片</u> `a₀` 和 `a₂`，GPU a 发送给 GPU b，由 GPU b 依次转发给 GPU d 和 GPU c。
* 对于<u>奇数分片</u> `a₁` 和 `a₃`，GPU a 发送给 GPU c，由 GPU c 依次转发给 GPU d 和 GPU b。

<figure>
<a href="/distml/02-collective-communication/images/07-broadcast.png" aria-label="打开全分辨率的双树 Broadcast 示意图">
  <img class="course-diagram" src="/distml/02-collective-communication/images/07-broadcast.png" width="3840" height="4843" loading="lazy" decoding="async" alt="GPU a 将偶数分片发送给 GPU b、奇数分片发送给 GPU c。GPU b 和 GPU c 随后转发各自的分片，直到全部 4 块 GPU 都获得来自 GPU a 的原始张量。" />
</a>

<figcaption>

从 GPU a 出发的双树广播。

</figcaption>
</figure>

注意，三块 GPU 可以同时发送不同的分片。在第 3 步中，GPU a 向 GPU b 发送 `a₂`，GPU b 向 GPU c 转发 `a₀`，GPU c 向 GPU d 转发 `a₁`。整个过程中 GPU a 总共只发送 4 MB，GPU b 和 GPU c 也各自分担转发 4 MB。

## 小结

集合通信算法经常在技术面试中作为某种脑筋急转弯式的考题出现，而且在面试现场手写实现也相当容易出错。对于需要准备这类面试的读者来说，本章或许是一个不错的起点。
幸运的是，在实际工程中，借助前沿的 LLM 编程模型，正确实现这些集合通信算法本身已不再是难题。
相比之下，更具挑战性的问题在于数值精度权衡、排查死锁与卡死（hang）、不规则集合通信以及容错机制。
我们将在接下来的三章中深入探讨这些主题。

## 参考资料

[^ring]: NVIDIA. NCCL, `runRing` in `src/device/all_reduce.h`. <https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/all_reduce.h#L14>
[^tree]: Sylvain Jeaugey. *Massively Scale Your Deep Learning Training with NCCL 2.4*. NVIDIA Technical Blog, 2019. <https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/>
[^trees]: NVIDIA. NCCL, `ncclGetBtree` and `ncclGetDtree` in `src/graph/trees.cc`. <https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/trees.cc>
[^pat]: Sylvain Jeaugey. *PAT: a new algorithm for all-gather and reduce-scatter operations at scale*. Figures 3 and 11, arXiv:2506.20252, 2025. <https://arxiv.org/pdf/2506.20252>
[^nccl-pat]: NVIDIA Technical Blog. *New Scaling Algorithm and Initialization with NVIDIA Collective Communications Library 2.23*. <https://developer.nvidia.com/blog/new-scaling-algorithm-and-initialization-with-nvidia-collective-communications-library-2-23/>
[^direct]: vLLM. `cross_device_reduce_2stage` in `csrc/custom_all_reduce.cuh`. <https://github.com/vllm-project/vllm/blob/349acd674cd14ca3e41774ebf9e6b134bb35bd07/csrc/custom_all_reduce.cuh#L32>
[^mrc]: OpenAI. *Supercomputer networking to accelerate large-scale AI training*. <https://openai.com/index/mrc-supercomputer-networking/>
[^uccl]: Yang Zhou et al. *UCCL-Tran: An Extensible Software Transport Layer for GPU Networking*. USENIX OSDI 2026. <https://www.usenix.org/system/files/osdi26-zhou-yang.pdf>
[^fp]: NVIDIA. *CUDA C++ Best Practices Guide*, “Floating Point Math Is Not Associative.” <https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#floating-point-math-is-not-associative>
[^sum2]: Takeshi Ogita, Siegfried M. Rump, and Shin’ichi Oishi. *Accurate Sum and Dot Product*. Algorithm 4.4, SIAM Journal on Scientific Computing, 2005. <https://www.tuhh.de/ti3/paper/rump/OgRuOi05.pdf#page=11>
[^binomial]: MPICH. `MPIR_Reduce_intra_binomial`, rank pairing and reduction order. <https://github.com/pmodels/mpich/blob/474886c936bef3cf6b711fbb1055e58cfd78dbbc/src/mpi/coll/reduce/reduce_intra_binomial.c#L45-L111>
[^shuffle]: NVIDIA. *CUDA Programming Guide*, [Warp Shuffle Functions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-shuffle-functions), and *PTX ISA*, [`shfl.sync`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-shfl-sync).
[^two-tree]: Peter Sanders, Jochen Speck, and Jesper Larsson Träff. *Two-tree algorithms for full bandwidth broadcast, reduction and scan*. Parallel Computing, 2009. <https://www.sciencedirect.com/science/article/pii/S0167819109000957> See also the [illustrated two-tree schedule](https://en.wikipedia.org/wiki/Two-tree_broadcast).
