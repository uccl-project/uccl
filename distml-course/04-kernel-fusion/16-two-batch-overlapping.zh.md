---
slug: zh/kernel-fusion/two-batch-overlapping
title: "双批次重叠"
author: "Dezhen Lu、Yang Zhou 与 UCCL 社区"
completed: "2026-12"
description: ""
language: zh
part: 4
order: 1
---

## 简介

我们已经介绍了各种并行方式以及它们所需的 GPU 间通信。在课程的这一部分，我们来看看如何通过重叠计算和通信来隐藏通信开销。本章介绍一种通用的技术，叫作*双批次重叠*（two-batch overlapping，TBO） [^design]。接下来的四章将介绍 *tile 级重叠*及其底层实现细节。

回顾[第 13 章](/distml/zh/ml-parallelism/expert-hybrid-parallelism/)的 MoE 层。GPU b 将 token `x` 的激活向量分别发给 GPU a 上的专家 `E₀` 和 GPU c 上的专家 `E₄`。GPU b 要拿到两个专家的结果，才能算出 `x` 的输出。等结果的时候，GPU b 能不能先算另一个请求的 attention？

这就是 TBO 的思路。我们把一个 batch 的请求拆成 A、B 两个 microbatch。在把 A 的 token 分发给各个专家的同时，我们可以计算 B 的 attention。即使通信和计算分别在两个 GPU kernel 里执行，两者也能重叠。

本章以 SGLang 用 [DeepEP V1](/distml/zh/collective-communication/deepep/) 做 DeepSeek-V3 推理为例。我们会看到，为什么 prefill 时 SGLang 要先下发 B 的 attention，再下发 A 的 dispatch，为什么到了 decode 又要换一个顺序，以及什么情况下拆分 batch 反而会降低吞吐量。

## 切分 batch

**平衡两个 microbatch 的工作量：** 我们希望 A 和 B 的执行时间尽量接近。一旦 B 跑完，就没法再用 B 的计算来隐藏 A 的通信时间了。

* <u>Decode：</u> 在普通的自回归解码中，每个请求每一步只贡献一个新 token。对于 256 个请求，SGLang [^split] 直接从中间切开，A 和 B 各处理 128 个请求。
* <u>Prefill：</u> 每个请求贡献的新 token 数可能不同。假设四个 prompt 分别有 1,000、1,000、2,000 和 4,000 个 token。如果从第二个 prompt 后切开，A 有 2,000 个 token，B 有 6,000 个。SGLang [^split] 会选最接近总 token 数一半的请求边界，也就是第三个 prompt 的末尾。

**在一个 prompt 内切分：** 假设现在只有两个 prompt，分别有 7,000 和 1,000 个 token。沿请求边界切分只能得到 7:1 的比例。较小的 microbatch 只分到 12.5% 的 token，低于 SGLang 默认的 token 分布阈值 [^twochunk]（48%），因此 SGLang 会在长 prompt 的第 4,000 个 token 后切分。

* <u>Microbatch A：</u> 处理长 prompt 的前 4,000 个 token。
* <u>Microbatch B：</u> 处理长 prompt 剩下的 3,000 个 token 和短 prompt 的 1,000 个 token。对于长 prompt，SGLang [^prefix] 会把 A 的 4,000 个 token 计入 B 的前缀长度。

**A 和 B 还能重叠吗？** 回顾第 14 章的[因果注意力](/distml/zh/ml-parallelism/sequence-context-parallelism/)。在每一层，长 prompt 的后 3,000 个 token 都需要前 4,000 个 token 的 key 和 value。只要 A 把这些数据写入 KV cache，B 就能在 A 做 dispatch 时计算 attention，无需等 A 的专家算完。

**平衡 GEMM 和 attention 的计算量：** token 数相等，attention 的计算量也可能相差很大。一个 query 和它能关注的每个 key 各组成一个 *query-key（QK）对*。假设 query、key 和 value 向量都有 `D` 个元素，不计缩放和 softmax，每个 QK 对在两个 GEMM 中合计约需 `4D` FLOPs。

* <u>QKᵀ：</u> 我们计算 query 和 key 的点积，需要 `D` 次乘法和 `D − 1` 次加法，约为 `2D` FLOPs。
* <u>PV：</u> 我们将各个 value 向量乘以 `P` 中对应的注意力权重，再把这些加权后的向量相加，得到每个 token 的注意力输出。每个 QK 对需要 `D` 次乘法和 `D` 次加法，又是 `2D` FLOPs。

假设没有预先缓存的前缀，且使用完整的因果注意力。A 的每个 head 要计算 `4,000 × 4,001 / 2 ≈ 800 万` 个 QK 对。B 光是跨切分点就要算 `3,000 × 4,000 = 1,200 万` 对！再加上 B 内部两段序列各自的 attention，一共约 1,700 万对。我们来比较一下这两个 prompt 的三种切分方式。

| 切分方式 | A 的 token 数 | B 的 token 数 | A 的 QK 对 | B 的 QK 对 |
| --- | ---: | ---: | ---: | ---: |
| 沿请求边界 | 7,000 | 1,000 | 2,450 万 | 50 万 |
| 平分 token 数 | 4,000 | 4,000 | 800 万 | 1,700 万 |
| 平衡 attention | 5,000 | 3,000 | 1,250 万 | 1,250 万 |

* <u>GEMM：</u> 在投影层和 MLP 的 GEMM 中，每个 token 的计算量大致相同。在第 4,000 个 token 后切分，既能平衡这部分计算量，又能把两边 attention 计算量的差距从约 49 倍缩小到 2.1 倍。
* <u>Attention：</u> 如果改在第 5,000 个 token 后切分，两边的 QK 对数量就几乎相等了，但 A 在投影层和 MLP 上的计算量是 B 的 `5,000 / 3,000 ≈ 1.67` 倍。处理长 prompt 时，如果 prefill 的大部分时间都花在 attention 上，这样切分可能更划算。

**GPU 之间的协调：** 同一个专家并行（EP）组里的 GPU 可以在不同位置切分各自的 batch，但 dispatch 和 combine 的调用必须一一匹配。如果一个 GPU 调用两次 dispatch，另一个只调用一次，第二次 dispatch 就可能一直等下去。SGLang [^agree] 会检查所有 rank 是否都能运行 TBO，以及有任务的 rank 是否处于相同的前向执行模式。

## 执行顺序

**让出执行权：** SGLang 把一个 microbatch 的计算和通信写成一串操作，用 `YieldOperation` 标出 CPU 可以切换到另一个 microbatch 的位置。我们把两个切换点之间的一组操作称为一个 *stage*。这里的 stage 指同一块 GPU 上的一组操作，而[流水线并行](/distml/zh/ml-parallelism/pipeline-parallelism/)中的 stage 指一组模型层。

**下发顺序：** SGLang 用一个 Python 线程给两个 microbatch 下发任务。用 `A₀` 表示 A 的第 0 个 stage。执行器 [^executor] 先下发 A 的前 `delta_stage` 个 stage，再交替下发 A 和 B 的任务。

* <u>Prefill：</u> `delta_stage = 0`，下发顺序为 `A₀ → B₀ → A₁ → B₁ → A₂ → B₂ → …`。
* <u>Decode：</u> `delta_stage = 2`，先下发 `A₀ → A₁`，接着是 `A₂ → B₀ → A₃ → B₁ → A₄ → B₂ → …`。我们会在后面的 [Decode 一节](#decode)解释为什么要先下发 `A₀` 和 `A₁`，再交替下发 A 和 B 的任务。

每个 microbatch 内部的 stage 依然按顺序执行。关键是利用 A 的两个操作之间的等待时间来做 B 的工作。

## Prefill

**让 dispatch 和 combine 分别与计算重叠：** 在 DeepEP 的高吞吐模式（normal mode）下，我们用一条计算流和一条通信流。下面跟着 SGLang 的 prefill 调度 [^strategy] 看 GPU b 如何执行一层。为清晰起见，prefill 示意图中省略了共享专家。本章时间线中各个方框的宽度仅用于示意。

<figure>
<a href="/distml/04-kernel-fusion/images/16-prefill.png" aria-label="打开高清时间线">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/16-prefill.png" width="3840" height="940" loading="lazy" decoding="async" alt="A 的 dispatch 与 B 的 attention 重叠，B 的 dispatch 与 A 的专家计算重叠。随后 A 的 combine 与 B 的专家计算重叠，B 的 combine 与 A 下一层的 attention 重叠。" />
</a>

<figcaption>

Prefill：两个箭头分别标出 A 的 dispatch 和专家计算何时可以开始。

</figcaption>
</figure>

* <u>Dispatch A：</u> A 的路由器选好专家后，我们可以一边分发 A 的 token，一边计算 B 的 attention 和路由。
* <u>Dispatch B：</u> A 的 dispatch 结束后，GPU b 就可以让本地专家处理刚收到的 A 的 token，同时分发 B 的 token。
* <u>Combine A：</u> GPU b 的本地专家计算 B 的同时，我们把 A 的专家输出发回原来的 GPU。
* <u>Combine B：</u> A 拿到合并后的结果，就能开始下一层的计算。此时我们可以把 B 的专家输出发回去。

### 依赖与同步

**为什么先下发 B 的 attention？** GPU b 知道自己要为 A 发送多少个 token，但它会收到多少个呢？这取决于其他 GPU 的路由结果。跨节点 dispatch 时，如果没有缓存的路由布局，DeepEP V1 [^counts] 就要先交换 token 数量。GPU 还在为 A 的 token 做路由时，CPU 就可以开始轮询，但要等接收数量确定后才能分配相应大小的输出张量。即使设置了 `async_finish=True`，这一步仍然可能阻塞 Python 线程。

<figure>
<a href="/distml/04-kernel-fusion/images/16-launch.png" aria-label="打开高清时间线">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/16-launch.png" width="3840" height="1690" loading="lazy" decoding="async" alt="A 的 dispatch 输入就绪后，CPU 仍在等待接收数量。此时计算流可以空等，也可以执行提前下发的 B 的 attention。A 的专家仍需等 token 到达。" />
</a>

<figcaption>

下发顺序：图中只画出了 A 的 dispatch 输入就绪后，CPU 还需等待的时间。

</figcaption>
</figure>

* <u>先调用 A 的 dispatch：</u> A 的路由算完后，计算流会一直空闲到 CPU 拿到接收数量，因为我们还没下发 B 的 attention。
* <u>先下发 B 的 attention：</u> SGLang [^blog] 在 CPU 开始等待前就把 B 的 attention 放进了计算流。下半幅图中，B 的 attention 隐藏了 CPU 剩余的等待时间。标有 *Wait* 的部分是计算流仍需等待 A 的 token 到达的时间。

**每个操作分两次调用：** 在 prefill 时，SGLang [^dispatch] 用 `_a` 和 `_b` 表示*同一个*操作的第一步和第二步。这两个后缀和 microbatch 的名字无关。A 和 B 都会执行下面这四次调用。

| 调用 | 在 prefill 中的作用 |
| --- | --- |
| `dispatch_a` | 准备 dispatch 的输入并记录输入就绪事件。 |
| `dispatch_b` | 发起 dispatch，在计算流上插入对 dispatch 完成事件的等待。 |
| `combine_a` | 在专家 GEMM 之后记录事件。 |
| `combine_b` | 发起 combine，在计算流上插入对 combine 完成事件的等待。 |

**A 的 dispatch 顺序：** 通过两个 CUDA 事件，B 的 attention 就能和 A 的 dispatch 重叠。

* <u>E1（输入就绪）：</u> `dispatch_a` 在计算流上记录 E1，位置在 B 的 attention 之前。通信流等到 E1 就绪后才开始 A 的 dispatch。
* <u>E2（dispatch 完成）：</u> A 的 dispatch 完成时，DeepEP 在通信流上记录 E2。`dispatch_b` 把计算流对 E2 的等待排在 B 的 attention 之后、A 的专家 GEMM 之前。

<figure>
<a href="/distml/04-kernel-fusion/images/16-dispatch-events.png" aria-label="打开高清 E1 和 E2 示意图">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/16-dispatch-events.png" width="3840" height="1080" loading="lazy" decoding="async" alt="在计算流上，dispatch_a 在 A 的路由之后记录 E1，dispatch_b 在 B 的 attention 和 A 的专家 GEMM 之间插入对 E2 的等待。通信流等待 E1，完成 A 的 dispatch 后记录 E2。" />
</a>

<figcaption>

Prefill：圆点表示记录事件的位置，箭头指向等待该事件的流。

</figcaption>
</figure>

Combine 也遵循同样的模式，A 的 combine 可以和 B 的专家 GEMM 重叠。

**如何记住 token 的去向？** 等到 A 做 combine 时，B 已经做过 dispatch 了。回顾 [DeepEP](/distml/zh/collective-communication/deepep/)，`dispatch` 返回的 `handle` 记录了 `combine` 该把结果发回哪里。如果 B 覆盖了 A 的 `handle`，我们就不知道该把 A 的结果发回哪里了。因此，SGLang [^inner] 为每个 microbatch 各建一个 dispatcher，并用独立的状态字典 [^state] 保存中间张量。

## Decode

**重叠 RDMA 和计算：** DeepEP V1 的低延迟模式 [^hook] 按每个 rank 的最大 token 数确定接收缓冲区大小。这样，GPU 就能直接发起 RDMA 写，CPU 无需等待实际接收数量。开启 `return_recv_hook=True` 后，发送和接收 kernel 都在同一条计算流上执行。

* <u>发送：</u> `dispatch_a` [^lowlat] 下发发送 kernel 来提交 RDMA 写请求。SGLang 保存 DeepEP 返回的接收 hook。
* <u>传输：</u> NIC 传输数据时，GPU 可以运行其他 kernel。这段时间不需要 SM 轮询接收标志。
* <u>接收：</u> `dispatch_b` 调用 hook 下发接收 kernel。如果数据还没到，这个 kernel 仍然需要等待。combine 也用同样的机制。

**为什么让 A 领先两个 stage？** 我们希望在 NIC 传回 A 的专家输出时计算 B 的 attention。先看一下 SGLang 的 decode 调度 [^decode] 中 A 的前五个 stage。B 也会经历相同的五个 stage。

| Stage | 操作 |
| --- | --- |
| `A₀` | 为 attention 准备输入。 |
| `A₁` | 计算 attention 并选择专家。 |
| `A₂` | 发起 dispatch，发送 token 并计算共享专家。 |
| `A₃` | 接收 token，计算路由专家，再发起 combine，发回专家输出。 |
| `A₄` | 接收 combine 返回的专家输出。 |

注意，一个 stage 可以跨越两层 [^executor]。当前层的最后一个切换点在 `A₄` 结束时，因此 `A₅` 既要处理当前层的输出，也要为下一层的 attention 准备输入。现在，我们来比较下面两种情况。

* <u>`delta_stage = 0`：</u> 如果 decode 沿用 prefill 的偏移量，下发顺序就会是 `A₀ → B₀ → A₁ → B₁ → A₂ → …`。B 的 attention 算完时，A 还没开始 dispatch，因此这部分计算无法隐藏 A 的通信时间。
* <u>`delta_stage = 2`：</u> 下发顺序为 `A₀ → A₁ → A₂ → B₀ → A₃ → B₁ → A₄ → …`。此时 B 的 attention（`B₁`）正好落在 A 的 combine 发送（`A₃`）和接收（`A₄`）之间。要让 `B₁` 紧跟在 `A₃` 之后，A 就得领先 `3 − 1 = 2` 个 stage。

<figure>
<a href="/distml/04-kernel-fusion/images/16-decode.png" aria-label="打开高清时间线">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/16-decode.png" width="3840" height="945" loading="lazy" decoding="async" alt="A 的 dispatch 期间，GPU 计算 A 的共享专家并准备 B 的 attention。A 的 combine 期间，GPU 在收发两个 kernel 之间计算 B 的 attention 和路由。" />
</a>

<figcaption>

Decode：NIC 传输 A 的专家输出时，GPU 计算 B 的 attention 和路由。

</figcaption>
</figure>

* <u>`A₂ → B₀`：</u> GPU b 发起 A 的 dispatch，用共享专家处理 A 的本地 token，再为 B 的 attention 准备输入。
* <u>`A₃ → B₁`：</u> GPU b 收到 A 的 token，计算路由专家，接着发起 A 的 combine。趁 A 的结果还在传输，GPU b 可以计算 B 的 attention 和路由。
* <u>`A₄`：</u> GPU b 运行 A 的 combine 接收 kernel。如果结果都已到达，这个 kernel 就能直接处理数据。

这是 DeepSeek-V3 的调度方式。在同一版本的 SGLang 中，DeepSeek-V4 的调度策略 [^v4] 只支持在 prefill 时启用 TBO。

## 资源竞争与调优

**给 DeepEP 多少个 SM？** 两个 kernel 即使能同时执行，也会竞争 GPU 资源。

* <u>Prefill：</u> SGLang [^strategy] 用 GPU 的 SM 总数减去为 DeepEP 配置的 SM 数，得到 DeepGEMM 可以使用的 SM 数。例如，132 个 SM 中给 DeepEP 分 20 个，就剩 112 个给 DeepGEMM。dispatch 可能更快了，但专家 GEMM 也可能因此变慢。我们会在 [SM 调度](/distml/zh/kernel-fusion/sm-scheduling/)一章再讨论这个取舍。
* <u>Decode：</u> SGLang [^decode] 不额外限制 DeepGEMM 的 SM 数。正如[第 9 章](/distml/zh/collective-communication/deepep/)所讲，收发 kernel 仍然会占用 SM，但两者之间的网络传输可以由 NIC 自己完成。

**GEMM 变小：** decode 的 batch 较小时，关闭 TBO 反而可能提高吞吐量。假设一个专家收到 32 个 token，每个 token 在该专家的 GEMM 输入矩阵中占一行。如果 A 和 B 各占 16 行，我们就得启动两次专家 kernel，而每次的计算量可能都不够跑满 GPU。我们应该在不同的 batch 大小下对比开启和关闭 TBO 时的 decode 吞吐量，看看从多大的 batch 开始启用 TBO 才划算。

## 性能测量

**盈亏平衡点：** batch 较小时，B 可能很快就算完了，只能隐藏 A 的一小部分通信时间。与此同时，GEMM 变小、kernel 启动次数增加以及 SM 竞争都会带来额外开销。当隐藏的通信时间刚好抵消这些开销时，TBO 就达到了盈亏平衡点。

**测量加速比：** 我们应该在 CPU 端计时，比较开启和关闭 TBO 时处理同一个 batch 的实际耗时。我们要等 GPU 处理完整个 batch 后再停止计时。如果我们只是把各个 kernel 的耗时相加，就会把重叠的时间算两遍。

**SGLang 的结果：** SGLang 团队 [^blog] 在 H100 GPU 上测量了 DeepSeek-V3 开启和关闭 TBO 时的吞吐量。decode 的结果尤其能体现 batch 大小的影响。

| 阶段 | 切分前每张 GPU 的 token 数 | 开启 TBO 后的吞吐量变化 |
| --- | ---: | ---: |
| Prefill | 两种配置的 token 数相同 | +27% 至 +35% |
| Decode | 32 | −27% |
| Decode | 256 | +25.5% |

* <u>Decode：</u> 每张 GPU 只有 32 个 token 时，路由前每个 microbatch 只有 16 个 token。在这组测试中，TBO 的盈亏平衡点在每张 GPU 64 到 128 个 token 之间。
* <u>Prefill：</u> 较小的 microbatch 也降低了显存峰值。不开启 TBO 时，每张 GPU 能处理 8,192 个 token，到 16,384 个时就会耗尽显存。开启 TBO 后，16,384 个 token 也能放得下了。

## 小结

使用 TBO 时，A 的路由专家仍要等 A 的 dispatch 完成后才能开始计算 GEMM。假设分给某个专家的前 128 个 token 已经到达，NIC 还在写剩下的数据。我们能不能先用这 128 行启动 GEMM？这就是下一章要讲的 [tile 级重叠](/distml/zh/kernel-fusion/tile-level-overlapping/)的思路。

## 参考资料

[^design]: DeepSeek. [DeepSeek-V3/R1 Inference System Overview, *Computation-Communication Overlapping*](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md#computation-communication-overlapping).
[^split]: SGLang, `e696b2a`. [Per-mode split index](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L81-L97) and [balancing the number of tokens at a request boundary](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L155-L171).
[^twochunk]: SGLang, `e696b2a`. [Default threshold](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/arg_groups/fields/exec_.py#L1274-L1277), [when to split a request](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L100-L137), and [token split index](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L289-L300).
[^prefix]: SGLang, `e696b2a`. [Updating the second microbatch's prefix length](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L608-L653).
[^agree]: SGLang, `e696b2a`. [Checking local eligibility and agreement on the forward mode](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L396-L497).
[^executor]: SGLang, `e696b2a`. [Concatenating operations across layers](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations_strategy.py#L20-L46), [yield points and stages](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations.py#L228-L248), and [interleaving the two executors](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations.py#L38-L71).
[^strategy]: SGLang, `e696b2a`. [DeepSeek prefill schedule and SM budget](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations_strategy.py#L93-L121) and [applying the DeepGEMM limit](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L996-L1006).
[^counts]: DeepEP, `v1.2.1`. [Inter-node dispatch, receive counters, and allocation](https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/csrc/deep_ep.cpp#L796-L850).
[^blog]: The SGLang Team. [*Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism on 96 H100 GPUs*](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/), May 2025.
[^dispatch]: SGLang, `e696b2a`. [Capturing the input event](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L787-L796), [submitting dispatch and waiting on the compute stream](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L846-L921), and [the corresponding combine calls](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L937-L970).
[^inner]: SGLang, `e696b2a`. [Selecting a dispatcher by microbatch](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L1162-L1209) and [passing the handle to combine](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L952-L970).
[^state]: SGLang, `e696b2a`. [Per-executor state](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations.py#L110-L122) and [checking for leftover tensors at the layer boundary](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/models/deepseek_v2.py#L3427-L3448).
[^hook]: DeepEP, `v1.2.1`. [Receive buffer capacity and hook semantics](https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/deep_ep/buffer.py#L546-L582), [stream selection and dispatch phases](https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/csrc/deep_ep.cpp#L1131-L1202), and [combine phases](https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/csrc/deep_ep.cpp#L1273-L1305).
[^lowlat]: SGLang, `e696b2a`. [Enabling receive hooks](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L275-L288), [low-latency dispatch](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L999-L1043), and [low-latency combine](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L1165-L1184).
[^decode]: SGLang, `e696b2a`. [DeepSeek decode schedule](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations_strategy.py#L124-L149) and [shared expert computation](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/models/deepseek_v2.py#L2342-L2349).
[^v4]: SGLang, `e696b2a`. [DeepSeek-V4 prefill strategy](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations_strategy.py#L155-L171).
