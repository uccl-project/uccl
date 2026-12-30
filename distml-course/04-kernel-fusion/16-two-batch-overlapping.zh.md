---
slug: zh/kernel-fusion/two-batch-overlapping
title: "双批次重叠"
author: "Dezhen Lu 与 UCCL 社区"
completed: "2026-12"
description: ""
language: zh
part: 4
order: 1
---

## 简介

在[专家并行](/distml/zh/ml-parallelism/expert-hybrid-parallelism/)中，MoE 层把 token 发到其专家所在的 GPU，再把结果送回来。专家必须等 token 到达才能开始计算，下一层也得等结果返回才能启动。对单个 batch 来说，通信和计算串成了一条链，只要网络在忙，GPU 的计算单元就只能等着。采用双批次重叠（two-batch overlapping，TBO）时，我们把 batch 拆成 A、B 两个 microbatch，让 B 在 A 通信时做计算。如果 A 和 B 包含的是不同的请求，它们在模型内部就不共享数据，没有依赖关系会阻止它们重叠。

TBO 保持 kernel 本身不变，只调整它们的下发顺序和所在 stream，是这一部分里粒度最粗的重叠方式；后面的[tile 级重叠](/distml/zh/kernel-fusion/tile-level-overlapping/)会把同样的思路搬进单个 kernel 内部。我们会顺着 SGLang 的 TBO 实现跟踪一个 MoE 层的执行过程，其中的 dispatch 和 combine 由[DeepEP](/distml/zh/collective-communication/deepep/)完成。

## 切分 batch

两个 microbatch 的耗时应该尽量接近；如果 A 比 B 大得多，B 提前结束后，A 剩下的通信就没有计算可以重叠了。在 decode 阶段，每个请求贡献的 token 数相同（通常是一个），所以 SGLang 直接从请求列表中间切开[^split]，把 256 个请求的 batch 分成两个各 128 个请求的 microbatch。到了 prefill 阶段，每个请求贡献的是整段 prompt，请求数相同不代表工作量相同，SGLang 改为挑选让两边 token 总数最接近的请求边界[^split]。假设我们有 4 段 prompt，分别是 3,000、1,000、2,500 和 1,500 个 token，共 8,000 个：

| 切分位置 | A 的 token 数 | B 的 token 数 | 差值 |
| --- | ---: | ---: | ---: |
| 第 1 段之后 | 3,000 | 5,000 | 2,000 |
| 第 2 段之后 | 4,000 | 4,000 | 0 |
| 第 3 段之后 | 6,500 | 1,500 | 5,000 |

在第 2 段之后切开能让两边各有 4,000 个 token，不过只在请求边界上切并不总是够用。如果两段 prompt 分别是 7,000 和 1,000 个 token，唯一的请求边界会切出 7:1 的比例。SGLang 用了一个可配置的阈值（默认 0.48）来处理这种情况：如果较小一侧的 token 占比低于这个阈值，就改在总 token 数的一半处切开，哪怕切点落在某段 prompt 中间[^twochunk]。在这个例子里，A 拿到长 prompt 的前 4,000 个 token，B 拿到它剩下的 3,000 个 token 和那段短 prompt。这时两个 microbatch 各包含同一个请求的一部分，不再完全独立：B 里的那段长 prompt 要对 A 的前 4,000 个 token 做 attention，SGLang 会把这些 token 计入 B 的前缀长度[^prefix]。因此在每一层里，B 的 attention 都需要 A 的 attention 写入的 KV，必须排在 A 的 attention 之后。不过它不依赖 A 的 MoE 阶段，仍然可以和 A 的 dispatch 重叠。

因为 dispatch 和 combine 都是集合操作，EP 组里的每块 GPU 必须按相同的顺序调用它们。如果一块 GPU 跑两个 microbatch，另一块只跑一个，调用就对不上了。每一步开始前，各 GPU 会先交换两个值：本地能不能跑 TBO，以及当前是 prefill 还是 decode。只有所有 GPU 都能跑，并且有任务的 GPU 模式一致时，TBO 才会启用[^agree]，而各 GPU 的切分点仍可以不同，因为 dispatch 本来就允许每块 GPU 处理不同数量的 token。

## 执行顺序

如果手写交错执行，每个模型里都会混进两个 microbatch 的代码。SGLang 的做法是把每一层写成单个 microbatch 的一串 operation，再用 **yield point** 标出可以让另一个 microbatch 接手的位置。DeepSeek MoE 层的 prefill 列表如下[^strategy]：

```python
operations=[
    layer.op_comm_prepare_attn,
    layer.self_attn.op_prepare,
    layer.self_attn.op_core,
    layer.op_comm_prepare_mlp,
    layer.mlp.op_gate,
    layer.mlp.op_select_experts,
    layer.mlp.op_dispatch_a,
    operations.YieldOperation(),
    layer.mlp.op_dispatch_b,
    layer.mlp.op_experts,
    layer.mlp.op_combine_a,
    operations.YieldOperation(),
    layer.mlp.op_shared_experts,
    layer.mlp.op_combine_b,
    layer.mlp.op_output,
    layer.op_comm_postprocess_layer,
]
```

SGLang 先把所有层的列表拼接起来，再从 yield point 处切成一个个 **stage**。每层有两个 yield point，所以 `L` 层一共得到 `2L + 1` 个 stage，因为上一层的尾部和下一层的开头共用一个 stage。随后，一个很小的执行器在同一个 Python thread 里交替运行两个 microbatch 的 stage[^executor]：

```python
for _ in range(delta_stage):
    executor_a.next()

for _ in range(executor_a.num_stages - delta_stage):
    executor_a.next()
    executor_b.next()

for _ in range(delta_stage):
    executor_b.next()
```

这里的 `delta_stage` 决定 A 领先的 stage 数：`delta_stage = 0` 时下发顺序是 A0、B0、A1、B1 等，而 `delta_stage = 2` 时则是 A0、A1、A2、B0、A3、B1，依此类推。

### Prefill

DeepSeek 的 prefill 使用 `delta_stage = 0`[^strategy]。把一层里的工作归为 attention 和 gate（`Attn`）、dispatch、专家计算（`MoE`）以及 combine 四块，GPU 上的执行时间线如下图所示。

<figure>
<a href="/distml/04-kernel-fusion/images/16-prefill.png" aria-label="打开全分辨率的双批次 prefill 时间线">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/16-prefill.png" width="3840" height="1060" loading="lazy" decoding="async" alt="DeepSeek prefill的两个stream。计算stream依次运行A的attention、B的attention、A的专家计算、B的专家计算，以及A的shared experts和下一层attention；通信stream依次运行A的dispatch、B的dispatch、A的combine和B的combine，每一项都与另一个microbatch的计算重叠。" />
</a>

<figcaption>

`delta_stage = 0` 时，TBO prefill 在 GPU 上的执行情况。方块宽度不代表实际比例。

</figcaption>
</figure>

在上面的时间线里，A 的 dispatch 运行在 B 计算 attention 的同时，B 的 dispatch 则落在 A 的专家计算期间。紧接着，A 的 combine 与 B 的专家计算重叠，B 的 combine 与 A 的 shared experts 及下一层的 attention 同时运行，这样每一次通信都配上了另一个 microbatch 的计算。

### Decode

Decode 使用另一份操作列表，每层有 5 个 yield point，`delta_stage = 2`[^decode]，把一层切成了 5 段：

| Stage | 操作 |
| --- | --- |
| 0 | 准备 attention |
| 1 | attention、gate、选择专家 |
| 2 | 发起 dispatch，计算 shared experts |
| 3 | 等待 dispatch，计算专家，发起 combine |
| 4 | 等待 combine |

产生输出的操作排在最后一个 yield point 之后，因此会并入下一层的 stage 0。由于 A 领先两个 stage，A 的 stage 3 之后会轮到 B 的 stage 1，也就是 A 刚发起 combine，B 正好开始算 attention；随后 A 的 stage 4 等待这个 combine 完成，B 的 stage 2 则发起 B 的 dispatch。因为 attention 是 decode 里耗时较长的计算，这样错开就能让它和 combine 重叠。

不同模型适合的顺序并不一样，所以 SGLang 为每个模型、每种模式单独保存一份策略。DeepSeek-V4 的策略就只支持 prefill，源码注释说 decode 的 TBO 还没有实现，测试中启用后性能反而下降[^v4]。

## 依赖与同步

上面排出的只是 kernel 的 *下发* 顺序。由于 CPU 向 GPU 提交任务往往远早于任务真正执行，TBO 还需要两种机制：一种让通信和计算能够同时运行，另一种保证每个 microbatch 内部的先后顺序。同一个 CUDA stream 上的 kernel 会按顺序执行，所以在 prefill 中，DeepEP 的 normal 模式（即 DeepEP 一章里的高吞吐模式）以异步方式运行，把通信放到独立的 stream 上，与默认的计算 stream 分开，让不同 stream 上的 kernel 可以同时运行。为了在不阻塞 CPU 的前提下表达跨 stream 依赖，SGLang 借助 event：一个 event 在一条 stream 里标出位置，供另一条 stream 等待。在 prefill 中，dispatch 的 `_a` 和 `_b` 两半是这样使用 event 的[^dispatch]：

```python
def dispatch_a(self, hidden_states, topk_output):
    # ...
    previous_event = Buffer.capture() if self.async_finish else None
    return hidden_states, topk_ids, topk_weights, previous_event

def dispatch_b(self, hidden_states, topk_ids, topk_weights, previous_event):
    (
        # ...
        event,
    ) = self._dispatch_core(hidden_states, topk_ids, topk_weights, previous_event)
    event.current_stream_wait() if self.async_finish else ()
```

我们跟着 microbatch A 走一遍这两个调用。首先，在 A 的 gate 下发之后，`dispatch_a` 在计算 stream 上记录 event `eA`。执行器接着切换到 B，把 B 的 attention 下发到计算 stream。随后，`dispatch_b` 把 A 的 dispatch 下发到通信 stream 并让它等待 `eA`，这样它只依赖 A 的 gate，即便比 B 的 attention *更晚* 下发，只要 A 的 gate 一结束就能开始。最后，`current_stream_wait` 让计算 stream 等待 dispatch 结束，只挡住此后下发的任务，也就是从 A 的专家计算开始的部分。

直接在 `dispatch_a` 里下发 dispatch 看起来更简单，但在 normal 模式下，GPU 事先不知道自己会收到多少 token。SGLang 团队指出，因为接收端张量必须按实际大小分配，即使在异步模式下，dispatch 也会阻塞 CPU，直到其他 rank 的元数据到达[^blog]。如果先下发 A 的 dispatch，CPU 就会在 B 的 attention 发出去之前卡住，让计算 stream 空着；先下发 B 的 attention，GPU 在 CPU 等待期间就仍然有活可干。

<figure>
<a href="/distml/04-kernel-fusion/images/16-launch.png" aria-label="打开全分辨率的下发顺序示意图">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/16-launch.png" width="3840" height="2540" loading="lazy" decoding="async" alt="两种下发顺序。先下发dispatch时，CPU被阻塞，计算stream在元数据到达之前一直空闲，B的attention开始得晚；先下发B的attention时，它正好在CPU阻塞期间运行，A的专家计算也能更早开始。" />
</a>

<figcaption>

两种情况下 CPU 被阻塞的时间相同。先下发 B 的 attention，可以消除计算 stream 的空隙。方块宽度不代表实际比例。

</figcaption>
</figure>

Decode 使用 DeepEP V1 的 low-latency 模式，它的接收 buffer 提前分配好了[^blog]，无需等待大小信息。这时 `dispatch_a` 只下发发送 kernel，`dispatch_b` 再调用一个 hook，下发接收 kernel[^lowlat]。两个 kernel 都在计算 stream 上运行[^hook]，能与计算重叠的是两者之间的网络传输，这段时间不占用 SM。这正是 DeepEP 一章讲的 zero-SM 重叠，DeepEP V2 放弃了它。

同时让两个 microbatch 在途，还需要把两边的状态分开保存。从 dispatch 到 `combine_b`，dispatcher 要保存一个 handle 来记录每个 token 去了哪里，如果只用一个 dispatcher 对象，一个 microbatch 就会覆盖另一个的 handle。因此 SGLang 创建了两个 dispatcher，按 microbatch 的编号选用[^inner]。中间张量也需要同样的隔离：每个执行器都有自己的状态字典，不允许覆盖已有 key，并在每层结束时检查有没有遗留内容[^state]；这关系到显存占用，因为忘记释放的张量会在两个 microbatch 里各占一份。

## 资源竞争与调优

前面的时间线把重叠的通信和计算当成彼此独立的任务，但实际上两边共用同一块 GPU。在 prefill 中，DeepEP 的 normal 模式 kernel 用 SM 来搬运 token，这些 SM 也就不能再做计算。SGLang 会读取 GPU 的 SM 总数，减去 DeepEP 占用的数量，再把 GEMM kernel 限制在剩下的 SM 上[^strategy]。例如从 132 个 SM 里划出 20 个做通信，GEMM 还剩 112 个（约 85%）。分给通信的 SM 越多，dispatch 就越快，但每个 GEMM 都会变慢，所以这个配比需要调优；[SM 调度](/distml/zh/kernel-fusion/sm-scheduling/)一章会在单个 kernel 内部再次讨论这个取舍。而 decode 的策略没有设置这个限制[^decode]，因为 SGLang 团队观察到，decode 的通信 kernel 要么在收发时占满全部 SM，要么在数据传输途中完全不占 SM[^blog]。

切分 batch 也意味着每个 kernel 只处理一半 token，而且要启动两次。由于 GPU kernel 在小输入上效率更低，只有隐藏起来的通信时间超过这部分损失，TBO 才划算。

虽然 TBO 要保存两份通信状态，但每个 kernel 的临时张量会随 microbatch 一起缩小。在 prefill 中，SGLang 团队的测量显示显存峰值总体上有所下降：不用 TBO 时，单卡能处理 8,192 个 token，到 16,384 个就会耗尽显存，启用 TBO 后则可以处理 16,384 个[^blog]。

## 性能测量

设一层对整个 batch 的计算时间为 `T_comp`，通信时间为 `T_comm`。不重叠时，一层的耗时为

`T_seq = T_comp + T_comm`。

使用 TBO 时，每个 microbatch 计算 `T_comp/2`，通信 `T_comm/2`。假设切分和资源竞争让总计算时间变为原来的 `1 + p` 倍。即使通信能藏在计算后面，任何一种资源也不可能在自己的工作做完之前结束：

`T_tbo ≥ max((1 + p) · T_comp, T_comm)`。

我们代入 `p = 0.1` 和几组假设数字来说明这个模型：

| 情况 | `T_comp`（ms） | `T_comm`（ms） | `T_seq`（ms） | `T_tbo` 的下界（ms） | 最大加速比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 两边接近 | 6 | 4 | 10 | 6.6 | 1.52× |
| 计算为主 | 9 | 1 | 10 | 9.9 | 1.01× |
| 通信为主 | 2 | 8 | 10 | 8 | 1.25× |

`T_comp` 和 `T_comm` 接近时，TBO 的收益最大：计算占主导时，可供隐藏的通信很少，额外开销几乎会抵消全部收益；通信占主导时，网络成为瓶颈，GPU 仍然要等。

SGLang 团队在 H100 GPU 上比较了启用和不启用 TBO 的 DeepSeek 推理[^blog]：

| 阶段 | 设置 | 启用 TBO 后的吞吐变化 |
| --- | --- | ---: |
| Prefill | 每块 GPU 的 token 数相同 | +27% 至 +35% |
| Decode | 每块 GPU 32 个 token | −27% |
| Decode | 每块 GPU 256 个 token | +25.5% |

每块 GPU 32 个 token 的 decode 体现了小 batch 的代价，因为分到每个 microbatch 只有 16 个 token，kernel 无法高效运行；在他们的测试中，盈亏平衡点在每块 GPU 64 到 128 个 token 之间。

测量 TBO 时应该比较整个 step 的时间，不能把各个 kernel 的时间直接加起来。重叠之后，单个 kernel 看起来都会比之前慢，总和可能变大，而整个 step 其实变短了。在时间线 trace 里，我们可以直接检查计算 stream 有没有空着的时候，以及每个通信 kernel 上方是不是都有计算 kernel 在跑；如果计算 stream 出现空隙，通常是缺少可以重叠的任务，或者 CPU 被阻塞了。

即便如此，TBO 的粒度仍然是整个 kernel：A 的专家计算要等 A 的 *全部* token 到齐才能开始，尽管最早的 token 其实早就到了。下一章会去掉这个限制，让计算在第一个[tile](/distml/zh/kernel-fusion/tile-level-overlapping/)就绪时就开始。

## 参考资料

[^split]: SGLang, `e696b2a`, [split index for decode and prefill](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L81-L97) and [balanced token sums](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L155-L171).
[^twochunk]: SGLang, `e696b2a`, [threshold for splitting inside a request](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L100-L130), [default threshold](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/arg_groups/fields/exec_.py#L1274-L1277), and [token split index](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L289-L299).
[^prefix]: SGLang, `e696b2a`, [A's tokens added to B's prefix length](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L636-L651).
[^agree]: SGLang, `e696b2a`, [agreement across ranks](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L396-L469).
[^strategy]: SGLang, `e696b2a`, [DeepSeek prefill schedule](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations_strategy.py#L93-L121).
[^executor]: SGLang, `e696b2a`, [overlapped stage executor](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations.py#L36-L72).
[^decode]: SGLang, `e696b2a`, [DeepSeek decode schedule](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations_strategy.py#L124-L149).
[^v4]: SGLang, `e696b2a`, [DeepSeek-V4 strategy](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations_strategy.py#L160-L171).
[^dispatch]: SGLang, `e696b2a`, [event capture](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L787-L796) and [normal-mode dispatch](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L846-L854).
[^blog]: The SGLang Team, [Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism on 96 H100 GPUs](https://lmsys.org/blog/2025-05-05-large-scale-ep/), May 2025.
[^lowlat]: SGLang, `e696b2a`, [low-latency dispatch](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/token_dispatcher/deepep.py#L1017-L1042) and [receive hook enabled by default](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L275-L288).
[^hook]: DeepEP, `v1.2.1`, [stream selection in low-latency dispatch](https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/csrc/deep_ep.cpp#L1130-L1138).
[^inner]: SGLang, `e696b2a`, [one dispatcher per microbatch](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/two_batch_overlap.py#L1162-L1203).
[^state]: SGLang, `e696b2a`, [per-microbatch state](https://github.com/sgl-project/sglang/blob/e696b2a196b517e15e3eebf140370ea4e4c92d2e/python/sglang/srt/batch_overlap/operations.py#L190-L225).
