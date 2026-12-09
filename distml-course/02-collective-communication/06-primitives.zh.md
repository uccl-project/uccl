---
slug: zh/collective-communication/primitives
title: "集合通信原语"
author: "Yang Zhou 与 UCCL 社区 · 翻译：William X. Zheng"
completed: "2026-12"
description: ""
language: zh
part: 2
order: 1
---

## 简介

AllReduce、AllGather、ReduceScatter 等集合通信原语广泛应用于 LLM 训练与推理系统中，用于在分布式 GPU 之间交换和合并数据。
例如，当每块 GPU 都需要获取所有参与 GPU 的梯度总和时，就会使用 AllReduce 这一集合通信原语。
这些原语定义了一组语义清晰的操作，对上层开发者提供了一个隐藏实现细节的抽象。
在底层，集合通信原语本质上是一系列 GPU 通信操作（即上一部分介绍的 NVLink 与 RDMA 操作）加上一系列数据拷贝与归约（reduction）操作的组合。
本章将介绍这些原语的接口与语义，以及如何正确使用业界应用最广泛的 NCCL 库中的集合通信原语。

## PyTorch 接口

集合通信描述了一组 GPU 需要协同完成的操作。每个参与者都拥有一个 **rank**，即在通信域（communicator）中用于标识该参与者的整数编号。这里我们假设“每块 GPU 对应一个进程”的模式，并通过 PyTorch 的 `torch.distributed`[^pytorch] 调用 NCCL。下面这段代码在全部 4 个 rank 上运行，其中进程启动和 rendezvous 配置默认由启动器提供。

```python
import os

import torch
import torch.distributed as dist

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group(backend="nccl")

x = torch.ones(4, dtype=torch.float32, device="cuda")
dist.all_reduce(x, op=dist.ReduceOp.SUM)
y = x * 2  # On the same CUDA stream: every element of y becomes 8.
```

这些看似简短的调用，背后却隐藏着若干关乎正确性与性能的关键要求：

* <u>执行与完成：</u>NCCL 的主机端 API 会将通信操作作为 GPU kernel 提交到 CUDA stream 中[^streams]。主机端函数返回并不意味着这些 kernel 已经执行完毕；只有当这些 kernel 之后的 `cudaStreamSynchronize` 调用返回时，才代表它们真正完成。集合通信在 GPU 上完成后，输入缓冲区方可复用，输出结果方可安全读取。在同一条按序执行的 stream 上，后续操作可以直接安全地使用这些缓冲区；若跨 stream 使用，则需要建立显式依赖。
* <u>主机侧数据量：</u>底层 `ncclAllReduce`[^nccl-api] 的元素个数参数是一个主机侧的 `size_t`，而不是指向 GPU 显存中计数值的指针。PyTorch 通常直接从主机侧的张量元数据（如 `x.numel()`）获取该值。如果元素个数是由 GPU kernel 动态算出来的（例如 MoE 场景），通过 `.item()` 将其读回主机通常需要触发一次 `cudaDeviceSynchronize()` 来等待计算完成并将数值拷回主机，而这种做法往往无法与 CUDA Graph 兼容。
* <u>调用匹配：</u>所有 rank 必须在同一个通信域（对应相应的 CUDA stream）上按相同顺序发起相匹配的集合通信操作。对于固定大小的 AllReduce[^collectives]，各 rank 的元素个数、数据类型和归约算子都必须一致。如果一个 rank 调用 AllReduce 而另一个 rank 调用 AllGather，或者传入不同的元素个数，都可能导致死锁或产生错误结果。非均匀的 AlltoAll（Uneven AlltoAll）属于特殊情况，将在下文单独讨论。
* <u>缓冲区位置：</u>这些 PyTorch 示例使用的都是位于 GPU 全局显存（通常是 HBM）中的 CUDA 张量。GPU kernel 内的共享内存（shared memory）无法作为主机端发起的集合通信缓冲区。需要注意，原生 NCCL API 接受的范围更广，支持多种 CUDA 可访问指针[^pointers]，包括部分 CUDA 注册过的主机内存（registered host memory）和统一管理内存（managed memory）。

**动态大小：** 由 GPU 计算出的元素个数会在常规集合通信启动前引入对主机侧的依赖。因此，通过 `.item()` 或阻塞式 `.cpu()` 拷贝来提取该数值的操作通常无法用 PyTorch CUDA Graph[^cuda-graphs]。相应地，NCCL 本身只对固定大小的集合通信支持 CUDA Graph[^nccl-graphs]。在工程实践中，通常会填充（pad）到固定容量，或从预先捕获的若干尺寸分桶（size bucket）中进行选择，以避免在图重放（CUDA Graph replay）期间改变集合通信的元素数量。当然这么做的代价则是额外的传输字节数或维护更多份 CUDA Graph。

## 纯拷贝类集合通信

纯拷贝类集合通信只负责重排或复制数据，而不对数据内容执行运算。Broadcast、AllGather 和 AlltoAll 就属于这一类型，它们的主要区别在于每个 rank 贡献哪些输入、又会收到哪些输出：

* <u>Broadcast：</u>由单个 root 节点提供数据，每个 rank 都会收到一份完整拷贝。下图中，rank 0 的 `1` 成为全部 4 个 rank 的输出，其余 rank 的初始值不参与结果。
* <u>AllGather：</u>每个 rank 贡献一个分片，并按 rank 顺序收集到所有分片。4 块 GPU 上各 1 个元素的输入，最终在每块 GPU 上都汇聚成包含 4 个元素的输出 `[1, 1, 1, 1]`。
* <u>AlltoAll：</u>每个 rank 按目标节点切分自身输入，每个目标节点都会从所有源节点各收到一份分片。下图中每个输入包含 4 个 `1`，分别对应 4 个目标 rank；输出同样包含 4 个元素，按源 rank 顺序排列。与 AllGather 不同，源节点发给不同对等节点的是各自独立的数据片段，而不是把同一份数据复制给所有人。

<figure>
<a href="/distml/02-collective-communication/images/06-copy-collectives.png" aria-label="打开全分辨率的纯拷贝类集合通信示意图">
  <img class="course-diagram" src="/distml/02-collective-communication/images/06-copy-collectives.png" width="3840" height="3450" loading="lazy" decoding="async" alt="4 个 rank 上的 Broadcast、AllGather 和 AlltoAll 示意图。Broadcast 将 rank 0 的值复制到每个 rank；AllGather 将全部 4 个输入值复制到每个 rank；AlltoAll 将每个输入分块发送到对应的目标 rank。蓝色高亮表示 rank 0 的贡献。" />
</a>

<figcaption>

4 个 rank 上的纯拷贝类集合通信[^collectives]，箭头标示了 rank 0 的数据贡献。

</figcaption>
</figure>

**FSDP 中的 AllGather：** 在 LLM 训练中，AllGather 常用于在分片模型上重构当前计算所需的完整参数。在 FSDP[^fsdp] 中，某层权重在不使用时只按分片分散存储在各块 GPU 上；在计算该层之前，通过 AllGather 在每块参与计算的 GPU 上拼装出完整权重。通过预取（prefetch）下一层权重，通常可以将这次通信与当前层的计算重叠执行。

**无 SM 实现（SM-free）：** 纯拷贝类集合通信可以在不占用 GPU SM 的前提下实现，例如 NVIDIA 与苏黎世联邦理工学院（ETH Zurich）合作的 Zero-SM NCCL 论文[^zero-sm] 所提出的方法。需要注意的是，对 Zero-SM NCCL 而言，数据搬运只解决了一半问题：实现方案还必须在不使用轮询 kernel 的情况下进行等待输入就绪和通知输出完成这两个同步操作。其核心技术有两项：

* <u>NVLink 域内：</u>由 Copy Engine 在 GPU 显存之间搬运有效载荷，并利用 CUDA stream 内存操作来等待或更新同步标志位，从而在不占用 SM 的情况下保持通信与前后计算的顺序一致。
* <u>跨 NVLink 域：</u>由 CPU proxy 负责提交并推进 RDMA 传输，并通过按 stream 排序的就绪标志与完成标志将 proxy 与 GPU 执行衔接起来，确保既不会读取尚未写完的输入，也不会暴露尚未传完的输出。

释放 SM 有助于通信与计算重叠，但并不能消除所有资源争抢，因为数据传输依然会消耗显存带宽和互连链路带宽。该论文也报告了更高的单次操作延迟，因此对于小消息而言，无 SM 路径并不一定是最佳选择。

## 归约类集合通信

归约类集合通信在写入结果之前会先对不同 rank 的对应元素进行合并，支持 `SUM`、`MIN`、`MAX` 和 `PRODUCT` 等算子[^nccl-api]。下面示例均采用 `SUM`，因此 4 个输入 `1` 归约后得到 `4`：

* <u>Reduce：</u>所有 rank 都参与贡献数据，但只有 root 节点会收到归约后的结果。这里 rank 0 收到 `4`，该操作不保证其他 rank 上存在有效结果。
* <u>AllReduce：</u>每个 rank 都会收到完整的归约结果。4 块 GPU 上各 1 个元素的输入，最终在每块 GPU 上都产出 1 个元素的输出 `4`，而不同于 AllGather 产出的 4 个独立的 `1`。
* <u>ReduceScatter：</u>每个 rank 提供一个完整的输入数组，但只接收归约后数组中分配给自己的那一份分片。这里每个 rank 贡献 `[1, 1, 1, 1]`，按元素求和得到 `[4, 4, 4, 4]`，而 rank `r` 只接收第 `r` 个元素。

<figure>
<a href="/distml/02-collective-communication/images/06-reduce-collectives.png" aria-label="打开全分辨率的归约类集合通信示意图">
  <img class="course-diagram" src="/distml/02-collective-communication/images/06-reduce-collectives.png" width="3840" height="3450" loading="lazy" decoding="async" alt="4 个 rank 上的求和归约示意图。Reduce 仅在根节点 rank 0 上产出 4；AllReduce 在每个 rank 上都产出 4；ReduceScatter 对 4 个全 1 输入数组做归约，并将结果数组中的不同元素分别分发给对应 rank。" />
</a>

<figcaption>

4 个 rank 上的求和归约示意图，其中 ReduceScatter 的箭头展示了对第 0 个分片的贡献。

</figcaption>
</figure>

AllReduce 和 ReduceScatter 在机器学习系统中尤为常见：

* <u>张量并行（TP）：</u>沿归约维度切分的 GEMM 会在不同 GPU 上产生维度和输出矩阵一样但只有部分和的结果矩阵。当每块 GPU 都需要完整结果时，张量并行就会使用 AllReduce 对这些部分和求和。
* <u>FSDP：</u>反向传播会在每块 GPU 上生成各自的梯度贡献。ReduceScatter[^fsdp] 对它们求和并只返回每个 rank 负责的那一份分片，使每个 rank 能够据此更新本地的参数分片；随后的参数 AllGather 再将更新后的完整权重重新分发给计算使用。

**归约卸载（Reduction offload）：** 归约引入了普通 Copy Engine 无法执行的算术运算。传统实现通常由 SM 将收到的远端数值与本地数值合并；而像 NVLink SHARP[^nvls] 这样的新硬件可以将归约计算卸载到 NVSwitch 交换网络中，从而不必总在 SM 上做算术运算。不过需要注意，仅卸载算术计算并不会让整个集合通信变成无 SM 实现：其数据搬运和同步仍然可能需要使用 GPU kernel。

## BusBw 与 AlgoBw

在 LLM infra 中，你很可能经常听到算法带宽（algorithm bandwidth，`algbw`）和总线带宽（bus bandwidth，`busbw`）这两个指标，它们具体代表什么？最通用的定义来自 `nccl-tests`[^performance]，它会根据一次集合通信操作完成所耗费的时间 `t`，同时报告算法带宽和总线带宽：

* <u>AlgoBw：</u>定义为 `S / t`，其中 `S` 是该集合通信所定义的逻辑数据量。它衡量操作处理数据的速度，也方便我们直接用 `S / algbw` 估算操作耗时。
* <u>BusBw：</u>定义为 `algbw × factor`，其中系数 `factor` 与具体集合通信原语相关，用于折算归一化后的通信量。它适合用来将集合通信吞吐与底层硬件带宽上限作对比，但并非网卡计数器读数，也不是某条物理链路上实际流过字节数的直接测量值。

逻辑数据量的约定与修正系数同等重要。对于 `n` 个 rank，`nccl-tests` 的标准定义如下：

| 集合通信原语 | 逻辑数据量 `S`（字节） | `busbw / algbw` |
| --- | --- | --- |
| Broadcast | root 节点的输入大小 | `1` |
| AllGather | 每个 rank 上的完整输出大小 | `(n − 1) / n` |
| AlltoAll | 每个 rank 上的完整输入大小（包含发往自身的部分） | `(n − 1) / n` |
| Reduce | 每个 rank 上的输入大小 | `1` |
| AllReduce | 每个 rank 上的输入大小 | `2(n − 1) / n` |
| ReduceScatter | 每个 rank 上的完整输入大小 | `(n − 1) / n` |

举个例子：8 个 rank 各提供一个 1 GB 分片执行 AllGather，最终每个 rank 得到 8 GB 输出。如果耗时为 0.1 s，则 AlgoBw 为 `8 / 0.1 = 80 GB/s`，BusBw 为 `80 × 7/8 = 70 GB/s`——因为每块 GPU 实际上是从其他对等节点获取了 7 GB 数据。`nccl-tests` 中的 AlltoAll 实现[^alltoall-bw] 同样在计算 BusBw 时扣除了发往自身的那一份。需要注意，这里的单位都是十进制的 GB/s，而不是 GiB/s 或双向带宽之和。

## NCCL PyTorch 算子

PyTorch 封装层在 NCCL 之上引入了自己的缓冲区与完成语义约定。同时理解 PyTorch 与 NCCL 两层的语义，是构建正确且高效的分布式机器学习系统的关键。

**异步与同步：** 同步的 PyTorch 集合通信保证的是与后续 GPU 任务之间的执行顺序，而不一定保证在 CPU 函数调用返回前就在 GPU 上执行完毕。PyTorch 集合通信中的 `async_op` 参数[^pytorch] 控制的正是这一顺序关系何时建立。

为了理解这一点，我们需要区分**当前 CUDA stream** 与由 PyTorch `ProcessGroupNCCL` 管理的**内部通信 stream**。
前者是调用方选定的 stream，可以是默认 stream，也可以是通过 `torch.cuda.stream(...)` 切换的 stream。
后者则是 PyTorch 自身的实现选择，并非 NCCL 通信域自动分配的 stream——原生 NCCL[^streams] 只会在调用方显式传入的那条 CUDA stream 上执行。

PyTorch 可以让通信运行在与调用方计算不同的独立 stream 上。对于常规 AllReduce 调用，PyTorch 2.15[^pytorch-nccl] 采用如下顺序：

* <u>同步调用（`async_op=False`）：</u>AllReduce 直接运行在当前 stream 上，排在 `x = a @ b` 之后、后续任务之前。同一条 stream 上紧接着的 `z = c @ d` 必须等待 AllReduce 完成，即使它根本没有用到 `x`。
* <u>异步调用（`async_op=True`）：</u>调用会立即返回一个 `Work` 句柄（此处记为 `work`），不会等待 GPU 执行完成。AllReduce 在 PyTorch 内部通信 stream 上执行，但会先等待一个输入就绪事件（event），以确认 `x = a @ b` 已经完成；与此同时，当前 stream 可以继续执行互不依赖的 `z = c @ d`。随后调用 `work.wait()` 会让此时所处的当前 stream 等待 AllReduce 的完成事件（通常不会阻塞 CPU），从而保证该 stream 上后续任务可以安全地使用 `x`。

<figure>
<a href="/distml/02-collective-communication/images/06-stream-ordering.png" aria-label="打开全分辨率的 CUDA stream 排序示意图">
  <img class="course-diagram" src="/distml/02-collective-communication/images/06-stream-ordering.png" width="3900" height="2400" loading="lazy" decoding="async" alt="PyTorch 2.15 中 AllReduce 的 stream 执行顺序示意图。两种路径都先执行 x = a @ b。同步 AllReduce 在当前 CUDA stream 上排在 z = c @ d 之前执行；异步 AllReduce 在输入就绪事件之后于 PyTorch 内部通信 stream 上执行，与独立的 z = c @ d 重叠，并在结束时发出完成事件，供当前 stream 在使用 x 之前等待。" />
</a>

<figcaption>

PyTorch 2.15 中同步与异步 AllReduce 的 CUDA stream 执行顺序。

</figcaption>
</figure>

**原地（In-place）与非原地（Out-of-place）：** 这两个术语用于区分输入和输出是否共享同一块存储空间。原地集合通信会直接将结果写回输入缓冲区，覆盖原始数据；非原地集合通信则将结果写入独立的输出存储空间，从而保留原始输入。PyTorch 的集合通信 API[^pytorch-buffers] 通过张量参数体现了这一区别：

* <u>AllReduce：</u>`dist.all_reduce(x)` 是原地操作：`x` 既是输入也是输出，调用接口本身没有单独的输出张量参数。
* <u>AllGather、ReduceScatter 与 AlltoAll：</u>`dist.all_gather_single(output, x)`、`dist.reduce_scatter_single(output, x)` 和 `dist.all_to_all_single(output, x)` 均接收显式的输出张量参数。当 `output` 使用独立分配的存储空间时，这些调用即为非原地操作，调用方必须提前按所需大小分配好 `output`。

如果在使用 `dist.all_reduce` 时希望保留 `x`，可以先拷贝一份再做归约：

```python
reduced = x.clone()
dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
```

这本质上仍然是对 `reduced` 执行原地 AllReduce，只是通过额外的一次拷贝和缓冲区换取了对 `x` 的保留。需要注意，底层的 `ncclAllReduce` API[^nccl-api] 本身支持分别传入独立的输入和输出指针；当两者传入相同指针时，则表示执行原地操作[^inplace]。

**SendRecv：** 点对点通信只需要参与通信的发送端和接收端配合，而无需整个通信组全体参与。每次发送都必须与具有相同元素个数和数据类型的接收相匹配[^p2p]。同一对有序 rank 之间的多条消息按提交顺序依次匹配，NCCL 不提供消息标签（tag）来加以区分。下面的示例通过一次批量提交与相邻 rank 交换数据：

```python
rank = dist.get_rank()
nranks = dist.get_world_size()
send_buffer = torch.full((4,), float(rank), device="cuda")
recv_buffer = torch.empty_like(send_buffer)

ops = [
    dist.P2POp(dist.isend, send_buffer, (rank + 1) % nranks),
    dist.P2POp(dist.irecv, recv_buffer, (rank - 1) % nranks),
]
requests = dist.batch_isend_irecv(ops)
for request in requests:
    request.wait()

received = recv_buffer + 1  # Safe on the stream on which we waited.
```

批量提交能够让彼此存在依赖关系的发送和接收操作共同推进[^p2p]；否则，如果所有 rank 都先发起阻塞式发送，就可能陷入大家互相等待对方尚未发出的接收操作的死锁。需要注意的是，同一批次中 `send` 与 `recv` 的书写先后本身并不是匹配规则，真正的匹配规则是每个对等节点在各个方向上的消息序列：如果 rank 0 向 rank 1 依次发送 `A` 和 `B`，那么 rank 1 从 rank 0 接收时也必须依次接收 `A` 和 `B`。

**非均匀 AlltoAll（Uneven AlltoAll）：** `dist.all_to_all_single`[^pytorch-splits] 支持通过 `input_split_sizes` 和 `output_split_sizes` 为每个节点指定不同的数据量。rank `i` 发送给 rank `j` 的数据量必须与 rank `j` 预期从 rank `i` 接收的数据量完全相等，且双方的数据类型必须一致。这些切分尺寸依然是主机侧的列表：它虽然能够支持不规则的通信流量（这在 Expert Parallel 的场景下很重要），但在 MoE 路由器于 GPU 端生成切分尺寸时，仍无法消除 GPU 到主机的同步依赖。

## 小结

集合通信原语是一层非常出色的抽象，极大简化了分布式机器学习系统的构建。不过，正如我们在后续关于 NCCL 和 DeepEP 的章节中会进一步探讨的那样，面对新兴的 MoE 工作负载，常规集合通信原语在某些场景下也会牺牲一部分效率。
尽管如此，集合通信原语在机器学习工作负载中依然应用广泛，因此我们将在下一章深入剖析它们的具体实现算法。

## 参考资料

[^pytorch]: PyTorch. *Distributed communication package*, Python collective APIs and synchronous/asynchronous operation semantics, version 2.15. <https://docs.pytorch.org/docs/2.15/distributed.html#synchronous-and-asynchronous-collective-operations>
[^streams]: NVIDIA. *NCCL User Guide*, “CUDA Stream Semantics.” <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/streams.html>
[^nccl-api]: NVIDIA. *NCCL User Guide*, “Collective Communication Functions.” <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html>
[^collectives]: NVIDIA. *NCCL User Guide*, “Collective Operations.” <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html>
[^pointers]: NVIDIA. *NCCL User Guide*, “Data Pointers.” <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/data.html>
[^cuda-graphs]: PyTorch. *CUDA semantics*, CUDA Graph capture constraints, version 2.15. <https://docs.pytorch.org/docs/2.15/notes/cuda.html#constraints>
[^nccl-graphs]: NVIDIA. *NCCL User Guide*, “Using NCCL with CUDA Graphs.” <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html>
[^fsdp]: PyTorch. *Getting Started with Fully Sharded Data Parallel (FSDP2)*, parameter AllGather, gradient ReduceScatter, and prefetching. <https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html>
[^zero-sm]: Zhenhao He, Siyuan Shen, Ke Wen, et al. *Zero-SM NCCL: A Systematic Guide to Designing and Deploying SM-Free GPU Communication*. NVIDIA and ETH Zurich, arXiv:2611.18075v1, 2026. <https://arxiv.org/html/2611.18075v1>
[^megatron]: Mohammad Shoeybi, Mostofa Patwary, Raul Puri, et al. *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*. Section 3, arXiv:1909.08053v4. <https://arxiv.org/html/1909.08053v4#S3>
[^nvls]: NVIDIA. *NCCL User Guide*, `NCCL_NVLS_ENABLE` and NVLink SHARP reduction offload. <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-nvls-enable>
[^performance]: NVIDIA. *nccl-tests*, “Performance reported by NCCL tests.” <https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md>
[^alltoall-bw]: NVIDIA. *nccl-tests*, `AlltoAllGetBw` in `src/alltoall.cu`, logical size and bandwidth correction. <https://github.com/NVIDIA/nccl-tests/blob/master/src/alltoall.cu>
[^pytorch-nccl]: PyTorch. `ProcessGroupNCCL.cpp`, stream selection in `collective`, input ordering in `syncStream`, and completion ordering in `WorkNCCL::wait` and `synchronizeStream`, version 2.15.0. <https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp>
[^pytorch-buffers]: PyTorch. *Distributed communication package*, `all_reduce`, `all_gather_single`, `reduce_scatter_single`, and `all_to_all_single` tensor arguments, version 2.15. <https://docs.pytorch.org/docs/2.15/distributed.html#collective-functions>
[^inplace]: NVIDIA. *NCCL User Guide*, “In-place Operations.” <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/inplace.html>
[^p2p]: NVIDIA. *NCCL User Guide*, “Point-to-point communication.” <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html>
[^pytorch-splits]: PyTorch. `distributed_c10d.py`, `all_to_all_single` and split-size arguments, version 2.15.0. <https://github.com/pytorch/pytorch/blob/v2.15.0/torch/distributed/distributed_c10d.py>
