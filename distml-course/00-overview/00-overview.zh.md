---
slug: overview-zh
title: "分布式机器学习系统"
author: "Yang Zhou 与 UCCL 社区 · 翻译：Zhiying Xu"
completed: "2026-11"
description: ""
type: overview
---

## 简介

如今，从超大规模LLM训练到稍小规模的推理服务，背后几乎都离不开分布式机器学习系统。
分布式机器学习系统由多块GPU或其他加速器组成：它们相互连接，各自承担一部分模型参数和运行状态，并协同地完成任务。
例如，GPT-6 Astra[^1]在约10万块NVIDIA NVL72 GB300 GPU上进行训练；Kimi K3[^2]在16个NVIDIA DGX Spark上部署推理。

<div class="figure-pair">
  <a href="/distml/00-overview/images/00-pretraining-gpus.png" aria-label="查看训练 GPU 截图原图">
    <img src="/distml/00-overview/images/00-pretraining-gpus.png" alt="Jensen Huang reports that GPT-6 Astra trained on roughly 100,000 NVIDIA Grace Blackwell GPUs." width="400"/>
  </a>
  <a href="/distml/00-overview/images/00-serving-gpus.png" aria-label="查看推理 GPU 截图原图">
    <img src="/distml/00-overview/images/00-serving-gpus.png" alt="llmwish.open reports serving Kimi K3 on 16 NVIDIA GB10 systems and shows the DGX Spark setup." width="400"/>
  </a>
</div>

分布式机器学习系统显然已成为了LLM infra的核心部分。然而，十年前课堂上学到的计算机网络知识，距离今天真正需要搭建的LLM infra，已经出现了巨大的缺口。本课程的目的，就在于补上这块缺口。这个课有三个特点：1）总结了UCCL通信系统开发者多年的一线经验；2）展示了许多实践技巧，这些已经在工业界得到验证，却很少见于公开资料；3）在讲概念的同时，还提供了代码，并尽可能用代码解释问题。如果你在准备头部AI Lab的面试，或者想深入研究LLM infra，又或者单纯喂给你的coding agent，这门课程都会有所帮助。根据分布式机器学习系统的难点出发，我们把课程分成五个部分：

**GPU 通信：** 分布式机器学习给GPU通信带来了巨大挑战，其中有两个原因：

* <u>通信墙：</u>为了不让昂贵的算力闲置，我们必须及时快速地向GPU发送数据。设备间通信速度几乎每年都在提升，目前一个 NVLink域内的总带宽甚至可以接近整个互联网的总带宽。
* <u>同步的工作负载：</u>分布式机器学习往往需要所有GPU保持同步。只要一个GPU稍微变慢，其他的GPU就只能等待，最终拖慢整个任务。这些等待时间会形成所谓的bubble，让昂贵的算力闲置。

更麻烦的是，GPU通信并不是一套统一的通信，而是由多种通信域组成：

* <u>Scale-up（纵向扩展）域：</u>典型技术包括NVIDIA NVLink、AMD Infinity Fabric、Google TPU的ICI（Inter-Chip Interconnect），Amazon Trainium的NeuronLink和NeuronSwitch。它们通常能为单颗芯片提供TB/s级带宽，但覆盖范围较小，一般连接几十个GPU或加速器。Google的ICI是个例外，在TPU v7上最多可连接9,216颗芯片。
* <u>Scale-out（横向扩展）域：</u>这里主要使用RDMA。几乎所有主流芯片厂商都在生产RDMA网卡，包括NVIDIA、Broadcom和AMD；AWS等云服务商也推出了自己的网卡，例如 EFA。根据硬件的代际不同，单块GPU的通信带宽可达400–1600Gb/s，也就是50–200GB/s。

**集合通信：** 当GPU数量从几块增加到成百上千块时，怎么样用统一的编程接口处理它们之间的通信呢？集合通信正是由此诞生。AllReduce、AllGather和ReduceScatter等集合通信操作，已经广泛应用于LLM的训练和推理。工业界最关心两个问题：

* <u>性能：</u>能否充分利用硬件，达到物理的带宽上限，也就是所谓的线速（line rate）。
* <u>容错：</u>在大规模系统中，故障不可避免，容错尤为重要。NCCL正在慢慢改进容错性，但目前仍然不太成熟。

**机器学习并行：** 有了集合通信这层编程接口，下一步就是把模型权重、运行状态和计算任务拆分到多块GPU上。常见的并行包括数据并行、张量并行、专家并行、上下文或序列并行，以及流水线并行。这些并行通过集合通信，实现了多个GPU之间的协同计算。

**内核（kernel）融合：** 这是分布式机器学习系统中的新兴方向，其重要程度与日俱增。传统通信操作（包括NCCL操作）通常由独立kernel完成，例如运行一次AllReduce kernel，因此通信与计算只能在几十毫秒这样的粗颗粒度上重叠。但是，MoE等模型引入了越来越多动态的token级操作，这就很值得把通信和计算融合进同一个kernel了：两者的重叠颗粒度能缩小到单个token级，甚至微秒级。内核融合建立在由GPU发起通信的机制上，例如NVLink LD/ST，GPU发起RDMA的IBGDA。

**加速器互连：** Google TPU、AWS Trainium、Meta MTIA和Microsoft MAIA等非GPU加速器正变得越来越常见。原因很简单：1）它们可以避开“NVIDIA税”，成本更低；2）NVIDIA GPU长期供不应求，难以满足工业界需求，这在推理系统中尤为常见。这些非GPU加速器大多从零开始设计，因此采用了许多有趣、千差万别的互连方案。遗憾的是，公开资料往往十分有限。本课程会尽可能梳理这些技术，带大家看看不同加速器内部究竟如何通信。

## 致谢

感谢Mibura和Verda为本课程提供服务器赞助。课程中的所有性能测试都在这些服务器上完成。

<div class="not-prose my-8 flex items-center justify-center gap-8">
  <img class="min-w-0" src="/distml/00-overview/images/00-mibura-logo.png" alt="Mibura" width="180" />
  <img class="min-w-0" src="/distml/00-overview/images/00-verda-logo.png" alt="Verda" width="140" />
</div>

## 参考资料

[^1]: Jensen Huang（@JensenHuang）。关于 GPT-6 Astra 训练集群的帖子。X，2026。<https://x.com/JensenHuang/status/2096700264569090384>
[^2]: @ciprianveg。关于使用 16 套 DGX Spark 部署 Kimi K3 推理服务的帖子。X，2026。<https://x.com/ciprianveg/status/2090432579451097096>
