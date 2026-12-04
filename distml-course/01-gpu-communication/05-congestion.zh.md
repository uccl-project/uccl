---
slug: zh/gpu-communication/congestion
title: "Congestion"
author: "Yang Zhou 与 UCCL 社区 · 翻译：Yulong Tang"
completed: "2026-12"
description: ""
language: zh
part: 1
order: 5
---

## 简介

大规模管理RDMA网络拥塞极具挑战性，尤其是在同时面对网络拥塞与网络设备故障的时候。其中故障类型包括停止故障（fail-stop）和灰色故障（grey failures）。
这些RDMA网络拥塞问题反复出现，一直困扰着大规模训练任务[^mrc-blog][^mrc-paper][^meta][^hpn]。
我们认为其中一个关键原因在于，网络厂商沿用了旧CPU时代的一些错误设计决策，例如单路径拥塞控制，以及依赖PFC（Priority Flow Control，优先流量控制）的无损网络。

实际上，CPU工作负载与GPU工作负载有着本质区别：

* CPU流量模式通常是零星分散的，而GPU流量则呈现高度同步的突发特征（即所有GPU会在同一时刻发起RDMA write）。
* 相比小消息的延迟，GPU工作负载更关心大消息的传输耗时。
* GPU工作负载对99分位（P99）的长尾网络性能极为敏感。

值得一提的是，AWS EFA率先在其自研EFA RDMA网卡上推出了名为SRD[^srd]的多路径RDMA传输协议，用来连接其全部GPU与Trainium加速器。
OpenAI MRC也将这种多路径传输思想应用到了来自NVIDIA、Broadcom和AMD的商用RDMA网卡上。
话不多说，接下来我们依次探讨：为什么会发生拥塞、多路径传输如何解决这一问题、实际工程中如何排查RDMA性能问题，以及NVLink scale-up域本身是否也会出现拥塞。

## 为什么会发生拥塞？

网络总带宽充足，并不意味着每次传输都能分到应得的份额。[上一章](/distml/zh/gpu-communication/topology/)介绍了fat-tree拓扑如何提供多条路径；而这一章要关注的问题是，流量在现实中能否均匀地利用这些路径。

**流冲突（Flow collision）：** 两条大流可能会被分配到同一条路径上，而其他路径却处于空闲状态。传统的等价多路径路由（ECMP）通过对数据包头部字段做哈希来选择下一跳，从而让同一条流的所有数据包走相同路径。然而每块GPU通常只有少数几条大流，这些哈希结果往往无法均匀分摊。OpenAI[^mrc-blog]和Meta[^meta]都曾在各自的文章中描述过训练流量中的这一问题：一次流冲突可能会贯穿整个集合通信过程，使受影响的GPU成为拖慢全局进度的慢节点（straggler）。

<figure>
<a href="/distml/01-gpu-communication/images/05-flow-collision.png" aria-label="查看流冲突示意图全分辨率原图">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/05-flow-collision.png" width="3840" height="1631" loading="lazy" decoding="async" alt="OpenAI diagram showing blue and green GPU flows colliding on a shared link between a tier-0 leaf and a tier-1 spine, while other paths remain unused." />
</a>

<figcaption>

负载均衡不佳导致的拥塞。图片转载自OpenAI的MRC博客[^mrc-blog]，由原始矢量图重新渲染。

</figcaption>
</figure>

即便两条流的目的地不同，共享的上行链路也会同时限制它们。例如，如果两个发送端各自发出400 Gb/s的流量，合计800 Gb/s的数据无法塞进这一条链路。拥塞控制可以让它们降速，但单纯降速并不能利用那些空闲路径。这正是“控制发送速率”与“选择更优路径”之间的区别。

还有其他几个问题会把局部瓶颈放大成波及面大得多的整体性能下降：

* <u>PFC背压：</u>PFC[^pfc]暂停的是交换机端口上的整个流量优先级队列，而不是单独某一条造成拥塞的流。当发生拥塞的接收端向上游交换机发送Pause帧后，上游交换机的缓冲区可能随之填满，进而继续向更上游触发Pause。共享这些队列的其他无关传输也不得不等待，从而引发队头阻塞（head-of-line blocking）。一张卡死的网卡甚至能让这条连锁反应持续下去，演变成PFC风暴，使得单个故障端点波及自身传输之外的大量训练任务。
* <u>故障交换机或网卡：</u>设备可能在保持可达状态的同时不断丢包或转发过慢。这种灰故障（grey failure）[^mrc-paper]比干脆的链路中断（link-down）更难处理：路由表仍会继续选择这条路径，而重传则会拖慢整个集合通信。传输层必须能够主动探测劣化路径并将流量切走，而不能坐等设备从路由表中消失。
* <u>拥塞控制参数调优不当：</u>即便底层网络完全健康，如果发送端反应过于激进或过于迟缓，性能依然会很差。例如在传统的RDMA拥塞控制算法DCQCN中，ECN标记阈值与速率调节参数需要在链路利用率、队列堆积和恢复速度之间做权衡。像HPCC[^hpcc]这样更新的拥塞控制算法利用更精准的拥塞反馈来控制队列长度，但它们本身并不能把一条流从拥塞路径上移走。
  * 一个更贴近实际的例子是：在公有GPU云上，你会发现RDMA网络通常相当拥挤，集合通信性能也很容易出现意料之外的下滑。这正是因为公有云为了避免跨租户的网络干扰，往往会设置非常严苛的拥塞控制参数，但结果却把每个租户的网络性能都拉低了。

虽然听起来有些绝对，但我们的观点如下：

* 单路径拥塞控制不适用于GPU网络。尤其是当存在空闲备用路径时，单纯依靠速率控制无法解决持续性的流冲突。
* PFC就像一个幽灵，会出人意料地拉低任意任务的性能，在硬件发生故障或异常时尤其明显。

## 多路径传输

多路径传输允许单次数据传输同时使用多条路由，而不必受制于单一的哈希选择。这就要求接收端能够处理乱序到达的数据包，发送端也必须能够避开拥塞或故障路径。AWS自研的SRD[^srd]在EFA上开创了这一路线；下面介绍两种将多路径能力带到更广泛RDMA网卡上的方案。

<figure>
<a href="/distml/01-gpu-communication/images/05-multipathing.png" aria-label="查看多路径数据包喷洒示意图全分辨率原图">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/05-multipathing.png" width="3840" height="1631" loading="lazy" decoding="async" alt="OpenAI diagram showing packets from both GPU flows spread across all four tier-1 spines to balance the load across multiple paths." />
</a>

<figcaption>

将数据包分散发送到多条路径上可以均衡负载。图片转载自OpenAI的MRC博客[^mrc-blog]，由原始矢量图重新渲染。

</figcaption>
</figure>

**OpenAI MRC：** MRC[^mrc-paper]将数据包喷洒（packet spraying）和丢包恢复下沉到网卡中实现。每个数据包都携带足够的信息，可以独立到达最终的内存地址，因此即使前面的数据包尚未到达，接收端也能直接将数据写入对应位置。发送端将数据包分散到多条路径上，并对丢失的数据包进行选择性重传，从而让网络得以在关闭PFC的情况下运行。

MRC还使路径选择能够响应网络拥塞与故障：拥塞路径会被替换，发生丢包的路径会被避开并定期探测其是否恢复。OpenAI将这一机制与静态SRv6源路由[^mrc-blog]结合起来，使网卡无需等待全网路由收敛即可切换路径。更多细节可参考我们的[MRC解析文章](https://uccl-project.github.io/posts/openai-mrc/)。

**UCCL-Tran：** UCCL-Tran[^uccl-tran]在CPU上实现传输控制，同时继续利用现有RDMA网卡完成有效载荷传输。在其RC/UC后端中，它将消息切分为多个chunk并通过多条QP发送；`write-with-imm`负责把有效载荷写入目标内存，并将控制信息暴露给接收端CPU。UCCL-Tran依据每条路径的RTT来选择拥塞较轻的路径，并控制在途（in-flight）数据量。这种设计还让我们无需重新设计网卡硬件，就能灵活调整丢包恢复和拥塞控制策略，包括在UC后端实现选择性重传，以及基于接收端驱动的准入控制（admission control）。详见我们的[OSDI论文](https://www.usenix.org/system/files/osdi26-zhou-yang.pdf)与[UCCL代码仓库](https://github.com/uccl-project/uccl)。

需要注意的一点是，多路径传输依然无法突破接收端自身的处理上限：如果多块GPU同时向同一块GPU发送数据，所有路径最终都会汇入同一张目标网卡和同一条内存通路，从而引发接收端拥塞。
这就是所谓的**incast**。要解决incast问题，即便网络内部已经实现了负载均衡，我们仍需对发送端进行速率控制（pacing），或者由接收端分配发送额度（credits），正如UCCL-Tran[^uccl-tran]所支持的那样。

## 故障排查

我们常听到一个调侃：大多数训练任务的失败在表面上都会表现为NCCL或网络故障，而在这些故障中，只有极少一部分能被彻底定位；大多数时候，大家只是重启任务，然后忽略这次报错。
这个玩笑恰如其分地反映了排查RDMA网络问题的巨大难度。
这里我们简单列出几条建议，希望能对实际的网络调试有所帮助。

**测量先行：** 首先找出究竟是哪项资源拖慢了传输。可以对比单对GPU与多对GPU并发传输的表现，以及同leaf交换机下与跨leaf交换机之间的流量表现。如果单独一对GPU就很慢，问题通常出在链路健康状况或GPU–NIC通路上；如果只有在并发时才变慢，则指向资源争用。此外，也要直接测量实际的集合通信性能，因为良好的点对点带宽并不保证集合通信一定快。

对于RoCE网卡，PFC计数器[^counters]有助于定位背压的来源。可以在出现变慢的时间段前后，针对与RDMA端口关联的以太网接口读取这些计数器：

```bash
ethtool -S <interface>
```

* <u>接收到的Pause帧：</u>在`mlx5`驱动上，`rx_prio<p>_pause`增长意味着上游设备正在要求当前网卡暂停优先级`p`的发送。`rx_prio<p>_pause_duration`会以微秒为单位报告暂停时长，这比单独看Pause帧数量更有参考价值。
* <u>发送出的Pause帧：</u>`tx_prio<p>_pause`增长意味着当前网卡正在向上游施加背压，阻止更多入向流量进入。此时应检查接收端的PCIe或内存通路是否能够足够快地消化数据，这一点我们在前一章中也讨论过。
* <u>关联多种指标：</u>将同一时间窗口内的Pause增量与端口吞吐量、丢包数、ECN标记以及链路错误计数器放在一起对比。Pause本身只代表存在背压，真正的根因可能位于更下游的位置。注意这些都是以太网PFC计数器；InfiniBand使用的是基于信用（credit-based）的流控机制。

**追踪受影响流量：** 交换机遥测可以找出被聚合网卡计数器掩盖的问题流或问题队列。Broadcom和NVIDIA都提供了相应工具，具体取决于交换机ASIC及所安装的软件：

* <u>Broadcom：</u>BroadView[^broadview]提供用于捕捉微突发（microburst）的缓冲区占用追踪、用于逐流统计的Flow Tracker，以及用于追踪特定流量在ECMP或LAG中选路情况的Live-PTI。这些工具可以帮助确认是否存在多条流碰撞在同一条上行链路上、而其他链路却利用率不足的问题。
* <u>NVIDIA：</u>What Just Happened（WJH）[^wjh]会在Spectrum交换机上记录异常数据包及其丢弃原因。配合NetQ，它可以帮助定位受影响的端点与交换机；延迟和拥塞监控功能则需要Spectrum-2及更新型号。利用事件时间戳，可以将网络事件与具体的集合通信变慢对应起来。

**调整NCCL参数：** 针对观测到的瓶颈调整对应参数，然后重新运行同一负载进行验证。首先可以设置`NCCL_DEBUG=INFO`和`NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH`[^nccl-env]，查看实际选用的传输层、网卡以及拓扑。以下三组参数在排查中尤为常用：

* <u>网卡选择：</u>`NCCL_IB_HCA`用于选择RDMA接口；`NCCL_CROSS_NIC=0`倾向于在不同节点间匹配对应的rail，在跨rail代价较高时很有帮助。这些设置需要与物理拓扑相匹配。
* <u>路径多样性：</u>`NCCL_IB_QPS_PER_CONNECTION`用于增加QP数量；`NCCL_IB_SPLIT_DATA_ON_QPS=1`会把每条消息拆分到多个QP上发送，设为`0`则会在多个QP之间轮转发送消息。增加QP数量能提升路由多样性，但也可能增加延迟，而且在ECMP下依然可能发生冲突。
* <u>传输粒度：</u>`NCCL_P2P_NET_CHUNKSIZE`和`NCCL_BUFFSIZE`[^debug-nccl]会影响传输块大小和缓冲区配置。根据我们的调试经验，有时还需要调整channel数量以及PCIe relaxed ordering。这些参数的效果高度依赖具体负载和网络后端，因此照搬另一个集群的参数配置并不可靠。

通过对照实验可以把网络问题与本地通信问题隔离开来。例如，排查时可以临时设置`NCCL_P2P_DISABLE=1`和`NCCL_SHM_DISABLE=1`[^debug-nccl]，强制本地传输也走网络传输路径以进行诊断；测试结束后记得恢复。我们的[NCCL调试文章](https://uccl-project.github.io/posts/debug-nccl/)详细梳理了这一流程以及大量参数实验。

## NVLink 也会发生拥塞吗？

遗憾的是，答案是肯定的。尽管NVLink带宽很高，但它同样会面临负载不均和拥塞问题。例如，论文*Scale-up networking research: the next frontier*[^scale-up]在DGX H100上的实测发现，物理地址会以确定性的方式将流量映射到特定的NVLink通道（lane）上，因此某些访存模式会让个别通道过载，而其他通道却处于闲置状态。同一项研究还表明，incast会触发背压，进而拖慢参与其中的某个发送端发往另一无关目的地的传输。由此可见，哪怕是单层NVSwitch网络也会出现队头阻塞。论文作者为此针对copy engine和SM发起的传输设计了基于延迟的速率控制原型，以减轻这种相互干扰。

甚至在NVLink尚未打满之前，通信也可能通过共享的GPU内存子系统拖慢计算。论文*Understanding Contention in GPU Scale-Up Domains*[^contention]指出，重叠执行的copy engine、SM和TMA传输之间对带宽的分配并不均匀，而且NVLink流量会通过内存子系统拖慢attention kernel的执行。这意味着，把传输做成异步或不占用SM，并不代表它与计算重叠就是“零开销”的。我们应该同时测量关键路径上的计算kernel耗时与集合通信延迟，如果发现重叠反而拉长了整体迭代时间，就需要对后台传输做速率控制、分块或延后调度。

## 小结

对于LLM工作负载而言，网络拥塞是一个极具挑战性的问题。我们认为要彻底解决它，必须在架构设计上做出根本性转变，正如AWS EFA/SRD、OpenAI MRC和UCCL-Tran所做的那样。我们也希望通过这门DistML课程——尤其是网络拥塞这一章——让更广泛的LLM系统社区（包括工业界与学术界）认识到转向多路径传输并抛弃PFC的重要性。

## 参考资料

[^mrc-blog]: OpenAI. *Supercomputer networking to accelerate large scale AI training*. May 5, 2026. <https://openai.com/index/mrc-supercomputer-networking/>
[^mrc-paper]: Joao Araujo et al. *Resilient AI Supercomputer Networking using MRC and SRv6*. <https://cdn.openai.com/pdf/resilient-ai-supercomputer-networking-using-mrc-and-srv6.pdf>
[^meta]: Adithya Gangidi et al. *RDMA over Ethernet for Distributed AI Training at Meta Scale*. ACM SIGCOMM 2024. <https://engineering.fb.com/wp-content/uploads/2024/08/sigcomm24-final246.pdf>
[^hpn]: Kun Qian et al. *Alibaba HPN: A Data Center Network for Large Language Model Training*. ACM SIGCOMM 2024. <https://ennanzhai.github.io/pub/sigcomm24-hpn.pdf>
[^srd]: AWS HPC Blog. *How we enabled uncompressed live video with CDI over EFA*. <https://aws.amazon.com/blogs/hpc/how-we-enabled-uncompressed-live-video-with-cdi-over-efa/>
[^pfc]: NVIDIA. *NVIDIA Onyx*, “Priority Flow Control (PFC)” and “PFC Watchdog.” <https://networking-docs.nvidia.com/onyxum/3104706lts/priority-flow-control-pfc>
[^hpcc]: Yuliang Li et al. *HPCC: High Precision Congestion Control*. ACM SIGCOMM 2019. <https://liyuliang001.github.io/publications/hpcc.pdf>
[^uccl-tran]: Yang Zhou et al. *UCCL-Tran: An Extensible Software Transport Layer for GPU Networking*. USENIX OSDI 2026. <https://www.usenix.org/system/files/osdi26-zhou-yang.pdf>
[^counters]: Linux kernel documentation. *Ethtool counters*, `mlx5` priority port counters. <https://docs.kernel.org/networking/device_drivers/ethernet/mellanox/mlx5/counters.html>
[^broadview]: Broadcom. *BroadView Analytics*, buffer statistics, Flow Tracker, and Live-PTI features. <https://www.broadcom.com/products/ethernet-connectivity/software/broadview-analytics>
[^wjh]: NVIDIA. *Configure and Monitor What Just Happened*, Cumulus NetQ documentation. <https://docs.nvidia.com/networking-ethernet-software/cumulus-netq-51/Manage-Events-and-Notifications/Monitor-WJH-Events/>
[^nccl-env]: NVIDIA. *NCCL Environment Variables*. <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>
[^debug-nccl]: UCCL Team. *How to Debug NCCL Performance Issues for ML Workloads?* June 30, 2025. <https://uccl-project.github.io/posts/debug-nccl/>
[^scale-up]: Andrei Stan et al. *Scale-up networking research: the next frontier*. ACM HotNets 2026. <https://djapg7v42ea9q.cloudfront.net/pdf/hotnets26-final29.pdf>
[^contention]: William X. Zheng et al. *Understanding Contention in GPU Scale-Up Domains*. ACM HotNets 2026. <https://djapg7v42ea9q.cloudfront.net/pdf/hotnets26-final216.pdf>
