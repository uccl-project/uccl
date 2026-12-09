---
slug: zh/gpu-communication/topology
title: "硬件拓扑"
author: "Yang Zhou 与 UCCL 社区 · 翻译：William X. Zheng"
completed: "2026-11"
description: ""
language: zh
part: 1
order: 4
---

## 简介

在前三章中，我们重点讨论了如何对 NVLink 和 RDMA 进行编程，但仅掌握这些还不足以获得极致性能。
目前我们还缺少一块关键拼图，那就是硬件拓扑——数十万块 GPU 究竟是如何互连在一起，从而像一台巨型计算机那样协同工作的。
拓扑结构之所以至关重要，是因为它在很大程度上决定了数据的邻近性与局部性，进而决定整体能达到的 TFLOPs。
接下来，我们将由小到大依次剖析这些硬件拓扑：从一台多 GPU 服务器，到一座 NVL72 机柜，再到一个 GPU 集群。

## 多 GPU 服务器

**基于 NVLink 的 8 卡服务器：** 一台 8 GPU Hopper 节点为机内通信与跨机 RDMA 采用了彼此独立的路径，分别对应前几章介绍的机制：

* <u>GPU-to-GPU：</u>全部 8 块 GPU 都连接到 4 个 NVSwitch[^fabric-manager]，因此即使两块 GPU 隶属于不同的 CPU 插槽（socket），它们之间的对等显存访问也始终走 NVLink。
* <u>GPU-to-NIC（网卡）：</u>每块 GPU 通过 PCIe 连接到邻近的一块 400 Gb/s ConnectX-7 网卡。在不计协议开销的情况下，一条 PCIe 5 ×16 链路单向可提供约 64 GB/s 带宽，通常足以支撑该网卡 50 GB/s 的网络速率。

<figure>
<a href="/distml/01-gpu-communication/images/04-h100-server.png" aria-label="打开全分辨率的 Hopper 节点拓扑图">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/04-h100-server.png" width="3840" height="1992" loading="lazy" decoding="async" alt="简化版 Hopper 节点拓扑：两颗 CPU 连接到 8 个 PCIe 交换机，每个交换机服务 1 块 GPU 和 1 块 CX7 网卡；全部 8 块 GPU 连接到 4 个 NVSwitch。" />
</a>

<figcaption>

Hopper 节点布局，改编自 DeepSeek-V3 硬件论文的图 2[^deepseek]。每对 GPU–NIC 配备一个 PCIe 交换机；图中 NVLink 连线代表链路束。

</figcaption>
</figure>

有些 Hopper 节点会将两块 GPU 和两块网卡挂在同一个 PCIe 交换机下，例如 NVIDIA 的 HGX 参考架构[^hgx-b200]。一个很自然的问题是：共享交换机会让它们的带宽减半吗？这取决于流量是停留在交换机内部，还是需要向上经过 CPU：

* <u>GPU 显存 RDMA：</u>如果交换机能够在内部无超额订阅（oversubscription）的情况下就地转发对等访问流量，两对 GPU–NIC 就可以同时跑满线速。像 Broadcom PEX89000[^pcie-switch] 这类交换机支持在不同端口之间并发转发。两块 400 Gb/s 网卡总共需要 100 GB/s 带宽，但这些流量并不经过通往 CPU 的上行链路。
* <u>CPU 内存 RDMA：</u>两块网卡都必须经过面向 CPU 的连接。如果它们共享一条 PCIe 5 ×16 上行链路，这条链路约 64 GB/s 的带宽预算无法承载两者合计 100 GB/s 的流量。增加上行通道（lane）数量会有所帮助，但 CPU 内存带宽仍可能成为最终瓶颈。

因此，GPU–NIC 局部性关注的是整条 PCIe 路径，而非死板的一对一配对。同一个交换机下的第二块网卡可能同样近；而位于另一个交换机或另一颗 CPU 插槽之后的网卡，则可能需要经过根复合体（root complex）[^gpudirect] 走一条更慢且共享的路径。

最新的 Blackwell Ultra 服务器通过拓宽面向 GPU 的 PCIe 路径来提升网络带宽。如下图所示，HGX B300 架构[^hgx-b300] 在每块 ConnectX-8 网卡[^cx8] 内部集成了 PCIe 交换机，使其两侧可以采用不同的速率：

* <u>GPU 侧：</u>PCIe 6 ×16 单向可提供约 128 GB/s 带宽，足以匹配 800 Gb/s（即 100 GB/s）的网卡速率。
* <u>CPU 侧：</u>PCIe 5 ×16 单向仍提供约 64 GB/s 带宽。因此，通过这一连接，网卡访问 GPU 显存时可以达到比访问 CPU 内存更高的速率。

<figure>
<a href="/distml/01-gpu-communication/images/04-b300-server.png" aria-label="打开全分辨率的 HGX B300 拓扑图">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/04-b300-server.png" width="3840" height="1680" loading="lazy" decoding="async" alt="8 块 B300 GPU 通过 PCIe 6 连接到 8 块 CX8 网卡，各网卡再通过 PCIe 5 连接到两颗 CPU。每块 GPU 同时连接到两个 NVSwitch。" />
</a>

<figcaption>

HGX B300 拓扑[^hgx-b300]。每块 CX8 均内置 PCIe 交换机；两个 NVSwitch 互连全部 8 块 GPU[^fabric-manager]。

</figcaption>
</figure>

需要特别注意的是，CPU 侧的瓶颈可能会向上游传播到整个网络中。如果远端 GPU 向 CPU 内存执行 RDMA Write 的速度超过接收端从网卡排空数据的速度，接收缓冲区就会被填满。在启用了 PFC（基于优先级的流量控制）[^pfc] 的 RDMA 网络中，接收端会暂停上游流量，从而将背压扩散开来。因此，我们需要限制在途（inflight）数据量，并按接收端的处理能力来调节发送速率——这部分内容将在[拥塞一章](/distml/zh/gpu-communication/congestion/)中详细讨论。

**基于 PCIe 的 8 卡服务器：** 在没有 NVLink 的情况下，GPU 之间的对等访问通信必须与 RDMA 共享 PCIe。NVIDIA 的 RTX PRO 服务器[^rtx] 很好地展示了由此带来的带宽影响：

* <u>拓扑：</u>每个 PCIe 交换机连接两块 RTX PRO 6000 Blackwell Server Edition GPU 和一块 400 Gb/s 网卡。均分之后，每块 GPU 可获得 200 Gb/s 的网络带宽。
* <u>争抢：</u>对等显存访问与 RDMA 共用同一个 GPU PCIe 端口。即使 GPU 之间的对等传输完全停留在单个交换机内部，它依然会占用原本可供网卡使用的端口带宽。

<figure>
<a href="/distml/01-gpu-communication/images/04-rtx-server.png" aria-label="打开全分辨率的 RTX PRO 服务器拓扑图">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/04-rtx-server.png" width="3840" height="1536" loading="lazy" decoding="async" alt="8 块 RTX PRO GPU 两两一组挂在 4 个 PCIe 交换机下。每对 GPU 共享一块 400 Gb/s 网卡，每个交换机连接到一颗 CPU。" />
</a>

<figcaption>

RTX PRO 服务器拓扑[^rtx]，省略了存储与管理连接。

</figcaption>
</figure>

因此，如果要让本地拷贝与 RDMA 重叠执行，前提是有足够富余的 PCIe 带宽。把这些操作放进并发内核中并不会增加它们所共享端口的总容量；同时，我们还需要考虑究竟是哪两块 GPU 共享同一个交换机和网卡。

**NVL72 系列 4 卡服务器：** NVL72 计算托盘（compute tray）通过 NVLink-C2C 为 GPU 提供了带宽高得多的 CPU 内存访问通道。一个 GB300 计算托盘[^gb300-tray] 包含两颗 Grace CPU、4 块 GPU 和 4 块 ConnectX-8 网卡：

* <u>CPU 内存：</u>每颗 Grace CPU 通过 NVLink-C2C[^grace-blackwell] 服务两块 GPU，这两块 GPU 共享 900 GB/s 的双向带宽。作为对比，PCIe 5 ×16 的双向带宽约为 128 GB/s。实际传输速率还会受到 CPU DRAM 带宽的制约。
* <u>网卡访问：</u>每块 GPU 都配有专属的 CX8 网卡，其面向 GPU 采用 PCIe 6、面向 CPU 采用 PCIe 5 的设计，与上述 B300 服务器相同。
* <u>CPU 局部性：</u>两颗 Grace CPU 之间通过带宽较窄的 CLinks[^gb300-tray] 互连。访问另一颗 CPU 的内存需要跨过这条额外链路，因此 CPU 缓冲区仍应尽量放置在消费该数据的 GPU 附近。

<figure>
<a href="/distml/01-gpu-communication/images/04-gb300-tray.png" aria-label="打开全分辨率的 GB300 计算托盘拓扑图">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/04-gb300-tray.png" width="3840" height="1584" loading="lazy" decoding="async" alt="两颗 Grace CPU 各自通过 NVLink-C2C 连接两块 GPU，两颗 CPU 之间由 CLinks 互连。4 块 CX8 网卡通过 PCIe 6 连接 GPU，通过 PCIe 5 连接 CPU。" />
</a>

<figcaption>

GB300 计算托盘[^nvl72]。GPU 到 GPU 的 NVLink 连接延伸至机柜级交换机，详见下一节。

</figcaption>
</figure>

Vera Rubin 延续了 4 GPU、2 CPU 的托盘结构，同时进一步提升了链路速率。其 ConnectX-9 网卡[^rubin] 可为每块 GPU 提供 1.6 Tb/s 带宽。纵观这些代际演进，下一步的思路是一致的：将多个计算托盘互连成一个更大规模的 NVLink 域。

## NVL72 机柜

**多托盘互连：** NVL72 将 NVLink 域从单机的 8 块 GPU 跨托盘扩展到了 72 块 GPU。一座 GB200/GB300 机柜[^nvl72] 包含：

* <u>计算托盘：</u>18 个托盘 × 4 块 GPU = 72 块 GPU。
* <u>交换托盘：</u>9 个托盘 × 2 个 NVSwitch = 18 个 NVSwitch。
* <u>连接方式：</u>每块 GPU 与全部 18 个 NVSwitch 各有一条 NVLink 连接。因此，任意两块 GPU 之间（包括位于不同托盘中的 GPU）只需经过一跳 NVSwitch 即可通信。

<figure>
<a href="/distml/01-gpu-communication/images/04-nvl72-fabric.png" aria-label="打开全分辨率的 NVL72 机柜与互连拓扑图">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/04-nvl72-fabric.png" width="3840" height="1800" loading="lazy" decoding="async" alt="NVL72 机柜包含上方的 10 个计算托盘、中间的 9 个交换托盘和下方的 8 个计算托盘。全部 72 块 GPU 连接到全部 18 个 NVSwitch 芯片，每块 GPU 与每个交换芯片之间有一条 NVLink。" />
</a>

<figcaption>

GB200/GB300 机柜及 NVLink 互连网络[^nvl72]，省略了重复连线。

</figcaption>
</figure>

**实际部署：** 受供电、散热等因素限制，一个 72 GPU 的 NVLink 域有时会跨越多个物理机柜。例如，Meta 的 Prometheus 集群部署[^prometheus] 展示了网络带宽与运维需求如何影响机柜布局：

* <u>GB200：</u>Catalina/Ariel 将 72 块 GPU 分布在两座机柜中，合计功耗约 120 kW。每块 GPU 配备两块 400 Gb/s CX7 网卡。Meta 采用这一设计是为了让每块 GPU 获得 800 Gb/s 带宽，而非标准 GB200 配置的 400 Gb/s。
* <u>GB300：</u>Clemente 将 72 块 GPU 集成在一座功耗约 135 kW 的单机柜内。每块 GPU 仅需一块 CX8 网卡即可提供同样的 800 Gb/s 带宽，从而减少了网卡数量与布线复杂度。
* <u>8 块备用 GPU：</u>Meta 将 72 块 GPU 中的 64 块用于训练切片，另保留 8 块用于故障恢复。这样做既契合 2 的幂次并行分组，也允许在从检查点（checkpoint）重启前迅速替换故障 GPU。这里的备用数量属于资源分配策略，并非在机柜 72 块 GPU 之外额外增加 8 块。

NVLink 为这些 GPU 提供了高速的本地 Scale-up 域，但更大规模的作业仍必须在多个域之间通信。这就引出了连接整个集群的 RDMA Scale-out 网络。

## GPU 集群

**网络拓扑：** 集群网络必须在众多 NVLink 域之间承载流量，同时避免将其汇聚到某个瓶颈。下面我们来看三种相互关联的设计：首先是基础交换网络，其次是如何将 GPU 接入该网络，最后是如何将网络拆分为多个平面。

* <u>胖树（Fat-tree）：</u>胖树在服务器之间提供多条等价路径。在下面的两层折叠 Clos（folded-Clos）示例中，每台 Leaf（叶）交换机都连接到每台 Spine（脊）交换机，因此跨 Leaf 传输会经过 Leaf–Spine–Leaf 路径。每台 Leaf 交换机拥有两条面向网卡的 400 Gb/s 下行链路和两条 400 Gb/s 上行链路，其下行与上行容量比[^oversubscription] 为 800:800，即 1:1。下图展示的是全对分带宽（full bisection bandwidth）[^bisection]——即使按最窄的割面将所有网卡均分为两半，跨割面链路依然足以承载其中一半网卡的合计线速：在这里为单向 4 × 400 Gb/s = 1.6 Tb/s。
  * <u>超额订阅（Oversubscription）：</u>移除一台 Spine 交换机后，每台 Leaf 交换机面向网卡仍有 800 Gb/s，但面向核心交换网络只剩 400 Gb/s，容量比变为 2:1。
  * <u>欠额订阅（Undersubscription）：</u>增加第三台 Spine 交换机后，每台 Leaf 交换机拥有 1,200 Gb/s 上行带宽来对应 800 Gb/s 的网卡带宽，容量比为 2:3，具备富余的上行容量。

<figure>
<a href="/distml/01-gpu-communication/images/04-fat-tree.png" aria-label="打开全分辨率的胖树拓扑图">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/04-fat-tree.png" width="3840" height="1536" loading="lazy" decoding="async" alt="一个具有两台 Spine、四台 Leaf 和八块网卡的全对分折叠 Clos 网络。每条链路单向带宽为 400 Gb/s，每台 Leaf 具有两条面向网卡的链路和两条上行链路。一条虚线割面将网卡分为左右各四块，穿过四条链路，单向总带宽为 1.6 Tb/s。" />
</a>

<figcaption>

遵循 NVIDIA Scale-out 架构[^network-topology] 的 1:1 Leaf/Spine 交换网络。虚线标示一个对分割面；所有链路均为全双工。

</figcaption>
</figure>

* <u>轨道优化胖树（Rail-optimized fat-tree）：</u>轨道（Rail）设计将不同服务器中相同编号的 GPU–NIC 配对拉近。每台服务器的 NIC 0 连接到 Rail 0，NIC 1 连接到 Rail 1，依此类推。相同索引的 GPU 可以在同一个 Leaf 交换机组内直接通信[^pxn]，而服务器内不同索引的 GPU 之间则通过 NVLink 搬运数据。当集合通信沿对应 Rail 进行时，这能减少对上层网络的占用——正因如此，某些公有云中不同 Rail 的 GPU 之间甚至不提供 RDMA 连通性。

<figure>
<a href="/distml/01-gpu-communication/images/04-rail-optimized.png" aria-label="打开全分辨率的轨道优化拓扑图">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/04-rail-optimized.png" width="3840" height="1776" loading="lazy" decoding="async" alt="两台服务器中相同索引的 GPU 与网卡连接到同一个 Rail 的 Leaf 交换机。每台服务器内部的 GPU 通过 NVLink 互连，Spine 交换机则将各个 Rail 互连起来。" />
</a>

<figcaption>

一个四轨道（four-rail）示例[^pxn]。实线和虚线网络连线分别区分两台服务器。

</figcaption>
</figure>

* <u>多平面拓扑（Multi-plane topology）：</u>平面（Plane）将每块 GPU 的带宽分散到多个彼此独立的交换网络中。OpenAI[^mrc-blog] 将一块 800 Gb/s 网卡拆分为 8 条 100 Gb/s 连接，分别接入 8 个平面。这样一来，一台 51.2 Tb/s 的交换机就可以提供 512 个 100 Gb/s 逻辑端口，而不是 64 个 800 Gb/s 逻辑端口。更高的端口数让每个平面仅用两层架构就能连接多得多的 GPU。

<figure>
<a href="/distml/01-gpu-communication/images/04-mrc-multiplane.png" aria-label="打开全分辨率的 OpenAI 多平面拓扑图">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/04-mrc-multiplane.png" width="3840" height="1844" loading="lazy" decoding="async" alt="OpenAI 的八平面网络中，每个平面包含 512 台 Leaf 交换机和 256 台 Spine 交换机。每台 Leaf 连接 256 块 GPU，总计 131,072 块 GPU 共享全部 8 个平面。" />
</a>

<figcaption>

采用多平面架构能够仅用两层网络构建超大规模集群。同一批 GPU 连接到全部 8 个平面。图片来源：OpenAI MRC 博客[^mrc-blog]。

</figcaption>
</figure>

要充分利用这些并行路径，还需要传输层的配合。MRC[^mrc-spec] 会将单次传输的数据包分散发送到多条路径上，并在接收端处理乱序到达。Rail 将不同 GPU 上对应编号的网卡分组互连；Plane 则为同一块 GPU 增加另一条独立交换网络连接。因此，Rail 与 Plane 可以结合使用，而非彼此替代的方案。

**深层拓扑与扁平拓扑：** 更多的交换机端口让我们能够在保持大型集群层级扁平的同时降低通信延迟。OpenAI 的设计[^mrc-blog] 体现了这一权衡：

* <u>更少的跳数：</u>两层网络的跨 Leaf 路径只需经过 3 台交换机；而跨 Pod 的三层路径则需要经过 5 台，不仅增加了转发延迟，也引入了更多可能形成排队的节点。
* <u>规模上限：</u>每台 512 端口的 Leaf 交换机拿出 256 个端口连接 GPU、256 个端口连接 Spine。在配备 512 台 Leaf 交换机时，最多可连接 `512 × 256 = 131,072` 块 GPU。若要在相同端口配比下继续扩展规模，就需要增加一层交换网络或换用更高基数（higher-radix）的交换机；接受一定程度的超额订阅则是另一种权衡。

**路径多样性：** 多条路径还能让通信在单条链路或单台交换机发生故障后继续进行。但我们需要在拓扑结构与故障恢复机制两个层面同时具备冗余：

* <u>拓扑冗余：</u>额外的 Spine 交换机可以抵御 Spine 故障，但如果某块 GPU 仅连接了一台 Leaf 交换机且该 Leaf 发生故障，增加 Spine 也无济于事。双 ToR（Dual-ToR）或多平面接入能在更靠近 GPU 的位置提供备选路径。在 8 个等速平面中损失其中 1 个时，只要其余平面保持可用，仍能保留八分之七的标称链路容量。
* <u>故障恢复：</u>传统交换网络通过 BGP 等分布式协议或集中式 SDN 控制器来更新路由。OpenAI 的 MRC/SRv6 设计[^mrc-paper] 则另辟蹊径：交换机保持静态转发表项，由发送端主动避开故障路径并通过另一条路径重传，无需等待全网路由收敛。

拥有足够多的路径只是第一步。我们还需要将流量均衡地分配到这些路径上，并防止接收端不堪重负——这正是下一章要重点探讨的内容。

## 小结

我常常惊叹于 GPU 硬件拓扑演进与分化得如此之快。当然，这在很大程度上是由遵循缩放定律（Scaling Laws）的 LLM 浪潮所驱动的。

我相信，透彻理解这些硬件拓扑并主动利用数据局部性，是打造极致性能 LLM 系统的关键所在。

## 参考资料

[^fabric-manager]: NVIDIA. *NVIDIA Fabric Manager*, “NVSwitch-Based Systems.” <https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html>
[^deepseek]: Chenggang Zhao et al. *Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures*. ISCA 2025, Figure 2. <https://arxiv.org/pdf/2505.09343>
[^hgx-b200]: NVIDIA. *NVIDIA HGX AI Factory for H100, H200, and B200*, “Components.” <https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory-h100-h200-b200/latest/components.html>
[^pcie-switch]: Broadcom. *PEX89000 Series: Managed PCI Express 5.0 Switches*, product brief. <https://docs.broadcom.com/doc/PEX89000-Managed-PCI-Express-5.0-Switches>
[^gpudirect]: NVIDIA. *GPUDirect RDMA*, “Supported Systems.” <https://docs.nvidia.com/cuda/gpudirect-rdma/#supported-systems>
[^hgx-b300]: NVIDIA. *NVIDIA HGX AI Factory*, “Components,” HGX B300 topology. <https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory/latest/components.html>
[^cx8]: NVIDIA Technical Blog. *NVIDIA ConnectX-8 SuperNICs Advance AI Platform Architecture with PCIe Gen6 Connectivity*. <https://developer.nvidia.com/blog/nvidia-connectx-8-supernics-advance-ai-platform-architecture-with-pcie-gen6-connectivity/>
[^pfc]: NVIDIA. *NVIDIA Onyx*, “Priority Flow Control (PFC).” <https://networking-docs.nvidia.com/onyxum/3104706lts/priority-flow-control-pfc>
[^rtx]: NVIDIA. *NVIDIA RTX PRO AI Factory*, “Components.” <https://docs.nvidia.com/enterprise-reference-architectures/rtx-pro-ai-factory/latest/components.html>
[^gb300-tray]: Lenovo Press. *Lenovo NVIDIA GB300 NVL72 Rack Scale AI*, “System architecture.” <https://lenovopress.lenovo.com/lp2357-lenovo-nvidia-gb300-nvl72-rack-scale-ai>
[^grace-blackwell]: NVIDIA Technical Blog. *NVIDIA GB200 NVL72 Delivers Trillion-Parameter LLM Training and Real-Time Inference*, including the clarification of shared C2C bandwidth in the comments. <https://developer.nvidia.com/blog/nvidia-gb200-nvl72-delivers-trillion-parameter-llm-training-and-real-time-inference/>
[^nvl72]: NVIDIA. *NVIDIA NVL72 AI Factory*, “System Hardware & Components.” <https://docs.nvidia.com/enterprise-reference-architectures/nvl72-ai-factory/latest/components.html>
[^rubin]: NVIDIA Technical Blog. *Inside the NVIDIA Vera Rubin Platform: Six New Chips, One AI Supercomputer*, “Vera Rubin NVL72 compute tray.” <https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/>
[^prometheus]: Engineering at Meta. *Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Supercluster*. October 19, 2026. <https://engineering.fb.com/2026/10/19/data-center-engineering/inside-prometheus-meta-gigawatt-scale-supercluster/>
[^network-topology]: NVIDIA. *NVIDIA NVL72 AI Factory*, “Networking Physical Topologies.” <https://docs.nvidia.com/enterprise-reference-architectures/nvl72-ai-factory/latest/networking-physical-topologies.html>
[^oversubscription]: NVIDIA. *Layer 1 Data Center Cheat Sheet*, “Oversubscription Calculation.” <https://docs.nvidia.com/networking-ethernet-software/knowledge-base/Setup-and-Getting-Started/layer-1-Data-Center-Cheat-Sheet/#oversubscription-calculation>
[^bisection]: Pooria Namyar et al. *A Throughput-Centric View of the Performance of Datacenter Topologies*. ACM SIGCOMM 2021, Section 1. <https://minlanyu.seas.harvard.edu/writeup/sigcomm21-throughput.pdf>
[^pxn]: NVIDIA Technical Blog. *Doubling all2all Performance with NVIDIA Collective Communication Library 2.12*. <https://developer.nvidia.com/blog/doubling-all2all-performance-with-nvidia-collective-communication-library-2-12/>
[^mrc-blog]: OpenAI. *Supercomputer networking to accelerate large scale AI training*. May 5, 2026. <https://openai.com/index/mrc-supercomputer-networking/>
[^mrc-spec]: Open Compute Project. *Multipath Reliable Connection Specification*, version 1.0. <https://www.opencompute.org/documents/ocp-mrc-1-0-pdf>
[^mrc-paper]: Joao Araujo et al. *Resilient AI Supercomputer Networking using MRC and SRv6*. <https://cdn.openai.com/pdf/resilient-ai-supercomputer-networking-using-mrc-and-srv6.pdf>
