---
slug: zh/gpu-communication/ibgda
title: "IBGDA"
author: "Yang Zhou 与 UCCL 社区 · 翻译：Zhiying Xu"
completed: "2026-11"
description: ""
language: zh
part: 1
order: 3
---

## 简介

IBGDA的全称是InfiniBand GPUDirect Async，是Mellanox/NVIDIA推出的一项突破性技术。它让GPU thread可以直接操作RDMA网卡，对GPU显存执行read、write和signal操作，连控制路径也不再需要经过主机CPU。
这项技术最初被集成到NVSHMEM中，为GPU编程提供全局共享内存的抽象接口。后来，在2025年2月，DeepSeek发布的DeepEP库也采用了IBGDA，用于高效的MoE通信。
从那以后，IBGDA以及它所支持的GPU发起通信逐渐受到广泛关注，因为它在处理不规则、非集合通信任务时，既灵活又有很好的性能。

例如，在专家并行（EP）中，只有等GPU kernel完成router计算后，才知道每个token应该分发给哪些GPU rank。这些路由信息是动态的，而且保存在GPU显存中，而NCCL要求输入是静态的，并且位于主机端。有了IBGDA，GPU kernel就可以直接根据显存中的动态路由信息，通过RDMA write发送token。
这一章会先介绍IBGDA的工作机制，再讨论一种借助主机proxy thread的IBGDA变体，测量它们的性能，最后简单介绍AWS的EFA-GDA。

## IBGDA的工作机制

IBGDA把RDMA请求的提交和完成通知的处理，从CPU移到了GPU kernel中。kernel一旦知道数据和目的地，例如完成router计算后，就可以直接发起通信，而不必把请求交给CPU thread。NVLink通信原本就可以完全在GPU kernel中完成，而IBGDA让RDMA通信也能在GPU上完成。
NVIDIA通过开源的[GPUNetIO](https://github.com/NVIDIA-DOCA/gpunetio)[^setup]提供官方IBGDA支持。
CPU仍然负责初始化设置，并将队列和doorbell开放给GPU访问：

* <u>建立连接：</u>CPU注册内存，创建QP和CQ，并与对方交换连接信息。
* <u>GPU访问：</u>GPUNetIO可以把WQ和CQ放在GPU显存中，将它们注册到网卡上，再把网卡的doorbell寄存器映射到GPU地址空间。
* <u>GPU操作：</u>kernel拿到一个`doca_gpu_dev_verbs_qp`[^setup] handle后，就可以写入WQE，执行必要的fence，让WQE对网卡可见，再敲doorbell，并检查完成通知。

**IBGDA操作：** GPUNetIO提供`put`、`get`和atomics[^put]，基本对应CPU端的`write`、`read`和atomics verbs。
GPUNetIO还提供`put_signal`，把数据传输和对接收端的通知组合在一起。
这样，正在运行的接收端kernel就能知道传入的payload何时准备好。
它本质上是`put`加上`fetch_add` atomics，和上一章的例子类似：先向对方的GPU显存写入123，再在同一个RC QP上把对方的计数器加一。
下面的例子展示了怎样在GPU kernel中使用GPUNetIO。
NVIDIA的[双进程示例](https://github.com/NVIDIA-DOCA/gpunetio/tree/d30aa937093e702c0942b1733a867d5b8d47b697/examples/gpunetio_verbs_put_signal_lat)提供了主机端建立连接的代码。
下面每个地址对象都包含一个已注册的地址和key，接收端计数器的初始值为0。

```cpp
// Sender: launch with one GPU thread.
*reinterpret_cast<uint64_t*>(local_payload.addr) = 123;
__threadfence_system();

doca_gpu_dev_verbs_put_signal<
    DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD,
    DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE,
    DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB>(
    qp, remote_payload, local_payload, sizeof(uint64_t),
    remote_counter, atomic_result, uint64_t{1});

doca_gpu_dev_verbs_wait<
    DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(qp);
```

* `atomic_result`保存`fetch-add`返回的计数器旧值。
* `wait`确认发送端的操作已经完成，但并不表示接收端kernel已经使用完这些数据。

接收端必须先观察计数器，并通过acquire操作保证数据可见，才能读取payload。这个例子依赖NVIDIA RDMA RC QP提供的顺序保证：

```cpp
// Receiver: counter and payload are in this GPU's memory.
while (DOCA_GPUNETIO_VOLATILE(*counter) < 1) {}
doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
uint64_t value = *payload;  // 123
```

* <u>可见性：</u>使用volatile轮询，可以防止编译器复用旧的计数器值。但它不能替代acquire fence，后者保证后续的payload读取发生在观察到signal之后。
* <u>Buffer复用：</u>重复传输时，发送端需要先收到接收端已经使用完数据的确认，才能覆盖数据，避免覆盖接收端仍在使用的数据。

**QP共享：** 每个QP都会在RDMA网卡ASIC的SRAM中占用一部分空间来保存状态，而网卡需要在SRAM和较慢的主机DRAM之间换入换出QP状态，因此分配过多QP很容易拖慢RDMA性能。
与此同时，一块GPU可能有几十万个thread。
所以，实际要解决的问题是：在保证thread安全的前提下，每个QP应该由多少GPU thread共享？为此，GPUNetIO[^sharing]提供了三种共享模式或范围：

* <u>Exclusive：</u>一个thread独占这个QP。
* <u>CTA：</u>同一个CUDA block中的thread共享这个QP。
* <u>GPU：</u>所有CUDA block中的thread共享这个QP。

共享QP虽然可以避免给每个GPU thread都分配一个QP，但也会带来竞争（contention）。不同GPU thread可能不按顺序完成WQE的准备工作，因此共享QP时需要协调。
为此，GPUNetIO[^sharing]还会处理两个主要问题：

* <u>槽位预留与发布：</u>thread通过atomics申请WQE槽位。由于后面的槽位可能先准备好，GPUNetIO只会提交一段连续且已经准备好的WQE槽位，避免把尚未完成的工作交给网卡。
* <u>Doorbell更新：</u>如果另一个thread已经提交了当前thread的WQE，当前thread就可以省去一次敲doorbell的操作。批量提交可以推迟敲doorbell的时机，但在等待完成通知之前，必须先提交尚未提交的WQE。

使用更多QP可以减少共享带来的竞争和fence开销。例如，每个CTA使用一个QP，让每个block内部的thread共享，同时减少block之间的竞争。我们会在性能测试部分比较这些选择。

## 基于proxy的IBGDA

直接由GPU发起的IBGDA，是个万能方案吗？不！
在开发UCCL-EP[^uccl]时，我们发现，这种在数据路径上完全绕过CPU的直接IBGDA仍然存在不少问题，主要集中在性能和传输机制上：

* <u>性能：</u>准备描述符和敲doorbell涉及一系列相互依赖的标量操作[^uccl][^kiwi]，GPU处理这类操作的效率不如CPU。
* <u>顺序：</u>不少RDMA网卡不保证verb之间的顺序，例如OpenAI MRC和AWS EFA，参见[上一章](/distml/zh/gpu-communication/rdma/#操作顺序与完成通知)。
* <u>拥塞：</u>如果不限制正在传输中的请求数和正在传输中的数据量[^uccl]，就很容易让整个数据中心的RDMA网络发生拥塞，导致性能严重下降。
* <u>可移植性：</u>面对不同GPU和网卡厂商的硬件组合，IBGDA需要大量的迁移工作[^uccl][^ucclcode]。

下面这种基于proxy的IBGDA设计，可以很好地解决这些问题。
我们在GPU与网卡之间的控制路径上加入一个多线程CPU proxy。GPU仍然决定传输什么，但会通过高效的GPU-to-CPU FIFO队列，把传输指令交给CPU proxy，再由proxy提交RDMA操作。
CPU proxy让GPU仍然可以发起通信，同时把控制网卡的工作交给CPU：

* <u>控制路径：</u>GPU把指令写入映射到GPU地址空间的主机内存中的FIFO。CPU proxy从中读取对方的信息、buffer的offset和大小，再向网卡提交请求。
* <u>数据路径：</u>网卡通过GPUDirect RDMA，在GPU显存之间直接传输payload。Payload不经过CPU。

我们的UCCL-EP论文[^uccl]展示了基于proxy的IBGDA带来的几项好处：

* 在途数据量相同时，基于proxy的IBGDA性能优于直接IBGDA！
* 可以通过软件保证verb之间的顺序：使用`write-with-imm`通知并跟踪操作序列，等所需的写入都到达后，再发出完成signal。
* 可以在proxy中实现拥塞控制和发送速率调节（traffic pacing），避免网络拥塞。
* 对于NVIDIA、AMD和EFA后端，面向GPU的接口可以保持一致。

因此，我认为，即使已经可以使用直接IBGDA，下面这种基于proxy的IBGDA仍然有价值。现在的问题是，怎样实现一个足够高效的GPU-to-CPU FIFO队列？

**高效的GPU-to-CPU FIFO：** FIFO的设计决定了GPU和CPU交换指令时需要做多少工作。指令大小是一个因素，但槽位预留、轮询和可用额度（credit）更新也很重要。下面讨论的机制都对应其特定版本：

* <u>NCCL GIN proxy：</u>NCCL 2.31.2[^ncclfifo]使用128字节的描述符，默认使用一个CPU proxy thread，也可以通过`NCCL_GIN_PROXY_NTHREADS`启用多个proxy thread。
* <u>UCCL-EP proxy：</u>它的FIFO基于MSCCL++[^msccfifo]，使用16字节的指令。UCCL-EP[^ucclcode]把生产者索引和缓存的消费者可用额度保存在GPU上，减少GPU与CPU之间的通信。生产者通过atomics自增操作预留槽位，只有缓存的可用额度用完时，才重新读取主机上的消费者索引[^msccfifo]。CPU按顺序处理指令，并释放槽位供后续复用。不过，共享的生产者索引仍然可能成为竞争点，因此UCCL-EP会把请求分散到多个FIFO通道和CPU proxy中。
* <u>KIWI proxy：</u>KIWI[^kiwi][^kiwisource]在MSCCL++共享FIFO的基础上做了改进：每个生产者使用独立队列，并把索引缓存在寄存器中，避免对共享索引执行atomics。我们在接下来的测试中使用16字节的指令。

<figure>
<a href="/distml/01-gpu-communication/images/03-proxy.png" aria-label="Open the CPU proxy diagram at full resolution">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/03-proxy.png" width="3520" height="1376" loading="lazy" decoding="async" alt="GPU warps enqueue 16-byte commands in FIFO channels. CPU proxies consume the commands and post RDMA. A separate data path transfers GPU buffers through the local and remote NICs." />
</a>

<figcaption>

上图参考UCCL-EP论文的图6，将FIFO指令和可用额度[^uccl]与RDMA数据路径分开表示。释放一个FIFO槽位，并不一定意味着RDMA操作已经完成，这取决于proxy协议。

</figcaption>
</figure>

接下来，我们通过测量CPU proxy处理GPU指令的速度，测试FIFO的性能。这里使用大量生产者，让proxy始终有指令可处理，观察增加proxy数量后的性能变化：在一块GH200 GPU上，32个SM各运行32个生产者warp，共1,024个warp。只有lane 0提交指令，每个warp提交65,536条指令。每个FIFO队列有1,024个槽位。
三种设计分别使用1个、2个或4个CPU proxy。NCCL和UCCL-EP为每个proxy配置一个FIFO，而KIWI为每个生产者warp配置一个FIFO。

<a href="/distml/01-gpu-communication/images/03-fifo.png" aria-label="Open the FIFO throughput figure at full resolution">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/03-fifo.png" width="3200" height="1472" loading="lazy" decoding="async" alt="FIFO command throughput versus one, two, and four CPU proxy threads on gh200_1, using 32 SMs with 32 producer warps each. NCCL GIN uses 128-byte commands; KIWI and UCCL-EP use 16-byte commands. Grouped bars show medians and error bars show the three-run range." />
</a>

结果表明，UCCL-EP的FIFO在GH200上取得了最高吞吐量。更重要的是，一个设计良好的FIFO队列，每秒可以处理几千万到几亿次操作，足以支撑实际应用中的RDMA verb提交速率。
例如，在DeepSeek V3的EP场景中，token大小为7 KB，要用满400 Gb/s带宽，需要每秒提交714万次verb。即使每次写入一个7 KB的token后，都额外提交一次atomics来通知接收端，也只需要每秒提交1,428万次verb，就能达到线速。
[CSV数据](https://github.com/uccl-project/uccl/blob/main/distml-course/01-gpu-communication/code/03-fifo.csv)和[测试代码](https://github.com/uccl-project/uccl/blob/main/distml-course/01-gpu-communication/code/03-fifo-bench.cu)提供了每次运行的结果和验证代码。

## 实际性能

IBGDA的实际网络性能究竟如何？这既取决于指令传递路径，也取决于在途数据量。为此，我们比较了主机发起的libibverbs、直接GPUNetIO IBGDA、KIWI proxy IBGDA和UCCL-EP proxy IBGDA。每台主机使用一块GH200 GPU和一块400 Gb/s的ConnectX-7 InfiniBand网卡。两端都使用GPU buffer，两种proxy方案也使用相同的CPU端`libibverbs`请求提交和完成通知处理代码。
需要注意，GH200使用支持缓存一致性的NVLink-C2C连接，因此它的GPU与CPU之间的控制路径，与使用PCIe GPU的x86服务器不同。把这些结果应用到其他平台时，要考虑这一硬件差异。

**单消息带宽：** 这项测试测量每次只提交并完成一次write的开销。对于由GPU发起通信的路径，一个GPU thread先写入一条消息，等待完成后再提交下一条。每个proxy使用一个CPU thread和一个RC QP，因此消息大小也就是正在传输中的payload字节数。

<a href="/distml/01-gpu-communication/images/03-bandwidth.png" aria-label="Open the bandwidth figure at full resolution">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/03-bandwidth.png" width="3200" height="1472" loading="lazy" decoding="async" alt="Measured GPU-to-GPU bandwidth versus message size with one outstanding write, comparing Host libibverbs, direct IBGDA, and two CPU proxy designs." />
</a>

对于大消息，四种路径都能接近链路带宽；对于小消息，控制开销的影响则更加明显。由于同时只有一个write尚未完成，每次提交和等待完成的时延都会直接限制吞吐量：

* <u>4 KiB消息：</u>主机端libibverbs达到8.96 Gb/s，GPUNetIO IBGDA为4.31 Gb/s，KIWI proxy IBGDA为6.72 Gb/s，UCCL-EP proxy IBGDA为5.35 Gb/s。这正是基于proxy的IBGDA性能超过直接IBGDA的例子！
* <u>16 MiB消息：</u>这四种路径分别达到385.95、382.27、384.58和383.68 Gb/s。此时传输本身耗时较长，控制开销只占总时间的一小部分。

**小消息吞吐量：** 这项测试测量QP共享方式对8字节write完成速率的影响。我们把生产者warp的数量从1增加到256，每个warp只有lane 0提交请求，每个CTA最多包含8个warp。所有直接IBGDA路径都使用相同的GPUNetIO write操作和GPU doorbell模式，区别只在于QP共享方式。

* <u>GPU模式：</u>所有生产者warp共享一个QP。
* <u>CTA模式：</u>每个CTA内部的warp共享一个QP。使用256个warp时，共有32个CTA和32个QP。
* <u>Warp（exclusive）模式：</u>每个warp使用独立的QP，因此256个warp对应256个QP。由于只有lane 0提交请求，这里采用的是独占模式，而不是整个warp协作执行。

Proxy路径通过批量提交，把请求提交和完成通知处理的开销分摊到多次write上。每种方案都使用4个绑定到CPU核心的thread和4个QP，每次`ibv_post_send`最多提交32次write，每个QP最多有256次尚未完成的write。每批最后一次write会请求完成通知。这里有意让各条曲线使用不同数量的QP，因为我们比较的是不同配置，而不是相同资源配额下的性能。[CSV数据](https://github.com/uccl-project/uccl/blob/main/distml-course/01-gpu-communication/code/03-network.csv)和[CUDA测试代码](https://github.com/uccl-project/uccl/blob/main/distml-course/01-gpu-communication/code/03-network-kernel.cu)提供了测试结果和实现。

<a href="/distml/01-gpu-communication/images/03-message-rate.png" aria-label="Open the message-rate figure at full resolution">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/03-message-rate.png" width="3200" height="1472" loading="lazy" decoding="async" alt="Completed eight-byte RDMA writes per second versus producer warps, comparing GPU-wide, CTA-shared, and dedicated-warp QPs with two four-thread CPU proxy designs. Every path uses up to eight warps per CTA and one posting lane per warp." />
</a>

* 对于GPUNetIO IBGDA，**每个CTA使用一个QP**时，消息速率最高。继续增加QP数量，并不能进一步提升速率。
* 使用256个生产者warp时，GPUNetIO IBGDA的GPU模式每秒完成108万次write，CTA模式为2,022万次，warp模式为294万次。
* 使用256个生产者warp时，KIWI proxy IBGDA每秒完成756万次write，UCCL-EP为1,271万次。

## EFA-GDA

前面简单提到过，不同GPU和网卡厂商的硬件组合，需要各自的IBGDA实现。这里介绍AWS的EFA-GDA，它为AWS自己的EFA网卡和NVIDIA GPU实现了IBGDA机制。
EFA-GDA通过EFA自己的网卡接口，让GPU可以直接发起通信。GPU端提交请求时，必须符合网卡的队列格式，因此EFA需要一套不同于NVIDIA ConnectX IBGDA的实现。CPU仍然负责初始化设置，之后GPU kernel就可以直接提交请求。

NCCL GIN通过device端通信接口提供EFA-GDA。应用程序使用已注册的内存窗口、`put`、本地完成计数器和远端signal，EFA后端则由AWS OFI NCCL插件负责：

* <u>启用方式：</u>设置`NCCL_GIN_TYPE=5`可以选择EFA-GDA。它需要受支持的硬件、驱动和`efa-direct` provider，仅有GPUDirect RDMA还不够。AWS的[入门指南](https://github.com/aws/aws-ofi-nccl/blob/master/doc/gin-getting-started.md)[^efaguide]列出了支持的配置。
* <u>主机端初始化：</u>[`nccl_ofi_gin_gdaki.cpp`](https://github.com/aws/aws-ofi-nccl/blob/5313515727264a1a1019a52b5e915222100ebd19/src/rdma/gin/nccl_ofi_gin_gdaki.cpp)负责初始化插件，[`nccl_ofi_gin_gdaki_resources.cpp`](https://github.com/aws/aws-ofi-nccl/blob/5313515727264a1a1019a52b5e915222100ebd19/src/rdma/gin/nccl_ofi_gin_gdaki_resources.cpp)则通过libfabric映射EFA队列和doorbell。
* <u>GPU提交请求：</u>NCCL的[`gin_efa_gda.h`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/nccl_device/gin/efa_gda/gin_efa_gda.h)[^efaimpl]使用Amazon的`efa-dp-direct`库实现device端路径。

EFA的顺序规则决定了它需要采用与ConnectX RC示例不同的signal协议。EFA使用的SRD传输不提供同样的写入顺序保证，因此，一次单独的signal写入可能比前面提交的payload写入更早到达。EFA-GDA使用网卡硬件完成计数器[^efaorder]，将signal与对应write的完成绑定起来：

* <u>本地完成：</u>发送端的`FI_WRITE`计数器记录本地完成情况。
* <u>远端完成：</u>携带signal的payload写入完成后，会增加目标端点的`FI_REMOTE_WRITE`计数器。
* <u>独立signal：</u>一次零字节write可以携带一个signal。但这并不是对任意GPU地址执行原生`fetch-add`；这个后端支持的是基于索引的signal，而不是基于虚拟地址的signal。
* <u>弱signal：</u>EFA-GDA目前只支持弱signal[^efaguide]。因此，观察到signal只保证它所附带的payload写入已经可见，更早的写入仍然可能在传输中。

## 小结

IBGDA是一项很有吸引力的技术。但如果要在不同硬件设备上稳定使用它，我认为基于proxy的IBGDA是更合适的选择。
另一个有意思的方向是，探索Google TPU和AWS Trainium这类基于ASIC的加速器，能否实现类似的技术，来加速EP通信。
不过，我认为关键问题在于，TPU和Trainium的软件生态太封闭。例如，据我所知，Trainium的集合通信库至今仍未开源，这会严重影响开源开发者参与改进其软件生态的积极性。

## 参考资料

[^setup]: NVIDIA, [GPUNetIO open-source architecture and control/data paths](https://github.com/NVIDIA-DOCA/gpunetio/blob/d30aa937093e702c0942b1733a867d5b8d47b697/README.md), and [GPUNetIO architecture and design](https://networking-docs.nvidia.com/doca/archive/3-6-0/gpunetio-architecture-and-design).
[^put]: NVIDIA, [GPUNetIO one-sided device functions](https://github.com/NVIDIA-DOCA/gpunetio/blob/d30aa937093e702c0942b1733a867d5b8d47b697/include/device/doca_gpunetio_dev_verbs_onesided.cuh) and [put-with-signal kernel](https://github.com/NVIDIA-DOCA/gpunetio/blob/d30aa937093e702c0942b1733a867d5b8d47b697/examples/gpunetio_verbs_put_signal_lat/gpunetio_verbs_put_signal_lat_kernel.cu).
[^sharing]: NVIDIA, [QP reservation, publication, and doorbell submission](https://github.com/NVIDIA-DOCA/gpunetio/blob/d30aa937093e702c0942b1733a867d5b8d47b697/include/device/doca_gpunetio_dev_verbs_qp.cuh), and [GPUNetIO API reference](https://networking-docs.nvidia.com/doca/archive/3-6-0/gpunetio-api-reference).
[^ncclfifo]: NVIDIA, NCCL 2.31.2, [GIN proxy descriptor layout](https://github.com/NVIDIA/nccl/blob/7b83616df3ae082a1f32bb74c27458bfe8153a13/src/include/nccl_device/gin/proxy/gin_proxy_device_host_common.h) and [device posting path](https://github.com/NVIDIA/nccl/blob/7b83616df3ae082a1f32bb74c27458bfe8153a13/src/include/nccl_device/gin/proxy/gin_proxy.h), and [proxy-thread configuration](https://github.com/NVIDIA/nccl/blob/7b83616df3ae082a1f32bb74c27458bfe8153a13/src/gin/gin_host.cc#L90). See also the [newer short-descriptor path](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/nccl_device/gin/proxy/gin_proxy.h).
[^msccfifo]: Microsoft, MSCCL++ `215f073f`, [FIFO device implementation](https://github.com/microsoft/mscclpp/blob/215f073f755b454047a6cd550c8a13e013447895/include/mscclpp/fifo_device.hpp) and [host FIFO implementation](https://github.com/microsoft/mscclpp/blob/215f073f755b454047a6cd550c8a13e013447895/src/core/fifo.cc).
[^uccl]: *UCCL-EP: Portable Expert-Parallel Communication*, §§3.1–3.3 and §6, [arXiv:2512.19849](https://arxiv.org/pdf/2512.19849).
[^ucclcode]: UCCL, [EP implementation and inflight controls](https://github.com/uccl-project/uccl/tree/004d4ce32c03dc1f56b4e803a8fbfb623dc3a0ce/ep).
[^kiwi]: Jiakun Yan et al., *A Fast, Programmable GPU-to-CPU Invocation Layer for GPU-Initiated Communication*, §§III–IV and VI, [arXiv:2611.23848](https://arxiv.org/pdf/2611.23848).
[^kiwisource]: AMD Research, [KIWI source](https://github.com/AMDResearch/kiwi/tree/2b54dea2827612d758180fe63ce97e207bd07a99) and [queue-baseline methodology](https://github.com/AMDResearch/kiwi/blob/2b54dea2827612d758180fe63ce97e207bd07a99/benchmarks/queue_baselines/README.md).
[^efaguide]: AWS, [AWS OFI NCCL GIN getting started](https://github.com/aws/aws-ofi-nccl/blob/5313515727264a1a1019a52b5e915222100ebd19/doc/gin-getting-started.md).
[^efaimpl]: AWS, [GDAKI context resources](https://github.com/aws/aws-ofi-nccl/blob/5313515727264a1a1019a52b5e915222100ebd19/src/rdma/gin/nccl_ofi_gin_gdaki_resources.cpp), and Amazon, [EFA direct CUDA data path](https://github.com/amzn/efa-dp-direct/tree/5b50aab8fa0c81957cfe85461adc2e1201c8016f/CUDA).
[^ginsignals]: NVIDIA, [NCCL GIN signals and counters](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/device_gin.html#signals-and-counters).
[^efaorder]: NVIDIA/AWS, [NCCL EFA-GDA Put, Flush, and signal capabilities](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/include/nccl_device/gin/efa_gda/gin_efa_gda.h) and [plugin signal capabilities](https://github.com/aws/aws-ofi-nccl/blob/5313515727264a1a1019a52b5e915222100ebd19/src/rdma/gin/nccl_ofi_gin_gdaki.cpp).
