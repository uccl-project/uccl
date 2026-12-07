---
slug: zh/gpu-communication/nvlink
title: "NVLink Scale-Up"
author: "Yang Zhou 与 UCCL 社区 · 翻译：Zhiying Xu"
completed: "2026-11"
description: ""
language: zh
part: 1
order: 1
---

## 简介

Scale-up域的目标，是用尽可能高的带宽连接几块到几十块GPU。NVIDIA和AMD的GPU都有自己的Scale-up域，只不过底层的实现方式并不一样。

* 在NVIDIA NVSwitch系统中[^1]，每块GPU都通过NVLink连接到NVSwitch。NVSwitch为任意两块GPU提供通信路径，因此GPU A可以用满全部NVLink带宽与GPU B通信。在DGX H100上，这个单向带宽最高可达450 GB/s。
* AMD的八卡MI300X平台[^2]使用直连的Infinity Fabric。GPU A与GPU B之间的单向带宽最高为64 GB/s；它还可以同时与其他七块GPU通信，总带宽达到7 × 64 = 448 GB/s。
* AMD新的[Helios](https://www.amd.com/en/products/rackscale-solutions/helios.html)平台则使用基于以太网交换机的UALink网络。

[![NVIDIA DGX H100 与 AMD MI300X 的 Scale-up 拓扑。](/distml/01-gpu-communication/images/01-topologies.png)](/distml/01-gpu-communication/images/01-topologies.png)

GPU可以通过Scale-up域读写其他GPU的显存，就像读写本地显存一样。下表列出了不同代际GPU的Scale-up域的数据，表中的Scale-up带宽是单块GPU的收发带宽总和。以NVIDIA GB300的NVLink 5为例[^3]，每块GPU的双向带宽是1.8 TB/s，也就是每个方向900 GB/s。它共有18条NVLink，每条双向带宽为100 GB/s。因此，从GPU 0向GPU 1传输数据时，理论上限是900 GB/s。

我通常把NVLink 5想象成几十块嵌在GPU芯片边缘的RDMA网卡，只不过它使用显存读写语义，而不是RDMA的消息语义。在课程的第五部分，我们会看到更接近这个想象的设计：Meta的MTIA 300[^4]直接集成了用于Scale-up和Scale-out的RDMA网卡；Microsoft的Maia 200[^5]则集成了一块网卡，通过自定义传输协议实现以太网Scale-up。

| GPU种类 | 每块GPU的显存大小 | Scale-up域 | 每块GPU发送+接收的峰值带宽 | 域内GPU数量 | GPU连接方式 |
| --- | ---: | --- | ---: | ---: | --- |
| [A100 SXM](https://docs.nvidia.com/dgx/dgxa100-user-guide/introduction-to-dgxa100.html) | 40或80 GB | DGX A100，NVLink 3 | 600 GB/s | 8 | 通过NVSwitch任意互连 |
| [H100 SXM](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html) | 80 GB | DGX H100，NVLink 4 | 900 GB/s | 8 | 通过NVSwitch任意互连 |
| [B200 / B300 SXM](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory/latest/components.html) | 180 / 288 GB | HGX B200 / B300，NVLink 5 | 1.8 TB/s | 8 | 通过NVSwitch任意互连 |
| [GB200](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-gpus.html) / [GB300](https://www.nvidia.com/en-us/data-center/gb300-nvl72/) | 186 / 288 GB | GB200 / GB300 NVL72，NVLink 5 | 1.8 TB/s | 72 | 机架级NVSwitch网络 |
| [VR200 (Vera Rubin)](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) | 288 GB | Vera Rubin NVL72，NVLink 6 | 3.0 TB/s | 72 | 机架级NVSwitch网络 |
| [MI300X](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-platform-data-sheet.pdf) | 192 GB | Instinct MI300X，Infinity Fabric | 896 GB/s | 8 | 七条P2P直连链路 |
| [MI350X](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/workload-optimization.html) | 288 GB | Instinct MI350X，Infinity Fabric | 1,075.2 GB/s | 8 | 七条P2P直连链路 |
| [MI400系列（MI455X）](https://www.amd.com/en/products/accelerators/instinct/mi400/mi455x.html) | 432 GB | AMD Helios | 3.6 TB/s | 72 | 基于以太网交换机的UALink网络 |

理解这张表时，拓扑结构非常重要。在MI300X上，一对GPU之间只有一条单向64 GB/s的链路。要达到单块GPU的总带宽，需要同时与其他七块GPU通信。GB300 NVL72则不同，任意两块GPU都可以通过NVSwitch使用全部18条链路。Helios这一行描述的是机架配置，Rubin这一行采用的是[NVIDIA NVL72系统规格](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)。

原理说得差不多了。接下来我们看看代码：怎样建立Scale-up通信、怎样通过显存读写传输数据，以及怎样处理真实任务中最关键的同步问题。

## 配置GPU IPC

和CPU系统一样，GPU也提供IPC（进程间通信）机制，让两块GPU可以相互通信。这两块GPU既可以被同一个进程使用，也可以被多个不同进程使用。假设GPU 0刚刚在自己的显存中算好一个tile，GPU 1要在接下来的矩阵乘法中使用它。下面的代码展示了这个IPC机制。

我们先看接收端。进程1在GPU 1上调用`cudaMalloc`分配显存，并把返回的指针保存为`inbox`。如果直接通过TCP socket把这个指针发给进程0，它在进程0中并不能使用，因为这段显存还没有映射到GPU 0的地址空间。正确的做法是：进程1先为这段显存导出一个CUDA IPC handle[^6]，再把handle发给进程0。进程0打开这个handle，把对应的显存区域映射为`peer_inbox`。Handle可以通过TCP socket、MPI，或者任何能够传输这些字节的方式发送。

```cpp
// Receiver process, process 1, GPU 1
cudaSetDevice(1);
void* inbox;
cudaMalloc(&inbox, bytes);
cudaIpcMemHandle_t handle;
cudaIpcGetMemHandle(&handle, inbox);
send_handle_to_rank(0, handle);

// Sender process, process 0, GPU 0
cudaSetDevice(0);
cudaIpcMemHandle_t received = receive_handle_from_rank(1);
void* peer_inbox;
cudaIpcOpenMemHandle(&peer_inbox, received, cudaIpcMemLazyEnablePeerAccess);
// A kernel on GPU 0 can now store to peer_inbox.
```

现在我们把`inbox`和`peer_inbox`放在一起看：它们指向的其实是GPU 1上的同一块显存。进程1通过`inbox`读取tile，进程0通过`peer_inbox`写入tile。到目前为止，我们通过socket只传输了一个handle，而非真正的tile数据。这个映射可以被后续所有tile反复使用。最后一次传输结束后，进程0可以调用`cudaIpcCloseMemHandle(peer_inbox)`关闭映射。确认进程0不再访问后，进程1可以在自己的任务完成时调用`cudaFree(inbox)`释放这块显存。

如果两块GPU位于同一个NVL72机架的不同主机上，上文的读写操作仍然可以保持不变，区别只在于怎样拿到Peer Pointer。显存的拥有者先通过`cuMemCreate`创建一段可导出的显存，并分享它的Fabric Handle（`CU_MEM_HANDLE_TYPE_FABRIC`）。发送端再用`cuMemImportFromShareableHandle`导入这段显存，预留并映射一段虚拟地址，最后通过`cuMemSetAccess`授予GPU 0访问权限。如果需要与更多GPU通信，可以为每个GPU rank保存一个映射后的base pointer。Hazy Research[^7]正是用这种方法，让kernel只需要rank和offset就能找到远端tile。

在实际应用中，还有一个很容易忽略的问题。对任何合法的GPU显存地址，我们都可以调用`cudaIpcGetMemHandle`获得handle，即使这个地址位于`cudaMalloc`所分配显存中某个offset处。但是，当收到handle的进程（这里是进程0）打开它时，`peer_inbox`指向的是该显存段的起始地址，而不是原始offset对应的地址。通常我们会调用`cuMemGetAddressRange`，查询包含某个指针的显存段的起始地址和大小。

## 传输数据

现在，我们可以把`peer_inbox`传给GPU 0上的kernel，并将它转换成指向tile元素类型的指针。假设某个thread已经把计算结果保存在名为`result`的寄存器中，那么传输数据只需要执行`peer_inbox[i] = result`。这次存储会经过NVLink，最终写入GPU 1的显存。

* 如果tile最初位于显存中，thread还需要先把数据读取进来。下面这段代码是一个**寄存器传输**的例子：`src`位于GPU 0，`dst`位于GPU 1。先看第一个循环中两个相邻的lane。在相同的`j`下，它们会读取相邻的16-byte vector。然后只看其中一个lane，在第二个循环使用读取结果之前，它就在第一个循环中发起了八个相互独立的读取。这样可以让更多数据同时在链路上传送。
* 如果矩阵乘法kernel已经把整个tile放在shared memory中，可以使用**Tensor Memory Accelerator（TMA）**。只需要一个thread，就能从shared memory发起到`peer_inbox`的批量存储，而剩下的thread可以用于计算任务。接收端也可以反过来使用TMA读取，把发送端的数据读入本地shared memory。
* 如果完整且连续的tensor已经位于显存中，还可以让**Copy Engine（DMA）** 完成传输，不占用任何SM。Host端只需要执行`cudaMemcpyPeerAsync(dst, 1, src, 0, bytes, stream)`，把任务放进队列，SM就可以继续执行矩阵乘法。通常只有Host能调用DMA Engine，但CUDA 13.5[^8]（2026年11月4日）已经支持从Device Kernel中调用它。

```cpp
// src and dst are uint4 pointers. base indexes a full block-sized tile.
uint4 value[8];
#pragma unroll
for (int j = 0; j < 8; ++j)
  value[j] = src[base + j * blockDim.x + threadIdx.x];
#pragma unroll
for (int j = 0; j < 8; ++j)
  dst[base + j * blockDim.x + threadIdx.x] = value[j];
```

那传输数据的kernel究竟应该使用多少个SM呢？答案取决于具体的GPU种类。下面以GB300为例：我们通过NVLink 5（双向带宽1.8 TB/s），把256 MiB的数据从一块GPU的显存发送到另一块GPU的显存。测试使用发送端stream上的CUDA event计时，并把每个SM限制为只能驻留一个block。因此，启动16个block，就等于让传输数据的kernel使用16个SM。每个数据点都来自预热后的5组测试，每组执行8次copy，图中取5组结果的中位数。每种配置完成后，我们都会检查接收端的数据是否正确。[CUDA benchmark](https://github.com/uccl-project/uccl/blob/main/distml-course/01-gpu-communication/code/01-bench.cu) · [测试结果](https://github.com/uccl-project/uccl/blob/main/distml-course/01-gpu-communication/code/01-bandwidth.csv)

<p align="center">
  <a href="/distml/01-gpu-communication/images/01-gb300-bandwidth.png" aria-label="查看 GB300 带宽图原图">
    <img src="/distml/01-gpu-communication/images/01-gb300-bandwidth.png" alt="One-way bandwidth between two GB300 GPUs. Register and TMA copies both reach about 700 GB/s at 16 SMs and plateau. The copy engine reaches 768 GB/s." width="760"/>
  </a>
</p>

先看16个SM时的结果。寄存器传输达到**697 GB/s**，TMA达到**699 GB/s**。继续把SM数量增加到152，两条曲线最终也只到大约706 GB/s。也就是说，只使用16个SM，就可以把另外136个SM留给计算。如果可以从Host端提交整个传输任务，那么虚线所示的Copy Engine可以在不占用Copy Kernel SM的情况下达到**768 GB/s**。三种方式都没有达到链路单向900 GB/s的理论带宽，这是因为packet header也会占用链路带宽，而Copy Engine使用的packet header比另外两种copy方式更小。

## 同步

接下来是Scale-up通信中最复杂的问题：同步。同步让GPU之间能够相互通知：数据已经准备好了，可以开始读取；或者数据已经读取完毕，可以复用buffer。

假设GPU 0要把多个矩阵tile发送给GPU 1做矩阵乘法。GPU 1分配了一个只能容纳一个tile的`inbox`，GPU 0则通过`peer_inbox`向其中写入数据。如果GPU 0正在用tile 2覆盖tile 1，而GPU 1恰好同时读取，那么GPU 1可能读到一半tile 1和一半tile 2，最终产生错误结果。

为了避免这个问题，我们可以使用两个初始值均为0的counter。`ready`由GPU 1持有，GPU 0每写完一个tile就把它加一；`consumed`由GPU 0持有，GPU 1完成最后一次读取后再把它加一。

```text
GPU 0 (sender)                        GPU 1 (receiver)
Write tile 1, increment ready.    →   Wait for ready == 1, then read tile 1.
Wait for consumed == 1.           ←   Finish reading, then increment consumed.
Write tile 2, increment ready.    →   Wait for ready == 2, then read tile 2.
```

在实际实现中，[MSCCL++的Semaphore](https://github.com/microsoft/mscclpp/blob/feda3385954a1558cbfb1afd6356bcd744bbce8c/include/mscclpp/semaphore_device.hpp)会让`signal()`使用system scope的**release**顺序，让`wait()`使用system scope的**acquire**顺序。当GPU 1观察到`ready == 2`后，它随后的读取就能看到tile 2的写入。如果一个block中的多个thread共同写入tile，那么需要先同步所有thread，再由其中一个发出signal。对于TMA存储，还需要等待存储全部完成。Memory fence可以保证写入顺序，但GPU 1仍然需要一个counter或flag来轮询。

当接收端需要等待整个tile时，counter非常合适。但对于更小的消息，我们可以让每一小块数据在到达时分别做标记。

* **[LL8](https://github.com/microsoft/mscclpp/blob/feda3385954a1558cbfb1afd6356bcd744bbce8c/include/mscclpp/packet_device.hpp)** 把一个4字节的数据和一个4字节的编号打包进一个对齐的8字节的传输包。这个编号也叫*epoch*。GPU 1一次load就能同时读到两个字段，因此即使数据没有变化，也能区分`(42, 1)`和`(42, 2)`。
* **[LL128](https://github.com/NVIDIA/nccl/blob/master/src/device/prims_ll128.h)** 在一个128字节的数据块（line）中，用一个8字节的epoch来标记120字节的数据。GPU 1会等到epoch符合预期，再使用这个数据块。这要求GPU 1看到新标记时，前面的120字节的数据也已经全部可见。NVLink的最小传输单元至少为128字节，因此可以满足这一条件。
* **Sentinel[^9]** 是一种预留值，用来表示“空”。如果数据都是正整数，就可以把0留作sentinel：接收端读取并使用每个非零值后，再把对应槽位重置为0。以上三种方式仍然需要应答机制，或者通过调度保证GPU 0不会覆盖尚未读取的数据。

下表展示了我们的实测结果。2块GB300上各运行一个warp，双方每次发送**120字节**数据，相当于一个LL128数据块的有效载荷，或30个LL8传送包。GPU 1收到完整消息后再回复。Round-trip time（RTT）包含轮询、payload检查和sentinel重置的时间，但不包含kernel启动。两项GB300 benchmark都先预热256次，再运行五组测试，每组8,192次round trip，最后取五组平均值的中位数。[四种协议的CUDA benchmark](https://github.com/uccl-project/uccl/blob/main/distml-course/01-gpu-communication/code/01-sync.cu) · [测试结果](https://github.com/uccl-project/uccl/blob/main/distml-course/01-gpu-communication/code/01-sync.csv)

| 方法 | 实测RTT | GPU 1如何判断数据已经到达 | 优缺点 |
| --- | ---: | --- | --- |
| Release/acquire counter | **8.30 µs** | `ready`达到当前tile的编号。 | 一个独立signal可以覆盖整个tile。 |
| LL8 | **3.06 µs** | 一次load同时返回4字节的数据和它的4字节的epoch。 | 每个数值到达后都能立即使用，但传输包只有一半空间存放数据。 |
| LL128 | **3.42 µs** | 一个8字节epoch把120字节的数据标记为完成。 | 传输包的93.75%用于存放数据，但通信路径必须保证数据先于标记或与标记同时可见。 |
| Sentinel | **4.86 µs** | 对应槽位从“空”变成合法值。 | 不需要标记字节，但必须预留一种比特模式，并在使用后重置每个槽位。 |

## 小结

Scale-up域是GPU通信区别于传统CPU通信的关键。与后面会介绍的Scale-out域和RDMA相比，Scale-up域有足够的灵活性和带宽，可以支持MoE layer这类复杂且通信密集型操作。我们可以在[DeepGEMM/MegaMoE](https://github.com/deepseek-ai/DeepGEMM)、[DistMoE](https://github.com/meta-pytorch/dist_moe)和[Mixture-of-Kittens](https://github.com/cursor/mixture-of-kittens)等MoE Fused Kernel与Megakernel中看到这一点：一个kernel可以先把token分发给其他GPU，在tile到达时立即执行矩阵乘法，再把结果发送回来。在NVL72域内，这种设计可以让通信与真正产生计算FLOPs的工作重叠执行。

## 参考资料

[^1]: NVIDIA. *NVIDIA DGX H100/H200 User Guide*, “Introduction to NVIDIA DGX H100/H200 Systems.” <https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html>
[^2]: AMD. *AMD Instinct MI300X Platform*. Data sheet. <https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-platform-data-sheet.pdf>
[^3]: NVIDIA. *NVIDIA NVL72 AI Factory*, “System Hardware & Components.” <https://docs.nvidia.com/enterprise-reference-architectures/nvl72-ai-factory/latest/components.html>
[^4]: Engineering at Meta. *MTIA 300: Meta’s First Training Chip with Built-in NICs and Communication-Offloading Engines*. August 24, 2026. <https://engineering.fb.com/2026/08/24/networking-traffic/mtia-300-meta-training-chip-built-in-nics/>
[^5]: Scott Guthrie. *Maia 200: The AI accelerator built for inference*. Official Microsoft Blog, January 26, 2026. <https://blogs.microsoft.com/blog/2026/01/26/maia-200-the-ai-accelerator-built-for-inference/>
[^6]: NVIDIA. *CUDA Programming Guide*, “Interprocess Communication.” <https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/inter-process-communication.html>
[^7]: Stuart Sul, Dylan Lim, Benjamin Spector, and Chris Ré. *One Kernel for All Your GPUs*. Hazy Research, September 22, 2025. <https://hazyresearch.stanford.edu/blog/2025-09-22-pgl>
[^8]: Jonathan Bentz. *NVIDIA CUDA 13.5 Brings NVIDIA Vera Rubin GA Support*. NVIDIA Technical Blog, November 4, 2026. <https://developer.nvidia.com/blog/nvidia-cuda-13-5-brings-nvidia-vera-rubin-ga-support/>
[^9]: Siyuan Shen et al. *Every Microsecond Matters: Achieving Near Speed-of-Light Latency in GPU Collectives*. arXiv:2607.16100, 2026, §IV. <https://arxiv.org/pdf/2607.16100>
