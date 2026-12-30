---
slug: zh/gpu-communication/rdma
title: "RDMA Scale-Out"
author: "Yang Zhou 与 UCCL 社区 · 翻译：Zhiying Xu"
completed: "2026-11"
description: ""
language: zh
part: 1
order: 2
---

## 简介

无论使用NVIDIA、AMD的GPU，还是其他专用加速器，RDMA几乎都是Scale-out域的标准通信方式。它最早用于CPU高性能计算（HPC），在MPI环境下把多台CPU服务器紧密地连接起来。如今，借助GPUDirect RDMA等技术，RDMA已经可以连接数十万块GPU，让数据直接在GPU的HBM之间传输。这一章，我们会看看怎样用RDMA实现GPU通信，CPU、GPU和RDMA网卡之间怎样协作，再聊聊操作顺序和完成通知中容易踩坑的地方，最后用实测数据了解RDMA的典型性能。

## RDMA编程

RDMA编程通常采用事件驱动的方式。我们可以把RDMA网卡看作一台独立的状态机：主机进程向它提交请求，它执行请求，再把结果反馈给进程。
主机进程主要通过两个库与这台状态机交互：`libibverbs`和`libfabric`。`libibverbs`出现得较早，主要由Mellanox推动，后来Mellanox被NVIDIA收购。如今，大多数InfiniBand和RoCE网卡都支持`libibverbs`接口。`libfabric`出现得较晚，希望把不同硬件之间的差异隐藏起来，例如，不同RDMA网卡所支持的硬件功能并不一样。以我的经验，如果目标是追求极致性能，`libfabric`多出来的这层抽象往往会成为阻碍。因此，我更倾向于使用`libibverbs`，这门课程也会以它为主。

RDMA编程中有三组核心概念：

* **QP（Queue Pair，队列对）和CQ（Completion Queue，完成队列）：** 进程通过QP向一条连接提交任务，通过CQ检查任务是否完成。
* **WQE（Work Queue Entry，工作队列项）和CQE（Completion Queue Entry，完成队列项）：** WQE描述要执行的任务，CQE记录任务的执行结果。
* **Verbs：** 提交到QP上的通信操作，大致分为五类：`send`、`recv`、`read`、`write`和atomics。

当然，建立连接时还会遇到很多概念，例如PD（Protection Domain，保护域）、`RTR`（Ready to Receive，准备接收）、`RTS`（Ready to Send，准备发送）、AH（Address Handle，地址句柄）、LID（Local Identifier，本地标识符）、GRH（Global Routing Header，全局路由报头）和QP编号。不过，我们通常会长期复用连接和buffer，这些概念大多只在初始化时用到。因此，这里只在需要时简单介绍，更详细的用法可以查阅其他资料。

**QP、CQ和WQE：** 一个QP包含两个FIFO队列，主机进程通过它们向网卡提交指令：SQ（Send Queue，发送队列）和RQ（Receive Queue，接收队列）。SQ和RQ统称为工作队列（Work Queue，WQ）。主机进程准备好WQE后，把它放入WQ，告诉网卡要怎样传输数据。

* SQ中的`send`、`read`、`write`或atomics WQE会描述相应操作需要的信息：从哪段本地内存（地址和长度）<u>发送</u>数据，从哪段远端内存<u>读取</u>数据，向哪段远端内存<u>写入</u>数据，或者对哪个远端计数器执行<u>atomics</u>。
* RQ中的`recv` WQE会指定一段本地内存，用来<u>接收</u>对方通过`send`发来的数据。`send`和`recv`是发送端与接收端RDMA网卡之间配对的操作。

向QP提交verb之前，需要先把网卡将要访问的内存区域注册到网卡上。通常，我们会把内存地址和大小传给`ibv_reg_mr`。它会返回一个`ibv_mr`结构体，其中包含`lkey`和`rkey`。

* `lkey`用于访问本地已注册的内存区域。主机进程调用`libibverbs`接口时，需要提供这个key。
* `rkey`用于访问已在远端网卡上注册的内存区域。远端进程通常通过TCP socket等带外通信方式，把它传给本地进程。

**CQE：** 当需要报告操作完成时，本地RDMA网卡会向对应SQ或RQ所绑定的CQ写入一个CQE。CQE记录操作是否成功，以及失败时的原因。
由于RDMA编程采用事件驱动的方式，完成通知还会带回一个含义由应用自行定义的64位整数，也就是主机进程提交verb时提供的`wr_id`。这个值会被原样返回，因此主机进程可以通过请求和完成通知中相同的`wr_id`，把完成事件与提交该verb时的上下文关联起来，并从这个上下文继续执行。例如，一个常见做法是：用`malloc`分配一个记录当前执行进度的上下文或状态对象，在提交verb时，把这个对象的指针转换为64位整数，作为`wr_id`传入。

<a href="/distml/01-gpu-communication/images/02-queues.png" aria-label="Open the SEND and RECV diagram at full resolution">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/02-queues.png" width="1586" height="992" loading="lazy" decoding="async" alt="Host A posts a signaled SEND WQE with wr_id 17, and host B posts a RECV WQE with wr_id 93. Each NIC writes a CQE with its own host's wr_id into host memory. The blue arrow shows the payload crossing between NICs." />
</a>

在上图例子中，两个进程选择了不同的ID。网卡之间传输的是payload，但每个进程收到的完成通知中，带回的都是它自己提交的ID。如果A改为发起普通的`write`、`read`或`fetch-add`操作，就需要提供B的内存地址和`rkey`。这三种操作都不需要B在RQ中提交接收请求，因此B的RQ可以为空。对于`read`，读取的数据会返回给A；对于`fetch-add`，返回给A的只有计数器更新前的值。

**QP类型：** 常见的QP有三种：RC（Reliable Connected，可靠连接）、UC（Unreliable Connected，不可靠连接）和UD（Unreliable Datagram，不可靠数据报）。它们的区别主要在于传输可靠性（能否从丢包中恢复）和连接语义（面向连接还是无连接）。大多数情况下，我们会使用RC。

* RC提供一对一的消息通信。在我们的网卡上，单次操作最多可传输1 GiB数据，丢包和重传由网卡硬件处理。
* UC也提供一对一的消息通信，但没有RC的硬件重传保证。
* UD提供一对多的数据报通信，不保证数据一定送达。单次操作的数据量不能超过路径MTU，上限为4 KB。

**GPUDirect RDMA：** 它让RDMA网卡可以直接读写GPU显存，数据不再需要经过主机内存中转。编程接口也很简单：先用`cudaMalloc`分配一块显存，再把它注册到RDMA网卡上，和注册CPU内存类似。

注册GPU显存有两种方式[^registration]。使用`nvidia-peermem`时，可以直接把GPU指针传给`ibv_reg_mr`，由peer-memory模块协助网卡驱动固定并映射GPU显存页。使用DMA-BUF时，则先通过CUDA把分配的显存导出为文件描述符，再把这个描述符传给`ibv_reg_dmabuf_mr`。如果是新开发的RDMA应用，我建议选择DMA-BUF。它使用跨厂商的标准Linux接口，并且GPU驱动和网卡provider都需要支持该接口。无论采用哪种方式，后续操作QP时用到的仍然是`lkey`和`rkey`。

**PCIe relaxed ordering（宽松排序）：** 使用GPU虚拟机时，这个功能可能很有帮助。假设网卡正在写入一条消息中彼此独立的几个数据包，如果其中一次PCIe写入卡住了，relaxed ordering允许后面的写入继续推进，这在虚拟化I/O路径上尤其有用。
如果你发现GPU虚拟机上的NCCL性能很低，可以尝试为NCCL的IB传输设置`NCCL_IB_PCI_RELAXED_ORDERING=2`[^relaxed]。这也是默认值，表示在硬件支持时启用。需要特别注意的是，如果同步协议依靠轮询普通RDMA `write`写入的flag来判断数据是否就绪，就不能忽略这里的写入顺序：向启用了relaxed ordering的内存区域发出的两次写入，可能不按提交顺序到达。例如，[NVLink章节](/distml/zh/gpu-communication/nvlink/#同步)中的LL8和LL128，并不一定能直接用于RDMA。更多细节可以参考我们的[NCCL调试文章](https://uccl-project.github.io/posts/debug-nccl/)。

## 一个实际例子

接下来，我们看一个实际例子：向另一台机器的GPU 0写入数字123，再把旁边的计数器加一。两个进程都打开`mlx5_0` RDMA设备，分配PD和CQ，并创建一个RC QP。每个进程都在自己的PD中注册GPU buffer，再通过TCP把四个值告诉对方：LID、QP编号、`rkey`和GPU地址。在我们的InfiniBand子网中，双方利用这些信息，让QP依次进入`INIT`、`RTR`和`RTS`状态。

```cpp
ibv_send_wr write{}, add{};
write.opcode = IBV_WR_RDMA_WRITE;
write.sg_list = &payload;
write.num_sge = 1;
write.wr.rdma.remote_addr = dst.address;
write.wr.rdma.rkey = dst.rkey;
write.next = &add;

add.opcode = IBV_WR_ATOMIC_FETCH_AND_ADD;
add.sg_list = &old_counter;
add.num_sge = 1;
add.wr.atomic.remote_addr = dst.address + offsetof(Buffer, counter);
add.wr.atomic.rkey = dst.rkey;
add.wr.atomic.compare_add = 1;
add.send_flags = IBV_SEND_SIGNALED;
add.wr_id = 42;

ibv_send_wr* bad = nullptr;
if (ibv_post_send(qp, &write, &bad) != 0) {
    std::cerr << "Posting write/add failed\n";
    std::exit(EXIT_FAILURE);
}
```

发送端最值得注意的是这两个请求。第一个请求向对方的payload写入8字节数据。第二个请求把对方按8字节对齐的计数器加一，并让网卡把更新前的值写回本地已注册的buffer。我们把两个工作请求串接起来，这样只需要调用一次`ibv_post_send`，就能提交两个请求，减少提交verb的开销。
但要注意，如果设置了`sq_sig_all=1`，这两个WQE执行成功后都会在本地生成一个CQE。两者都不会在远端生成CQE。`IBV_SEND_SIGNALED`表示我们明确要求`fetch-add`这一atomics在本地生成一个CQE。

在两台GH200机器上运行时，发送端收到了`wr_id=42`的`fetch-add`成功完成通知，返回的计数器旧值为0。随后，发送端通过TCP告诉接收端操作已经完成。接收端再用`cudaMemcpy`把这两个值从显存中复制出来，打印出`GPU payload=123 counter=1`。请记住最后这个步骤，后面我们会讨论另一种情况：网卡写入时，GPU上的kernel**已经在运行**。

### 在一台Linux主机上试一试

即使没有GPU和RDMA网卡，你也可以试试上面的`write`和`fetch-add`。Soft-RoCE（RXE） [^rxe] 在CPU上实现了RoCEv2协议。在[`02-rxe.c`](https://github.com/uccl-project/uccl/blob/main/distml-course/01-gpu-communication/code/02-rxe.c)中，我们用`fork()`创建一个子进程。父进程负责发送，子进程负责接收。两个进程各自注册一块主机内存，并在`rxe0`上各创建一个RC QP。

* <u>建立连接：</u> 我们把上面的TCP连接换成了Unix域套接字。每个进程都把自己的QP编号、buffer地址、`rkey`和全局标识符（GID）发给对方。这里用GID代替了InfiniBand的LID。接收端准备好后，通过套接字向发送端发送`R`。
* <u>回环：</u> 两个QP的编号不同，但共用同一个GID。这个GID由以太网接口的IPv4地址生成。发送端仍然调用`ibv_post_send`提交这两个verb。RXE发现目的地址就是本机地址，便把数据包直接交给接收端的QP。RDMA数据既不会发到网络上，也不经过Unix域套接字。

**运行示例：** 在Ubuntu 24.04上，先用`ip -br -4 addr`找到一个已启用且有IPv4地址的以太网接口，再用它的名称替换下面的`ens5`。如果已有可用的`rxe0`，可以跳过`rdma link add`这条命令。如果`modprobe`找不到`rdma_rxe`，可以看看发行版是否把它放在了当前内核对应的额外模块包里。

```bash
sudo apt update
sudo apt install -y build-essential libibverbs-dev ibverbs-providers \
    ibverbs-utils rdma-core iproute2
sudo modprobe rdma_rxe
sudo rdma link add rxe0 type rxe netdev ens5
rdma link show rxe0/1
```

`rxe0`就绪后，编译并运行`02-rxe.c`。

```bash
cc -O2 -Wall -Wextra 02-rxe.c -libverbs -o 02-rxe
./02-rxe
```

我们在一台x86-64架构的EC2 `t3.small`上得到以下输出。系统为Ubuntu 24.04.5，内核版本为`7.0.0-1021-aws`，`rdma-core`版本为`50.0-2ubuntu0.2`，RXE绑定在`ens5`上。

```text
sender: wr_id=42 old_counter=0
receiver: payload=123 counter=1
PASS
```

* <u>为什么发送端看到的是0，接收端看到的却是1？</u> `fetch-add`把接收端的计数器从0加到1，返回给发送端的是计数器的**旧值**。
* <u>为什么两个WQE只生成了一个CQE？</u> 在前面的双机示例中，我们在两台GH200上都设置了`sq_sig_all=1`。这里我们用的是`sq_sig_all=0`，只给`fetch-add`设置了`IBV_SEND_SIGNALED` [^signaled]。发送端轮询到`wr_id=42`的CQE，确认操作成功后，就通过套接字向接收端发送`D`。这两个verb都不会在接收端生成CQE。

如果`rxe0`是专门为这次练习创建的，用完后可以运行`sudo rdma link delete rxe0`删除它。

## 操作顺序与完成通知

**主机内存上的操作顺序：** 在实际RDMA系统中，要正确地同步，就必须考虑操作顺序。例如，我们需要告诉远端进程，数据已经准备好，或者已经读取完毕。
`read`、`write`和atomics会让这个问题变得更复杂，因为它们都是单边操作：网卡直接读写远端内存，**不会通知远端CPU进程**。相比之下，`send`和`recv`是双边操作，需要本地和远端进程都参与。

通常，我们会用以下两种方式通知接收端：

* **`write-with-imm`：** 这个verb会让远端网卡在远端CQ中生成一个CQE，接收进程因此知道数据已经到达。CQE还会携带一个由发送进程提供的32位立即数（immediate value）。接收端必须提前提交一个`recv` WQE来接收这条通知，即便真正的数据仍然写入`write`指定的地址。
* **`write-then-atomic`：** 在同一个RC QP上，先提交一个`write`，紧接着向远端计数器提交一个`fetch-add` atomics。在有序RC路径上，网卡会保证atomics排在`write`之后。远端进程就可以持续轮询计数器，通过它的变化判断数据已经到达。

write与后续signal之间的顺序保证也有例外：AWS EFA RDMA网卡既不保证这种顺序，也不提供原生`fetch-add`，详情可以参考我们的[UCCL博客](https://uccl-project.github.io/posts/efa-programming/)；OpenAI使用的MRC传输协议[^mrc]也使用乱序写入。乱序的原因在于：这些传输方式会在两块网卡之间使用多条网络路径来避开拥塞，导致网卡硬件很难跟踪并保证不同verb之间的顺序。MRC在线路上传输的操作包括`write`和`write-with-imm`。接收端可以在数据包到达时立即把它写入目标位置，但必须等同一QP上更早的写入都处理完毕，才能发出`write-with-imm`的完成通知。我们会在[拥塞控制章节](/distml/zh/gpu-communication/congestion/)中进一步讨论这个设计。

**GPU显存上的操作顺序：** 当读写的对象换成GPU显存时，还有一些更容易忽略的细节。

<a href="/distml/01-gpu-communication/images/02-gpu-visibility.png" aria-label="Open the GPU visibility diagram at full resolution">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/02-gpu-visibility.png" width="1586" height="992" loading="lazy" decoding="async" alt="The receiving RDMA NIC sends payload DMA to GPU memory and CQE DMA to the host completion queue through PCIe. Dashed arrows show a running kernel's read and the host's flush-and-signal synchronization path." />
</a>

例如，我们要向GPU显存执行一次简单的`write-with-imm`。在PCIe系统上，接收端网卡把数据写入GPU显存，把CQE写入CPU内存。即使经过同一个PCIe交换机，这两次写入的目的地也不同。CPU看到CQE时，只能确认网卡已经完成接收；GPU上已经在运行的kernel[^visibility]，仍然可能读到旧数据，或者只看到部分新数据。

NCCL是怎样处理这个问题的呢？它会通过多种方式触发一次PCIe flush。NCCL的IB传输[^ncclflush]可以在本机的回环QP（loopback QP）上，对接收buffer发起一次很小的RDMA `read`，并等待它完成。这个过程中的通信都发生在接收端机器内部。另一种方式适用于部分支持该功能的x86系统：CPU读取接收端GPU上一个通过GDRCopy映射的字，来强制触发一次PCIe读取。只有flush完成后，proxy才会通知GPU使用这些数据。

如果`write-then-atomic`中的数据区域和计数器都在GPU显存中呢？因为数据和通知都经过同一条PCIe路径，**只要传输方式保证这两个操作的顺序**，计数器的变化就可以表明前面的`write`已经到达。由GPU发起通信的库，例如[MSCCL++](https://github.com/microsoft/mscclpp)、[NCCL GIN](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html)和[DeepEP](https://github.com/deepseek-ai/DeepEP)，就会使用这类数据与通知配合的协议。GPU kernel在读取数据前，需要使用这些库配套的wait或acquire操作。

**一个CQE到底意味着什么？** 假设我们通过RC发起一次普通的RDMA `write`，把本地1 MB数据写入远端1 MB的主机内存buffer。本地进程轮询到这次`write`成功完成的CQE后，是否意味着本地这块内存可以复用了？是否也意味着远端这块内存已经包含有效数据？
答案其实很简单：两者都是。对于普通、支持缓存一致性的主机内存，这正是RC `write`成功完成所提供的保证。RDMA网卡内部有数据包确认机制，远端网卡会向本地网卡确认传输完成，所以发送端看到成功的CQE后，就可以复用自己的buffer。不过，如果希望远端进程开始处理这些数据，仍然需要另行通知它。

## 实际性能

最后，我们来看一些RDMA实测数据。在做性能优化时，对这些数据有个基本认识会很有帮助。测试使用两台机器，每台各有一块GH200 GPU，使用`mlx5_0`端口1上的一个RC QP，以及一块400 Gb/s的NVIDIA CX7 InfiniBand网卡，实际启用的MTU为4096字节。我们运行[perftest](https://github.com/linux-rdma/perftest)，两端都使用CUDA显存buffer（`--use_cuda=0`），并把每个进程绑定到一个CPU核心上。[测试脚本](https://github.com/uccl-project/uccl/blob/main/distml-course/01-gpu-communication/code/02-bench.py)

**带宽与在途数据量的关系（每次write完成后再提交下一次write）：**

<a href="/distml/01-gpu-communication/images/02-bandwidth.png" aria-label="Open the bandwidth figure at full resolution">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/02-bandwidth.png" width="3200" height="1472" loading="lazy" decoding="async" alt="GPU-to-GPU bandwidth with one outstanding RDMA write rises from 8.96 Gb/s at 4 KiB to 368.26 Gb/s at 4 MiB and 387.59 Gb/s at 1 GiB." />
</a>

* 在没有拥塞的网络中，消息越大，通常越容易获得更高的带宽，直到消息足够大、能够用满链路为止。运行`ib_write_bw -q 1 -t 1 -l 1 -Q 1 -I 0`时，发送端会等每次write完成后，再提交下一次write。因此，图中横轴的在途数据量，就等于单次write的大小。4 KiB消息的带宽为9.0 Gb/s，256 KiB时为158.9 Gb/s，4 MiB时达到368.3 Gb/s。单次写入1 GiB（1,073,741,824字节）时，我们测得387.59 Gb/s。[原始测试数据](https://github.com/uccl-project/uccl/blob/main/distml-course/01-gpu-communication/code/02-bandwidth.csv)还记录了每个数据点的迭代次数。
* BDP（Bandwidth-Delay Product，带宽时延积）可以帮我们粗略估算：要让链路一直有数据可传、达到线速，需要保持多少数据正在传输中。在400 Gb/s带宽下，每1微秒的往返时延，对应50 KB在途数据。可以用一次大的write，也可以用多次小的write凑够这个数据量，前提是CPU提交请求的速度足够快。

**时延：** RDMA数据包经过的交换机跳数越多，小消息的时延就越高。我们的测试环境使用4 KiB MTU。根据eRPC的NSDI论文[^erpc]，在ConnectX-5以太网上，一次32字节请求与回复的往返时延中位数为2.3 µs，每经过一次交换机的三层转发，大约增加300 ns。对于长距离传输，两块RDMA网卡之间的物理距离和光在光纤中的传播速度决定了传播时延，单向每公里大约为5 µs。

在两台GH200机器上，我们针对不同消息大小运行`ib_write_lat --write_with_imm --use_cuda=0 -I 0 -n 10000`[^perftest-latency]。这里使用`write-with-immediate`，因为perftest在使用CUDA buffer进行这项时延测试时要求这样做。一块网卡先向对方GPU显存写入数据，对方看到接收CQE后，再发起一次同样大小的write，把数据写回来。工具把这个往返时延除以二，作为单次write的时延估计值，其中也包含主机轮询和提交请求所花的时间。[测试结果](https://github.com/uccl-project/uccl/blob/main/distml-course/01-gpu-communication/code/02-latency.csv)

| 写入大小 | RTT/2中位数（µs） | RTT/2的p99（µs） |
| --- | ---: | ---: |
| 8 B | 2.48 | 3.06 |
| 64 B | 2.51 | 3.12 |
| 4 KiB | 2.80 | 3.23 |

**Verb提交速率：** 一个CPU thread能持续提交多少次8字节write？我们仍然使用这两块GPU，以及传统的`ibv_post_send`接口。第一组测试中，每次write都要求生成完成通知。第二组每32次write才生成一次完成通知，也就是只给第32个请求设置`IBV_SEND_SIGNALED`。第三组进一步把32个工作请求串起来，用一次调用提交，让provider可以只敲一次doorbell，就把整批请求通知给网卡。

| 每次post调用提交的write数（`-l`） | 每个CQE对应的write数（`-Q`） | 每秒完成的write数（百万次） |
| ---: | ---: | ---: |
| 1 | 1 | 4.13 |
| 1 | 32 | 4.42 |
| 32 | 32 | 18.36 |

每一行都是[三次测试](https://github.com/uccl-project/uccl/blob/main/distml-course/01-gpu-communication/code/02-posting.csv)结果的中位数。每次使用`ib_write_bw --use_old_post_send -s 8 -t 128 -I 0 --use_cuda=0`执行100万次write。在CQE生成频率相同的情况下，把请求串起来批量提交，速率提高到了原来的4.1倍。这里测量的是每秒**完成**的write数量，由同一个thread负责提交和轮询，因此结果不仅取决于CPU提交请求的速度，也包含网卡和网络传输的影响。

**进阶技巧：**

* **SRQ（Shared Receive Queue，共享接收队列）：** 假设有100个发送方可能向你发送数据，但同时活跃的只有几个，就可以用一个SRQ，让多个QP共享一组`recv` WQE。当然，需要及时补充，不能让某个繁忙的发送方把它们全部用完。
* **Shared CQ（SCQ，共享完成队列）：** 可以把多个QP绑定到同一个SCQ，在一个地方统一轮询。每个CQE中的QP编号和`wr_id`会告诉你完成的是哪个请求。设置CQ容量时，需要考虑这些QP产生的完成通知总量。
* **Scatter/gather list（`sg_list`）：** 如果消息报头和payload已经分别存放在两个已注册的buffer中，可以用一个`send` WQE同时描述它们。网卡会把这些分散的数据收集起来，作为一条消息发送，省去一次额外的数据复制。

## 小结

某种程度上，RDMA编程和GPU kernel编程很像：刚开始都不容易上手，但入门后就会发现，实践中真正重要的性能优化技巧也就几十种，而且其中很多都和具体的硬件代际有关。我有时会开玩笑说，GPU kernel编程和RDMA编程是LLM infra中最重要的底层工作。不过现在看来，agent也能把它们做得相当不错。
相关资料还有很多，你现在未必有耐心逐一阅读。我把其中两份放在这里，等你遇到难以排查的RDMA硬件问题时，也许就能派上用场：

* [NVIDIA的RDMA编程手册](https://docs.nvidia.com/rdma-aware-networks-programming-user-manual-1-7.pdf)。
* [RDMAMojo博客](https://www.rdmamojo.com/)。作者是一位Mellanox工程师，文章很贴近实践，对定位具体问题尤其有帮助。

## 参考资料

[^nic-image]: NVIDIA, [ConnectX InfiniBand Adapters, ConnectX-7 product image](https://www.nvidia.com/en-us/networking/infiniband-adapters/).
[^registration]: NVIDIA, [GPUDirect RDMA and GPUDirect Storage](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/25.3.1/gpu-operator-rdma.html). See also the `libibverbs` [memory registration API](https://man7.org/linux/man-pages/man3/ibv_reg_mr.3.html).
[^relaxed]: NVIDIA, [NCCL environment variables, PCIe relaxed ordering](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-ib-pci-relaxed-ordering). The `libibverbs` [memory registration manual](https://man7.org/linux/man-pages/man3/ibv_reg_mr.3.html) describes the ordering and completion guarantees.
[^rxe]: Linux RDMA, [Soft-RoCE (`rxe`)](https://man7.org/linux/man-pages/man7/rxe.7.html). Linux v7.0, [local address detection and `rxe_loopback`](https://github.com/torvalds/linux/blob/v7.0/drivers/infiniband/sw/rxe/rxe_net.c#L410-L516).
[^signaled]: Linux RDMA, [`ibv_create_qp` and `sq_sig_all`](https://man7.org/linux/man-pages/man3/ibv_create_qp.3.html) and [`ibv_post_send` and `IBV_SEND_SIGNALED`](https://man7.org/linux/man-pages/man3/ibv_post_send.3.html).
[^mrc]: OpenAI, [Supercomputer networking to accelerate large-scale AI training](https://openai.com/index/mrc-supercomputer-networking/). Open Compute Project, [Multipath Reliable Connection Specification, v1.0, §6.3.2](https://www.opencompute.org/documents/ocp-mrc-1-0-pdf).
[^visibility]: NVIDIA, [GPUDirect RDMA, Synchronization and Memory Ordering](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html#synchronization-and-memory-ordering).
[^ncclflush]: NVIDIA, NCCL v2.27.3, [IB transport loopback read](https://github.com/NVIDIA/nccl/blob/v2.27.3-1/src/transport/net_ib.cc#L2173-L2197) and [receive proxy flush paths](https://github.com/NVIDIA/nccl/blob/v2.27.3-1/src/transport/net.cc#L1325-L1364).
[^erpc]: Anuj Kalia, Michael Kaminsky, and David G. Andersen, [Datacenter RPCs can be General and Fast](https://anujkalia.com/doc/nsdi19/erpc_nsdi19.pdf), NSDI 2019, §6.1.
[^perftest-latency]: Linux RDMA, [perftest testing methodology](https://github.com/linux-rdma/perftest#readme) and [write latency benchmark](https://github.com/linux-rdma/perftest/blob/master/src/write_lat.c).
