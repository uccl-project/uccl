---
slug: gpu-communication/rdma
title: "RDMA Scale-Out"
author: "Yang Zhou and the UCCL community"
completed: "2026-11"
description: ""
part: 1
order: 2
---

## Introduction

RDMA is the de facto communication mechanism for the scale-out domain, whether you use NVIDIA or AMD GPUs or even specialized accelerators. It originally came from the CPU HPC world to tightly connect many CPU servers in an MPI setting, and now it has evolved into "connecting" hundreds of thousands of GPU chips in an HBM-to-HBM way with the help of techniques like GPUDirect RDMA. This chapter will talk about how to program RDMA for GPU communication, dig into how CPUs, GPUs, and RDMA NICs interact with each other, look at some subtle topics around ordering and completion events, and finally get you familiar with typical RDMA performance numbers.

## RDMA programming

RDMA programming is event-driven by default, which means the RDMA NIC hardware functions like a standalone state machine accepting input and giving output to interact with a host process.
There are two main libraries that let the host process interact with the RDMA state machine: `libibverbs` and `libfabric`.
`libibverbs` came out early and was mostly driven by Mellanox (later acquired by NVIDIA), and today most InfiniBand and RoCE NICs support `libibverbs` as a programming interface.
`libfabric` came later and aims to hide hardware heterogeneity from the programmer (e.g., different RDMA NICs support different hardware features).
In my experience, as I pursue extreme performance, the additional level of abstraction in `libfabric` usually gets in the way of that goal. Therefore, my preference is `libibverbs`, and this course will also focus on how to use it.

There are three sets of concepts in RDMA programming:

* QP (Queue Pair) and CQ (Completion Queue): the process abstractions for posting work on a connection and checking its completion.
* WQE (Work Queue Entry) and CQE (Completion Queue Entry): the descriptors used to submit verbs and check the execution status of the submitted verbs.
* Verbs: the communication primitives/operations issued on the QP. There are roughly five operations: `send`, `recv`, `read`, `write`, and atomics.

Of course, there are tons of connection setup concepts like PD (protection domain), `RTR` (ready to receive), `RTS` (ready to send), AH (address handle), LID (local identifier), GRH (global routing header), QP number, etc., but with long-lived connections and buffers, most of these are only needed once during setup. Therefore, we will skim them whenever needed; you can easily check how they work using other online materials. 

**QP, CQ, and WQE:** A QP has two FIFO queues that let the host process send commands to the NIC: one SQ (Send Queue) and one RQ (Receive Queue). Collectively, we also just call the SQ and RQ work queues (WQs). A WQE is a descriptor that the host process prepares and puts into the WQ to tell the NIC how to transmit data.

* A `send`/`read`/`write`/atomic WQE on the SQ describes the local memory region (address + length) the NIC should <u>send</u> to the peer, the remote memory region the NIC should <u>read</u> from or <u>write</u> to, or the remote counter the NIC should do <u>atomics</u> on.
* A `recv` WQE on the RQ describes the local memory region the NIC should <u>receive</u> the incoming `send` data into. `send` and `recv` are paired operations between the sending and receiving RDMA NICs.

When you post verbs on QPs, the memory regions you want the RDMA NIC to operate on must have been registered with the NIC. This is usually done by calling the `ibv_reg_mr` function with the memory address and size, which will return you an `ibv_mr` struct containing `lkey` and `rkey`. 
* `lkey` is what the host process needs to supply to a `libibverbs` function when it needs to access a local registered memory region. 
* `rkey` is for accessing a remote memory region that has been registered with the remote NIC. It is usually passed from the remote process to the local process through out-of-band communication like TCP sockets. 

**CQE:** When a completion is reported, the local RDMA NIC generates a CQE in the CQ bound to the corresponding SQ/RQ. This CQE describes the completion status (success or failure) and the reason if it fails.
Since RDMA programming is event-driven, the completion also provides a 64-bit opaque integer, and this integer is exactly the same one the host process supplied as `wr_id` when it issued the verb.
This way, with the same 64-bit integer in the request and completion, the host process can associate this completion event with the verb-issuing context and resume from it.
For example, a common practice is to `malloc` a context/state object describing the current progress and use that object's pointer as the 64-bit integer when issuing the verb.

<a href="/distml/01-gpu-communication/images/02-queues.png" aria-label="Open the SEND and RECV diagram at full resolution">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/02-queues.png" width="1586" height="992" loading="lazy" decoding="async" alt="Host A posts a signaled SEND WQE with wr_id 17, and host B posts a RECV WQE with wr_id 93. Each NIC writes a CQE with its own host's wr_id into host memory. The blue arrow shows the payload crossing between NICs." />
</a>

Note that in the above example, the two processes picked different IDs. The NICs exchange the payload, but each process gets back its own ID. If A issues a plain `write`, `read`, or `fetch-add` instead, it supplies B's address and `rkey`, and B can leave its RQ empty for all three operations. For a `read`, the data comes back to A. For a `fetch-add`, only the old counter value comes back.

**QP types:** There are three common types of QPs: RC (Reliable Connected), UC (Unreliable Connected), and UD (Unreliable Datagram). They differ in transmission reliability (whether the transport recovers from packet loss) and connection semantics (connected or connectionless). Most of the time, we will use RC.

* RC provides one-to-one message semantics (up to 1 GiB per operation on our NICs), with the NIC hardware handling packet loss and retransmission.
* UC also provides one-to-one message semantics but without RC's hardware retransmission guarantee.
* UD provides one-to-many datagram semantics (up to one path MTU per operation, max 4KB), without a delivery guarantee.

**GPUDirect RDMA** allows an RDMA NIC to directly read and write GPU memory, bypassing host memory in the data path. The programming interface is very simple: just `cudaMalloc` a piece of GPU memory and register it with the RDMA NIC, much like you register CPU memory.

There are two ways [^registration] to get that registration done. With `nvidia-peermem`, you can just pass the GPU pointer to `ibv_reg_mr`, and the peer-memory module helps the NIC driver pin and map the GPU pages. With DMA-BUF, you ask CUDA to export the allocation as a file descriptor and pass that descriptor to `ibv_reg_dmabuf_mr`. I would suggest choosing DMA-BUF for newly built RDMA applications. It uses a standard Linux interface across vendors, though the GPU driver and the NIC provider both need to support it. Either way, what you use to program the QP afterward is still an `lkey` and an `rkey`.

**PCIe relaxed ordering.** This can be useful when using GPU VMs. Think of a NIC writing several independent pieces of a message, i.e., packets. If one PCIe write stalls, relaxed ordering lets later writes make progress, which can help on a virtualized I/O path. 
In practice, when you find the NCCL performance on GPU VMs to be very low, you should try to set `NCCL_IB_PCI_RELAXED_ORDERING=2` [^relaxed] (the default, enable when supported) for NCCL's IB transport. 
One note is that a synchronization protocol that polls a flag written by an ordinary RDMA `write` needs particular care here because two writes to a relaxed-ordering region can land out of order. For example, LL8 and LL128 in the [NVLink chapter](/distml/gpu-communication/nvlink/#synchronization) might not always work over RDMA. 
See more details in our [NCCL debugging post](https://uccl-project.github.io/posts/debug-nccl/).

## A working example

Now, let's look at a working example that writes the number 123 into GPU 0 on the other machine and increments a counter right next to it. Both processes open the `mlx5_0` RDMA device, allocate a PD and a CQ, and create one RC QP. Each process registers its GPU buffer in its PD and tells its peer four numbers over TCP: its LID, QP number, `rkey`, and GPU address. These numbers are used to drive both sides' QPs through `INIT`, `RTR`, and `RTS` on our InfiniBand subnet.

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

Here is the interesting part on the sender. The first request writes eight bytes into the peer's payload. The second increments the peer's eight-byte-aligned counter and asks the NIC to return the old value into a registered local buffer. Here we use the chained WQE to reduce the number of `ibv_post_send` calls from two to one to save verb posting overhead. But note that with `sq_sig_all=1`, both WQEs generate a local CQE on success. Neither generates a CQE on the remote side. `IBV_SEND_SIGNALED` means we explicitly ask the atomic `fetch-add` to generate a CQE locally.

On our two GH200s, the sender got a successful `fetch-add` completion with `wr_id=42` and an old counter value of 0. It then told the receiver over TCP that the operation was done. The receiver copied both words out of GPU memory with `cudaMemcpy` and printed `GPU payload=123 counter=1`. Keep that last step in mind when we talk about a GPU kernel that is *already running* while the NIC writes.

### Try it on one Linux machine

You can try the same `write` and `fetch-add` without a GPU or an RDMA NIC. Soft-RoCE (RXE) [^rxe] implements RoCEv2 on the CPU. In [`02-rxe.c`](https://github.com/uccl-project/uccl/blob/main/distml-course/01-gpu-communication/code/02-rxe.c), we use `fork()` to run the sender and receiver on the same machine. Each process registers its own host buffer and creates an RC QP on `rxe0`.

* <u>Connection setup:</u> We replace the TCP connection above with a Unix domain socket. Each process sends its QP number, buffer address, `rkey`, and global identifier (GID) to its peer. The GID replaces the InfiniBand LID. Once the receiver is ready, it sends `R` over the socket.
* <u>Loopback:</u> The two QPs have different QP numbers but share the same GID derived from the Ethernet interface's IPv4 address. The sender still calls `ibv_post_send` to post both verbs. RXE recognizes the local destination and loops the packets back to the receiving QP. The RDMA data never goes over the wire or through the Unix domain socket.

**Running the example:** On Ubuntu 24.04, use `ip -br -4 addr` to find an active Ethernet interface with an IPv4 address. Replace `ens5` below with its name. If you already have a working `rxe0`, skip the `rdma link add` command. If `modprobe` cannot find `rdma_rxe`, check whether your distribution provides an extra modules package for your running kernel.

```bash
sudo apt update
sudo apt install -y build-essential libibverbs-dev ibverbs-providers \
    ibverbs-utils rdma-core iproute2
sudo modprobe rdma_rxe
sudo rdma link add rxe0 type rxe netdev ens5
rdma link show rxe0/1
```

Once `rxe0` is up, compile and run `02-rxe.c`.

```bash
cc -O2 -Wall -Wextra 02-rxe.c -libverbs -o 02-rxe
./02-rxe
```

We got the following output on an x86-64 EC2 `t3.small` running Ubuntu 24.04.5 with kernel `7.0.0-1021-aws`, `rdma-core` version `50.0-2ubuntu0.2`, and RXE on `ens5`.

```text
sender: wr_id=42 old_counter=0
receiver: payload=123 counter=1
PASS
```

* <u>Why does the sender see 0 and the receiver see 1?</u> The `fetch-add` increments the receiver's counter from 0 to 1 and returns the **old** value to the sender.
* <u>Why only one CQE for two WQEs?</u> On the GH200s, we set `sq_sig_all=1`. Here we set `sq_sig_all=0` and specify `IBV_SEND_SIGNALED` [^signaled] only for the `fetch-add`. Once the sender polls the successful CQE with `wr_id=42`, it sends `D` over the socket. The receiver gets no CQE for either verb.

If you created `rxe0` for this exercise, remove it with `sudo rdma link delete rxe0`.

## Ordering and completion

**Ordering on host memory:** Real-world RDMA systems need ordering to achieve correct synchronization, like when one needs to inform a remote process that the data is ready or has been consumed.
Ordering can become tricky for `read`, `write`, and atomic verbs, which are one-sided operations, meaning that they will **NOT** notify the remote CPU process while they are silently reading/writing remote memory.
Note that `send` and `recv` are two-sided operations, which means both the local and remote processes need to participate.

To address this issue, people usually adopt the following two approaches:

* `write-with-imm` is a verb that lets the remote RDMA NIC generate a CQE in the remote completion queue, so the remote process knows the data has arrived. That CQE also contains a 32-bit immediate value supplied by the write-initiating process. The receiver must post a `recv` WQE for this notification, even though the payload goes to the address in the `write`.
* `write-then-atomic`: after you post a `write` verb, you immediately post a `fetch-add` atomic verb to a remote counter on the same RC QP. On an ordered RC path like the one above, the NIC orders the atomic after the `write`, so the remote process can spin on that counter and learn when the `write` has arrived from the change in its value.

There are exceptions to the ordering between a `write` and a subsequent signal: AWS EFA RDMA NICs do not guarantee such ordering or expose native `fetch-add` (see our [UCCL blog](https://uccl-project.github.io/posts/efa-programming/) for details), and OpenAI uses a special RDMA transport called MRC [^mrc] that allows out-of-order write placement as well. The reason is that these transports use multiple network paths between RDMA NIC peers to avoid network congestion, which makes it hard for the NIC hardware to track ordering among verbs. MRC has `write` and `write-with-imm` on the wire. Its receiver can place packets as they arrive but must hold a `write-with-imm` completion until earlier writes on that QP have been processed. We will talk more about this design in the [congestion chapter](/distml/gpu-communication/congestion/).

**Ordering on GPU memory** is more subtle when interacting with GPU memory.

<a href="/distml/01-gpu-communication/images/02-gpu-visibility.png" aria-label="Open the GPU visibility diagram at full resolution">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/02-gpu-visibility.png" width="1586" height="992" loading="lazy" decoding="async" alt="The receiving RDMA NIC sends payload DMA to GPU memory and CQE DMA to the host completion queue through PCIe. Dashed arrows show a running kernel's read and the host's flush-and-signal synchronization path." />
</a>

Take the simple `write-with-imm` into GPU memory as an example. On a PCIe system the receiving NIC writes the payload toward the GPU and the CQE toward host memory. They have different destinations, even if they share a PCIe switch. When the CPU sees the CQE, it knows the NIC has completed the receive. A kernel already running on the GPU [^visibility] can still see old or partial data.

How does NCCL handle this? It turns out that NCCL uses various means to trigger an explicit PCIe flush. NCCL's IB transport [^ncclflush] can post a small RDMA `read` of the receive buffer on a local loopback QP and wait for the `read` to complete. The traffic stays on the receiving machine. Another path, available on supported x86 systems, has the CPU read a GDRCopy-mapped word on the receiving GPU to force a PCIe read. Only after the flush does the proxy tell the GPU to consume the data.

What if the region targeted by the `write` and the counter targeted by the atomic in `write-then-atomic` are both in GPU memory? Because both the data and the signal go through the same PCIe path, the counter change can indicate that the `write` has arrived **if** the transport orders the two operations. This is the kind of data-and-signal protocol that GPU-initiated communication libraries use, including [MSCCL++](https://github.com/microsoft/mscclpp), [NCCL GIN](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html), and [DeepEP](https://github.com/deepseek-ai/DeepEP). GPU kernels can use these libraries' matching wait or acquire operations before reading the payload.

**What does a CQE really mean?** Think of a simple RDMA `write` over RC that moves 1 MB of local data to a remote 1 MB host memory buffer. Once the local process polls the successful CQE for that `write`, does it mean that the local 1 MB memory region is available for reuse, and does it mean that the remote 1 MB memory region already holds valid data?
The answer is surprisingly simple: yes to both, and this is basically what a successful RC `write` completion guarantees for ordinary coherent host memory.
Internally, the RDMA NIC hardware has a packet acknowledgment mechanism that lets the remote NIC acknowledge the transfer to the local NIC, so polling a successful CQE means the sender can reuse its buffer. You still need a notification if you want the remote process to *do* something with the data.

## Practical performance numbers

Finally, let's look at some real RDMA performance numbers that are very useful in performance engineering. Here, we used one GH200 GPU on each of two machines, one RC QP on `mlx5_0` port 1, and a 400 Gb/s NVIDIA CX7 InfiniBand NIC with an active MTU of 4096 bytes. We ran [perftest](https://github.com/linux-rdma/perftest) with CUDA device buffers on both ends (`--use_cuda=0`) and pinned each process to a CPU core. [Benchmark runner](https://github.com/uccl-project/uccl/blob/main/distml-course/01-gpu-communication/code/02-bench.py)

**Achievable bandwidth vs. inflight bytes (one outstanding write):**

<a href="/distml/01-gpu-communication/images/02-bandwidth.png" aria-label="Open the bandwidth figure at full resolution">
  <img class="course-diagram" src="/distml/01-gpu-communication/images/02-bandwidth.png" width="3200" height="1472" loading="lazy" decoding="async" alt="GPU-to-GPU bandwidth with one outstanding RDMA write rises from 8.96 Gb/s at 4 KiB to 368.26 Gb/s at 4 MiB and 387.59 Gb/s at 1 GiB." />
</a>

* In a congestion-free network, the achievable bandwidth usually depends on the message size until the message is large enough to saturate the link. With `ib_write_bw -q 1 -t 1 -l 1 -Q 1 -I 0`, the sender waits for each write to complete before posting the next one. The inflight bytes on the x-axis therefore equal the size of one write. We got 9.0 Gb/s at 4 KiB, 158.9 Gb/s at 256 KiB, and 368.3 Gb/s at 4 MiB. With a single 1 GiB (1,073,741,824 bytes) write, we got 387.59 Gb/s. The [underlying measurements](https://github.com/uccl-project/uccl/blob/main/distml-course/01-gpu-communication/code/02-bandwidth.csv) include the iteration count for each point.
* BDP (bandwidth-delay product) is a back-of-the-envelope approximation telling you how many bytes you need in flight to keep the link busy, thus achieving line rate. At 400 Gb/s, every microsecond of round-trip time corresponds to 50 KB in flight. You can cover that with one large write or many small ones, provided the CPU can post them fast enough.

**Latency:** Small-message latency will increase with the number of switch hops the RDMA packet traverses. In our testbed, the RDMA link used a 4 KiB MTU. According to the eRPC NSDI paper [^erpc], a 32-byte request and reply took 2.3 µs at the median on ConnectX-5 Ethernet, and the switch added about 300 ns each time a layer-3 packet crossed it. Note that for long distances, the physical distance between the two RDMA NICs and the speed of light in fiber determine the propagation latency, which is about 5 µs/km one way.

On the two GH200s, we ran `ib_write_lat --write_with_imm --use_cuda=0 -I 0 -n 10000` [^perftest-latency] at each size. We used `write-with-immediate` because perftest requires it for this latency test with CUDA buffers. One NIC writes to the peer's GPU memory. When the peer sees the receive CQE, it posts a `write` of the same size back. The tool divides the ping-pong round-trip time by two to estimate the latency of one write. That estimate includes the time the hosts spend polling and posting. [Results](https://github.com/uccl-project/uccl/blob/main/distml-course/01-gpu-communication/code/02-latency.csv)

| Write size | Median RTT/2 (µs) | p99 RTT/2 (µs) |
| --- | ---: | ---: |
| 8 B | 2.48 | 3.06 |
| 64 B | 2.51 | 3.12 |
| 4 KiB | 2.80 | 3.23 |

**Verb issuing rate:** How many 8-byte writes can a single CPU thread keep issuing? We used the same two GPUs and the classic `ibv_post_send` interface. First we asked for a completion on every write. Then we signaled only every 32nd write (i.e., set `IBV_SEND_SIGNALED` for one CQE every 32). Finally we chained 32 work requests in one call, so the provider could ring one doorbell for the whole list.

| Writes per post call (`-l`) | Writes per CQE (`-Q`) | Million writes/s |
| ---: | ---: | ---: |
| 1 | 1 | 4.13 |
| 1 | 32 | 4.42 |
| 32 | 32 | 18.36 |

Each row is the median of [three runs](https://github.com/uccl-project/uccl/blob/main/distml-course/01-gpu-communication/code/02-posting.csv) of one million writes with `ib_write_bw --use_old_post_send -s 8 -t 128 -I 0 --use_cuda=0`. With the same CQ moderation, chaining the requests gave us 4.1× the rate. These are completed writes per second with one thread both posting and polling, so the number includes the work of the NIC and the fabric too.

**Advanced techniques:**

* **SRQ (shared receive queue).** If 100 peers can send to you but only a few are active at once, you can then use a single SRQ to allow multiple QPs to share a pool of `recv` WQEs. Of course, you need to replenish that pool before a busy peer drains it.
* **Shared CQ (SCQ).** You can attach several QPs to one SCQ and poll them all in one place. The QP number and `wr_id` in each polled CQE tell you which request completed. You can size the CQ capacity for the completions from all those QPs together.
* **Scatter/gather list (`sg_list`).** If your header and payload already live in separate registered buffers, you can describe both in one `send` WQE. The NIC gathers the pieces, which saves you a copy, and still sends one message.

## Remark

To some extent, RDMA programming is like GPU kernel programming: they are both hard to get into the first time, but once you get in, you will find there are ultimately just dozens of performance optimization techniques that matter in practice, and many of them are hardware-generation specific. Once in a while, I joke that GPU kernel programming and RDMA programming are the most important low-level LLM infra jobs, but now it seems that they can be done quite well by agents.
Nevertheless, there are tons of good materials that you might not even have the patience to look at for now, and I put them here in case you are trying to debug a hard hardware problem during RDMA programming:

* The [RDMA textbook from NVIDIA](https://docs.nvidia.com/rdma-aware-networks-programming-user-manual-1-7.pdf).
* The [RDMAMojo blog](https://www.rdmamojo.com/), a practitioner's blog about RDMA (these posts were written by a Mellanox engineer, and they are remarkably useful for pinpointing practical issues).

## References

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
