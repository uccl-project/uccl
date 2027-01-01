---
slug: kernel-fusion/signaling
title: "Signaling"
author: "Yang Zhou and the UCCL community"
completed: "2027-01"
description: ""
part: 4
order: 3
---

## Introduction

Recall the AllGather + GEMM example in [Chapter 17](/distml/kernel-fusion/tile-level-overlapping/). GPU 1 already has its weight shard, but the first 128 rows of the input are on GPU 0. Once GPU 0 sends the first NVLink tile, how does GPU 1 know it can start the GEMM?

If we launch AllGather and GEMM sequentially on the same CUDA stream, CUDA takes care of this dependency. In a fused kernel, we want GPU 1 to start computing while GPU 0 is still sending the remaining tiles. We now have to handle the dependency ourselves.

We'll start with a signal between two GPUs and see why signaling itself can become a bottleneck. In UCCL-Fuse [^fuse], we use NVSwitch to notify many GPUs at once. The UCCL-Fuse paper and code will be publicly available soon.

## Signaling Between GPUs

**Tile readiness:** Let's put the tile and a flag called `ready` in GPU 1's memory. GPU 0 writes the tile over NVLink and then updates `ready`. GPU 1 polls the flag locally. Only the producer needs to cross NVLink to signal the consumer.

<figure>
<a href="/distml/04-kernel-fusion/images/18-publication.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/18-publication.png" width="3840" height="840" loading="lazy" decoding="async" alt="GPU 0 writes the tile and publishes 7. GPU 1 observes 7 before reading the tile." />
</a>

<figcaption>

GPU 1 can read the tile once it observes the signal for iteration 7.

</figcaption>
</figure>

**Ordering the two writes:** Suppose GPU 1 sees the new flag but still reads part of the old tile. The GEMM can now silently give us a wrong result! Writing the two statements in order in our CUDA code alone doesn't guarantee that another GPU observes them in that order.

Let's simplify the tile to one value and use one thread on each GPU. Assume the GPUs support peer access and native peer atomics, and `ready` starts at 6. Here is the handoff for iteration 7 using CUDA's release and acquire operations [^model].

```cpp
using Flag = cuda::atomic_ref<unsigned, cuda::thread_scope_system>;

// GPU 0, using peer pointers to GPU 1's memory.
*peer_data = value;
Flag(*peer_ready).store(7, cuda::std::memory_order_release);

// GPU 1, using local pointers to the same two locations.
while (Flag(*ready).load(cuda::std::memory_order_acquire) != 7) {}
use(*data);
```

* <u>Release:</u> GPU 0 publishes 7 after writing the value. We use system scope because the two threads run on different GPUs.
* <u>Acquire:</u> Once GPU 1 reads 7 from that release, its subsequent read of `data` sees the value GPU 0 wrote.
* <u>Multiple writers:</u> For a real tile, the signaling thread must first wait for all the writers to finish. For example, if a warp issues an asynchronous TMA store, issuing the store alone doesn't make the tile ready.

**Reusing a flag:** If we used 1 for every iteration, GPU 1 might still see the 1 from the previous iteration. We can use the iteration number, or *epoch*, instead. For now, assume GPU 0 waits for GPU 1 to finish reading before writing the next tile. Otherwise, it could even overwrite 7 with 8 before GPU 1 sees 7.

## Many-to-Many Signaling

**One producer can have many consumers.** Take three GPUs, each with a producer warp and a consumer warp. Consumer `C₀` needs data from producers `P₁` and `P₂`. Similarly, `C₁` needs `P₀` and `P₂`, and `C₂` needs `P₀` and `P₁`. Let's follow `P₀`.

* <u>Consumer-side counters:</u> Once `P₀` finishes, it atomically increments a counter on GPU 1 and another on GPU 2. Each consumer polls its own counter until it reaches 2. What if 128 consumer warps each have their own counter? `P₀` now needs 128 remote atomic adds.
* <u>Producer-side flags:</u> `P₀` sets one flag on GPU 0. However, `C₁` and `C₂` now have to poll GPU 0 over NVLink. The longer `P₀` takes, the more NVLink bandwidth we waste polling it.

<figure>
<a href="/distml/04-kernel-fusion/images/18-fanout.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/18-fanout.png" width="3840" height="1150" loading="lazy" decoding="async" alt="On the left P₀ increments two remote counters. On the right C₁ and C₂ repeatedly read the flag on GPU 0." />
</a>

<figcaption>

Remote atomic adds and remote polling, adapted from UCCL-Fuse [^fuse].

</figcaption>
</figure>

**How expensive are these atomic adds?** On H200, we measured about 1.5 μs for a remote atomic add in UCCL-Fuse [^fuse]. With 32 lanes updating 32 counters in parallel, 128 counters take four rounds, or about 6 μs. For comparison, computing a `128 × 256` output tile took about 25 μs in the same example.

## NVLS Offloading for Signaling

**Replicating the flags:** We would like `P₀` to issue just one store and both consumers to poll locally. The trick in UCCL-Fuse [^fuse] is to keep a replica of each producer's flag on every GPU. NVLink SHARP (NVLS) lets us update all the replicas with one instruction.

<figure>
<a href="/distml/04-kernel-fusion/images/18-multicast.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/18-multicast.png" width="3840" height="1320" loading="lazy" decoding="async" alt="NVSwitch replicates P₀'s store to the first flag on all three GPUs. P₁ and P₂ have separate flags." />
</a>

<figcaption>

With replicated flags [^fuse], C₁ and C₂ both poll locally.

</figcaption>
</figure>

* <u>Mapping:</u> We bind a region of memory on each GPU to the same CUDA multicast object [^mc]. A multicast address refers to the corresponding locations on all three GPUs. Each GPU can also access its own region through a local address.
* <u>Signaling:</u> `P₀` uses `multimem.st` [^ptx] to store the new epoch in the first flag on all three GPUs. Only `P₀` writes this flag, so we don't need an atomic add. NVSwitch handles the fan-out.
* <u>Waiting:</u> In the figure, `C₁` sees 1 for `P₀` and 0 for `P₂`, so it still has to wait for `P₂`. Two lanes of `C₁` can poll these local flags in parallel. If ten more warps on GPU 1 need `P₀`'s data, all ten can reuse the same local flag.

**Offloading a barrier:** Suppose all three GPUs need to wait for one another. We only care how many have arrived. NVIDIA's multicast barrier [^mc] uses one counter per GPU, initially zero.

* Each GPU issues one `multimem.red` [^ptx] with the add operation to increment **every** replica by one.
* Each GPU polls its own counter until it reaches 3. A plain multicast store of 1 would leave every counter at 1, no matter how many GPUs arrived.

Note that we cannot let a fast GPU contribute to the next round while another GPU is still counting arrivals for this round. Otherwise, two arrivals from GPU 0 could hide a missing arrival from GPU 2. NVIDIA's example uses a second barrier between rounds.

**Memory ordering:** A multicast store and a local load can access the same physical memory through different virtual addresses. CUDA's barrier example [^mc] uses a release increment, a `fence.proxy.alias` between the multicast and unicast accesses, and an acquire load. The alias fence addresses the two mappings. We still need to order the data before the signal. In UCCL-Fuse [^fuse], we use release and acquire when the flag establishes this ordering. If a separate completion event already guarantees visibility, we can use relaxed accesses for the flag.

## Cross-Node Signaling

**An RDMA notification tells the receiver which data arrived.** Recall [Chapter 2](/distml/gpu-communication/rdma/). Posting a write on GPU 0 doesn't tell a kernel on the other node when it can use the data.

* <u>Separate notification:</u> On a path that guarantees the required ordering and GPU visibility, we can write the payload and then write an arrival flag. The receiver polls the flag.
* <u>AWS EFA:</u> Two independent writes can arrive out of order. UCCL-Fuse [^fuse] uses a write with immediate data. The receive completion carries a 32-bit value identifying the tile or batch, so we don't need a second write for the flag.

If a batch is striped across two NICs, the first completion only accounts for one slice. The receive warp has to account for both slices before signaling that the whole batch is ready. We can then use the local NVLS mechanism to notify the dependent warps on this node.

## Performance Evaluation

**The same optimization can have very different effects in two fused kernels.** In a two-node experiment [^fuse] on 16 H200 GPUs, we compared replicated flags with consumer-side atomic counters and retuned the resource allocation for each variant.

* <u>Dispatch + GroupGEMM:</u> The speedup was negligible. We signal at token granularity, and most of the waiting overlaps with GEMM.
* <u>GroupGEMM + Combine:</u> Replicated flags gave us a 1.25–1.28× speedup. Here, each GEMM tile produces a slice of 256 elements for each of 128 tokens. Signaling these slices separately can cost millions of remote atomic adds.

## Remark

A readiness flag tells GPU 1 when it can read the tile. How does GPU 0 know when GPU 1 has finished reading it? In [Chapter 19](/distml/kernel-fusion/buffer-management/), we'll see how to reuse the same memory without making GPU 0 wait after every tile.

## References

[^fuse]: Xingyu Xiang et al., *UCCL-Fuse: Multi-GPU Fused Kernels for LLM Inference over RDMA*, preprint.
[^model]: NVIDIA, [CUDA C++ Memory Model](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html), §§5.7.3–5.7.5.
[^mc]: NVIDIA, [CUDA Programming Guide, Virtual Memory Management](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/04-special-topics/virtual-memory-management.html), multicast mappings and the `all_reduce_norm_barrier_kernel` example.
[^ptx]: NVIDIA, [Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-multimem-ld-reduce-multimem-st-multimem-red), “`multimem.ld_reduce`, `multimem.st`, `multimem.red`.”
