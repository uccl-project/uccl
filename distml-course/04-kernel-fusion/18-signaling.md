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

Consider AllGather + GEMM as an example of [tile-level overlapping](/distml/kernel-fusion/tile-level-overlapping/). Suppose GPU 1 already has its weight shard, but the first 128 rows of the input are on GPU 0. When GPU 0 sends the first tile over NVLink, how does GPU 1 know it can start computing on that tile?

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

**Ordering the two writes:** Suppose GPU 1 sees the new flag but still reads part of the old tile. The GEMM can now silently give us a wrong result! Writing the tile before the flag in our CUDA code doesn't guarantee that another GPU observes the two writes in that order.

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

* <u>Release:</u> GPU 0 publishes 7 after writing the value.
* <u>Acquire:</u> Once GPU 1 reads 7 from that release, its subsequent read of `data` sees the value GPU 0 wrote.
* <u>Multiple writers:</u> For a real tile, the signaling thread must first wait for all the writers to finish. For example, if a warp issues an asynchronous TMA store, the signaling thread must wait for the store to complete.

**Atomic scopes:** Release and acquire order the tile write before the tile read. The scope [^model] of each atomic operation must include the thread on the other end. Even though GPU 1 polls `ready` locally, GPU 0 writes it. Both the store and the load therefore need system scope.

We can read `cuda::thread_scope_system` as “the scope of participating threads is the entire system.” In `cuda::thread_scope_*`, the suffix tells us which scope we use. For example, `_thread` means a single thread, and `_system` includes threads on the CPU and across GPUs.

| **Scope** | **CUDA C++ identifier** | **PTX** [^scopes] | **Which threads does it cover?** |
| --- | --- | --- | --- |
| Thread | `cuda::thread_scope_thread` | — | Only the calling thread. It cannot signal another thread. |
| Block | `cuda::thread_scope_block` | `.cta` | Threads in the same thread block (CTA), including different warps. |
| Cluster | `__NV_THREAD_SCOPE_CLUSTER` [^builtins] | `.cluster` | Threads in CTAs belonging to the same thread block cluster. |
| Device | `cuda::thread_scope_device` | `.gpu` | Threads on the same GPU in the same memory synchronization domain [^domains]. |
| System | `cuda::thread_scope_system` | `.sys` | Threads across GPUs and the CPU, provided the memory supports system-wide atomic access. |

**Reusing a flag and a buffer:** If we use 1 for every iteration, GPU 1 might mistake the 1 from the previous iteration for a new signal. We can use the iteration number, or *epoch*, instead. To reuse the same buffer, we also need a signal in the reverse direction.

* <u>Ready:</u> GPU 0 writes tile 7 and sets `ready = 7` on GPU 1. Once GPU 1 sees 7, it can start reading the tile.
* <u>Free:</u> Once all threads on GPU 1 that need tile 7 have finished reading it, GPU 1 sets `free = 7` on GPU 0. GPU 0 waits until it sees 7 before overwriting the buffer with tile 8.

## Many-to-Many Signaling

**Fan-in and fan-out:** Both are pretty common in real-world fused kernels with tile-level overlapping. Take three GPUs, each with a producer warp and a consumer warp. Each consumer needs data from the producers on the other two GPUs. Let's follow consumer `C₁` on GPU 1 and producer `P₀` on GPU 0.

* <u>Fan-in (many to one):</u> Consumer `C₁` needs data from both `P₀` and `P₂`. Even if `P₀` finishes first, `C₁` still has to wait for `P₂`.
* <u>Fan-out (one to many):</u> Both `C₁` and `C₂` need data from producer `P₀`. Once `P₀` finishes, it needs to notify both consumers.

**Two strawman designs:** We can keep track of readiness on either the consumer side or the producer side.

* <u>Consumer-side counters:</u> `C₁` starts with a counter of 0. As `P₀` and `P₂` finish, each atomically increments the counter once. `C₁` polls locally until the counter reaches 2. But `P₀` also has to increment `C₂`'s counter. With a fan-out of 128 consumers, `P₀` needs 128 remote atomic adds.
* <u>Producer-side flags:</u> `P₀` sets a single flag on GPU 0, regardless of its fan-out. Now `C₁` has to poll two remote flags over NVLink, one on GPU 0 and one on GPU 2. The larger the fan-in, the more remote flags each consumer has to poll.

<figure>
<a href="/distml/04-kernel-fusion/images/18-fanout.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/18-fanout.png" width="3840" height="1150" loading="lazy" decoding="async" alt="P₀ increments the counters of C₁ and C₂, and P₂ increments C₁'s counter. With producer flags, the consumers poll in the opposite direction." />
</a>

<figcaption>

Only C₁'s fan-in and P₀'s fan-out are shown. Adapted from UCCL-Fuse [^fuse].

</figcaption>
</figure>

**How expensive are these atomic adds?** On an H200 GPU, we measured about 1.5 μs for a remote atomic add in UCCL-Fuse [^fuse]. A warp can update 32 counters in parallel, one per lane. Updating 128 counters takes four rounds, or about 6 μs. For comparison, computing a `128 × 256` output tile took about 25 μs in the same example. So the signaling overhead is not negligible.

## NVLS Offloading for Signaling

**Replicating the flags:** We would like `P₀` to issue just one store and both consumers to poll locally. The trick in UCCL-Fuse [^fuse] is to keep a replica of each producer's flag on every GPU. NVLink SHARP (NVLS) lets each producer update all replicas of its own flag with one instruction.

<figure>
<a href="/distml/04-kernel-fusion/images/18-multicast.png" aria-label="Open the diagram at full resolution">
  <img class="course-diagram" src="/distml/04-kernel-fusion/images/18-multicast.png" width="3840" height="1320" loading="lazy" decoding="async" alt="NVSwitch replicates P₀'s store to the first flag on all three GPUs. P₁ and P₂ have separate flags." />
</a>

<figcaption>

With replicated flags [^fuse], C₁ and C₂ both poll locally.

</figcaption>
</figure>

* <u>Mapping:</u> We bind a region of memory on each GPU to the same CUDA multicast object [^mc]. A multicast address refers to the corresponding locations on all three GPUs. Each GPU can also access its own region through a local address.
* <u>Fan-out:</u> `P₀` uses `multimem.st` [^ptx] to store the new epoch in the first flag on all three GPUs. Only `P₀` writes this flag, so we don't need an atomic add. NVSwitch replicates the store.
* <u>Fan-in:</u> Two lanes of `C₁` can poll the local flags for `P₀` and `P₂` in parallel. In the figure, `C₁` sees 1 for `P₀` and 0 for `P₂`, so it still has to wait for `P₂`.

**Offloading a barrier:** Suppose all three GPUs must reach a barrier before any of them can proceed. We can use NVLink multicast to offload this barrier, as in NVIDIA's example [^mc]. We start with one counter per GPU, initialized to 0.

* <u>Signal arrival:</u> Each GPU issues one `multimem.red` [^ptx] to atomically add 1 to all three counters, including its own.
* <u>Wait locally:</u> Each GPU polls its own counter until it reaches 3, one increment from each GPU. It can then proceed.

**Memory ordering:** GPU 0 increments all three counters through the multicast address `counter_mc`, then polls its own counter through the unicast address `counter_uc`. Both addresses map to the same physical counter on GPU 0, but CUDA's memory model [^proxies] treats accesses through these two virtual aliases as distinct memory access paths. Without `fence.proxy.alias`, even the thread that incremented the counter through `counter_mc` isn't guaranteed to see its own increment when it reads through `counter_uc`.

```cpp
// Pseudocode for one thread on each GPU, using system scope.
multimem.red.release.add(counter_mc, 1);  // Increment all three counters.
fence.proxy.alias;                        // Order accesses across aliases.
while (load_acquire(counter_uc) < 3) {}   // Poll the local counter.
```

The release increment and acquire load ensure that once GPU 0 sees 3, it can also see the data each GPU wrote before signaling. In UCCL-Fuse [^fuse], we likewise use a release store and an acquire load when a producer's flag signals that its data is ready. If a separate completion event already guarantees visibility, we can use relaxed accesses for the flag.

## Cross-Node Signaling

**An RDMA notification tells the receiver which data arrived.** Now suppose GPUs 0 and 1 are on different nodes. Mainstream RDMA NICs such as NVIDIA ConnectX [^connectx] and Broadcom BCM957608 [^broadcom] typically support direct writes to GPU memory. As we saw in [Chapter 2](/distml/gpu-communication/rdma/#ordering-and-completion), posting an RDMA write from GPU 0 doesn't tell a kernel on GPU 1 when it can use the data.

**Separate notification:** Suppose we write tile 7 into GPU 1's memory and then update `ready` from 6 to 7 on the same RC QP. For GPU 1 to use this flag, we need two guarantees.

* <u>Write ordering:</u> If we use a second RDMA write to set `ready = 7`, PCIe relaxed ordering [^ordering] can let the flag arrive before the last bytes of the tile. If we use an RDMA `fetch-add` to increment `ready`, the receiving NIC orders the atomic after the tile write even with `IBV_ACCESS_RELAXED_ORDERING` enabled.
* <u>GPU visibility:</u> Once a running kernel [^visibility] on GPU 1 sees `ready == 7`, it must be able to read all of tile 7 without seeing any stale values from tile 6. On platforms that require an explicit flush [^flush], the receiver must complete the flush before letting the kernel use the tile.

**AWS EFA:** Two independent writes can arrive out of order. UCCL-Fuse [^fuse] uses a write with immediate data. The receive completion carries a 32-bit value identifying the tile or batch, so we don't need a second write for the flag.

If we split a batch into two slices and send one through each NIC, the first completion covers only one slice. The receive warp must wait for both completions before signaling that the whole batch is ready. We can then use NVLS to notify the dependent warps on the receiving node.

## Performance Evaluation

**The same optimization can have very different effects in two fused kernels.** In a two-node experiment [^fuse] on 16 H200 GPUs, we compared replicated flags with consumer-side atomic counters and retuned the resource allocation for each variant.

* <u>Dispatch + GroupGEMM:</u> The speedup was negligible. We signal at token granularity, and most of the waiting overlaps with GEMM.
* <u>GroupGEMM + Combine:</u> Replicated flags gave us a 1.25–1.28× speedup. Here, each GEMM tile produces a slice of 256 elements for each of 128 tokens. Signaling these slices separately can cost millions of remote atomic adds.

## Remark

Low-overhead signaling is key to efficient tile-level overlapping. I expect GPU vendors to put even more emphasis on signaling in their future hardware designs.

However, with one buffer, GPU 0 has to wait for GPU 1 to finish reading tile 7 before it can send tile 8. In [Chapter 19](/distml/kernel-fusion/buffer-management/), we'll see how a second buffer lets us overlap the two operations.

## References

[^fuse]: Xingyu Xiang et al., *UCCL-Fuse: Multi-GPU Fused Kernels for LLM Inference over RDMA*, preprint.
[^model]: NVIDIA, [CUDA C++ Memory Model](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html), thread scopes, atomicity, and synchronization.
[^scopes]: NVIDIA, [Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#scope), §8.5, “Scope.”
[^builtins]: NVIDIA, [CUDA C++ Language Extensions](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/05-appendices/cpp-language-extensions.html), “Built-in Atomic Functions.” CUDA's `__nv_atomic_*` compiler built-ins accept `__NV_THREAD_SCOPE_CLUSTER` on `sm_90` and later.
[^domains]: NVIDIA, [Memory Synchronization Domains](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/04-special-topics/memory-sync-domains.html), “Isolating Traffic with Domains.”
[^mc]: NVIDIA, [CUDA Programming Guide, Virtual Memory Management](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/04-special-topics/virtual-memory-management.html), multicast mappings and the `all_reduce_norm_barrier_kernel` example.
[^ptx]: NVIDIA, [Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-multimem), “`multimem.ld_reduce`, `multimem.st`, `multimem.red`.”
[^proxies]: NVIDIA, [Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#proxies), §8.6, “Proxies.”
[^connectx]: NVIDIA, [GPUDirect RDMA and GPUDirect Storage](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-rdma.html), “About GPUDirect RDMA.”
[^broadcom]: Broadcom, [BCM957608 Ethernet Networking Guide for NVIDIA H100 GPU Clusters](https://docs.broadcom.com/doc/957608-AN3XX#page=66), `ib_write_bw` with GPU memory.
[^ordering]: rdma-core, [`ibv_reg_mr`](https://github.com/linux-rdma/rdma-core/blob/master/libibverbs/man/ibv_reg_mr.3), “Ordering Semantics.” InfiniBand Trade Association, [InfiniBand Architecture, Vol. 1](https://www.afs.enea.it/asantoro/V1r1_2_1.Release_12062007.pdf#page=266), §9.4.5.2, rule 3.
[^visibility]: NVIDIA, [GPUDirect RDMA](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html#synchronization-and-memory-ordering), “Synchronization and Memory Ordering.”
[^flush]: NVIDIA, [CUDA Runtime API, Device Management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html), `cudaDeviceFlushGPUDirectRDMAWrites` and `cudaDevAttrGPUDirectRDMAWritesOrdering`.
