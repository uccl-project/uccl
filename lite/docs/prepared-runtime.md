# Prepare and run a collective

Use [PreparedRuntime](../include/uccl_lite/runtime/prepared.hpp) when the application
can prepare its workloads before submitting them. Build with `make prepared-runtime`.
For a native communicator use the [C attachment API](nccl-prepared-api.md);
for ordinary NCCL calls use the [NCCL ABI](prepared-nccl-abi.md), which has
its own qualification and native handoff rules.

## Request and lifetime

Give each process one participating GPU. Distribute the bootstrap ID returned
by `PreparedRuntime::createUniqueId()` to all ranks; it is separate from the
native NCCL ID. Set the logical rank, CUDA device, rank count and per-rank
capacity. A [native baseline](native-fallback.md) needs a ready blocking
communicator from the named native library. The caller owns its lifetime.

```cpp
// context and nativeComm describe the same participants.
PreparationOptions options;
options.dtype = ScalarType::Float32;
options.fallback = integration::makeNativeNcclFallback(
    context, nativeComm, nativeLibrary, configurationIdentity, options.dtype);
PreparedRuntime runtime(context, options);
auto plan = runtime.prepare(request);  // collective; idle and outside groups/capture
runtime.enqueue(plan, input, output, stream);
runtime.synchronize();
```

All ranks must agree on operation, NCCL element count and the layout of **each**
rank: legal in-place or out-of-place placement and actual pointer alignment
(capped at 256 bytes). Use matching buffers at enqueue. A layout mismatch is an
error; one rank cannot switch to another transport on its own. Serialize host
calls on the runtime. Preparation owns probing, qualification and allocation;
enqueue uses the retained plan and chains completion across streams. After a
failed prepare, collectively revalidate before enqueuing again.

## Local selection

Discovery matches GPU UUIDs to logical ranks. A single host with incomplete or
different views of its participating GPUs keeps the caller baseline. With
consistent views, exact BF16 and FP32 requests can qualify these alternatives:

| Candidate | What must be true |
| --- | --- |
| Staged peer | All participating pairs have CUDA peer access. |
| [Peer tree](peer-tree-runtime.md) | Connected reciprocal access edges permit forwarding; all-pairs access is unnecessary. |
| BF16 host packet | Mapped host memory, NUMA placement and CPU capabilities admit the packet path. |
| [FP32 peer packet](peer-packet-mapping.md) | Four ranks in two physical NUMA pairs, full peer access, supported extent and alignment. |

FP16 retains the caller. With a caller baseline, each eligible candidate must
pass full-buffer and guard checks, improve the paired median by more than 3%,
and have a nonoverlapping faster sample range. Timing covers maximum-rank
enqueue through completion. Resource estimates can propose a candidate but
cannot qualify one. Without a caller baseline, the lower-level local selector
uses staged peer as its reference and requires its access graph.
For [multiple hosts](prepared-network-runtime.md) the eligible algorithms differ.

## Graphs and ordering

```cpp
auto graph = runtime.prepareGraph(request, input, output);
runtime.launchGraph(graph, stream);
runtime.synchronize();
runtime.releaseGraph(graph);
```

Prepare and release collectively while idle. Keep the bound allocations alive
until release or runtime destruction. Local graph replay has separate correctness
and timing checks; an eager winner does not qualify its graph. Distributed and
caller-only graphs use the caller's graph implementation and reject collectively
if it is unavailable. External capture and open native groups are outside the
core API; see the [ABI handoff contract](prepared-nccl-abi.md#native-ownership-and-completion)
if the application uses them.

## Check a decision

Inspect `placement()` for logical rank, host, GPU UUID and CUDA device. Inspect
`selection(plan)` or `graphSelection(graph)` for the chosen backend, candidate
eligibility, correctness and paired samples. First check the actual rank layout,
then the capability checks, then the measured gain. In the strict NCCL frontend,
the [profile workflow](../integration/nccl_lite/docs/RUNTIME.md#candidate-workflow)
also binds the launch environment and declared shapes. See [validation](validation.md)
for build and execution checks.
