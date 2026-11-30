# UCCL Lite

<img src="docs/assets/uccl-lite-logo.png" alt="UCCL Lite logo" width="220">

UCCL Lite is an experimental CUDA collective communication library for PCIe GPU
nodes. It implements AllGather, SUM AllReduce and SUM ReduceScatter. During
preparation it discovers GPU peer access, PCIe/NUMA placement and network
paths, then checks correctness and times candidates for the exact request.
A prepared call reuses that decision.

See [code and build layout](docs/code-layout.md) for module ownership and entry points.

## Quick start

From the repository root, build and run the CPU planner checks first. These
require a C++17 compiler and Make; they do not need a GPU.

```sh
cd lite
make planner-check
./build/uccl_lite_planner_check
./build/uccl_lite_peer_plan_check
./build/uccl_lite_hardware_profile_check
```

For GPU execution, configure CUDA and the matching MSCCL++ headers and build
as described in the [build guide](docs/build.md#dependencies), then run
`make prepared-runtime prepared-runtime-check`. Choose an entry point:

| If your application uses… | Build | How it behaves |
| --- | --- | --- |
| A C++ communicator and a caller-supplied baseline | `make prepared-runtime` | [Prepare an exact request](docs/prepared-runtime.md), then enqueue on its plan. |
| A native NCCL communicator, via C or FFI | `make nccl-prepared-api` | [Attach and prepare explicitly](docs/nccl-prepared-api.md); the caller retains its communicator. |
| Ordinary NCCL host calls with native fallback | `make nccl-prepared-abi` | [Prepare collectively](docs/prepared-nccl-abi.md), or [opt in at initialization](docs/automatic-nccl-init.md) with a workload manifest. Unsupported calls hand the communicator back to native NCCL. |
| A strictly native-free NCCL experiment | `make nccl-runtime` | Use a [qualified workload and provider profile](integration/nccl_lite/docs/RUNTIME.md). Unsupported calls have no native fallback. |

### Single-node collectives

BF16 and FP32 requests can use peer copies, peer trees or staged transfers,
subject to the candidate's access and placement requirements. The optional
[CPU router](docs/cpu-router.md) can reduce or multicast packets in NUMA-local
host memory. FP16 uses the caller baseline in the prepared interface.
[Recorded single-node results](benchmarks/results.md#single-node-collectives)
include both wins and losses against native NCCL.

### Multi-node collectives

[Distributed preparation](docs/prepared-network-runtime.md) can qualify direct
exchange on different host layouts. The specialized hierarchy requires two
hosts with four GPUs each. Physical runtime validation covers at most two hosts
and eight L4s; the 32-rank storage bound is not a tested deployment size.
Distributed graphs use the caller's graph implementation.

See the [capability matrix](docs/topology-runtime-status.md) for admission
limits and the [validation guide](docs/validation.md) for correctness checks.
For performance and application experiments, see the
[benchmark report](benchmarks/results.md), [reproduction commands](benchmarks/README.md)
and [communication/GEMM and MoE fusion](docs/fusion.md).

[License](../LICENSE) · [Third-party notice](NOTICE.md)
