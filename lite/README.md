<p align="center">
  <img src="docs/assets/uccl-lite-logo.png" alt="UCCL Lite" width="460">
</p>

<p align="center"><strong>Topology-aware GPU collectives for PCIe servers</strong></p>

<p align="center">
  <a href="#getting-started"><b>Getting Started</b></a> ·
  <a href="#architecture"><b>Architecture</b></a> ·
  <a href="#performance"><b>Performance</b></a> ·
  <a href="#documentation"><b>Documentation</b></a> ·
  <a href="#contributing"><b>Contributing</b></a>
</p>

## About

UCCL Lite is a GPU collective communication library for PCIe servers.
Applications can keep their NCCL calls while UCCL Lite chooses how to move
data between GPUs. The same collective can take different paths on two
servers with identical GPUs but different PCIe wiring.

### Design principles

- **Keep the NCCL interface.** The interposer exposes the NCCL ABI. Ranks
  agree on a common execution path so the application can use accelerated
  collectives and native NCCL on the same communicator.
- **Follow the PCIe hierarchy.** The [planner](src/planner/peer_plan.cc)
  groups nearby GPUs when ordering ring and hypercube transfers. This limits
  traffic across NUMA boundaries while preserving rank order in user buffers.
- **Optimize small messages for latency and large ones for bandwidth.**
  The [peer executor](src/collectives/peer_staged.cu) uses flagged 16-byte
  packets for short FP32 exchanges. GPU threads handle direct transfers and
  bidirectional rings. For large messages, copy engines move one chunk while
  the next is staged in a second buffer.
- **Use the links the machine provides.** When only some GPU pairs can talk
  directly, the [local runtime](src/runtime/prepared_local.cu) can evaluate a
  spanning tree over accessible links. For BF16 it can also evaluate a path
  through mapped host memory on eligible AVX2 systems.

### Supported collectives

The GPU peer path supports FP32 and BF16. The benchmark and dynamic drop-in
size limits use the complete tensor size on each rank.

| Collective | Reduction | Bytes counted per rank |
| --- | --- | --- |
| AllReduce | Sum | Input tensor |
| AllGather | — | Full gathered output |
| ReduceScatter | Sum | Full input before scattering |

### Testbeds

| GPUs | CUDA target | PCIe topology | GPU peer access |
| --- | --- | --- | --- |
| 8 × RTX PRO 6000 | `sm_120` | Gen5, PCIe switches and NUMA nodes | Full |
| 4 × L4 | `sm_89` | Gen4, dual socket (NODE/SYS) | Full |
| 4 × L4 | `sm_89` | Gen4, single socket (PHB) | Full |
| 8 × L4 | `sm_89` | Gen4, dual socket | No full mesh |

## Architecture

UCCL Lite offers two ways to select an executor. The difference is when
the runtime decides whether to use native NCCL.

| | Dynamic drop-in | Explicit preparation |
| --- | --- | --- |
| Best fit | Serving with changing batch sizes | Repeated calls with known shapes and layouts |
| Entry point | Set `UCCL_LITE_DROPIN=1` with the interposer loaded | Call `ucclLiteNcclPrepare()` on an idle, blocking communicator |
| Selection | Ranks check eligibility on each call and initialize peer resources on first use | Ranks verify outputs and time each candidate against NCCL before execution |
| Available paths | Single-node GPU peer transfers or native NCCL | Local peer, peer tree, host memory, multi-node RDMA/TCP or native NCCL |

Dynamic acceleration requires one rank per process, a blocking communicator,
shared memory and full peer access on one node. It skips per-shape timing.
Explicit preparation uses [paired timing trials](src/runtime/qualification.cuh)
and admits a verified candidate only when its slowest sample beats NCCL's
fastest. The [L4 measurements](#how-topology-affected-l4-results) illustrate
why this matters even on a machine with full peer access.

## Performance

The following experiments used **recorded revisions** of UCCL Lite. The
collective sweeps used a preparation workflow that has since been removed.
The [quick start](#getting-started) exercises today's dynamic routing policy.
See the [measurement methods](benchmarks/simplified-results-details.md#measurement-methods)
for software versions, timing and source revisions.

### End-to-end vLLM serving on 8 × RTX PRO 6000

With GLM-5.3-NVFP4 on vLLM 0.34.0 (TP=8, BF16 collectives), output throughput
reached **1.21×** that of native NCCL 2.30.7 across six workloads by geometric
mean. The corresponding speedups were **1.24×** for time per output token
and **1.16×** for time to first token.

![Native NCCL and UCCL Lite output throughput and time per output token across six GLM workloads](docs/assets/pro6000-serving.svg)

At batch size 4 with 1,509 input and 128 output tokens, throughput rose
from **81.1 to 99.5 tokens/s** and time per output token fell from
**28.17 to 21.62 ms**.

[Batch sizes, sequence lengths and latency charts](benchmarks/simplified-results-details.md#serving-latency)

### BF16 serving and training on 8 × RTX PRO 6000

Seven benchmarks modeled Llama-70B serving and ZeRO-3 training. Forward passes
and training steps ran **1.24–1.65×** faster than with native NCCL 2.28.9.
These synthetic workloads are separate from the GLM checkpoint run above.

![BF16 latency in milliseconds for native NCCL and UCCL Lite, with speedup above each pair of bars](docs/assets/pro6000-bf16.svg)

[Per-workload timings in milliseconds](benchmarks/simplified-results-details.md#bf16-workload-latency)

### FP32 collectives on 8 × RTX PRO 6000

UCCL Lite achieved **3.03×** geometric-mean speedup over default NCCL 2.28.9
and **1.38×** over tuned NCCL measured in the same experiment. It won 63 of 63
comparisons against default NCCL and 62 of 63 against tuned NCCL. Tuned NCCL
was 0.7% faster on the 8 MiB AllReduce.

![Median latency for 1 KiB to 1 MiB and bus bandwidth for 1 MiB to 1 GiB across AllReduce, AllGather and ReduceScatter](docs/assets/pro6000-collectives.svg)

At 1 KiB all three collectives completed in about **7 µs**. At large sizes
each reached **over 52 GB/s** of bus bandwidth. Each point shows the median
of five rounds, including dispatch and fallback but excluding preparation.
The two rows share the 1 MiB measurement.

[Round ranges](benchmarks/simplified-results-details.md#collective-curves)
· [Speedup by operation](docs/assets/simplified-collectives.png)
· [Raw CSV](benchmarks/data/pro6000_prepared_abi_20261130.csv)
· [Plot script](benchmarks/plot_readme.py)

### How topology affected L4 results

The FP32 sweep covered 57 operation and size combinations from 1 KiB to
256 MiB per system. Speedups are geometric means against default NCCL 2.28.9.

| PCIe topology | Speedup | Routing observed in the recorded run |
| --- | ---: | --- |
| 4 × L4, dual socket, full peer access | 1.212× | 45 of 57 requests qualified for acceleration |
| 4 × L4, single socket, shared host bridge | 1.169× | Native NCCL handled messages of 1 MiB and larger |
| 8 × L4, incomplete peer access | 1.016× | All requests used native NCCL |

On the single-socket system, the standalone peer executor achieved only
[0.506× native performance](benchmarks/simplified-results-details.md#l4-topology-results).
This is where retaining NCCL for larger messages helped.

## Getting Started

### Requirements

Use a Linux host with NVIDIA GPUs, a CUDA toolkit targeting your GPU, a C++17
compiler, GNU Make, Open MPI (`mpicxx` and `mpirun`), MSCCL++ and native NCCL.
See the [build guide](docs/build.md) for library layouts and optional patches.

### Build

From the repository root, adjust the dependency paths and CUDA target.
Keep the same shell for the examples below.

```sh
cd lite
export CUDA_HOME=/usr/local/cuda
export CUDA_ARCH=sm_89  # Use sm_120 for RTX PRO 6000
export MSCCLPP_HOME="$HOME/third_party/mscclpp"
export MSCCLPP_BUILD="$MSCCLPP_HOME/build"
export NCCL_HOME="$HOME/third_party/nccl/build"

make -j12 all
export LITE_ABI="$PWD/build/integration/libuccl_lite_nccl_prepared_abi.so"
export UCCL_LITE_REAL_NCCL="$NCCL_HOME/lib/libnccl.so.2"
```

### Compare native NCCL and dynamic drop-in

Run on one host with four visible GPUs. Start with a clean shell free of
preloaded NCCL wrappers and cluster-specific NCCL settings. Both runs use
the same NCCL calls and sweep all three collectives from 1 KiB to 128 MiB.

```sh
# Native NCCL
mpirun -np 4 ./build/uccl_lite_bench --mode nccl --dtype fp32 \
  --min-bytes 1024 --max-bytes 134217728

# Load the interposer in each rank process
mpirun -np 4 env LD_PRELOAD="$LITE_ABI" UCCL_LITE_DROPIN=1 \
  ./build/uccl_lite_bench --mode nccl --dtype fp32 \
  --min-bytes 1024 --max-bytes 134217728 --report
```

Check the rank-zero `REPORT` JSON for `accelerated_calls` and `native_calls`.
The default eligibility window is 4 KiB to 128 MiB, so the first two sizes
use native NCCL. Loading the library alone leaves NCCL in control.
Use `--dtype bf16` for BF16 or `--mode core` without the interposer to
benchmark the single-node peer executor directly.

### Use with vLLM

For an eight-GPU deployment with vLLM installed, point its NCCL loader at the
interposer and replace the model path below.

```sh
VLLM_NCCL_SO_PATH="$LITE_ABI" UCCL_LITE_DROPIN=1 \
  vllm serve /path/to/model --tensor-parallel-size 8
```

CUDA Graph capture can accelerate previously initialized FP32 peer calls up
to 8 MiB. BF16 capture or capture before peer initialization hands subsequent
calls on that communicator to native NCCL. Review the
[capture and fallback rules](docs/prepared-nccl-abi.md) when interpreting
serving results.

## Documentation

- [Build and tests](docs/build.md) covers dependency paths and correctness checks.
- [Architecture](docs/architecture.md) describes topology discovery, planning and transport backends.
- [NCCL integration](docs/prepared-nccl-abi.md) documents environment variables, explicit preparation and fallback.
- [Explicit ABI example](tests/nccl_mscclpp/prepared_abi.cu) shows how to qualify requests on an existing communicator.
- [Full benchmark report](benchmarks/results.md) records hardware, verification protocols and historical commands.

## Contributing

Follow the [contributor guide](AGENTS.md) for code layout and formatting.
From `lite/`, run `make cpu-checks` to execute the CPU tests. Run
`make gpu-checks` to build the GPU test binaries, then launch the relevant
[MPI checks](docs/build.md#running-checks) on your hardware.

## Acknowledgments

UCCL Lite builds on CUDA, NCCL and MSCCL++. See the
[third-party notices](NOTICE.md) and the repository's [Apache 2.0 license](../LICENSE).
