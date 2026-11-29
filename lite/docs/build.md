# Building and running UCCL Lite

Run all commands from `lite/`. The Makefile builds independent
benchmarks and writes only to `build/`; it does not install libraries or modify
the rest of UCCL. Use `make help` for the target list.

The [optional CPU-router module](cpu-router.md) has independent targets:
`make cpu-router` builds its static/shared libraries, `make local-collectives`
builds the project-owned two-NUMA BF16 fallback, `make adaptive-collectives`
builds the AR/AG/RS calibration example. `make router-checks` and
`make local-collectives-check` build their checks. These are not dependencies of the
existing single-node/fusion targets. The router and local fallback use CUDA
without NCCL; the calibration binary links NCCL for an optional external
comparison. Its default fallback is UCCL Lite local on eight supported GPUs.
`make eight-gpu-alltoall` builds the separate BF16 two-NUMA host/peer benchmark
and its grouped NCCL send/recv control.

## Dependencies

| Dependency | Used by | Tested configuration |
| --- | --- | --- |
| CUDA toolkit | All CUDA sources | CUDA 12.9, L4 / `sm_89` |
| MSCCL++ | Collectives and fusion | Commit `52f659d` for the IB experiments; see compatibility note below |
| NCCL | Fusion and peer reference baselines; optional adaptive-example control | 2.28.7 on four L4s; 2.28.9 on the eight-L4 control |
| cuBLAS | GEMM baselines and dense fusion | Toolkit library, including grouped GEMM API |
| CUTLASS | Grouped fusion kernels and optional CPU router | 4.5.0, using its 2.x grouped-GEMM interfaces |
| Open MPI + UCX | Two-node benchmarks | Open MPI 4.1.7rc1 on the measured host |
| Python + Matplotlib + NumPy | Figure regeneration only | No Python dependency for CUDA executables |

The single-node reference library was an earlier local MSCCL++ build; its exact
revision was not recorded. Do not interpret the IB revision as a fully pinned
single-node environment. Build and validate against the headers and library from
the same MSCCL++ checkout. Generated MSCCL++ headers are under its build tree.

The ordinary kernels compile as C++20. CUTLASS-heavy targets compile as C++17
because the measured CUDA 12.9 compiler had a frontend failure with C++20.

## Build targets

For topology-driven library use, the common entry points are:

| Target | Responsibility |
| --- | --- |
| `topology`, `calibrate-hardware`, `planner` | Discover resources, measure effective paths, build resource models |
| `peer-runtime` | Standalone peer collectives and prepared algorithm selection |
| `prepared-runtime`, `prepared-runtime-check` | Common caller-baseline API: discover participants and choose local/distributed/native-only preparation |
| `prepared-local-runtime` | Multiprocess BF16/FP32 selection, optional caller fallback, owned graph qualification |
| `prepared-network-runtime` | Distributed exact-request comparison against a caller-owned baseline; static/shared core without NCCL/MPI linkage |
| `nccl-runtime` | One strict NCCL frontend with capability-described providers |
| `native-nccl-fallback` | Optional adapter for a caller-owned native communicator |
| `nccl-prepared-api`, `nccl-prepared-api-check` | C extension attaching unified preparation to a native communicator; explicit handles and diagnostics |
| `nccl-prepared-abi`, `nccl-prepared-abi-check` | Standard host NCCL calls on explicitly prepared native communicators, whole-ABI qualification and native handoff |
| `automatic-network-check` | Two-host automatic GPU/NIC resource measurement, cache and caller-baseline validation |
| `network-cache-runtime-check` | Cross-process distributed plan reuse, checkpoints, drift and cache rejection |
| `peer-tree-check`, `peer-graph-check` | Source-ordered path/star forwarding, direct regressions and owned-graph correctness |
| `prepared-local-check`, `prepared-scalar-check`, `prepared-graph-check` | Build correctness clients; invoke them on the documented GPU layouts |
| `network-runtime-check` | Build the direct network-registry checker for two four-GPU hosts |
| `prepared-network-check` | Build caller-baseline distributed admission and fallback checks |

Peer packet and host packet control/device objects are owned by
`src/collectives/module.mk` and live in `build/collectives/`.
The main runtime does not consume `nccl_local/local_strict.o` or `nccl_local8/`
objects. The peer implementation uses the same configured MSCCL++ IB headers as
the common runtime's linked library.

The network algorithm similarly builds as
`build/multinode/network_hierarchy.o`, owned by `src/multinode/module.mk` with
parameters in `network_hierarchy_flags.mk`. Its current candidate retains the
declared two-host/four-ranks-per-host contract; the name is not an assertion of
arbitrary topology support. Live network discovery and measured-path preparation
choose NIC placement. Historical `UCCL_LITE_NCCL_POLICY` settings affect the
separate `nccl-mscclpp-strict` reproduction target; they do not configure the
common runtime's network object.

`nccl-local-strict` and `nccl-local8-strict` remain historical reproduction
targets with separate objects and policy flags. `UCCL_LITE_NCCL_LOCAL_POLICY`
and `LOCAL8_PACKET_BYTES` affect those targets, not common-runtime candidates.
The common host packet size is configured with `HOST_PACKET_BYTES`; a changed
value rebuilds both control and device objects. Peer candidate flags live next
to the algorithm in `src/collectives/peer_packet_flags.mk`. Compiling a retained
candidate never admits it: live capability checks and exact-request timing
remain required. Historical timing does not qualify rebuilt artifacts.

For current limitations and execution commands, see
[the migration record](https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/cea1faf6473fc76b5bd192db025f5291169d3b58/lite/docs/topology-runtime-refactor.md),
[prepared local selection](prepared-runtime.md#local-selection), and
[owned graphs](prepared-runtime.md#graphs-and-ordering). The standalone benchmark targets below retain
their recorded workload/topology names.

```bash
# Required paths can be supplied on every make invocation.
make -j2 single-node MSCCLPP_HOME=/path/to/mscclpp
make peer_ag_rs MSCCLPP_HOME=/path/to/mscclpp NCCL_HOME=/path/to/nccl/build
make peer-ag-rs-packet MSCCLPP_HOME=/path/to/mscclpp \
  NCCL_HOME=/path/to/nccl/build CUTLASS_HOME=/path/to/cutlass
make nccl_4l4_mpi_baseline NCCL_HOME=/path/to/nccl/build MPICXX=/path/to/mpicxx
make nccl_2x4l4_baseline NCCL_HOME=/path/to/nccl/build MPICXX=/path/to/mpicxx
make multinode_host_allgather NCCL_HOME=/path/to/nccl/build MPICXX=/path/to/mpicxx
make eight-gpu-alltoall NCCL_HOME=/path/to/nccl/build
make -j2 fusion MSCCLPP_HOME=/path/to/mscclpp \
  CUTLASS_HOME=/path/to/cutlass NCCL_HOME=/path/to/nccl/build
make -j2 probes CUTLASS_HOME=/path/to/cutlass
make hardware_profiler  # standalone CUDA topology and bandwidth probe
make headers MSCCLPP_HOME=/path/to/mscclpp CUTLASS_HOME=/path/to/cutlass
```

`make all` builds single-node and peer collectives, fusion, probes, and the reusable-header
compile check. Multi-node targets are separate. Individual target names are
`allreduce`, `alltoall`, `peer_ag_rs`, optional `peer-ag-rs-packet`, `nccl_4l4_mpi_baseline`,
`nccl_2x4l4_baseline`, `multinode_host_allgather`, `dense_fusion`, `fused_moe`, `fused_moe_layer`,
`fused_moe_layer_qwen`, `gemm_probe`, `mma_gemm_probe`, `mma_peak_probe`,
`moe_overlap_probe`, `cutlass_gemm_probe`, and `hardware_profiler`. Executables have an `uccl_lite_`
prefix, for example `build/uccl_lite_dense_fusion`.

`peer_ag_rs` uses the MSCCL++ LL16 packet header but links no MSCCL++ library.
`peer-ag-rs-packet` links the optional CPU-router library and adds the FP32
AllGather host-packet candidate; the ordinary `peer_ag_rs` target remains
independent of that library.
`--packet-router-per-source` makes its GPU consumer copy each source tile
immediately after that source publishes readiness; `--packet-router-gpu-progress`
retains the older all-sources-ready GPU control for paired ablations.

Override `CUDA_HOME`, `NVCC`, `CUDA_ARCH`, `MSCCLPP_BUILD`, and
`EXTRA_NVCC_FLAGS` as needed. Changing compiler flags or dependency paths does
not invalidate existing Make outputs automatically; use `make -B <target>`
when changing those settings. Start with `-j2`: CUTLASS template compilation
uses substantial host memory.

## Single-node correctness runs

Use an idle four-GPU host, verify NUMA order with `nvidia-smi topo -m`, and
ensure CUDA peer access is available. The native AllReduce and All-to-All
executables fork four ranks before CUDA initialization; **do not launch them
with mpirun or torchrun**. The `nccl_4l4_mpi_baseline` control instead
requires four MPI ranks.

```bash
./build/uccl_lite_allreduce -b 1024 -e 16777216 -w 2 -n 3
./build/uccl_lite_alltoall -b 1024 -e 1048576 -w 2 -n 3
./build/uccl_lite_peer_ag_rs -b 1008 -e 1008 -w 2 -n 10 -r 3

./build/uccl_lite_dense_fusion \
  --ag-m 128 --ag-n 1024 --ag-k 512 \
  --rs-m 128 --rs-n 512 --rs-k 1024 -w 2 -n 3

./build/uccl_lite_fused_moe -b 8 -e 8 -w 1 -n 1 -r 1 -S 0
./build/uccl_lite_fused_moe_layer -b 8 -e 8 -w 1 -n 1 -r 1 -S 0 -c 2
```

For collectives, `-b/-e` are bytes. For MoE, they are tokens per rank. Common
flags are `-w` warmups, `-n` iterations, and `-c` correctness checking. MoE's
`-r` is measurement rounds and `-S` is settling time in milliseconds. Use
`-c 2` for the full-layer independent reference check. Keep checking enabled
when porting; some harnesses print an error metric without returning failure,
so inspect `maxrelerr`, `badrow`, and `bad` in the output as well as exit codes.

On the current eight-L4 host, the out-of-place BF16 All-to-All benchmark checks
every output element on all ranks and accepts a non-power-of-two tail size:

```bash
./build/uccl_lite_alltoall_8l4 --begin 1048704 --end 1048704 \
  --warmup 1 --iterations 1 --repeats 3
```

## Two-node build

The tested layout has four L4 GPUs and two HCAs per node. The same executable
and shared-library paths must exist on both hosts.

Build MSCCL++ with IB and GDRCopy enabled for GDR paths. The tested adapter
requires `host-no-atomic` signaling and a loaded `gdrdrv`; RDMA-atomic signaling
returned remote-access errors on that host. Host-staged global-ring mode also
needs [the mapped-host fix](../patches/mscclpp-host-memory-registration.patch).
Review/apply it to the external dependency before rebuilding that library.

```bash
cmake -S /path/to/mscclpp -B /path/to/mscclpp/build-ib \
  -DMSCCLPP_USE_IB=ON -DMSCCLPP_USE_GDRCOPY=ON \
  -DGDRCOPY_ROOT_DIR=/path/to/gdrcopy/install \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build /path/to/mscclpp/build-ib -j2

make -j2 multinode MSCCLPP_HOME=/path/to/mscclpp \
  MSCCLPP_IB_BUILD=/path/to/mscclpp/build-ib MPICXX=/path/to/mpicxx
```

`host_allreduce` depends only on CUDA and MPI and can be built separately without
MSCCL++. The default `multinode_cpu_router` requires local MSCCL++ CUDA IPC but
does not register GPU memory with the NIC; its optional direct-receive mode does.

```bash
export HOSTS=node0:4,node1:4
export MPIRUN=/path/to/mpirun
export SOCKET_IFNAME=your_network_interface
export HCA_DEVICES=mlx5_0,mlx5_1

bash scripts/run_multinode.sh multinode_allreduce -b 1024 -e 67108864 -c 1
bash scripts/run_multinode.sh multinode_allreduce --op allgather \
  --ag-ring 1 --gpu-timing 1 -b 1024 -e 67108864 -c 1
bash scripts/run_multinode.sh multinode_allreduce --op reducescatter \
  --rs-ring 1 --rs-direct-ring 1 --rs-piece-bytes 8388608 -B 96 -T 512 \
  --gpu-timing 1 -b 1024 -e 67108864 -c 1
bash scripts/run_multinode.sh multinode_cpu_router -k 1048576 -c 1
bash scripts/run_multinode.sh host_allreduce -k 4194304 -c 1
```

The launcher uses eight MPI ranks and four ranks per node. It uses TCP/shared
memory for MPI bootstrap when MSCCL++ owns the IB data path, and UCX for the
host-router paths. Set `BUILD_DIR` if executables live outside the default
directory. On hosts with multiple IP addresses on one interface, use an
interface with one address for `SOCKET_IFNAME`; the recorded two-node AG/RS
comparison used `ibp55s0f0`. The same executable and MSCCL++ library must be
present on both hosts. See [multi-node design](multinode.md) for tuning,
matched NCCL commands and constraints.

## Reproduce a recorded run

Use the [benchmark guide](../benchmarks/README.md) for today's retained inputs
and renderers. The [dated sweep instructions](https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/cea1faf6473fc76b5bd192db025f5291169d3b58/lite/docs/build.md#november-10-refresh-commands)
use the archived checkout, toolchain and raw measurements. For the current
runtime, use the [validation guide](validation.md).
