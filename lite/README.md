# UCCL Lite

UCCL Lite is a topology-driven GPU collective runtime and drop-in NCCL ABI
interposer for PCIe-attached GPU servers (and multi-node RDMA/TCP fabrics).
The explicit prepared runtime inspects live PCIe/NUMA topology, verifies exact
workload shapes, and admits executors only after paired comparison with native
NCCL. Dynamic serving uses `UCCL_LITE_DROPIN=1` to initialize peer resources
lazily and route supported requests without per-shape qualification.

## Key Components

- **Peer collectives** (`src/collectives/peer_staged.cu` + `peer_{primitives,ll,direct_sm,ring_sm,ring_ce}.cuh`):
  - **LL16** (`peer_ll.cuh`): low-latency 16-byte flagged packet all-to-all / hypercube for small FP32 collectives.
  - **Direct SM** (`peer_direct_sm.cuh`): SM-driven P2P all-to-all and power-of-2 hypercube for small/medium collectives on PCIe Gen4/Ada GPUs.
  - **Bidirectional SM Ring** (`peer_ring_sm.cuh`): dual-direction CW+CCW SM ring for medium messages (`4 KiB–8 MiB`).
  - **Pipelined CE Ring** (`peer_ring_ce.cuh`): MSCCL++ Copy-Engine ring with double-buffered ping-pong banks for large messages (`>= 8 MiB`).
  - **Sparse peer tree**: source-ordered forwarding over arbitrary connected P2P spanning trees.
- **Prepared runtime** (`src/runtime/`, `src/planner/`, `src/topology/`):
  - Passive PCIe/NUMA/NIC topology discovery and topology-aware ring/hypercube rank ordering (`peer_plan.cc`).
  - Evidence-based admission: every accelerated workload must pass output/guard verification and beat native NCCL by a clear non-overlapping margin.
- **Drop-in NCCL ABI interposer** (`integration/nccl_lite/prepared/`):
  - `libuccl_lite_nccl_prepared_abi.so` interposes standard `nccl*` calls via `LD_PRELOAD` with opt-in `UCCL_LITE_DROPIN=1` and fast shared-memory local agreement (`local_agreement.hpp`).
  - `libuccl_lite_nccl_prepared.so` provides an explicit C API (`prepared_api.h`) alongside native NCCL communicators.

## Historical Cross-Machine Summary

Start with the [simplified performance report](benchmarks/simplified-results.md)
for three focused figures covering collectives, real serving and BF16 workloads.

These measurements describe their recorded source configurations; they do not
validate later runtime changes or the removal of automatic preparation.
All results were verified with full element-wise output and guard checks across
AllReduce (in-place), AllGather, and ReduceScatter (see [benchmarks/results.md](benchmarks/results.md)
for full tables, protocols, and reproduction commands):

| Hardware | Topology | Scope | Mode | Geomean vs Native NCCL | Peak Bus BW |
| --- | --- | --- | --- | ---: | --- |
| 8x RTX PRO 6000 (`sm_120`, PCIe Gen5) | Full P2P (`PIX/NODE/SYS`) | 1 KiB–1 GiB FP32 (63 pts) | Drop-in `.so` (5-round) | **1.349x** vs frozen tuned / **3.034x** vs default | **52.38 / 52.32 / 52.25 GB/s** |
| 8x RTX PRO 6000 (`sm_120`, PCIe Gen5) | Full P2P (`PIX/NODE/SYS`) | 1 KiB–1 GiB FP32 (63 pts) | Core (`uccl_lite_bench`) | **3.145x** vs default (`63/63`) | **52.45 / 52.37 / 52.29 GB/s** |
| 4x NVIDIA L4 (`sm_89`, PCIe Gen4) | Dual-socket `NODE+SYS` P2P | 1 KiB–256 MiB FP32 (57 pts) | Core / Drop-in `.so` | **1.316x** (`57/57`) / **1.171x** (`49/57`) | **19.65 / 19.31 / 18.45 GB/s** |
| 4x NVIDIA L4 (`sm_89`, PCIe Gen4) | Single-socket `PHB` P2P | 1 KiB–256 MiB FP32 (57 pts) | Drop-in `.so` | **1.169x** (`41/57`; auto SHM fallback `>=1 MiB`) | Matches native SHM (`~4.8 GB/s`) |
| 8x NVIDIA L4 (`sm_89`, PCIe Gen4) | Dual-socket non-P2P | 1 KiB–256 MiB FP32 & 64K–64M BF16 | Drop-in `.so` | **1.016x** FP32 / **1.018x** BF16 (clean fallback) | Matches native NCCL (`0` errors) |

## Quick Start

```sh
cd lite
make -j12 CUDA_HOME=/usr/local/cuda CUDA_ARCH=sm_89 \
  MSCCLPP_HOME=/path/to/mscclpp NCCL_HOME=/path/to/nccl \
  cpu-checks all
```

Run the unified MPI benchmark (native NCCL, drop-in `.so`, or direct core):

```sh
# Native NCCL baseline
mpirun -np 4 ./build/uccl_lite_bench --mode nccl --dtype fp32 --min-bytes 1024 --max-bytes 268435456

# Direct PeerStagedCollectives
mpirun -np 4 ./build/uccl_lite_bench --mode core --dtype fp32 --min-bytes 1024 --max-bytes 268435456

# Dynamic drop-in LD_PRELOAD interposition
mpirun -np 4 env \
  LD_PRELOAD=$PWD/build/integration/libuccl_lite_nccl_prepared_abi.so \
  UCCL_LITE_REAL_NCCL=/path/to/libnccl.so.2 \
  UCCL_LITE_DROPIN=1 UCCL_LITE_DROPIN_CAPACITY=268435456 \
  ./build/uccl_lite_bench --mode nccl --dtype fp32 --min-bytes 1024 --max-bytes 268435456 --report
```

## Documentation

- [docs/build.md](docs/build.md) — build variables, targets, and test suites.
- [docs/architecture.md](docs/architecture.md) — directory layout and execution stack.
- [docs/prepared-nccl-abi.md](docs/prepared-nccl-abi.md) — dynamic drop-in, explicit preparation, and fallback semantics.
- [benchmarks/simplified-results.md](benchmarks/simplified-results.md) — selected performance figures and measurement notes.
- [benchmarks/results.md](benchmarks/results.md) — verified cross-machine benchmark results and reproduction steps.
