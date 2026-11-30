# UCCL Lite Contributor Guide

## Build & Verification

Run commands from `lite/`. Pass your machine's dependency paths:

```sh
make -j12 CUDA_HOME=/usr/local/cuda CUDA_ARCH=sm_89 \
  MSCCLPP_HOME=/path/to/mscclpp MSCCLPP_BUILD=/path/to/mscclpp-build \
  NCCL_HOME=/path/to/nccl cpu-checks all gpu-checks
```

- `make cpu-checks`: builds and runs all 18 CPU-only unit tests (planner, topology, local agreement, auto-manifest).
- `make all`: builds `libuccl_lite_prepared.{a,so}`, `libuccl_lite_nccl_prepared.so`, `libuccl_lite_nccl_prepared_abi.so`, and `build/uccl_lite_bench`.
- `make gpu-checks`: builds all MPI/CUDA correctness checks.

## Code Layout

- `include/uccl_lite/`: public C/C++ headers for topology, planner, bootstrap agreement, collectives, and prepared runtime.
- `src/collectives/`: peer-staged CUDA kernels (`peer_staged.cu`, `peer_{primitives,ll,direct_sm,ring_sm,ring_ce}.cuh`), host-packet collectives, and direct exchange.
- `src/planner/` & `src/topology/`: passive topology discovery, PCIe/NUMA ring/hypercube planning, and hardware/network calibration models.
- `src/runtime/`: `PreparedLocalRuntime`, `PreparedNetworkRuntime`, `PreparedRuntime`, and paired ABBA qualification (`qualification.cuh`).
- `src/multinode/`: multi-node hierarchical MSCCL++ collective backend.
- `integration/nccl_lite/prepared/`: explicit C API (`prepared_api.*`) and drop-in `LD_PRELOAD` NCCL ABI interposer (`prepared_abi.*`, `auto_init.*`, `auto_manifest.*`, `native_fallback.*`).
- `benchmarks/`: unified benchmark `bench_collectives.cu`, verified multi-machine report `results.md`, and PRO 6000 CSV data.
- `tests/`: planner, topology, collective, and prepared API/ABI test suites.

## Formatting & Conventions

- Format all C/C++/CUDA files with `clang-format 14.0.6` using the repo root `.clang-format`.
- Never commit `lite/build/` artifacts or temporary benchmark outputs.
- When running NCCL or ABI binaries on hosts with cluster env vars (e.g., `NCCL_NET=gIB`), clear stale `NCCL_*` variables so single-node P2P/SHM runs are clean.
