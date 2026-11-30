# Building UCCL Lite

All commands run from `lite/`. External dependencies (CUDA, MSCCL++, NCCL, Open MPI) are never vendored.

## Build Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `CUDA_HOME` | `/usr/local/cuda` | CUDA toolkit root (`nvcc`, headers, `lib64/libcudart.so`) |
| `CUDA_ARCH` | `sm_89` | Target GPU architecture (e.g. `sm_89` for L4/Ada, `sm_120` for RTX PRO 6000/Blackwell) |
| `MSCCLPP_HOME` | `$(HOME)/third_party/mscclpp` | MSCCL++ source/install root |
| `MSCCLPP_BUILD` | auto (`MSCCLPP_HOME` or `MSCCLPP_HOME/build`) | MSCCL++ build/install directory containing `lib/libmscclpp.so` |
| `MSCCLPP_IB_BUILD` | `$(MSCCLPP_BUILD)` | Optional separate IB-enabled MSCCL++ build directory |
| `NCCL_HOME` | `$(HOME)/third_party/nccl/build` | Native NCCL directory containing `include/nccl.h` and `lib/libnccl.so.2` |
| `MPICXX` | `mpicxx` | MPI C++ compiler wrapper (queried via `--showme:compile` / `--showme:link`) |

If your MSCCL++ build requires host-memory registration support, apply
`patches/mscclpp-host-memory-registration.patch` to MSCCL++ before building it.

## Targets

- `make all` (default): builds `prepared-runtime`, `nccl-prepared-api`, `nccl-prepared-abi`, and `bench`.
- `make prepared-runtime`: builds `build/runtime/libuccl_lite_prepared.{a,so}`.
- `make nccl-prepared-api`: builds `build/integration/libuccl_lite_nccl_prepared.so`.
- `make nccl-prepared-abi`: builds `build/integration/libuccl_lite_nccl_prepared_abi.so`.
- `make bench`: builds `build/uccl_lite_bench`.
- `make cpu-checks`: builds and executes all 18 CPU unit checks (no GPUs required).
- `make gpu-checks`: builds all MPI/CUDA correctness executables under `build/`.
- `make clean`: removes `build/`.

## Running Checks

```sh
# 18 CPU checks (planner, topology, local agreement, auto-manifest)
make -j12 cpu-checks

# Example GPU correctness checks (4 local GPUs)
mpirun -np 4 ./build/uccl_lite_peer_graph_check fp32 4 ring 262144
mpirun -np 4 ./build/uccl_lite_peer_tree_check fp32 path 262144
mpirun -np 4 ./build/uccl_lite_prepared_runtime_shared_check /path/to/libnccl.so.2 automatic fp32
```

On hosts whose login shell exports multi-node NCCL variables (such as `NCCL_NET=gIB`),
unset `NCCL_*` or launch with a clean `env -i` environment for single-node benchmarks.
