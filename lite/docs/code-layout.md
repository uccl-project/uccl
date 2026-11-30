# Code and build layout

`src/` contains the reusable runtime and its executors. Standalone programs
with `main()` live in `benchmarks/collectives/`; correctness clients live in
`tests/`. Moving a harness does not change its algorithm or qualify a new
hardware configuration.

| Location | Responsibility |
| --- | --- |
| `include/uccl_lite/` | Shared types, public runtime interfaces and reusable device headers |
| `src/topology/` | Participating-device discovery and resource measurements |
| `src/planner/` | Capability filtering, resource/dependency models and plan evidence |
| `src/runtime/` | Preparation, qualification, selected execution and lifetime |
| `src/collectives/` | Peer, staged, direct and packet library implementations |
| `src/multinode/` | Network hierarchy and transport implementation |
| `src/cpu_router/` | Optional independently linked CPU packet pipeline |
| `benchmarks/` | Standalone programs, experimental kernels and calibration harnesses |
| `integration/nccl_lite/` | Prepared/strict adapters, legacy proxy, tools and application hooks in separate subdirectories |
| `tests/` | Independent correctness, policy, ABI and lifetime checks |

The PCIe hierarchy and ring experiment headers are local to
`benchmarks/collectives/`, named `pcie_hierarchical_allreduce.cuh` and
`pcie_ring_ag_rs.cuh`. Their topology restrictions remain explicit in the
code. They are not public prepared-runtime backends selected by GPU model.
Use `make pcie-allreduce-bench pcie-ag-rs-bench`; existing `pro6000-*` targets
and executable names remain available to recorded runners.

## Makefile ownership

The top-level `Makefile` composes modules. `mk/toolchain.mk` holds external
paths and compiler flags; `mk/help.mk` describes entry points. Each core module
owns its build rules, while `benchmarks/module.mk`, `tests/module.mk` and
`integration/nccl_lite/module.mk` own harnesses, checks and adapters.
`integration/nccl_lite/strict/experiments.mk` contains the restricted legacy
builds, separately from the common runtime objects.

Run Make from `lite/` and keep artifacts in `build/`. Existing build target
names are preserved. Use a fresh output directory after relocation, for
example `make BUILD=build/fresh prepared-runtime nccl-prepared-abi`.
Rebuilt artifacts and moved launchers have fresh identities: regenerate
qualification profiles rather than changing old records to make them match.

The [NCCL integration guide](../integration/nccl_lite/README.md) lists the new
source and launcher locations. Frozen external baseline checkouts retain their
original paths and recorded hashes; local relocation does not rewrite their
measurement identity.
