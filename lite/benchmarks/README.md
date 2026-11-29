# Benchmarks and retained figure inputs

This directory contains benchmark and probe sources plus the fixtures used by offline checks. The [benchmark report](results.md) shows the archived measurements. Raw-run
archives, duplicate source trees, obsolete benchmark copies and superseded
figures are in the [immutable experiment archive](../docs/archived-experiments.md).

Historical results retain their recorded hardware, dtype, baseline, timing
scope, repetitions and variant-selection rules. They do not qualify the
current runtime. Negative results remain in the retained method notes and
linked archive. Future raw outputs should be written under `build/`.

## Active harnesses

| Directory | Purpose | Example build target |
| --- | --- | --- |
| `collectives/` | Standalone collective and native NCCL controls | `make nccl_4l4_mpi_baseline nccl_2x4l4_baseline` |
| `cpu_router/` | Router comparisons, transport probes and worker calibration | `make router-worker-calibrate compact-collectives` |
| `fusion/` | Dense and MoE complete-operation comparisons | `make fusion` |
| `joint/` | Current peer/router harness and independent native reference | `make joint-bench joint-nccl-reference` |
| `probes/` | Topology, memory, compute and network resource measurements | `make topology calibrate-hardware calibrate-host` |

See [build instructions](../docs/build.md) for dependencies and correctness
commands. The host-memory triad source is now `probes/host_memory_triad.cc`;
`make host-memory-bw-triad` retains its existing executable target.

## Run a fresh PRO 6000 experiment

The figure archive below can be rendered without GPUs. To take **new** measurements
on an eight-GPU PRO 6000 testbed, supply the existing dependency environment
and an unused output directory under `build/`. Run from `lite/`, for example:

```sh
export UCCL_LITE_RUNTIME_ENV=/path/to/experiment/runtime_env.sh
bash scripts/run_pro6000_large_experiment.sh build/pro6000-ar-new
bash scripts/run_pro6000_ag_rs_experiment.sh build/pro6000-ag-rs-new
```

The wrappers also accept the environment file as the second argument. Its parent
is the AllReduce experiment root containing the original dependency layout
(`deps/` and `env/`); pass that directory as `--experiment` when calling
`run_pro6000_allreduce.py` or `profile_pro6000_allreduce.py` directly. AG/RS
needs its benchmark and reference binaries built first (`make pro6000-ag-rs
pro6000-ag-rs-reference` with the matching toolchain). See the
[measurement protocol](https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/benchmarks/data/pro6000_ag_rs_cpp_20261116/README.md) for what
the checks cover.

The runners take a nonblocking file lock before measuring. They default to
`~/uccl-eval.lock`; on a shared testbed, point **every** launcher at the same
writable lock path via `UCCL_LITE_EVAL_LOCK`. Direct Python invocations also
accept `--lock`. To replay the old binaries and exact source hashes, use the
[archived checkout](../docs/archived-experiments.md).

## Retained datasets

Seven inputs stay in Git so tests work without downloading benchmark history:
the CPU-router CSV, two frozen PRO 6000 policies, a four-L4 source identity and
three two-node reference curves. The [manifest](retained-inputs.json) identifies
each consumer and records both the fixture hashes and the archive SHA-256.

## Regenerate the benchmark figures

Download the [v1 evidence bundle](https://github.com/zhongjiechen/uccl-zhongjie-dev/releases/tag/lite-benchmarks-v1) to reproduce the historical
results. It includes all 90 original measurement/provenance files, the 34
published SVGs, the renderer sources, pinned Python dependencies and per-file
checksums. From `lite/` on Linux, using Python 3.11:

```sh
mkdir -p build
(cd build && curl -fsSLO https://github.com/zhongjiechen/uccl-zhongjie-dev/releases/download/lite-benchmarks-v1/uccl-lite-benchmarks-v1.tar.gz &&
  echo "643aa5a2bc933099bdae90df8f464b3455d0c28fb977dc8734d0045af45e081f  uccl-lite-benchmarks-v1.tar.gz" | sha256sum --check - &&
  tar -xzf uccl-lite-benchmarks-v1.tar.gz)
python3 -m venv build/figure-env
build/figure-env/bin/python -m pip install -r build/uccl-lite-benchmarks-v1/requirements.txt
make benchmark-figures PYTHON="$PWD/build/figure-env/bin/python"
```

The Make target verifies the extracted files and runs the 13 original plotting
commands in a new directory under `build/`. Its final line gives the SVG output
path. Use `make nccl-dropin-figures` or `make nccl-local8-figures` with the same
`PYTHON` for just the NCCL plots and previews. Set `BENCHMARK_SNAPSHOT` to use
a bundle extracted elsewhere. The archive's `reproduce.sh` also works without a
source checkout. No GPU measurements are rerun.
