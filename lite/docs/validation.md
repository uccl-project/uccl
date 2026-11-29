# Validation scope

The current runtime and its limits are described in
[topology-runtime-status.md](topology-runtime-status.md). Build and launch
commands are in [build.md](build.md).

## Run the checks

From `lite/`, run the [three CPU planner checks](../README.md#quick-start)
and the Python evidence tests:

```sh
python3 -B -m unittest discover -s tests -p 'test_*.py'
```

On an idle four-GPU host with the CUDA/MSCCL++/MPI toolchain and native NCCL
configured as in the [build guide](build.md), build and launch the prepared
runtime checker. Set `NATIVE_NCCL` to the absolute path of the real native
library on every host (not the Lite interposer).

```sh
make prepared-runtime prepared-runtime-check
mpirun --bind-to none -np 4 build/uccl_lite_prepared_runtime_check "$NATIVE_NCCL" automatic fp32
```

For distributed changes, also run with four GPUs on each of two hosts and
the [documented network setup](build.md#two-node-build). A build alone does
not exercise transport or verify device buffers.

## Recorded hardware coverage

The final topology-runtime implementation passed 14 runtime cases and 13 CPU
planner checkers on the recorded Xeon Silver 4410Y/L4 machines. Runtime coverage
includes four GPUs on one host, two-host 1+1/3+1/4+4 layouts, isolated CUDA
visibility, FP32/BF16, complete buffers and guards, aliases, scalar tails, direct
cache cold/warm reuse, C API reporting, ordinary NCCL ABI ownership and strict
execution without native NCCL. The four-rank BF16 Compute Sanitizer run reports
zero device errors; only handled MSCCL++ capability-probe API reports were
suppressed. These checks are correctness evidence, not a speedup claim.

The core's 2–32-rank capacity does not validate deployments larger than the two
physical hosts/eight GPUs tested. Distributed graphs retain the caller's graph
implementation; specialized executors keep explicit topology restrictions.
Hardware/software/configuration changes invalidate qualification evidence.

The source cleanup changes benchmark/documentation packaging and build entry
points, not collective algorithms or admission thresholds. Retained figures
use historical, scoped observations and do not qualify a subsequent source
change. [Archived experiments](archived-experiments.md) retain earlier numerical
checks, failed candidates, performance regressions and original run protocols.

For new router or collective changes, run the applicable policy/dispatcher,
eager/graph and four-GPU checks; network changes additionally require two
four-GPU hosts. Compilation alone must be reported as such.
