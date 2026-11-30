# NCCL integration

The primary interface is the topology-driven prepared runtime. Build from
`lite/` with `make nccl-prepared-api nccl-prepared-abi nccl-runtime`.

| Directory | Responsibility |
| --- | --- |
| `prepared/` | C attachment API, NCCL ABI dispatch, native fallback and opt-in automatic preparation |
| `strict/` | Native-free NCCL frontend, export policy and restricted experiment builds |
| `legacy/` | Earlier compatibility proxy and fusion entry points |
| `tools/` | Profile creation, capability inspection, launch validation and calibration |
| `sglang/` | Application launchers and SGLang hooks |
| `benchmarks/` | Application-specific measurement clients and result processing |
| `tests/` | Compatibility/fusion correctness clients |
| `docs/` | Interface contracts, profile workflows and legacy experiment instructions |

See the [prepared C API](../../docs/nccl-prepared-api.md),
[prepared NCCL ABI](../../docs/prepared-nccl-abi.md) and
[strict runtime workflow](docs/RUNTIME.md). For example:

```sh
python3 -B integration/nccl_lite/tools/runtime_profile.py catalog \
  --library build/nccl_runtime/libuccl_lite_nccl_runtime.so
```

The root-level public headers forward to `prepared/` or `legacy/`, preserving
existing downstream include paths.

This directory's own `Makefile` builds the retained legacy proxy. Its target
names and `build/` artifacts are unchanged; application launchers now live
under `sglang/`. [Legacy integration instructions](docs/legacy-integration.md)
and [wheel packaging](docs/WHEEL.md) describe that separate experiment contract.
Neither legacy performance results nor a hardware-named benchmark admits a
backend into the prepared runtime.
