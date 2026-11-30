# Testbed 5 (8x RTX PRO 6000): Prepared Core and Drop-In NCCL ABI Performance

This directory records the 8x NVIDIA RTX PRO 6000 Blackwell Server Edition
benchmarks for the peer-collective and prepared-ABI optimizations in
`peer_staged.cu`, `peer_ll.cuh`, `peer_ring_sm.cuh`, `peer_ring_ce.cuh`,
`prepared_local.cu`, `prepared_abi.cu`, and `local_agreement.hpp`.

## Measurement Protocol

- **Hardware**: 8 x NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120`, 96 GB
  GDDR7, PCIe Gen5 x16, full P2P across `PIX`/`NODE`/`SYS`), dual AMD EPYC 9B45
  (384 threads, 2 NUMA nodes), four virtual PLX 8796 switches pairing `{0,1}`
  and `{2,3}` on NUMA 0 with `{4,5}` and `{6,7}` on NUMA 1.
- **Dtype and layout**: FP32; AllReduce in-place `SUM`; AllGather and
  ReduceScatter out-of-place across 21 power-of-two sizes (`1 KiB-1 GiB`,
  `1 GiB` communicator capacity).
- **Timing scope**: 10 warmups, 20 continuously queued collective calls,
  maximum-rank host completion time divided by 20, 4 physical CPU cores per rank
  (`UCCL_LITE_PLACEMENT=local-four`), with full output and guard-canary checks.
  Explicit/automatic communicator preparation is excluded from timed loops;
  runtime CPU SHM agreement and any observed native fallback are included inside
  timed `.so` loops.
- **Baselines and variant selection**:
  - **UCCL Lite (`.so`)**: single `libuccl_lite_nccl_prepared_abi.so` interposer
    loaded via `LD_PRELOAD` with `UCCL_LITE_AUTO_INIT=1`; one communicator
    sweeps all 21 sizes per round over 5 independent rounds (`155` validation
    jobs + `28` diagnostic jobs).
  - **NCCL (tuned SM/CE)**: fresh 5-round measurements of the frozen historical
    per-size tuned NCCL 2.28.9 configurations (no best-of-validation selection).
  - **NCCL (default)**: fresh 5-round measurements of unconfigured NCCL 2.28.9.
  - **UCCL Lite (prepared core)**: direct `PreparedRuntime` sweep over 3
    independent rounds (`core_3round_summary.json`) scored against the frozen
    historical Tuned NCCL reference.

## Summary Results

| Evaluation | vs Frozen Tuned NCCL | vs Live Tuned NCCL | vs Live Default NCCL | Points > Frozen Tuned | 1 GiB AR / AG / RS (GB/s) |
| --- | ---: | ---: | ---: | ---: | --- |
| Prepared Core (3-round) | **1.3516x** | — | — | **61 / 63** | **52.26 / 52.27 / 52.26** |
| Drop-In `.so` (5-round) | **1.3486x** | **1.3780x** | **3.0340x** | **61 / 63** (62/63 live) | **52.38 / 52.32 / 52.25** |
| Live Tuned NCCL 2.28.9 | 0.9787x | 1.0000x | 2.2018x | — | 50.89 / 50.28 / 49.94 |
| Live Default NCCL 2.28.9 | 0.4445x | 0.4542x | 1.0000x | — | 21.05 / 24.32 / 18.09 |

- **Accelerated `.so` calls**: `12,246 / 12,285` (`99.68%`) across 5 rounds
  (`195/195` on 62 of 63 points; `156/195` at 32 MiB ReduceScatter, visible as
  the min-max band in the ReduceScatter figure).
- **Per-collective `.so` geometric means vs frozen Tuned NCCL**: AllReduce
  `1.3833x` (`19/21`; `4 MiB` at `0.996x` and `8 MiB` at `0.992x`), AllGather
  `1.3468x` (`21/21`), ReduceScatter `1.3164x` (`21/21`).

## Notes and Caveats

1. **Live Tuned NCCL outliers**: During the matched 5-round run, live Tuned
   NCCL 2.28.9 recorded elevated medians at `4 KiB` AllReduce
   (`allreduce-nccl-sm-ll`, `59.98 us`) and `4 MiB` AllReduce
   (`allreduce-nccl-sm-simple-ch4`, `249.44 us`). Both live-tuned (`1.3780x`)
   and distortion-free frozen-tuned (`1.3486x`) geometric means are reported.
2. **Round 4 ReduceScatter init retry**: In the matched 5-round run,
   `validation-4-reducescatter-prepared-abi` encountered one transient `90.23 s`
   initialization-time `ncclSystemError` prior to `size0`. The unexecuted
   Round 4 ReduceScatter tail (`11` jobs) completed cleanly (`68.8 s`) with
   zero re-runs of the `144` already-completed validation jobs.
3. **Associative reduction order**: Direct full-mesh `PeerStagedCollectives`
   uses associative ring and hypercube reductions (matching NCCL) and passes all
   tolerance-checked graph, ABI, and benchmark validation suites. Sparse `star`
   and `path` tree modes retain exact sequential `0..ranks-1` summation order
   and pass `peer_tree_check`.

## Reproducing Figures and Runs

Regenerate the three PR-style SVGs offline from `comparison.csv`:

```sh
python3 scripts/plot_pro6000_prepared_abi.py
```

To re-run the matched 5-round `.so` sweep on an 8x RTX PRO 6000 host:

```sh
make -j16 nccl-prepared-abi pro6000-ar-reference pro6000-ag-rs-reference
python3 scripts/run_pro6000_nccl_abi.py \
  --historical /path/to/pro6000_nccl_baselines_cpp_20261116 \
  --library build/integration/libuccl_lite_nccl_prepared_abi.so \
  --native-library /path/to/libnccl.so.2 \
  --output build/pro6000-prepared-abi-new
```
