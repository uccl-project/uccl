# Performance details

[← Back to the performance overview](simplified-results.md)

[Collectives](#collective-curves) · [Serving](#serving-latency) ·
[BF16 workloads](#bf16-workload-latency) · [L4 results](#l4-topology-results) ·
[Methods](#measurement-methods)

## Collective curves

**8 × RTX PRO 6000 · FP32 · NCCL 2.28.9.** Each operation includes all 21
sizes from 1 KiB to 1 GiB. Lines show medians across five rounds; the shaded
area is the observed minimum–maximum range, not a confidence interval.

### AllReduce

![AllReduce latency and bus bandwidth versus default and live tuned NCCL](../docs/assets/simplified-allreduce.png)

Live tuned NCCL is about **0.7% faster at 8 MiB**. Its elevated 4 KiB and
4 MiB measurements remain in the data. The overall 1.38× live-tuned speedup
differs from the separately reported **1.35×** against a frozen historical
tuned reference. The overview uses this five-round sweep, not the separate
single-round refactor results (3.14× versus default NCCL).

### AllGather

![AllGather latency and bus bandwidth versus default and live tuned NCCL](../docs/assets/simplified-allgather.png)

### ReduceScatter

![ReduceScatter latency and bus bandwidth versus default and live tuned NCCL](../docs/assets/simplified-reducescatter.png)

At **32 MiB**, one round fell back to NCCL; its slower result appears in the
range. One initialization failure was retried before that job measured any
points. Previously completed measurements were retained.

## Serving latency

**GLM-5.3-NVFP4 · vLLM 0.34.0 · 8 × RTX PRO 6000 · TP=8.**
Collectives use BF16; the native baseline is NCCL 2.30.7. The first five cases
use **1,509 input → 128 output tokens**. The batch-4 long-context case uses
**6,009 → 64**.

### Time per output token

**1.24× faster**, by geometric mean across all six cases.

![Time per output token in milliseconds for native NCCL and UCCL Lite](../docs/assets/simplified-serving-tpot.png)

### Time to first token

**1.16× faster**, by geometric mean across all six cases.

![Time to first token in seconds for native NCCL and UCCL Lite](../docs/assets/simplified-serving-ttft.png)

## BF16 workload latency

**8 × RTX PRO 6000 · native NCCL 2.28.9.** Model-shaped serving and training
workloads, separate from the real GLM checkpoint evaluation.

| Workload | NCCL (ms) | UCCL Lite (ms) | Speedup |
| --- | ---: | ---: | ---: |
| Decode, batch 1 | 4.77 | 3.82 | 1.25× |
| Decode, batch 8 | 5.33 | 4.10 | 1.30× |
| Decode, batch 32 | 6.60 | 4.78 | 1.38× |
| Decode, batch 64 | 8.52 | 5.55 | 1.54× |
| Prefill, 512 tokens | 30.20 | 24.28 | 1.24× |
| Prefill, 2,048 tokens | 111.79 | 76.05 | 1.47× |
| ZeRO-3 training step | 71.83 | 43.48 | 1.65× |

## L4 topology results

These are separate FP32 runs against default NCCL 2.28.9. They are not pooled
with the PRO 6000 results.

| Topology | Geometric-mean speedup | Observed behavior |
| --- | ---: | --- |
| 4 × L4, dual-socket full P2P | 1.212× | 48/57 wins; 45/57 requests admitted |
| 4 × L4, single-socket PHB | 1.169× | 41/57 wins; native fallback from 1 MiB |
| 8 × L4, no full peer mesh | 1.016× | No accelerated requests; native fallback parity |

The standalone core measured **0.506×** on the PHB system. Its drop-in path
uses native fallback for larger messages.

## Measurement methods

### Collectives

- **Placement:** full P2P over PCIe Gen5; four physical CPU cores per rank.
  AllReduce is in-place; AllGather and ReduceScatter are out-of-place.
- **Timing:** five rounds, each with 10 warmups and 20 queued calls. The metric
  is maximum-rank host batch completion time divided by 20. Preparation is
  excluded; dispatch and observed native fallback are included.
- **Sizes:** complete AR tensor, AG output or RS input per rank, with 1 GiB
  communicator capacity. Bus GB/s is `bytes / microseconds / 1000`, multiplied
  by `1.75` for AR or `0.875` for AG/RS.
- **Aggregation:** summary bars are geometric means of all 21 per-size
  speedups for each operation. Tuned NCCL variants were frozen per size before
  validation. No best-of-validation curve is constructed. Full curves retain
  every point and its round range.

### Real serving

- **Software:** vLLM 0.34.0, PyTorch 2.14.0+cu130; NVFP4 model weights, BF16
  collectives and FP8 KV cache. The PR body identifies NCCL 2.30.7 as the
  native baseline. Full and piecewise CUDA Graphs are enabled.
- **Timing:** published end-to-end output throughput, time per output token
  and time to first token. One main pair and a separate confirmation pair are
  reported; within-run repetitions are not specified. The confirmation pair
  is not pooled into the figures.
- **Selection:** all six workloads from the main pair are included, with no
  best-case selection or inferred error bars. Ratios use the published rounded
  values.

### Model workloads and L4 summary

- **Model workloads:** PyTorch 2.11, vLLM 0.26 and native NCCL 2.28.9; BF16
  calls through the NCCL C ABI. Timing covers the reported forward or training
  step. Repetitions and precise timer boundaries are not specified. All seven
  BF16 cases are shown, without best-variant selection or inferred error bars.
- **L4 summary:** FP32, 1 KiB–256 MiB. The unified harness uses 10 warmups and
  20 queued calls with maximum-rank host completion timing. Per-row round
  counts are not given. The table retains runtime admission and fallback.

## Sources and reproduction

- [Pinned PR #6 report](https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/855a00973ce8deec8525207c5182c1d749bc81ad/lite/benchmarks/results.md)
- [Five-round collective CSV](data/pro6000_prepared_abi_20261130.csv)
- [Original measurement protocol](https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/de2f036b84cb8a2f98681154656eb24977dd875d/lite/benchmarks/data/pro6000_prepared_abi_20261130/README.md)

From `lite/`, with Python, Matplotlib and NumPy installed:

```sh
make simplified-results
```

The pinned Git revisions must be present in the checkout's history. The renderer
verifies the collective CSV hash, complete size grid, speedups and bandwidth
calculations. PNG, SVG, individual and combined PDFs, HTML reports, plotted
values and source hashes go to `build/simplified-results/`. No GPU measurements
are run; these records do not validate later source changes.
