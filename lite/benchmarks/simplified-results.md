# UCCL Lite performance: selected results

Three views of William's measurements on **8 × NVIDIA RTX PRO 6000**:
collectives, real GLM serving, and BF16 model workloads. These are separate
experiments from [PR #6](https://github.com/zhongjiechen/uccl-zhongjie-dev/pull/6),
redrawn from its recorded data; they do not validate later runtime changes.

## Collective latency and bandwidth

![AllReduce, AllGather and ReduceScatter latency and bus bandwidth versus default and live tuned NCCL on eight RTX PRO 6000 GPUs](../docs/assets/simplified-collectives.png)

Across all 63 FP32 operation/size pairs, the drop-in library is **3.03× faster
than default NCCL** and **1.38× faster than live tuned NCCL**, by geometric mean.
It reaches approximately **52 GB/s** at 1 GiB. Live tuned NCCL wins at 8 MiB
AllReduce; the 32 MiB ReduceScatter fallback remains in the range shown.

The curves use the five-round sweep carried into PR #6. The separately reported
**1.35×** compares against a frozen historical tuned reference; it is not the
live tuned curve plotted here.

## Real GLM serving

![GLM-5.3-NVFP4 serving: time per output token, time to first token and output throughput for all six workloads](../docs/assets/simplified-real-serving.png)

With **GLM-5.3-NVFP4 on vLLM 0.34.0**, output-token generation is **1.24× faster**,
time to first token improves by **1.16×**, and output throughput increases by
**1.21×**, by geometric mean across all six workloads. The dots show absolute
measurements; the adjacent labels show each workload's speedup.

## BF16 model workloads

![BF16 serving and ZeRO-3 training workload latency relative to native NCCL, with absolute latency and speedup for every workload](../docs/assets/simplified-bf16-workloads.png)

The Llama-70B-style serving and ZeRO-3 training workloads show **1.24–1.65×**
speedups in BF16. These are model-shaped workload benchmarks, separate from the
real GLM checkpoint evaluation above. Every reported BF16 workload is included.

## Topology limits

The PRO 6000 results do not describe every PCIe system. The recorded FP32 L4
drop-in results versus default NCCL are:

| Topology | Geometric-mean speedup | Observed behavior |
| --- | ---: | --- |
| 4 × L4, dual-socket full P2P | 1.212× | 48/57 wins; 45/57 requests admitted |
| 4 × L4, single-socket PHB | 1.169× | 41/57 wins; native fallback from 1 MiB |
| 8 × L4, no full peer mesh | 1.016× | No accelerated requests; native fallback parity |

The standalone core measured **0.506×** on the PHB system. Its drop-in path
uses native fallback for larger messages. These runs are not pooled with the
PRO 6000 results.

<details>
<summary>Measurement details and sources</summary>

- **Collectives:** full P2P over PCIe Gen5; FP32; native NCCL 2.28.9. AllReduce
  is in-place; AllGather and ReduceScatter are out-of-place. Each of five rounds
  uses 10 warmups and 20 queued calls, with four physical CPU cores per rank.
  Timing is maximum-rank host batch completion time divided by 20; preparation
  is excluded, while dispatch and observed fallback are included. Lines show
  medians across rounds; shading is min–max, not a confidence interval. Two
  elevated live tuned AllReduce measurements are retained. The tuned variants
  were frozen per size before validation; there is no best-of-validation curve.
- **Size and bandwidth:** 21 powers of two from 1 KiB to 1 GiB per operation,
  with 1 GiB communicator capacity. Size is the complete AR tensor, AG output
  or RS input per rank. Bus GB/s is `bytes / microseconds / 1000`, multiplied
  by `1.75` for AR or `0.875` for AG/RS.
- **Real serving:** tensor parallelism 8; NVFP4 model weights, BF16 collectives
  and FP8 KV cache; native NCCL 2.30.7 as identified in the PR body. Full and
  piecewise CUDA Graphs are enabled. The first five cases use 1,509 input and
  128 output tokens; the long-context case uses 6,009 and 64. One main pair and
  a separate confirmation pair are reported; within-run repetitions are not
  specified. The confirmation pair is not pooled into the plots.
- **Model workloads:** PyTorch 2.11, vLLM 0.26 and native NCCL 2.28.9; BF16
  calls through the NCCL C ABI. Timing covers the reported forward or training
  step. Repetitions and precise timer boundaries are not specified. All seven
  BF16 cases are shown, without best-variant selection or inferred error bars.
- **L4 summary:** FP32, 1 KiB–256 MiB, native NCCL 2.28.9; the unified harness
  uses 10 warmups and 20 queued calls with maximum-rank host completion timing.
  Per-row round counts are not given. The table retains runtime admission and
  fallback rather than constructing a best-variant curve.
- **Sources:** [pinned PR #6 report](https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/855a00973ce8deec8525207c5182c1d749bc81ad/lite/benchmarks/results.md),
  [five-round collective CSV](data/pro6000_prepared_abi_20261130.csv), and
  [original measurement protocol](https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/de2f036b84cb8a2f98681154656eb24977dd875d/lite/benchmarks/data/pro6000_prepared_abi_20261130/README.md).
  Application ratios are recomputed from the published rounded values.

</details>

## Recreate the figures

From `lite/`, with Python, Matplotlib and NumPy installed:

```sh
make simplified-results
```

The renderer reads the pinned Git revisions, so they must be present in the
checkout's history. It verifies the collective CSV against its original hash
and checks the complete size grid, speedups and bandwidth calculations.
PNG, SVG, individual and combined PDFs, an HTML report, plotted values and
source hashes are written to `build/simplified-results/`. No GPU measurements
are run. See the [full report](results.md) for all recorded results.
