# UCCL Lite performance

Recorded on **8 × RTX PRO 6000**, from William's [PR #6](https://github.com/zhongjiechen/uccl-zhongjie-dev/pull/6).
The three sections below are separate experiments.

## Collectives

**3.03× faster than default NCCL; 1.38× faster than live tuned NCCL.**
Each bar is the geometric-mean speedup across all 21 message sizes
(1 KiB–1 GiB, FP32).

![UCCL Lite speedup for AllReduce, AllGather and ReduceScatter versus default and live tuned NCCL](../docs/assets/simplified-collectives.png)

UCCL Lite wins at 63/63 points versus default NCCL and 62/63 versus live tuned
NCCL. [Full latency and bandwidth curves →](simplified-results-details.md#collective-curves)

## Real model serving

**1.21× output throughput** with GLM-5.3-NVFP4 on vLLM 0.34.0.
All six workloads are shown; higher bars mean more output tokens per second.

![Native NCCL and UCCL Lite output throughput for all six GLM serving workloads](../docs/assets/simplified-real-serving.png)

Latency also improves: **1.24×** for each output token and **1.16×** to the first
token, by geometric mean. [Latency charts and workload sizes →](simplified-results-details.md#serving-latency)

## BF16 serving and training workloads

**1.24–1.65× faster than native NCCL.** These are Llama-70B-style serving and
ZeRO-3 training benchmarks. Every BF16 case is included.

![UCCL Lite speedup versus native NCCL for all seven BF16 serving and training workloads](../docs/assets/simplified-bf16-workloads.png)

These are model-shaped workloads, separate from the real GLM checkpoint above.
[Absolute latency values →](simplified-results-details.md#bf16-workload-latency)

---

[Measurement methods, L4 results and sources](simplified-results-details.md) ·
[Full original report](results.md)

These measurements describe the recorded PR configurations, not later runtime
changes. Regenerate the figures with `make simplified-results` from `lite/`.
