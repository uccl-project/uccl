# PCIe GPU benchmark results

These are measurements of the binaries and configurations recorded below. A
published curve does not establish that the current runtime will select that
path on another machine. To rebuild the figures without GPUs, use the
[v1 archive and reproduction instructions](README.md#regenerate-the-benchmark-figures).
The images below are the original SVGs at the archive’s pinned source revision.
For current supported operations and hardware limits, see the
[runtime capability matrix](../docs/topology-runtime-status.md).

Read each result against its own baseline. In the [strict eight-L4 sweep](https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/benchmarks/data/nccl_local8_strict_20261119/README.md),
all 126 points met the comparison against the earlier **Lite binaries**;
native NCCL was faster at 25 of those points. [Dense and MoE fusion](../docs/fusion.md)
also lost at some smaller shapes. The serving adapters below have different
workloads and integration requirements.

## Testbeds

<div align="center">

<table align="center">
  <tr><th>#</th><th>GPUs</th><th>GPU P2P</th><th>PCIe switch P2P</th><th>PCIe root complex P2P</th></tr>
  <tr><td>1</td><td>8 × NVIDIA L4</td><td>Partial support</td><td align="center">✓</td><td align="center">✗</td></tr>
  <tr><td>2</td><td>8 × NVIDIA L4</td><td>Not supported</td><td align="center">✗</td><td align="center">✗</td></tr>
  <tr><td>3</td><td>4 × NVIDIA L4</td><td>Full support</td><td align="center">✗</td><td align="center">✓</td></tr>
  <tr><td>4</td><td>2 × NVIDIA RTX PRO 6000</td><td>Full support</td><td align="center">✓</td><td align="center">✗</td></tr>
  <tr><td>5</td><td>8 × NVIDIA RTX PRO 6000</td><td>Full support</td><td align="center">✓</td><td align="center">✓</td></tr>
</table>

</div>

## Measured results

### End-to-end serving and training

#### Testbed 1

<table>
  <tr><th>Serving</th><th>Training</th></tr>
  <tr>
    <td width="50%" valign="top"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/sglang-large-prefill-e2e-8l4.svg" alt="GLM-4.5-Air-FP8 serving latency and latency reduction versus NCCL on eight L4 GPUs" width="100%"></td>
    <td width="50%" valign="top"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/training-large-message-e2e-8l4.svg" alt="DDP and experimental adapted FSDP training-step latency and latency reduction versus NCCL on eight L4 GPUs" width="100%"></td>
  </tr>
</table>

#### Testbed 3: four L4 GPUs

GPT-2-XL BF16 · experimental parameter-sharded serving and checkpointed training.

<table>
  <tr><th>Serving</th><th>Training</th></tr>
  <tr>
    <td width="50%" valign="top"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/serving-e2e-1x4l4.svg" alt="Four L4 GPT-2-XL BF16 parameter-sharded whole HTTP batch latency, packet AG plus peer RS versus default NCCL" width="100%"></td>
    <td width="50%" valign="top"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/training-e2e-1x4l4.svg" alt="Four L4 GPT-2-XL BF16 checkpointed full SGD step latency, packet AG plus peer RS versus default NCCL" width="100%"></td>
  </tr>
</table>

#### Testbed 3 × 2 nodes

DP2 × shard4; global batch doubles with GPU count (weak scaling).

<table>
  <tr><th>Serving</th><th>Training</th></tr>
  <tr>
    <td width="50%" valign="top"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/serving-e2e-2x4l4.svg" alt="Two four-L4 replicas GPT-2-XL BF16 whole distributed HTTP batch latency versus NCCL, DP2 and shard4" width="100%"></td>
    <td width="50%" valign="top"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/training-e2e-2x4l4.svg" alt="Two four-L4 replicas GPT-2-XL BF16 checkpointed full synchronized SGD step latency versus NCCL, DP2 and shard4" width="100%"></td>
  </tr>
</table>

[Experiment setup, numerical checks and retained summaries](../integration/l4_e2e/README.md).

#### Testbed 4

Both workloads below use an explicit parameter-sharded application adapter,
not a drop-in NCCL replacement.

<table>
  <tr><th>Serving</th><th>Training</th></tr>
  <tr>
    <td width="50%" valign="top"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/serving-large-message-e2e-pro6000.svg" alt="Pretrained GPT-2-large experimental weight-sharded HTTP serving on two RTX PRO 6000 GPUs, UCCL Lite versus NCCL" width="100%"></td>
    <td width="50%" valign="top"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/training-large-message-e2e-pro6000.svg" alt="GPT-2-large experimental block fine-tuning full training steps on two RTX PRO 6000 GPUs, UCCL Lite versus NCCL" width="100%"></td>
  </tr>
</table>

The [PRO 6000 experiment](../integration/peer_e2e/README.md) records communication
fractions, numerical checks, raw repetitions and the parameter-sharded adapter's
scope. Its per-layer BF16 AG/RS messages are 37.53 MiB; this is a separate
workload from Testbed 1's SGLang serving and DDP/FSDP training.

### Single-node collectives

#### Testbed 1

<table>
  <tr><th>AllReduce</th><th>AllGather</th><th>ReduceScatter</th></tr>
  <tr>
    <td width="33%"><a href="https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/benchmarks/data/nccl_local8_strict_20261119/README.md"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/collectives-8l4-dropin-allreduce.svg" alt="8xL4 GPU AllReduce: 1 KiB–1 MiB latency and 1 MiB–1 GiB bus throughput, UCCL Lite, NCCL CE (tuned), NCCL SM (tuned), NCCL (default)" width="100%"></a></td>
    <td width="33%"><a href="https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/benchmarks/data/nccl_local8_strict_20261119/README.md"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/collectives-8l4-dropin-allgather.svg" alt="8xL4 GPU AllGather: 1 KiB–1 MiB latency and 1 MiB–1 GiB bus throughput, UCCL Lite, NCCL CE (tuned), NCCL SM (tuned), NCCL (default)" width="100%"></a></td>
    <td width="33%"><a href="https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/benchmarks/data/nccl_local8_strict_20261119/README.md"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/collectives-8l4-dropin-reducescatter.svg" alt="8xL4 GPU ReduceScatter: 1 KiB–1 MiB latency and 1 MiB–1 GiB bus throughput, UCCL Lite, NCCL CE (tuned), NCCL SM (tuned), NCCL (default)" width="100%"></a></td>
  </tr>
</table>

#### Testbed 2

<table>
  <tr><th>AllReduce</th><th>AllGather</th><th>ReduceScatter</th></tr>
  <tr>
    <td width="33%"><a href="https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/benchmarks/data/nccl_local8_strict_20261119/README.md"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/collectives-8l4-shm-dropin-allreduce.svg" alt="8xL4 SHM AllReduce: 1 KiB–1 MiB latency and 1 MiB–1 GiB bus throughput, UCCL Lite, NCCL CE (tuned), NCCL SM (tuned), NCCL (default)" width="100%"></a></td>
    <td width="33%"><a href="https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/benchmarks/data/nccl_local8_strict_20261119/README.md"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/collectives-8l4-shm-dropin-allgather.svg" alt="8xL4 SHM AllGather: 1 KiB–1 MiB latency and 1 MiB–1 GiB bus throughput, UCCL Lite, NCCL CE (tuned), NCCL SM (tuned), NCCL (default)" width="100%"></a></td>
    <td width="33%"><a href="https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/benchmarks/data/nccl_local8_strict_20261119/README.md"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/collectives-8l4-shm-dropin-reducescatter.svg" alt="8xL4 SHM ReduceScatter: 1 KiB–1 MiB latency and 1 MiB–1 GiB bus throughput, UCCL Lite, NCCL CE (tuned), NCCL SM (tuned), NCCL (default)" width="100%"></a></td>
  </tr>
</table>

#### Testbed 3

<table>
  <tr><th>AllReduce</th><th>AllGather</th><th>ReduceScatter</th></tr>
  <tr>
    <td width="33%"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/collectives-4l4-allreduce-all-sizes.svg" alt="AllReduce: 1 KiB–1 MiB latency and 1 MiB–1 GiB bus throughput, UCCL Lite, NCCL CE (tuned), NCCL SM (tuned), NCCL (default)" width="100%"></td>
    <td width="33%"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/collectives-4l4-allgather-all-sizes.svg" alt="AllGather: 1 KiB–1 MiB latency and 1 MiB–1 GiB bus throughput, UCCL Lite, NCCL CE (tuned), NCCL SM (tuned), NCCL (default)" width="100%"></td>
    <td width="33%"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/collectives-4l4-reducescatter-all-sizes.svg" alt="ReduceScatter: 1 KiB–1 MiB latency and 1 MiB–1 GiB bus throughput, UCCL Lite, NCCL CE (tuned), NCCL SM (tuned), NCCL (default)" width="100%"></td>
  </tr>
</table>

#### Testbed 4

<table>
  <tr><th>AllReduce</th><th>AllGather</th><th>ReduceScatter</th></tr>
  <tr>
    <td width="33%"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/collectives-pro6000x2-allreduce-overview.svg" alt="PRO6000 x2 AllReduce: UCCL Lite, NCCL CE (tuned), NCCL SM (tuned), NCCL (default P2P)" width="100%"></td>
    <td width="33%"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/collectives-pro6000x2-allgather-overview.svg" alt="PRO6000 x2 AllGather: UCCL Lite, NCCL CE (tuned), NCCL SM (tuned), NCCL (default P2P)" width="100%"></td>
    <td width="33%"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/collectives-pro6000x2-reducescatter-overview.svg" alt="PRO6000 x2 ReduceScatter: UCCL Lite, NCCL CE (tuned), NCCL SM (tuned), NCCL (default P2P)" width="100%"></td>
  </tr>
</table>

#### Testbed 5

<table>
  <tr><th>AllReduce</th><th>AllGather</th><th>ReduceScatter</th></tr>
  <tr>
    <td width="33%"><a href="https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/benchmarks/data/pro6000_nccl_baselines_cpp_20261116/README.md"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/collectives-pro6000x8-allreduce-fp32-nccl-baselines.svg" alt="Eight RTX PRO 6000 FP32 AllReduce: UCCL Lite, NCCL (tuned SM/CE), and NCCL (default); median latency and bus throughput over five independent runs" width="100%"></a></td>
    <td width="33%"><a href="https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/benchmarks/data/pro6000_nccl_baselines_cpp_20261116/README.md"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/collectives-pro6000x8-allgather-fp32-nccl-baselines.svg" alt="Eight RTX PRO 6000 FP32 AllGather: UCCL Lite, NCCL (tuned SM/CE), and NCCL (default); median latency and bus throughput over five independent runs" width="100%"></a></td>
    <td width="33%"><a href="https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/benchmarks/data/pro6000_nccl_baselines_cpp_20261116/README.md"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/collectives-pro6000x8-reducescatter-fp32-nccl-baselines.svg" alt="Eight RTX PRO 6000 FP32 ReduceScatter: UCCL Lite, NCCL (tuned SM/CE), and NCCL (default); median latency and bus throughput over five independent runs" width="100%"></a></td>
  </tr>
</table>

#### Testbed 5 — Prepared NCCL ABI (`.so`)

Matched five-round `LD_PRELOAD` measurements of `libuccl_lite_nccl_prepared_abi.so`
(`UCCL_LITE_AUTO_INIT=1`, one communicator sweeping all 21 sizes) against fresh
frozen tuned SM/CE NCCL 2.28.9 and default NCCL 2.28.9: **1.349x** geometric
mean vs frozen tuned NCCL (`61/63` points faster; **1.378x** vs live tuned,
**3.03x** vs default NCCL; **99.68%** accelerated calls; `52.38 / 52.32 / 52.25 GB/s`
at 1 GiB). See [measurement protocol, tables, and caveats](data/pro6000_prepared_abi_20261130/README.md).

<table>
  <tr><th>AllReduce</th><th>AllGather</th><th>ReduceScatter</th></tr>
  <tr>
    <td width="33%"><a href="data/pro6000_prepared_abi_20261130/README.md"><img src="../docs/assets/collectives-pro6000x8-allreduce-prepared-abi.svg" alt="Eight RTX PRO 6000 FP32 AllReduce (Prepared NCCL ABI .so): UCCL Lite, NCCL (tuned SM/CE), and NCCL (default); median latency and bus throughput over five independent runs" width="100%"></a></td>
    <td width="33%"><a href="data/pro6000_prepared_abi_20261130/README.md"><img src="../docs/assets/collectives-pro6000x8-allgather-prepared-abi.svg" alt="Eight RTX PRO 6000 FP32 AllGather (Prepared NCCL ABI .so): UCCL Lite, NCCL (tuned SM/CE), and NCCL (default); median latency and bus throughput over five independent runs" width="100%"></a></td>
    <td width="33%"><a href="data/pro6000_prepared_abi_20261130/README.md"><img src="../docs/assets/collectives-pro6000x8-reducescatter-prepared-abi.svg" alt="Eight RTX PRO 6000 FP32 ReduceScatter (Prepared NCCL ABI .so): UCCL Lite, NCCL (tuned SM/CE), and NCCL (default); median latency and bus throughput over five independent runs" width="100%"></a></td>
  </tr>
</table>

### Multi-node collectives

#### Testbed 3 × 2 nodes

<table>
  <tr><th>AllReduce</th><th>AllGather</th><th>ReduceScatter</th></tr>
  <tr>
    <td width="33%"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/collectives-2x4l4-dropin-allreduce.svg" alt="Two-node FP32 AllReduce: 1 KiB–1 MiB latency and 1 MiB–1 GiB bus throughput, UCCL Lite, NCCL CE (tuned), NCCL SM (tuned), NCCL (prior)" width="100%"></td>
    <td width="33%"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/collectives-2x4l4-dropin-allgather.svg" alt="Two-node FP32 AllGather: 1 KiB–1 MiB latency and 1 MiB–1 GiB bus throughput, UCCL Lite, NCCL CE (tuned), NCCL SM (tuned), NCCL (prior)" width="100%"></td>
    <td width="33%"><img src="https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/collectives-2x4l4-dropin-reducescatter.svg" alt="Two-node FP32 ReduceScatter: 1 KiB–1 MiB latency and 1 MiB–1 GiB bus throughput, UCCL Lite, NCCL CE (tuned), NCCL SM (tuned), NCCL (prior)" width="100%"></td>
  </tr>
</table>

### Fusion

#### Testbed 3

##### Dense AG+GEMM, GEMM+RS, GEMM+AR

![Complete-operation latency at every dense shape, UCCL Lite versus NCCL and cuBLAS](https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/dense-fusion-4l4-refresh.svg)

##### Expert-parallel MoE

![Complete-layer latency at every token count, UCCL Lite versus NCCL and grouped cuBLAS](https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/moe-fusion-4l4-refresh.svg)

#### Testbed 1

##### GEMM + AllReduce

![Eight-L4 GEMM plus AllReduce decode latency bars for four model shapes at M=1,32,64](https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/fusion-8l4-model-gemm-ar-decode-m64-labeled-bars.svg)

![Eight-L4 GEMM plus AllReduce prefill latency bars for four model shapes at M=2048,4096,8192](https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/fusion-8l4-model-gemm-ar-prefill-labeled-bars.svg)

##### AllGather + GEMM

![Eight-L4 AllGather plus GEMM decode latency bars for four model shapes at M=8,32,64](https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/fusion-8l4-model-ag-gemm-decode-labeled-bars.svg)

![Eight-L4 AllGather plus GEMM prefill latency bars for four model shapes at M=2048,4096,8192](https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/fusion-8l4-model-ag-gemm-prefill-labeled-bars.svg)

##### GEMM + ReduceScatter

![Eight-L4 GEMM plus ReduceScatter decode latency bars for four model shapes at M=1,32,64](https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/fusion-8l4-model-gemm-rs-decode-optimized-labeled-bars.svg)

![Eight-L4 GEMM plus ReduceScatter prefill latency bars for four model shapes at M=2048,4096,8192](https://raw.githubusercontent.com/zhongjiechen/uccl-zhongjie-dev/e9d6f81314e844ec8d102b58795a3ab06b9d4ee9/lite/docs/assets/fusion-8l4-model-gemm-rs-prefill-optimized-labeled-bars.svg)
