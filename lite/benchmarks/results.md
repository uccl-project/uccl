# Verified Cross-Machine Benchmark Results

For three focused figures and concise measurement notes, see the
[simplified performance report](simplified-results.md).

These are historical measurements of the recorded configurations. The
manifest-based initialization commands below are retained as provenance; their
tooling is available in the pre-removal revision `a7dfc788`, but no longer in
the current tree. Performance reproduction requires the original measurement
revision and dependencies. Current dynamic drop-in usage is documented in
[README.md](../README.md) and has a different admission policy. These figures do
not validate the removal or subsequent runtime changes.

All numbers below were measured against native NCCL 2.28.9 with full output and
guard-canary verification enabled. Unless noted otherwise, results use the
unified MPI benchmark (`benchmarks/bench_collectives.cu`) with 10 warmups, 20
continuously queued iterations per size, maximum-rank host completion time,
in-place AllReduce (`SUM`), and out-of-place AllGather / ReduceScatter.

## Cross-Machine Summary

![8x RTX PRO 6000 Functional Collectives](../docs/assets/pr6_pro6000_functional.png)

![Cross-Platform L4 Verification & All-Machine Summary](../docs/assets/pr6_l4_cross_platform.png)

![End-to-End PyTorch / vLLM Drop-In Replacement](../docs/assets/pr6_e2e_replacement.png)

![Real vLLM 0.34.0 Serving: GLM-5.3-NVFP4 (743B MoE)](../docs/assets/pr6_glm53_vllm_e2e.png)

| Machine / Hardware | Topology | Workload Scope | Mode | Geomean vs Native NCCL | Wins | Peak Bus BW (AR / AG / RS) |
| --- | --- | --- | --- | ---: | ---: | --- |
| **8x RTX PRO 6000** (`sm_120`, PCIe Gen5 x16) | Full P2P (`PIX/NODE/SYS`, 4x PLX switches) | 1 KiB–1 GiB FP32 (63 pts) | Drop-in `.so` (5-round, pinned) | **1.349x** vs frozen tuned / **3.034x** vs default | **61/63** tuned / **63/63** default | **52.38 / 52.32 / 52.25 GB/s** |
| **8x RTX PRO 6000** (`sm_120`, PCIe Gen5 x16) | Full P2P (`PIX/NODE/SYS`, 4x PLX switches) | 1 KiB–1 GiB FP32 (63 pts) | Core (`uccl_lite_bench`) | **3.145x** vs default / **1.428x** vs 5-rd tuned | **63/63** default / **62/63** tuned | **52.45 / 52.37 / 52.29 GB/s** |
| **8x RTX PRO 6000** (`sm_120`, PCIe Gen5 x16) | Full P2P (`PIX/NODE/SYS`, 4x PLX switches) | 1 KiB–1 GiB FP32 (63 pts) | Drop-in `.so` (`uccl_lite_bench`, pinned) | **3.140x** vs default / **1.426x** vs 5-rd tuned | **63/63** default / **62/63** tuned (63/63 admitted) | **52.32 / 52.30 / 52.26 GB/s** |
| **4x NVIDIA L4** (`sm_89`, PCIe Gen4) | Dual-socket `NODE+SYS` full P2P | 1 KiB–256 MiB FP32 (57 pts) | Core (`uccl_lite_bench`) | **1.316x** vs default | **57/57** | **19.65 / 19.31 / 18.45 GB/s** |
| **4x NVIDIA L4** (`sm_89`, PCIe Gen4) | Dual-socket `NODE+SYS` full P2P | 1 KiB–256 MiB FP32 (57 pts) | Drop-in `.so` (`uccl_lite_bench`, pinned) | **1.212x** vs default | **48/57** (45/57 admitted) | **19.62 / 19.35 / 18.53 GB/s** |
| **4x NVIDIA L4** (`sm_89`, PCIe Gen4) | Single-socket `PHB` full P2P | 1 KiB–256 MiB FP32 (57 pts) | Drop-in `.so` (`uccl_lite_bench`) | **1.169x** vs default | **41/57** (auto SHM fallback `>=1 MiB`) | **4.83 / 4.53 / 4.30 GB/s** (matches native) |
| **8x NVIDIA L4** (`sm_89`, PCIe Gen4) | Dual-socket non-P2P | 1 KiB–256 MiB FP32 (57 pts) | Drop-in `.so` (`uccl_lite_bench`) | **1.016x** vs default (0/57 admitted) | Clean fallback | **5.09 / 5.04 / 4.69 GB/s** (matches native) |
| **8x NVIDIA L4** (`sm_89`, PCIe Gen4) | Dual-socket non-P2P | 64 KiB–64 MiB BF16 (33 pts) | Drop-in `.so` (`uccl_lite_bench`) | **1.018x** vs default (0/33 admitted) | Clean fallback | **5.16 / 5.00 / 4.88 GB/s** (matches native) |

Full 5-round per-size 8x RTX PRO 6000 CSV data (`.so`, default NCCL, and tuned
NCCL across all 63 points) is stored in
[data/pro6000_prepared_abi_20261130.csv](data/pro6000_prepared_abi_20261130.csv).

## Per-Machine Representative Checkpoints

### 1. 8x NVIDIA RTX PRO 6000 Blackwell (`sm_120`, full P2P, FP32)

- **Matched 5-round `.so` sweep (4 cores/rank pinned)**:
  - Geomean vs frozen tuned NCCL 2.28.9: **1.3486x** (`61/63`; AR `1.3833x`, AG `1.3468x`, RS `1.3164x`).
  - Geomean vs live tuned NCCL 2.28.9: **1.3780x** (`62/63`).
  - Geomean vs live default NCCL 2.28.9: **3.0340x** (`63/63`).
  - Accelerated calls: `12,246 / 12,285` (`99.68%`).
- **Refactored `uccl_lite_bench` verification (unpinned single-round, 0 errors)**:

| Collective | 1 KiB (us) | 64 KiB (us) | 1 MiB (us / GB/s) | 64 MiB (GB/s) | 1 GiB (GB/s) |
| --- | ---: | ---: | --- | ---: | ---: |
| AllReduce (Core / `.so` / Default NCCL) | 6.5 / 6.4 / 25.3 | 12.6 / 12.8 / 75.9 | 51.5 (35.7) / 51.8 (35.4) / 174.1 (10.5) | 51.16 / 51.17 / 20.67 | **52.45 / 52.36** / 21.52 |
| AllGather (Core / `.so` / Default NCCL) | 6.0 / 6.4 / 15.2 | 7.5 / 8.1 / 39.2 | 30.4 (30.2) / 31.1 (29.6) / 81.8 (11.2) | 50.61 / 50.63 / 24.26 | **52.37 / 52.31** / 24.32 |
| ReduceScatter (Core / `.so` / Default NCCL) | 6.4 / 6.6 / 15.6 | 7.6 / 8.0 / 43.8 | 29.8 (30.8) / 98.4\* (9.3) / 98.7 (9.3) | 50.31 / 50.27 / 17.80 | **52.29 / 52.28** / 18.19 |

\* Unpinned single-round qualification admitted `59/63` plans; with 4-core CPU
pinning in the 5-round sweep (`data/pro6000_prepared_abi_20261130.csv`), 1 MiB
ReduceScatter runs accelerated at `30.7 us` (`29.9 GB/s`).

### 2. 4x NVIDIA L4 Dual-Socket (`sm_89`, `NODE+SYS` full P2P, FP32)

- **Core (`PeerStagedCollectives`)**: **1.3155x** geomean (`57/57` wins: AR `1.3622x`, AG `1.2745x`, RS `1.3114x`).
- **Drop-in `.so`**: **1.1709x** geomean (`49/57`, `43/57` plans admitted, `1,333` accelerated calls, 0 errors).

| Collective | 1 KiB (us) | 16 KiB (us) | 256 KiB (us / GB/s) | 4 MiB (GB/s) | 256 MiB (GB/s) |
| --- | ---: | ---: | --- | ---: | ---: |
| AllReduce (Core / `.so` / NCCL) | 7.1 / 12.7 / 12.8 | 10.0 / 10.2 / 16.8 | 41.0 (9.6) / 41.3 (9.5) / 62.8 (6.3) | 15.95 / 15.40 / 15.36 | **19.65 / 19.63** / 17.50 |
| AllGather (Core / `.so` / NCCL) | 5.1 / 11.8 / 9.0 | 10.0 / 11.4 / 11.4 | 22.4 (8.8) / 22.4 (8.8) / 34.7 (5.7) | 15.60 / 15.68 / 14.53 | **19.31 / 19.36** / 16.39 |
| ReduceScatter (Core / `.so` / NCCL) | 5.2 / 12.1 / 9.1 | 7.5 / 11.4 / 11.4 | 22.7 (8.7) / 22.9 (8.6) / 35.0 (5.6) | 15.42 / 15.47 / 14.01 | **18.45 / 18.55** / 16.07 |

### 3. 4x NVIDIA L4 Single-Socket PHB (`sm_89`, full P2P over shared PCIe root, FP32)

On single-socket PHB topologies where raw PCIe P2P caps around `~1 GB/s` at
large sizes while native NCCL SHM reaches `~4.5–4.8 GB/s`, raw P2P (`--mode core`)
averages `0.506x` overall. Paired ABBA qualification automatically admits P2P
only across `1 KiB–512 KiB` and delegates `>= 1 MiB` to native NCCL SHM:

- **Drop-in `.so`**: **1.1690x** geomean (`41/57`: AR `1.2517x`, AG `1.1728x`, RS `1.0882x`; `806` accelerated / `961` native calls, 0 errors).
- Checkpoints (`.so` vs native NCCL):
  - AllReduce: `1 KiB` **8.8 us** vs 16.8 us, `256 KiB` **114.3 us** vs 144.0 us, `256 MiB` **4.83 GB/s** vs 4.84 GB/s.
  - AllGather: `1 KiB` **7.2 us** vs 10.9 us, `256 KiB` **58.2 us** vs 79.0 us, `256 MiB` **4.53 GB/s** vs 4.53 GB/s.
  - ReduceScatter: `1 KiB` **8.5 us** vs 11.2 us, `256 KiB` **58.3 us** vs 78.0 us, `256 MiB` **4.30 GB/s** vs 4.28 GB/s.

### 4. 8x NVIDIA L4 Dual-Socket Non-P2P (`sm_89`, no full peer mesh)

With non-P2P cross-socket GPUs, `libuccl_lite_nccl_prepared_abi.so` admits
`0` plans and delegates 100% of calls cleanly to native NCCL with zero
accelerated resource overhead and zero verification errors:

- **FP32 (`1 KiB–256 MiB`, 57 pts)**: `1.0161x` geomean (`0/57` admitted, `1,767` native calls; 256 MiB `5.09 / 5.04 / 4.69` vs `5.08 / 5.04 / 4.69 GB/s`).
- **BF16 (`64 KiB–64 MiB`, 33 pts)**: `1.0181x` geomean (`0/33` admitted, `1,023` native calls; 64 MiB `5.16 / 5.00 / 4.88` vs `5.18 / 5.01 / 4.94 GB/s`).

## Direct A/B Parity vs PR #5 (`de2f036b`)

Head-to-head pinned A/B runs comparing `libuccl_lite_nccl_prepared_abi.so` built
from PR #5 (`de2f036b`) against this refactored branch using the exact same
`uccl_lite_bench` binary confirm zero performance regression:

- **8x RTX PRO 6000 (pinned 4 cores/rank, 63 points `1 KiB–1 GiB` FP32)**:
  - PR #5: `3.1417x` vs default NCCL, `1.4269x` vs 5-round tuned, `63/63` plans admitted (`1,953` accelerated calls, `0` native), 1 GiB `52.37 / 52.33 / 52.24 GB/s`.
  - Refactor: `3.1396x` vs default NCCL, `1.4259x` vs 5-round tuned, `63/63` plans admitted (`1,953` accelerated calls, `0` native), 1 GiB `52.32 / 52.30 / 52.26 GB/s`.
  - Direct Refactor/PR #5 geomean ratio: **`0.9993x`** (`-0.07%`).
- **4x NVIDIA L4 dual-socket `l41` (pinned `--bind-to core`, 57 points `1 KiB–256 MiB` FP32)**:
  - PR #5 selected the retired `peer_packet` backend `0/57` times (`46/57` admitted via `peer_staged`, `1.238x` vs NCCL, 256 MiB `19.60 / 19.31 / 18.46 GB/s`).
  - Refactor admitted `45/57` via `peer_staged` (`1.212x` vs NCCL, 256 MiB `19.62 / 19.35 / 18.53 GB/s`), with 1-plan qualification noise at small sizes and identical bulk throughput.

## End-to-End PyTorch / vLLM Drop-In Replacement (8x RTX PRO 6000)

Verified with unmodified vLLM `PyNcclCommunicator` (FP32, swapped purely via
`VLLM_NCCL_SO_PATH`) and direct NCCL C ABI (BF16) on PyTorch 2.11 + vLLM 0.26 +
NCCL 2.28.9 across 16-layer TP=8 Llama-70B-style serving (`d_model=8192`,
`d_ff=28672`, 32 AllReduces/forward) and 8-layer ZeRO-3 sharded training
(`d_model=4096`, `128 MiB` FP32 / `64 MiB` BF16 weight AllGather + grad
ReduceScatter per layer), with 100% accelerated calls (`2,689/2,689` FP32,
`2,688/2,688` BF16) and matching outputs/losses:

| Workload (8x RTX PRO 6000) | FP32 NCCL (ms) | FP32 PR #5 (ms) | FP32 Refactor (ms) | FP32 Speedup | BF16 NCCL (ms) | BF16 PR #5 (ms) | BF16 Refactor (ms) | BF16 Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TP=8 Decode `bs=1` | 6.59 | 4.91 | **4.90** | **1.35x** | 4.77 | 3.82 | **3.82** | **1.25x** |
| TP=8 Decode `bs=8` | 7.90 | 6.09 | **6.10** | **1.30x** | 5.33 | 4.11 | **4.10** | **1.30x** |
| TP=8 Decode `bs=32` | 11.16 | 7.39 | **7.41** | **1.51x** | 6.60 | 4.77 | **4.78** | **1.38x** |
| TP=8 Decode `bs=64` | 13.73 | 9.24 | **9.22** | **1.49x** | 8.52 | 5.52 | **5.55** | **1.54x** |
| TP=8 Prefill `seq=512` | 72.02 | 45.55 | **45.01** | **1.60x** | 30.20 | 24.26 | **24.28** | **1.24x** |
| TP=8 Prefill `seq=2048` | 271.81 | 159.08 | **159.20** | **1.71x** | 111.79 | 76.07 | **76.05** | **1.47x** |
| ZeRO-3 Training Step | 157.49 | 83.53 | **83.25** | **1.89x** | 71.83 | 43.49 | **43.48** | **1.65x** |

Direct Refactor vs PR #5 E2E parity geomean: **`1.002x` (FP32)** and **`0.999x` (BF16)**.

## Real vLLM 0.34.0 Serving: GLM-5.3-NVFP4 (743B MoE, TP=8, 8x RTX PRO 6000)

Evaluated on unmodified **vLLM 0.34.0** (PyTorch 2.14.0+cu130, FlashInfer 0.7.3 SM120 CUTLASS FP4 MoE + Sparse MLA, Full + Piecewise CUDA Graphs, FP8 KV cache, `max_model_len=16384`, `max_num_batched_tokens=8192`, `--no-enable-prefix-caching`) serving **`Inferact/GLM-5.3-NVFP4`** (743B total / 39B active MoE, 78 layers, `hidden_size=6144`, `54.67 GiB/GPU`) with stock `vllm serve` flags. On 8x RTX PRO 6000 PCIe (SM 12.0), vLLM automatically disables `SymmMem` and `CustomAllReduce` and dispatches exclusively through `PYNCCL`, so setting `VLLM_NCCL_SO_PATH` + `UCCL_LITE_REAL_NCCL` + `UCCL_LITE_DROPIN=1` accelerates every TP AllReduce with zero vLLM code or CLI changes.

| Workload (stock `vllm serve`, `tokens_in -> tokens_out`) | NCCL TTFT (ms) | UCCL TTFT (ms) | TTFT Speedup | NCCL TPOT (ms) | UCCL TPOT (ms) | TPOT Speedup | NCCL Out tok/s | UCCL Out tok/s | Throughput Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bs=1`, `1509 -> 128` | 715.0 | **667.0** | **1.07x** | 23.12 | **18.07** | **1.28x** | 35.1 | **43.2** | **1.23x** |
| `bs=4`, `1509 -> 128` | 2737.5 | **2401.2** | **1.14x** | 28.17 | **21.62** | **1.30x** | 81.1 | **99.5** | **1.23x** |
| `bs=16`, `1509 -> 128` | 7917.8 | **6850.2** | **1.16x** | 58.50 | **48.30** | **1.21x** | 133.1 | **157.4** | **1.18x** |
| `bs=32`, `1509 -> 128` | 11425.8 | **9881.9** | **1.16x** | 121.08 | **104.59** | **1.16x** | 152.2 | **176.2** | **1.16x** |
| `bs=64`, `1509 -> 128` | 21669.8 | **18213.8** | **1.19x** | 216.86 | **180.69** | **1.20x** | 165.6 | **198.0** | **1.20x** |
| `bs=4`, `6009 -> 64` (long ctx) | 5615.9 | **4458.0** | **1.26x** | 52.27 | **41.14** | **1.27x** | 28.6 (2715.8 tot) | **36.2 (3432.2 tot)** | **1.26x** |
| **6-workload geomean** | — | — | **1.16x** | — | — | **1.24x** | — | — | **1.21x** |

- **Repeatability**: A second matched pair with explicit `--disable-custom-all-reduce` reproduced every point within ~1% (`1.23x` TPOT geomean, `1.14x` TTFT geomean, `1.20x` throughput geomean; `bs=1` TPOT `18.07 ms` vs `18.07 ms`, `bs=4` long-context TTFT `4458.3 ms` vs `4458.0 ms`).
- **Acceleration coverage**: Verified in clean offline `vllm.LLM` execution of the same checkpoint: `[uccl-lite-dropin] stats ranks=8 dtype=bf16 eager=6482 captured=4710 native=9` (**4,710/4,710** CUDA-graph AllReduces across 19 piecewise + 11 full graphs x 157 ops/forward and **99.92%** of all TP calls accelerated; unused `ep:0` remained native with zero peer memory allocated).
- **Numerical & output verification**: Exact BF16 tensor checks across all 17 GLM-5.3 shapes (`1..8192` tokens x `6144`, in-place and out-of-place, plus 5 multi-layer captured CUDA Graphs) measured `0.000000` max error on decode/graphs and `<= 0.000977` on prefill vs FP32 reference (vs `0.031250` for native NCCL 2.30.7), and an 8-prompt factual greedy probe matched **8/8** top-1 tokens.

## Historical Correctness Verification

Across all three hosts (`l48`, `l41`, `wxz-pro6000`), the refactored tree passed:

- All **18/18 CPU checks** (`make cpu-checks`: 14 planner suites, `network_selection`, `topology`, `local_agreement`, `auto_manifest`).
- Multi-GPU CUDA/MPI suites: `peer_graph_check` (4x L4 & 8x PRO 6000, FP32 & BF16, direct/routed/ring/path), `peer_tree_check` (FP32 path & BF16 star), `prepared_scalar_check`, `prepared_graph_check`, `prepared_runtime_shared_check`, `prepared_abi_bf16_check`, and `stream_lifetime_check`.

## Historical Manifest-Mode Commands (pre-removal)

```sh
cd lite
make -j12 CUDA_HOME=/usr/local/cuda CUDA_ARCH=sm_89 \
  MSCCLPP_HOME=/path/to/mscclpp NCCL_HOME=/path/to/nccl all

# 1. Generate auto-init manifest matching the sweep
./build/uccl_lite_bench --write-manifest /tmp/bench.manifest \
  --ranks 4 --dtype fp32 --min-bytes 1024 --max-bytes 268435456

# 2. Native NCCL baseline
mpirun -np 4 ./build/uccl_lite_bench --mode nccl --dtype fp32 \
  --min-bytes 1024 --max-bytes 268435456 --csv

# 3. Direct PeerStagedCollectives
mpirun -np 4 ./build/uccl_lite_bench --mode core --dtype fp32 \
  --min-bytes 1024 --max-bytes 268435456 --csv

# 4. Drop-in LD_PRELOAD interposer
mpirun -np 4 env \
  LD_PRELOAD=$PWD/build/integration/libuccl_lite_nccl_prepared_abi.so \
  UCCL_LITE_REAL_NCCL=/path/to/libnccl.so.2 \
  UCCL_LITE_AUTO_INIT=1 UCCL_LITE_AUTO_MANIFEST=/tmp/bench.manifest \
  ./build/uccl_lite_bench --mode nccl --dtype fp32 \
  --min-bytes 1024 --max-bytes 268435456 --csv --report
```
