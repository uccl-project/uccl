# Verified Cross-Machine Benchmark Results

All numbers below were measured against native NCCL 2.28.9 with full output and
guard-canary verification enabled. Unless noted otherwise, results use the
unified MPI benchmark (`benchmarks/bench_collectives.cu`) with 10 warmups, 20
continuously queued iterations per size, maximum-rank host completion time,
in-place AllReduce (`SUM`), and out-of-place AllGather / ReduceScatter.

## Cross-Machine Summary

| Machine / Hardware | Topology | Workload Scope | Mode | Geomean vs Native NCCL | Wins | Peak Bus BW (AR / AG / RS) |
| --- | --- | --- | --- | ---: | ---: | --- |
| **8x RTX PRO 6000** (`sm_120`, PCIe Gen5 x16) | Full P2P (`PIX/NODE/SYS`, 4x PLX switches) | 1 KiB–1 GiB FP32 (63 pts) | Drop-in `.so` (5-round, pinned) | **1.349x** vs frozen tuned / **3.034x** vs default | **61/63** tuned / **63/63** default | **52.38 / 52.32 / 52.25 GB/s** |
| **8x RTX PRO 6000** (`sm_120`, PCIe Gen5 x16) | Full P2P (`PIX/NODE/SYS`, 4x PLX switches) | 1 KiB–1 GiB FP32 (63 pts) | Core (`uccl_lite_bench`) | **3.145x** vs default / **1.428x** vs 5-rd tuned | **63/63** default / **62/63** tuned | **52.45 / 52.37 / 52.29 GB/s** |
| **8x RTX PRO 6000** (`sm_120`, PCIe Gen5 x16) | Full P2P (`PIX/NODE/SYS`, 4x PLX switches) | 1 KiB–1 GiB FP32 (63 pts) | Drop-in `.so` (`uccl_lite_bench`) | **2.886x** vs default / **1.311x** vs 5-rd tuned | **61/63** default / **58/63** tuned | **52.36 / 52.31 / 52.28 GB/s** |
| **4x NVIDIA L4** (`sm_89`, PCIe Gen4) | Dual-socket `NODE+SYS` full P2P | 1 KiB–256 MiB FP32 (57 pts) | Core (`uccl_lite_bench`) | **1.316x** vs default | **57/57** | **19.65 / 19.31 / 18.45 GB/s** |
| **4x NVIDIA L4** (`sm_89`, PCIe Gen4) | Dual-socket `NODE+SYS` full P2P | 1 KiB–256 MiB FP32 (57 pts) | Drop-in `.so` (`uccl_lite_bench`) | **1.171x** vs default | **49/57** (43/57 admitted) | **19.63 / 19.36 / 18.55 GB/s** |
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

## Correctness Verification

Across all three hosts (`l48`, `l41`, `wxz-pro6000`), the refactored tree passed:

- All **18/18 CPU checks** (`make cpu-checks`: 14 planner suites, `network_selection`, `topology`, `local_agreement`, `auto_manifest`).
- Multi-GPU CUDA/MPI suites: `peer_graph_check` (4x L4 & 8x PRO 6000, FP32 & BF16, direct/routed/ring/path), `peer_tree_check` (FP32 path & BF16 star), `prepared_scalar_check`, `prepared_graph_check`, `prepared_runtime_shared_check`, `prepared_abi_bf16_check`, and `stream_lifetime_check`.

## Reproduction Commands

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
