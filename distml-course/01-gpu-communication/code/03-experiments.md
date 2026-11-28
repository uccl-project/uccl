# IBGDA experiments

Measured on November 27, 2026. `03-fifo.csv` and `03-network.csv` contain individual
measured runs, not values digitized from a paper. All recorded runs passed the
checks described below. The figures show the median and min–max range of three
runs. Rates use decimal millions of operations and decimal Gb/s; sizes use bytes.

## Machines

Both `gh200_0` and `gh200_1` have one NVIDIA GH200, a 72-core Grace CPU, and one
400 Gb/s ConnectX-7 InfiniBand port. GPU memory is HBM at both ends. The CPU–GPU
connection is NVLink-C2C. `gh200_0` sends to `gh200_1` in the network tests.

| Setting | Value |
| --- | --- |
| GPU | NVIDIA GH200 480GB, 97,871 MiB reported GPU memory |
| GPU driver | 595.58.03 |
| CUDA compiler | `/usr/local/cuda/bin/nvcc`, CUDA 13.2, V13.2.78 |
| Kernel / architecture | Linux 6.8.0-136-generic / aarch64 |
| NIC | `mlx5_0`, port 1, native InfiniBand, MTU 4096 |
| NIC firmware | `gh200_0`: 32.38.3056; `gh200_1`: 32.43.1014 |
| GPU PCI address | `0009:01:00.0` |
| CPU affinity | Main thread: CPU 0; proxy threads: CPUs 1–4 |
| GPU/NIC setup | Existing drivers and peer-memory support; no driver or clock changes |

GH200's coherent CPU–GPU connection matters to these results. Do not substitute
these numbers for measurements on a PCIe-connected x86 system. The network curves
also do not measure congested multi-tenant traffic, all-to-all traffic, or recovery.

## Pinned sources

| Component | Revision | Use |
| --- | --- | --- |
| [GPUNetIO](https://github.com/NVIDIA-DOCA/gpunetio) | `d30aa937093e702c0942b1733a867d5b8d47b697` | Host setup, GPU WQE posting, doorbells, completions |
| [MSCCL++](https://github.com/microsoft/mscclpp) | `215f073f755b454047a6cd550c8a13e013447895` | Actual `FifoDeviceHandle::push` and `sync` |
| [NCCL](https://github.com/NVIDIA/nccl) | `7b83616df3ae082a1f32bb74c27458bfe8153a13` (`v2.31.2-1`) | Actual 128-byte `nccl::gin::proxy::postGfd` |
| [NVSHMEM](https://github.com/NVIDIA/nvshmem) | `cffd2a5` | Reference for the reproduced 32-byte `transfer_dma` protocol |
| [KIWI](https://github.com/AMDResearch/kiwi) | `2b54dea2827612d758180fe63ce97e207bd07a99` | Reference for the CUDA SPSC queue design |

These are queue/design microbenchmarks, not full NCCL, NVSHMEM, UCCL-EP, or KIWI
library benchmarks. KIWI's upstream implementation is HIP/AMD; the measured
KIWI-style path is a small CUDA adaptation in `03-queues.cuh`. The UCCL-EP-style path
uses actual MSCCL++ device FIFO operations plus the host verbs code in
`03-network-kernel.cu`; it does not include UCCL's congestion control or full protocol.

## FIFO-only measurement

The current table uses **only `gh200_0`**. `03-fifo-bench.cu` launches 32 CTAs
of 1,024 threads: 32 warps per CTA, with only lane 0 of every warp posting.
There are 1,024 producers and 65,536 commands per producer, or **67,108,864
commands per timed launch**. This higher producer count is intended to expose
the host proxy's consumption capacity.

Each CTA reserves 116,992 bytes of unused dynamic shared memory, over half the
GH200's shared memory per SM, so at most one CTA can reside on an SM. The CUDA
occupancy API verifies that limit. The kernel records each CTA's SM ID at entry
and exit; every warmup and measured launch must have 32 distinct, unchanged SM
IDs. This verifies the requested 32-SM placement instead of assuming that a
32-CTA launch necessarily uses 32 SMs. `__launch_bounds__(1024, 1)` permits the
1,024-thread blocks. The selected SM IDs may differ between launches.

CUDA events time the kernel through its final drain. Placement verification and
its device-to-host copy happen after timing. CPU consumers check every producer's
sequence number and return credits. Each configuration runs one warmup and three
timed launches in the same process, retaining its queues, indices, and CPU
threads. Validation covers all **268,435,456 commands** across the four launches.
Per-producer validation counters occupy separate cache lines. CPU threads are
pinned to cores 1–4; no CPU or GPU clocks are locked.

`03-fifo.csv` contains 21 measurements across the seven displayed configurations.
The internal backend name `msccl` identifies the UCCL-EP FIFO row and its MSCCL++
device implementation. No NIC operation is in this timed region. The earlier
64-warp measurements, including NVSHMEM, are preserved in
[03-fifo-64warps.csv](03-fifo-64warps.csv) with their
[original harness](03-fifo-bench-64warps.cu). The [FIFO audit](03-fifo-audit.md) and
[earlier scaling checks](03-fifo-scaling.md) describe that historical configuration.

All queues have 1,024 slots **per queue**, not an equal total byte budget:

- UCCL-EP FIFO (MSCCL++ device code): one shared MPSC queue per proxy, 16-byte commands, GPU producer index
  and cached consumer index. The common host consumer checks the upstream parity
  format and publishes the consumer index after each command.
- NCCL 2.31.2: one shared MPSC queue, 128-byte descriptors. `postGfd` posts a
  synthetic valid descriptor containing the producer and sequence arguments.
  The consumer checks all 16 validity bits, clears all 16 words, and publishes
  the consumer index. Descriptor construction for an actual GIN transfer and the
  complete NCCL proxy scheduler are not timed.
- KIWI-style: one SPSC queue per producer warp, 64-byte physical slots. A command
  writes 16 bytes: two 32-bit arguments, each paired with a 32-bit sequence tag.
  Producer indices and cached credits stay in registers. A proxy polls its
  assigned queues round-robin. The CUDA store does not assume 128-bit atomicity;
  the consumer checks each 64-bit word's tag.

The NCCL case uses one CPU proxy. UCCL-EP and KIWI-style each use one,
two, and four. Command count, slot layout, credit updates, total queue memory, and
consumer work all affect the result. A smaller descriptor alone does not predict
the ordering of these rows.

## FIFO bottleneck control

The purpose of 1,024 producers is to keep the CPU consumers supplied. To check
whether additional GPU resources would still help, we kept the same 1,024
producers, command count, queues, and CPU counts, but used 64 SMs with 16 warps
per CTA. The [control CSV](03-fifo-sm-control.csv) contains three timed launches
per configuration after an in-process warmup. Every launch passed the same
sequence, count, and placement checks, this time with 64 distinct SMs.
Medians are in million FIFO commands consumed per second:

| Queue | CPU consumers | 32 SMs × 32 warps | 64 SMs × 16 warps |
| --- | ---: | ---: | ---: |
| NCCL GIN | 1 | 11.52 | 12.23 |
| UCCL-EP | 1 | 50.77 | 59.46 |
| UCCL-EP | 2 | 180.18 | 172.49 |
| UCCL-EP | 4 | 231.91 | 175.92 |
| KIWI-style | 1 | 17.70 | 17.10 |
| KIWI-style | 2 | 42.65 | 38.46 |
| KIWI-style | 4 | 78.27 | 78.92 |

Giving the producers twice as many SMs does not produce a consistent throughput
increase. KIWI's four-consumer result changes by less than 1%, while UCCL-EP
retains some variation with launch geometry and fresh process state. The main
32-SM table clearly exposes scaling with additional host proxies and queues;
this control does not establish that every row is limited exclusively by CPU
instructions. In particular, sharding also changes GPU reservation contention,
and FIFO publication and credit traffic remain part of the measurement.
The earlier 64-warp configurations are not directly comparable: their launch
shape differs, and KIWI now has 1,024 SPSC queues instead of 64.

Reproduce the control with:

```sh
python3 03-run-experiments.py --suite fifo --fifo-warps-per-cta 16 --output sm-control
```

## Network measurement

`03-prepare-network.py` adapts GPUNetIO's `gpunetio_verbs_put_bw` sample. The host
code retains connection setup, memory registration, warmup, CUDA event timing,
and receiver validation. The adaptation puts both endpoints' buffers in HBM
(the upstream bandwidth sample defaults to host memory at the receiver), disables
relaxed-ordering registration for the payload buffers, and replaces the kernel.
The original host log's block/thread calculation is not the adapted launch shape.
The updated small-message sweep packs up to eight warps into each CTA, with only
lane 0 of each warp posting. This launch shape is shared by all five curves.
`warps_per_cta` and `qps` in `03-network.csv` record each point's configuration.

Every direct path explicitly selects `GPU_SM_DB` (`-p 2`) and asserts that CPU
doorbell mode was not selected for any QP. Each QP has 2,048 SQ entries. There is
no CPU progress thread. The three message-rate modes are:

| Backend | GPUNetIO sharing scope | QPs for W warps |
| --- | --- | --- |
| `direct` | GPU | 1 |
| `direct_cta` | CTA | ceil(W / 8) |
| `direct_warp` | EXCLUSIVE | W |

The dedicated-warp mode has a single posting lane per QP, so exclusive ownership
is appropriate. All modes use `EXEC_SCOPE_THREAD`; this is different from having
all lanes cooperate to build one WQE. The per-call write/doorbell primitive and
final drain are otherwise the same. Additional QPs are created and connected
before timing. The runner checks the logged QP count and CTA packing against the
requested configuration. The single-message bandwidth sweep retains GPU scope
with one producer and one QP.

Both proxy paths use the same `libibverbs` implementation. Each proxy owns one
RC QP (512 requested send entries), keeps at most 256 writes outstanding, chains
up to 32 writes in one `ibv_post_send`, and signals the last write in each chain.
A successful completion releases the corresponding FIFO slots. Thus a kernel's
final FIFO drain also waits for its network writes to complete. The common proxy
code includes command decoding, batch bookkeeping, and CQ polling.

Two sweeps run serially:

1. **Single outstanding write:** One producer and, for a proxy backend, one CPU
   thread and QP. The producer waits after every write. Sizes are 8 B through
   16 MiB. The operation count is
   `max(512, min(8192, floor(256 MiB / size / 512) * 512))`.
2. **Eight-byte message rate:** 1–256 producer warps and 1,048,576 total writes.
   The three direct modes use the QP assignments above. Each proxy backend uses
   four CPU threads and four QPs; producers are assigned round-robin. There is no
   per-write wait in this sweep, but the final drain is included in the timing.

Each measured network process performs one full-count warmup and one full-count
timed launch. There are three independent processes per point. Setup and the
post-run validation copy are outside CUDA event timing. The receiver verifies
every byte of the final per-producer buffers, and both peers must exit
successfully. Every write from a given producer uses the same constant payload;
validation checks final data integrity, not a distinct payload for every write.
CQ completion and the final drain account for the issued writes.

The updated message-rate sweep contains 135 measurements: five paths, nine
producer counts, and three repeats. It replaces the earlier sweep that launched
one warp per CTA. The original 99 single-message bandwidth measurements are
retained; their one-producer launch shape is unchanged. QP counts intentionally
vary, so these are configuration comparisons, not equal-resource comparisons or
maximum-throughput claims. Results include the specific doorbell, batching,
sharing, and queue-polling policies above.

## Reproduce

Place the downloadable course files in `/tmp/distml-ibgda` on an aarch64 GH200
server, alongside fresh checkouts at the pinned revisions. Build and run only
in this scratch directory; the scripts do not change installed drivers.

```sh
cd /tmp/distml-ibgda
git clone https://github.com/NVIDIA-DOCA/gpunetio.git
git -C gpunetio checkout d30aa937093e702c0942b1733a867d5b8d47b697
git clone https://github.com/microsoft/mscclpp.git
git -C mscclpp checkout 215f073f755b454047a6cd550c8a13e013447895
git clone --branch v2.31.2-1 --depth 1 https://github.com/NVIDIA/nccl.git
make -C nccl/src /tmp/distml-ibgda/nccl/build/include/nccl.h CUDA_HOME=/usr/local/cuda
make -C gpunetio lib -j8 CUDA_HOME=/usr/local/cuda CUDA_ARCH=90

/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_90 \
  -I mscclpp/include -I nccl/build/include -I nccl/src/include \
  -Xcompiler -pthread 03-fifo-bench.cu -o fifo-bench

# Apply once to a fresh GPUNetIO checkout.
python3 03-prepare-network.py
make -C gpunetio/examples/gpunetio_verbs_put_bw -j4 \
  TOP_DIR=/tmp/distml-ibgda/gpunetio CUDA_HOME=/usr/local/cuda CUDA_ARCH=90
cp gpunetio/examples/gpunetio_verbs_put_bw/gpunetio_verbs_put_bw net-bench

# Compile the chapter's device-only write/atomic example.
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_90 \
  -I gpunetio/include -I gpunetio/include/device -I gpunetio/include/common \
  -I gpunetio/include/host -c 03-write-then-atomic.cu -o write-then-atomic.o
```

Both hosts need the same benchmark binaries and the GPUNetIO shared library at
`/tmp/distml-ibgda/gpunetio/lib`. Building on both works; these measurements used
the same benchmark binaries on both machines. A reachable peer IP is needed for
TCP connection setup. Payloads use the InfiniBand link.

Run the orchestrator from a machine with SSH aliases for both servers:

```sh
python3 03-run-experiments.py --suite all --output results \
  --sender gh200_0 --receiver gh200_1 --receiver-address PEER_IP
```

The script starts the receiver, waits for its ready message, starts the sender,
checks both return codes and receiver validation, and saves each network log
with its CSV row. `--suite smoke` provides a shorter validation run.
`--sizes`, `--warps`, and `--repetitions` restrict a network sweep.
`--suite fifo` runs only on `--sender` (default `gh200_0`) and does not require
a receiver address. Its defaults are `--fifo-warps 1024`,
`--fifo-warps-per-cta 32`, and `--fifo-iterations 65536`. The optional
`--fifo-binary` selects an alternate executable name.
`--rate-backends` selects among `direct,direct_cta,direct_warp,msccl,kiwi`;
`--warps-per-cta` controls the common packing (eight in the published rate sweep).
For a manual network invocation, set all five `DISTML_*` variables shown in
`03-run-experiments.py`; `DISTML_BYTES` and `DISTML_WARPS` are required by the host
adaptation.

Copy `03-network.csv` beside `03-plot.py` and run `python3 03-plot.py` to regenerate the
three PNGs. The diagram is 3,520 × 1,376 pixels; the plots are 3,200 × 1,472 pixels.

## Files

- [FIFO measurements](03-fifo.csv) and [SM-count control](03-fifo-sm-control.csv)
- [Network measurements](03-network.csv)
- [Shared queues](03-queues.cuh)
- [FIFO benchmark](03-fifo-bench.cu)
- [Network kernel and proxy](03-network-kernel.cu)
- [GPUNetIO host adaptation](03-prepare-network.py)
- [Experiment runner](03-run-experiments.py)
- [Diagram and plot generator](03-plot.py)
- [Write-then-atomic device kernels](03-write-then-atomic.cu)
- [FIFO audit findings](03-fifo-audit.md), [data](03-fifo-audit.csv),
  [benchmark](03-nvshmem-fifo-audit.cu), and [runner](03-run-fifo-audit.py)
- [FIFO scaling and process variation](03-fifo-scaling.md),
  [scaling data](03-fifo-scaling.csv), and [process repeats](03-fifo-process-repeat.csv)

The upstream sources retain their own licenses. The host adaptation modifies a
fresh checkout and retains GPUNetIO's BSD-3-Clause notices.

## Write/atomic example verification

The downloadable `03-write-then-atomic.cu` contains device kernels, not a standalone
connection-setup program. It compiled with the pinned GPUNetIO headers and CUDA
13.2. We also ran the unmodified upstream `gpunetio_verbs_put_signal_lat` sample
between both GH200s with `-p 2 -i 1024`. Both processes completed successfully
for all ten built-in sizes (1 B–16 KiB). That test exercises GPU-issued writes
followed by atomic increments, remote GPU counter polling, and the acquire fence
in a ping-pong loop. It is a mechanism smoke test; it does not independently
validate the downloadable kernel's literal value of 123. The bandwidth and
message-rate plots use the separately byte-validated write benchmark above.

To run the upstream sample after building it, start it on the receiver with
`-g 0009:01:00.0 -d mlx5_0 -p 2 -i 1024`, then start it on the sender with the same
options plus `-c PEER_IP`. Set `LD_LIBRARY_PATH` to the GPUNetIO library directory
and CUDA's `lib64` directory, as in the experiment runner.

The plotting script writes the figures to `../images/` with the `03-` prefix.
