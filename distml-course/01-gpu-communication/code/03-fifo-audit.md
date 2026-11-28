# Audit of the NVSHMEM-style FIFO result

The original row described a synthetic GPU-to-CPU FIFO as “NVSHMEM IBRC
protocol.” That wording was too easy to read as NVSHMEM's RDMA throughput.
The test never executed the IBRC transport or sent data over the network.
It counted CPU-consumed command descriptors. The chapter now calls this a
**NVSHMEM-style FIFO** and separates queue handoffs from completed RDMA writes.

## Source comparison

The pinned NVSHMEM revision is
[`cffd2a512787cdd08dce21453c3296b2908ad432`](https://github.com/NVIDIA/nvshmem/tree/cffd2a512787cdd08dce21453c3296b2908ad432).
The device publication in
[`transfer_dma`](https://github.com/NVIDIA/nvshmem/blob/cffd2a512787cdd08dce21453c3296b2908ad432/src/include/non_abi/device/pt-to-pt/proxy_device.cuh#L287)
reserves 32 bytes, checks cached credits, and publishes four tagged 8-byte words.
The original reproduction preserved that structure. Inspection of its generated
PTX confirmed the atomic reservation, device fence, credit-path system fence,
and four volatile stores; the compiler did not remove the queue writes.

However, the original host consumer used four acquire loads, extracted two
synthetic arguments, and returned credits. The real AArch64
[`progress_channels` / `process_channel_dma`](https://github.com/NVIDIA/nvshmem/blob/cffd2a512787cdd08dce21453c3296b2908ad432/src/host/proxy/proxy.cpp#L515)
path polls byte tags, decodes the request, and uses three full host barriers:
after checking the base tag, before decoding the fields, and before publishing
processed credits. The real proxy also invokes the transport between the latter
two barriers. The lightweight consumer omitted those barriers and the transport.

The corrected queue benchmark includes byte-tag polling, field checks, and the
three host barriers. It still has synthetic arguments and a validation-only
consumer, so it remains a protocol microbenchmark, not an NVSHMEM library test.
Its 1,024 slots occupy 32 KiB, whereas the pinned library's
[`CHANNEL_BUF_SIZE_LOG=22`](https://github.com/NVIDIA/nvshmem/blob/cffd2a512787cdd08dce21453c3296b2908ad432/src/include/non_abi/device/transport/transport_constants.h#L18)
sets a 4 MiB channel. The common 1,024-slot configuration is another reason not
to present this result as the performance of NVSHMEM's default runtime.
It also requires a multiple of 32 commands per queue for its final credit drain;
the real library has quiet/flush machinery for other cases.

## Count and timing checks

The independent [audit benchmark](03-nvshmem-fifo-audit.cu) verifies all of these:

- Each of 64 GPU producers emits 65,536 consecutive sequence numbers, and the
  CPU observes all **4,194,304 commands** without gaps or duplicates.
- The final GPU reservation counter and CPU credit counter both equal
  **134,217,728 bytes**, exactly 32 bytes per command.
- CUDA-event, host wall-clock, and CPU-consumer timing agree. Across the audit's
  36 measured runs, the largest wall-clock minus CUDA-event difference was
  **0.0234 ms**. This rules out an early CUDA event as the explanation for the
  original high rates in these runs.
- Delaying the CPU consumer by 200 ms also extends the GPU's measured time. The
  producer cannot finish while the CPU leaves the FIFO full.
- Doubling the command count to 8,388,608 preserves the exact command/byte counts.

The [audit CSV](03-fifo-audit.csv) retains every result, including variability. For
the original 4,194,304-command workload, the medians were:

| Host consumer | `gh200_0` (million handoffs/s) | `gh200_1` (million handoffs/s) |
| --- | ---: | ---: |
| Original lightweight consumer | 27.79 | 29.84 |
| Lightweight consumer plus three full barriers | 22.96 | 17.53 |
| Byte-tag polling, decoding, and three full barriers | 17.23 | 11.85 |

These are diagnostics from the standalone audit harness, not replacement
NVSHMEM library numbers. Results varied across processes: one longer decoding
run reached 36.55 million handoffs/s. Adding barriers therefore does not justify
a universal throughput limit or explain every difference between runs.

We also corrected the main FIFO harness's warmup: the original runner warmed up
in a separate process. The revised benchmark warms up once and then times three
launches in the **same process**, reusing the queue allocations, indices, and CPU
threads. All rows in the main FIFO table are rerun with that method. No GPU or CPU
clocks are fixed, and the table reports the measured configuration, not a maximum.

The rerun also pads the per-producer validation counters to separate cache lines.
In the original harness, different CPU proxies updated adjacent counters in one
array, introducing false sharing into the multi-proxy cases. This affects the
validation overhead, not the command-count correctness. The independent NVSHMEM
audit has one CPU consumer and is unaffected by that particular issue.

## Corrected main-harness results

The earlier 64-warp rerun in [03-fifo-64warps.csv](03-fifo-64warps.csv) contains 48 measured launches, covering
all eight queue configurations on both servers. Every configuration validates
16,777,216 commands across its warmup and three timed launches. Its NVSHMEM-style
FIFO medians are **12.08** and **51.29 million handoffs/s** on `gh200_0` and
`gh200_1`, respectively.

Because that difference is large, we repeated the NVSHMEM configuration in one
additional fresh process per host, with the same in-process warmup and three
timed launches. The [six follow-up results](03-fifo-repeat-check.csv) give medians
of **51.37** and **63.83 million handoffs/s**. Both hosts used the identical
binary, with SHA-256
`948be084a8c5fa693c203898c14168e7ca6e349f46ae5be4a43bb628a434f212`.
All command and sequence checks passed again. These follow-up runs are retained
separately; they do not replace selected rows in the complete sweep.

High FIFO rates therefore still occur after correcting the consumer. The
process-to-process variation is not explained by this audit, and the table does
not establish a stable difference between the servers. The original comparison
had omitted host work, a separate-process warmup, and validation false sharing;
we corrected those issues without finding inflated operation counts. None of
these FIFO rates demonstrates that NVSHMEM IBRC matches direct IBGDA's network
throughput, because the FIFO test excludes the transport and NIC work.

The current chapter table uses 1,024 warps on `gh200_0` and omits NVSHMEM.
The audit and results above are retained as historical diagnostics; the earlier
main harness is [03-fifo-bench-64warps.cu](03-fifo-bench-64warps.cu).

## Reproduce

Build `03-nvshmem-fifo-audit.cu` with the same includes and compiler flags as
`03-fifo-bench.cu` in [03-experiments.md](03-experiments.md), then copy that executable to
both GH200s at `/tmp/distml-ibgda/nvshmem-fifo-audit`.

```sh
python3 03-run-fifo-audit.py --output 03-fifo-audit.csv
```

The `light` variant preserves the original consumer even though `03-queues.cuh` now
uses the corrected host path. `fenced` adds barriers to that lightweight path;
`decode` performs byte-tag polling and descriptor decoding. None issues RDMA.

The main-harness follow-up on each server uses:

```sh
./fifo-bench-64warps nvshmem 1 64 65536 3
```
