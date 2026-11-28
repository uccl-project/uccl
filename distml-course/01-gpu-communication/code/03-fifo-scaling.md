# FIFO scaling and variation between processes

Measured on November 27, 2026, with the unchanged `fifo-bench` executable used
for the earlier 64-warp FIFO table. These follow-up measurements are kept
separate from that table. All 126 timed launches passed sequence and count
validation. No RDMA operations are performed by these tests.

## GPU producers versus CPU consumers

The [scaling CSV](03-fifo-scaling.csv) contains 72 measurements: two servers, four
producer counts, three consumer counts, and three timed launches. Each
configuration uses a fresh process, one in-process warmup, and three timed
launches that reuse allocations and queue indices. Each producer submits 65,536
commands per launch. Launches use one active lane in each 32-thread CTA.

The current chapter table uses 1,024 warps on one server. The measurements below
retain the earlier one-warp-per-CTA launch and source in
[03-fifo-bench-64warps.cu](03-fifo-bench-64warps.cu).

The backend named `msccl` uses the MSCCL++ device posting implementation for the
chapter's UCCL-EP FIFO row. Each CPU consumer owns a separate shared FIFO, and
producer warps are assigned round-robin. Thus adding consumers also shards the
producer-side reservation counters and increases the total queue capacity.

Each entry below is a median in million commands consumed per second:

| Server | Producer warps | 1 CPU consumer | 2 CPU consumers | 4 CPU consumers |
| --- | ---: | ---: | ---: | ---: |
| `gh200_0` | 32 | 20.02 | 20.25 | 20.53 |
| `gh200_0` | 64 | 40.72 | 40.58 | 41.46 |
| `gh200_0` | 128 | 41.07 | 78.88 | 76.47 |
| `gh200_0` | 256 | 67.28 | 83.86 | 84.06 |
| `gh200_1` | 32 | 20.61 | 20.73 | 21.24 |
| `gh200_1` | 64 | 38.23 | 40.59 | 39.19 |
| `gh200_1` | 128 | 41.99 | 75.54 | 74.56 |
| `gh200_1` | 256 | 68.07 | 79.96 | 90.83 |

Doubling from 32 to 64 producers approximately doubles throughput, while adding
consumers at either producer count has little effect. At 128 producers, two
consumers outperform one. This supports a producer-side limitation in the
64-warp configuration; it does not establish that additional CPU consumers are
generally ineffective. The experiment does not separate the benefits of CPU
parallelism from reduced contention across independent queues.

The pinned [device posting implementation](https://github.com/microsoft/mscclpp/blob/215f073f755b454047a6cd550c8a13e013447895/include/mscclpp/fifo_device.hpp)
reserves a slot using a device atomic, checks cached credits, and publishes the
16-byte command using a system-release store. More CPU consumers do not remove
that producer work. We did not isolate which instruction or hardware resource
sets the observed rate, so an atomic or fence bottleneck remains a hypothesis,
not a measured conclusion.

## Variation between fresh processes

The [KIWI repeat CSV](03-fifo-process-repeat.csv) contains 54 measurements: three
independent processes per server and consumer count, with one warmup and three
timed launches in each process. All cases use 64 producer warps. Each process
median is in million commands consumed per second:

| Server | CPU consumers | Process 1 | Process 2 | Process 3 |
| --- | ---: | ---: | ---: | ---: |
| `gh200_0` | 1 | 18.84 | 17.70 | 19.91 |
| `gh200_0` | 2 | 32.72 | 41.91 | 33.42 |
| `gh200_0` | 4 | 92.63 | 133.75 | 143.00 |
| `gh200_1` | 1 | 20.99 | 19.88 | 21.42 |
| `gh200_1` | 2 | 30.07 | 33.92 | 32.76 |
| `gh200_1` | 4 | 140.51 | 155.20 | 140.10 |

The earlier 64-warp table's 130.81 versus 159.58 Mops/s for four KIWI consumers came from
one process on each server. The additional process medians vary considerably,
and their ranges overlap. They do not establish a fixed server-level speedup.
The UCCL-EP four-consumer ordering also reverses: the original table has 40.44
versus 40.49 Mops/s, while the follow-up at 64 warps has 41.46 versus 39.19.

Read-only topology checks found the same GH200 GPU and 72-core Neoverse-V2 CPU
configuration on both servers, with CPU cores on NUMA node 0 and GPU memory on
node 1. Threads are pinned, but CPU/GPU clocks are not locked. Clock behavior,
cache/coherence state, and allocation placement are possible contributors; this
experiment did not isolate them, so none is established as the cause. NIC
firmware differences cannot explain these FIFO-only measurements because no
NIC is involved.

The network figures measure `gh200_0` sending to `gh200_1`. They do not contain
a reverse-direction comparison from which to infer a network throughput
difference between the servers.

## Reproduce

Use the binaries and setup in [03-experiments.md](03-experiments.md). On each server,
run the following in `/tmp/distml-ibgda`, without overlapping benchmark processes:

```sh
for warps in 32 64 128 256; do
  for consumers in 1 2 4; do
    ./fifo-bench-64warps msccl "$consumers" "$warps" 65536 3
  done
done

for process in 1 2 3; do
  for consumers in 1 2 4; do
    ./fifo-bench-64warps kiwi "$consumers" 64 65536 3
  done
done
```

The two hosts may run their local FIFO tests independently. No CPU/GPU clock
settings, drivers, or installed libraries were changed.
