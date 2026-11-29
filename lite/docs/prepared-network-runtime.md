# Prepare and diagnose a distributed collective

Use the [common prepare API](prepared-runtime.md) with one process per GPU.
It discovers physical hosts and GPU UUIDs independently of MPI rank order.
The lower-level [PreparedNetworkRuntime](../include/uccl_lite/runtime/prepared_network.hpp)
also accepts an explicit participating inventory. The core links neither NCCL
nor MPI; the baseline is provided by the caller.

## Candidates

| Eager candidate | Admission requirements |
| --- | --- |
| [Direct exchange](direct-exchange.md) | BF16/FP32, 2–32 logical ranks. Host sizes may differ. Local peers can use CUDA IPC; other edges require active IB, registration and GPU visibility of writes. |
| Network hierarchy | FP32, two actual hosts with four GPUs each. Each needs two NUMA pairs, full peer access, mapped host memory, cooperative launch, a compatible CUDA image and supported NIC paths. |

Logical rank order still defines AllGather outputs and ReduceScatter shards.
Inspect [rank placement](global-rank-placement.md) and [NIC mapping](network-rank-mapping.md)
for interleaved assignments or different per-process CUDA views. Distributed
graphs stay with the caller. The physical validation envelope is two hosts and
eight L4 GPUs, including unequal host populations.

## Qualification

Enable network candidates with `allowNetwork`. The distributed selector can test
hierarchy and direct independently. For a fresh exact request it compares each
eligible implementation with its own caller baseline on guarded buffers. Three
A–B–B–A rounds, two warmups and three timed calls per block give 18 samples per
side. The statistic is maximum-rank host completion, including send retirement.
Setup and data verification are outside timing. The candidate must be correct,
improve the median by more than 3%, and have its whole timing range below the
baseline range. A failing baseline is a preparation error.

Among admitted candidates the lowest median wins; ties keep hierarchy. If
different requests need both executors, the runtime rechecks winners with the
actual resources present and can update an earlier plan. Caller-only comparison
blocks release alternative executors. No candidate meeting the gate means the
caller keeps the work. The native-enabled [NCCL ABI](prepared-nccl-abi.md)
separately measures its wrapper and group/capture handoff. The
[strict distributed frontend](strict-distributed-selection.md) has no native
fallback and uses a validated direct reference instead.

## Resource calibration

Eligible hierarchy preparation can measure missing GPU/NIC paths and concurrent
transfers on private buffers before timing the collective. Set `probeResources = false`
to disable those probes when required, or provide an explicit
`UCCL_LITE_NETWORK_PROFILE`; supplied evidence is authoritative and is not
silently repaired. Disabling probing does not create evidence for an unknown
path. For standalone measurements and the profile reporter, see the
[network calibration procedure](network-calibration.md#reproduce) and
[concurrent-flow method](network-concurrent-model.md). The
[direct cost model](direct-model-calibration.md) is advisory: its prediction
errors and unknown shared resources are preserved.

## Plan cache

Set `PreparationOptions::networkPlanCache` (or
`UCCL_LITE_NETWORK_PLAN_CACHE`) **before construction** to enable persistent
eager evidence; by default it is off. Every rank supplies the same path string.
Only rank zero reads or updates the file. The cache binds the exact workload
and per-rank layout to hardware, software, transport and baseline identity.
It stores evidence per candidate, not an unconditional winner.

A cached winner runs a fresh guarded comparison. If it loses on timing, run full
qualification; if it fails correctness, evict it and retain the caller for that
prepare. A cached negative validates the baseline without initializing that
candidate. Clear the cache to search again for a gain. A malformed cache or
incorrect baseline is an error. Application pointers and graph handles are
never persisted.

## Troubleshooting

Use `placement()` and `selection(plan)` to check identities before interpreting
timings. Inspect per-candidate eligibility, correctness, selected NIC rails,
cache status and paired raw samples. An unsupported hierarchy need not exclude
direct exchange. Global fallback-only or network-disabled preparation skips
network qualification. Use `make prepared-network-check automatic-network-check
network-cache-runtime-check` to build the corresponding clients; see
[validation](validation.md) for what has actually run on hardware.
