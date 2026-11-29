# Archived experiments and measurement provenance

The working tree keeps the benchmark harnesses and seven offline test fixtures.
The [v1 evidence bundle](https://github.com/zhongjiechen/uccl-zhongjie-dev/releases/tag/lite-benchmarks-v1) supplies the [published figures](../benchmarks/results.md), their inputs and the renderers as one download. Raw run logs,
trace dumps, old figure variants, frozen source copies, packaged wheels and
superseded progress reports were removed from the source distribution.

The [complete pre-cleanup tree](https://github.com/zhongjiechen/uccl-zhongjie-dev/tree/cea1faf6473fc76b5bd192db025f5291169d3b58/lite) retains those records at commit
`cea1faf6473fc76b5bd192db025f5291169d3b58`. Links to removed evidence resolve to that immutable revision.
Restore a historical runner and its inputs together when reproducing an old
experiment; its configuration and timings do not qualify current source.

| Archived material | Interpretation retained |
| --- | --- |
| Raw benchmark and integration runs | Hardware, dtype, timing scope, repetitions, correctness and negative results belong to each recorded configuration. |
| Frozen four/eight-rank joint fixtures and CE trials | Historical candidates; current joint harness and independent reference remain buildable. |
| vLLM/PCIeCCL serving experiment | Quality acceptance was not met; it does not establish a quality-preserving serving improvement for UCCL Lite. |
| Early strict-runtime and optimization journals | Superseded by the [current capability matrix](topology-runtime-status.md); failures and regressions remain in Git history. |
| Older plots and integration wheel | Historical presentation/package artifacts, not current binaries or calibration evidence. |

Current results still have explicit limits. CPU-router benefit depends on the
exact size, layout and topology; it is not a universal win over NCCL. Direct
cost-model observations include sizeable prediction errors; the model never
replaces measured admission. The [calibration report](direct-model-calibration.md)
retains those errors and its measurement scope.

See [benchmark inputs and reproduction](../benchmarks/README.md),
[current runtime capabilities](topology-runtime-status.md), and
[validation](validation.md). New run outputs and binary artifacts belong in
`build/`, outside source directories.

## Historical benchmark scripts

The old eight-L4 GPU/SHM plots, compact-transfer, packet AllGather, duplex,
full-refresh and ReduceScatter recovery runs, and earlier four-L4 and multi-node
comparison plots used inputs removed from the current source distribution.
Their runners, summarizers and renderers are in the [archived scripts directory](https://github.com/zhongjiechen/uccl-zhongjie-dev/tree/cea1faf6473fc76b5bd192db025f5291169d3b58/lite/scripts),
next to the [matching datasets](https://github.com/zhongjiechen/uccl-zhongjie-dev/tree/cea1faf6473fc76b5bd192db025f5291169d3b58/lite/benchmarks/data).
Use that checkout for commands quoted in the dated records. To regenerate the
figures published here, use the [current renderer commands](../benchmarks/README.md#regenerate-the-benchmark-figures).

## Earlier runtime design notes

The [local preparation guide](prepared-runtime.md) and
[distributed preparation guide](prepared-network-runtime.md) describe the
current contracts. For the original measurements, negative results, checker
arguments and development logs, use the notes at the revision before consolidation:

- Local [selection](https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/87080ba56a0c0f671e7774a098185b1b502a9a47/lite/docs/prepared-local-runtime.md),
  [dtypes](https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/87080ba56a0c0f671e7774a098185b1b502a9a47/lite/docs/scalar-runtime.md) and
  [graph qualification](https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/87080ba56a0c0f671e7774a098185b1b502a9a47/lite/docs/prepared-graphs.md).
- Distributed [candidate selection](https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/87080ba56a0c0f671e7774a098185b1b502a9a47/lite/docs/network-candidate-selection.md),
  [resource calibration](https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/87080ba56a0c0f671e7774a098185b1b502a9a47/lite/docs/automatic-network-calibration.md) and
  [cache checks](https://github.com/zhongjiechen/uccl-zhongjie-dev/blob/87080ba56a0c0f671e7774a098185b1b502a9a47/lite/docs/network-plan-cache.md).

## Local-only records

Uncommitted local measurements were moved to the ignored
`build/cleanup-local-archive/` directory rather than discarded. These files
were never part of the published Git archive. References to local-only GPU
reduction/overlap trials and the local strict comparison report lead here;
the associated design notes retain their conclusions and limitations.
