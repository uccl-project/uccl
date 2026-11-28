---
slug: collective-communication/nccl
title: "NCCL"
author: "Yang Zhou and the UCCL community"
description: "Introduce collective semantics and the NCCL communication stack."
part: 2
order: 3
---

## Collective primitives

<!-- TODO: Write this section. -->

## Communicators and execution

<!-- TODO: Write this section. -->

## Algorithms and transports

<!-- TODO: Write this section. -->

## Numerical error in Ring Allreduce

In NCCL's Ring Allreduce, each chunk accumulates contributions in ring order [^1]. The order matters for floating-point sums because each addition can round away a small contribution. For example, in FP32, `(1e8 + 1) + (-1e8)` gives `0`, while `(1e8 + (-1e8)) + 1` gives `1` [^2].

## Measurement and debugging

<!-- TODO: Write this section. -->

## References

[^1]: NVIDIA. *NCCL*, Ring Allreduce implementation (`runRing`). <https://github.com/NVIDIA/nccl/blob/master/src/device/all_reduce.h>
[^2]: NVIDIA. *Floating Point and IEEE 754*, “Operations and Accuracy.” <https://docs.nvidia.com/cuda/archive/12.3.0/floating-point/index.html#operations-and-accuracy>
