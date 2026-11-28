---
slug: kernel-fusion/signaling
title: "Signaling"
author: "Yang Zhou and the UCCL community"
description: "Signal when a tile is ready and use NVLink SHARP (NVLS) to notify multiple GPUs."
part: 4
order: 3
---

## Signaling that a tile is ready

<!-- TODO: Write this section. -->

## NVLS offloading for signaling

With NVLink SHARP (NVLS) [^1], a GPU can signal its arrival at a barrier with one multicast increment. NVSwitch distributes the increment to the participating GPUs, and each GPU can poll its local arrival counter.

## References

[^1]: NVIDIA. *CUDA Programming Guide*, “Virtual Memory Management,” multicast barrier example. <https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/04-special-topics/virtual-memory-management.html>
