---
slug: kernel-fusion/signaling
title: "Signaling"
author: "Yang Zhou and the UCCL community"
description: ""
part: 4
order: 3
---

## Introduction

Overlapping computation and communication requires knowing when data is ready. This chapter will explain how GPU kernels signal progress and how communication hardware can help notify multiple GPUs.

We will cover:

* **Tile readiness:** Signaling that a tile is ready for the next computation or transfer.
* **NVLS offloading for signaling:** Using NVLink SHARP (NVLS) [^1] multicast increments and local arrival counters to coordinate GPU barriers.

Stay tuned for the full chapter!

<video class="block mx-auto" src="/distml/media/remy.mp4" autoplay loop muted playsinline width="480" aria-label="Remy animation"></video>

## References

[^1]: NVIDIA. *CUDA Programming Guide*, “Virtual Memory Management,” multicast barrier example. <https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/04-special-topics/virtual-memory-management.html>
