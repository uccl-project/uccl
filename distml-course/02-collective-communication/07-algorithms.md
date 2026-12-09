---
slug: collective-communication/algorithms
title: "Collective Algorithms"
author: "Yang Zhou and the UCCL community"
description: ""
part: 2
order: 2
---

## Introduction

Collective primitives specify how to call these collective communication operations, while collective algorithms determine how data moves between GPUs. 
Because of the high complexity of GPU server topology (as shown in the [topology chapter](/distml/gpu-communication/topology/)), collective algorithms 

This chapter will compare communication schedules and explain how message size and hardware topology affect the choice of algorithm.

We will cover:

* **Ring algorithms:** Organizing transfers around a ring and following the data through each step.
* **Tree algorithms:** Moving and combining data through a tree.
* **All-to-all algorithms:** Scheduling exchanges between every pair of ranks.
* **Topology-aware scheduling:** Mapping communication onto the available GPU and network links.
* **Communication cost models:** Comparing latency, transferred bytes, and bandwidth requirements.
* **Bottleneck analysis:** Identifying whether NVLink or RDMA limits collective throughput from link capacity and communication volume.

Stay tuned for the full chapter!

<video class="block mx-auto" src="/distml/media/remy.mp4" autoplay loop muted playsinline width="480" aria-label="Remy animation"></video>
