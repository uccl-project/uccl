---
slug: kernel-fusion/tile-level-overlapping
title: "Tile-Level Overlapping"
author: "Yang Zhou and the UCCL community"
description: ""
part: 4
order: 2
---

## Introduction

Tile-level overlapping starts the next step as smaller pieces of data become ready. This chapter will move from whole-batch scheduling to a producer–consumer pipeline and examine the synchronization and scheduling choices it requires.

We will cover:

* **Tensor tiling and data readiness:** Dividing tensors into tiles and tracking when each tile is available.
* **Producer–consumer pipelines:** Connecting computation and communication at tile granularity.
* **Fine-grained synchronization:** Coordinating the handoff between producers and consumers.
* **Tile size and scheduling:** Balancing synchronization overhead, resource use, and overlap opportunities.
* **Performance measurement:** Measuring whether finer-grained overlap reduces total execution time.

Stay tuned for the full chapter!

<video class="block mx-auto" src="/distml/media/remy.mp4" autoplay loop muted playsinline width="480" aria-label="Remy animation"></video>
