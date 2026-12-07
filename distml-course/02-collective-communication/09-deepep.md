---
slug: collective-communication/deepep
title: "DeepEP"
author: "Yang Zhou and the UCCL community"
description: ""
part: 2
order: 4
---

## Introduction

Expert parallelism needs to move tokens to their assigned experts and return the results. This chapter will use DeepEP to connect that dispatch-and-combine pattern to its communication implementation and performance tradeoffs.

We will cover:

* **Dispatch and combine:** Following tokens and results through the interface.
* **Communication architecture:** Understanding how DeepEP organizes communication within and across nodes.
* **Throughput, latency, and overlap:** Comparing the goals of different workloads and the opportunities to overlap work.
* **Worked example and experiments:** Walking through the implementation and measuring its behavior.

Stay tuned for the full chapter!

<video class="block mx-auto" src="/distml/media/remy.mp4" autoplay loop muted playsinline width="480" aria-label="Remy animation"></video>
