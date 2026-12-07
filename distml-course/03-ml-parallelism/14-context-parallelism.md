---
slug: ml-parallelism/sequence-context-parallelism
title: "Context Parallelism"
author: "Yang Zhou and the UCCL community"
description: ""
part: 3
order: 4
---

## Introduction

Context parallelism distributes long-context attention across GPUs. This chapter will explain which data is partitioned, how attention obtains information from other ranks, and what the partitioning means for memory use and communication.

We will cover:

* **What is partitioned:** Dividing the context and its associated tensors across ranks.
* **Attention across ranks:** Organizing the communication needed to compute attention.
* **Memory and communication tradeoffs:** Comparing memory savings with additional data movement.
* **Worked example and experiments:** Implementing distributed attention and measuring its costs.

Stay tuned for the full chapter!

<video class="block mx-auto" src="/distml/media/remy.mp4" autoplay loop muted playsinline width="480" aria-label="Remy animation"></video>
