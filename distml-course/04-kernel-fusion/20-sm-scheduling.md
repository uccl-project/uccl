---
slug: kernel-fusion/sm-scheduling
title: "SM Scheduling"
author: "Yang Zhou and the UCCL community"
description: ""
part: 4
order: 5
---

## Introduction

Overlapping communication with computation also requires deciding which GPU resources do each job. This chapter will compare SM and warp specialization, then bring scheduling, signaling, and buffer management together in an end-to-end implementation.

We will cover:

* **SM specialization vs. warp specialization:** Assigning communication and compute to separate SMs or to different warps within a thread block.
* **Balancing compute and communication:** Tuning resource allocation so the overlapping work can make progress.
* **e2e example: impl & optimization:** Implementing and profiling a baseline, tuning overlap and resource allocation, and measuring end-to-end performance.

Stay tuned for the full chapter!

<video class="block mx-auto" src="/distml/media/remy.mp4" autoplay loop muted playsinline width="480" aria-label="Remy animation"></video>
