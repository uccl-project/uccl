---
slug: ml-parallelism/pipeline-parallelism
title: "Pipeline Parallelism"
author: "Yang Zhou and the UCCL community"
description: ""
part: 3
order: 5
---

## Introduction

Pipeline parallelism assigns different model stages to different GPUs. This chapter will follow microbatches through those stages and explain how scheduling and load balance affect the time GPUs spend computing or waiting.

We will cover:

* **Stages and microbatches:** Partitioning the model and the work flowing through it.
* **Pipeline schedules:** Ordering forward and backward work across stages.
* **Bubbles and load balance:** Identifying idle time and uneven stage costs.
* **Worked example and experiments:** Implementing a pipeline and measuring its utilization and performance.

Stay tuned for the full chapter!

<video class="block mx-auto" src="/distml/media/remy.mp4" autoplay loop muted playsinline width="480" aria-label="Remy animation"></video>
