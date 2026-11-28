---
slug: kernel-fusion/sm-scheduling
title: "SM Scheduling"
author: "Yang Zhou and the UCCL community"
description: "Divide compute and communication work across SMs or across warps within a thread block."
part: 4
order: 5
---

## SM specialization vs. warp specialization

With SM specialization, some SMs run communication work while others run compute. With warp specialization, warps in the same thread block can take on different roles, such as moving the next tile and computing on the current one.

## Balancing compute and communication

<!-- TODO: Write this section. -->

## e2e example: impl & optimization

<!-- TODO: Profile the baseline, tune overlap and resource allocation, and measure end-to-end performance. -->
