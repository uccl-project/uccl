---
slug: gpu-communication/congestion
title: "Congestion"
author: "Yang Zhou and the UCCL community"
description: "Understand how shared network resources shape distributed training performance."
part: 1
order: 5
---

## Introduction

Manging RDMA network fabric at scale is challenging, especially when handling network congestion and network device failure (both fail-stop and grey failure). 

Single-path congestion control does not work now. 

PFC is like a ghost and can unexpectedly tempor with your random job performance. 

## Traffic patterns and contention

## Flow and congestion control

## Balancing traffic across paths

## Does scale-up domain have congestion?

## Troubleshooting

https://uccl-project.github.io/posts/debug-nccl/

### What to measure

PFC counters

### Correlating symptoms

### Faults and degraded links
