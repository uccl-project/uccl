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
Because of the high complexity of GPU server topology (as shown in the [topology chapter](/distml/gpu-communication/topology/)), collective algorithms need to be topology-aware for highest efficiency. 
Commonly-used collective algorithms include ring, tree, PAT, and direct alltoall. 

Collective algorithms also have a big impact on the numeric errors for reduction collectives on low-precision float numbers. The root cause is because of the non-associativity of floating-point arithmetic. 
This especially becomes critical in long-step pretraining process. 

## AllReduce algorithms

AllReduce can be viewed as a ReduceScatter + an AllGather. Thus here, we mainly focus on how to efficiently implement AllReduce. 

### Ring

Explain how it works with diagram, similar to setup in https://docs.google.com/presentation/d/14wUo9irW0lWZOlH5710Iay1VhGRB4XQNFOISBqNLyn0/edit?slide=id.g3a8ddcb4c77_0_10#slide=id.g3a8ddcb4c77_0_10

Mention it might have long latency for small message with large number of GPUs. 

It usually has the worst numercis. 

### Tree

Explain how it works with diagram, similar to setup in https://docs.google.com/presentation/d/14wUo9irW0lWZOlH5710Iay1VhGRB4XQNFOISBqNLyn0/edit?slide=id.g3a8ddcb4c77_0_10#slide=id.g3a8ddcb4c77_0_10

Mention it is better than ring when handling large number of GPUs

### PAT

Explain how it works with diagram, similar to setup in https://docs.google.com/presentation/d/14wUo9irW0lWZOlH5710Iay1VhGRB4XQNFOISBqNLyn0/edit?slide=id.g3a8ddcb4c77_0_10#slide=id.g3a8ddcb4c77_0_10

Mention where it is good at. 

### Direct AlltoAll

Explain how it works with diagram, similar to setup in https://docs.google.com/presentation/d/14wUo9irW0lWZOlH5710Iay1VhGRB4XQNFOISBqNLyn0/edit?slide=id.g3a8ddcb4c77_0_10#slide=id.g3a8ddcb4c77_0_10

It has the best numercis, but stress test the network. 
Mention that direct AlltoAll has very high requirement on the underlying network, typically requiring efficent multi-pathing transport like MRC or UCCL. 

### Numeric Precisions

Do a simple simulation to simulate the l2 error of doing allreduce in FP32 in ring, tree, pat, and direct alltoall, compare to the baseline FP64.

## Broadcast and Reduce

Butterfly Shuffle Tree: shfl.sync ().

Two tree broadcast: https://en.wikipedia.org/wiki/Two-tree_broadcast

## Remark

Collective algorithms often appear in technical interviews as some sort of brain teaser, and their implementation is also quite error-prune during interviews. This chapter might be a good starting point for people who need to preopare such interviews. 
In real-world engineering, fortunately, implementing these collective algorithms correctly are no longer a issue when using frontier LLM coding models. 
Instead, more challenging issues happen more in numerics trade-off, hang debugging, irregular collectives, and fault tolerance. 
We will cover these topics in the following three chapters. 
