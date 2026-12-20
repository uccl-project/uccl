---
slug: collective-communication/fault-tolerance
title: "Fault Tolerance"
author: "Yang Zhou and the UCCL community"
description: ""
part: 2
order: 5
---

## Introduction

Real-world large-scale training job fail almost everyday. 
For example, based on a Meta's recent blog (https://engineering.fb.com/2026/10/19/data-center-engineering/inside-prometheus-meta-gigawatt-scale-supercluster/ (to AI, make it a reference)), a 10k-GPU job would fail every 5.4 hours, while a 100k-GPU job would fail every 32 minutes.
Note that these failure do not necessarily mean hardware malfunction (that typically need NVIDIA's involvement to fix or replace), but they also include software issues such as CUDA runtime bugs, GPU kernel hangs, or even RDMA networking errors (eg, because of severe congestion). 

There are many fancy fault-tolerant design in traditional distributed systems such as Paxos and Raft, but they are not appliable to GPU systems as no one wants to spend double or tripple GPUs caused by replication. 
The failure recovery strategy in GPU systems is remarkably simple: just replacing the failed GPUs with new ones, let the new ones load from latest checkpoint, then restart from there. 
For collectives, any failed GPU rank could cause a collective communication appear to stall, and leave other ranks waiting and prevent the whole job from making progress. 
This chapter will cover how to detect that situation, stop the affected communication, and rebuild the communication group after a failure. 

## Fault-Tolerant Training

Based on the meta blog: inside a NVL72 rack, we have eight of them as standby for fast recovery, and load latest checkpoint. etc

PAFT, checkpointing


## Stall Detection

Pytorch seems to have a collective hang detection thread. 
Any nccl hang detection thread? 

## Abort In-flight Collectives

Abort the ongoing kernel cooperatively. 

Basically, when the GPU kernel is waiting for networking events (such as data readyness), it should also busy poll a `AbortFlag` that can be set by the host CPU to indicate aborting. 

## Communicator Recovery

NCCL grow and shrink APIs. 

Rebuilding communicator: need to be fast. 

## Remark

While failure happens everywhere in large-scale pretraining jobs, how to handle them was usually not clear in the public. 
This chapter based on public materials tries to unveil the curtain of fault-tolerant pretraining in the context of collective communication. 

