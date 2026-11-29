---
slug: gpu-communication/congestion
title: "Congestion"
author: "Yang Zhou and the UCCL community"
description: ""
part: 1
order: 5
---

## Introduction

Manging RDMA network congestion at scale is challenging, especially when handling network congestion and network device failure (both fail-stop and grey failure). 
These RDMA network congestion keeps happening and bothering large training jobs (TOAI: cite OpenAI MRC blog and paper, Meta sigcomm'24 paper, Alibaba sigcomm'24 paper); I think one of the key reasons is because networking vendors keep the wrong design decisions from the old CPU era, such as single-path congestion control, lossless network with PFC (priority flow control). 

CPU workloads are fundamentally different from GPU workloads in that 
* CPU traffic pattern is sporadic, while GPU traffic is bursty in a synchronized way (ie, all GPUs starting RDMA write at the same time).
* GPU workloads cares more about big-message transfer time than the small-message latency.
* GPU workloads are very sensitive to 99th network performance. 

I would like to mention AWS EFA has pioneered in bring multi-path RDMA transport called SRD (Cite SRD) in their prioprotery EFA RDMA NICs. 
OpenAI MRC then also applies multi-pathing idea into commedity RDMA NICs from NVDIA, Broadcom, and AMD. 
Without further ado, let's look at why congestion can happen, how multi-pathing can solve it, how to troubleshoot RDMA performance issues in practice, and finally know a bit about whether NVLink scale-up domain has congestion. 

## Why Congestion Hppens?

Flow collision: put a figure like the one in https://openai.com/index/mrc-supercomputer-networking/ and the one in slide 6 in https://docs.google.com/presentation/d/1LQxZzxghRmua4FkfQjWu69wXy9hrs9V_tXrXt_DT-F4/edit?slide=id.g3b7ab14cd65_0_28#slide=id.g3b7ab14cd65_0_28. one-two para

PFC backpressure and cause huge blast radius: one para

Bad switch or NIC: one para

Mis-tuned CC in NIC: one para, maybe you can refer to the HPCC sigcomm paper. 

Although it reads bold, my take is the following, 
* Single-path congestion control does not work for GPU networking. 
* PFC is like a ghost and can unexpectedly degrading random job performance especially in the event of hardware failure or malfunction. 

## Multi-Pathing

**OpenAI MRC:**
Two paragraph summarize of how it works, then refer to https://uccl-project.github.io/posts/openai-mrc/ for details

**UCCL-Tran:**
One paragraph summarize of how it works, then refer to https://www.usenix.org/system/files/osdi26-zhou-yang.pdf and https://github.com/uccl-project/uccl for details.

## Troubleshooting

Measurement first: PFC counters

Leveraging advanced per-flow or per-packet tracing tools. I remember broadcom has one? Does NVIDIA has too? 

Tunning NCCL parameters: summarize some important knows here, and refer to https://uccl-project.github.io/posts/debug-nccl/ for details. 

## NVLink Congestion?

Two paragraph: Refer to https://djapg7v42ea9q.cloudfront.net/pdf/hotnets26-final29.pdf and https://djapg7v42ea9q.cloudfront.net/pdf/hotnets26-final216.pdf
