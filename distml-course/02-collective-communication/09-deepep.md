---
slug: collective-communication/deepep
title: "DeepEP"
author: "Yang Zhou and the UCCL community"
description: ""
part: 2
order: 4
---

## Introduction

Frontier LLMs are all Mixture-of-Expert models, where a small on-GPU router decides which expert each token's activation should go to for FFN computation. 
The weight of these expert occupies the majority of the model weight, eg, ~98% for the KIMI k3. 
Because of the big expert size, we must place different experts onto different GPUs, thus incurring expert communications. 

Expert communication is a fun and challenging topic in LLM infra, both training and serving. 
It is fun because it has asymmetric and somewhat chaotic communication pattern, unlike regular collective communication where each GPU send and receive the same amount of data. 
It is challenging because the destination rank of each token depends on GPU computation in an online and unpredictable manner, each token is only a few KB stressing the network IO operation limit, and expert load imbalance could easily destroy training and serving effiency. 

Until Feb 2025, the public does not have a good knowledge of how to efficient expert communication. 
Then DeepSeek AI released their expert communication library called DeepEP (v1), which elegantly solves expert communication with GPU-initiated networking or IBGDA. 
DeepSeek continued upgrading DeepEP to V2 in Apr 2026, V2.5 in Sep 2026, and recently V2.6 in Nov 2026. 
DeepEP is becoming the de facto standard for expert communication in open-source training and serving framework, and arguably the most efficient way. 
This chapter will dive into how DeepEP works in different scenarios, and how it moves beyond just expert communication. 

## DeepEP V1

### High-Throughput Mode

### Low-Latency Mode

## DeepEP V2

**NVSHMEM IBGDA → NCCL GIN**

**Unified HT and LL**
It basically removes zero-SM LL EP support. 

**Reducing SM usage** 
Note that this is achieved by doing less message aggregation, but rely on the high message processing rate in modern RDMA NIC to reduce the GPU SM overhead. 

**GEMM-friendly token layout**

## DeepEP V2.5 and V2.6

**Dynamic expert replication**

## UCCL-EP: Portable DeepEP

For a long time being (before UCCL-EP or Dec 2025), DeepEP v1 can only run on NVIDIA GPUs + NVIDIA NICs, because it relies on the IBGDA technique that was only available for NVIDIA. 
UCCL-EP breaks the constraint by implementing efficient proxy-based IBGDA, and support a variety of GPU and NIC vendors such as NV, AMD, Broadcom, AWS EFA, Intel. 

In particular, UCCL-EP proxy threads enforce ordering that are needed for DeepEP, through a software approach (refer to the corresponding previous chapter). This make it be able to run DeepEP efficiently on AWS EFA NICs for the first time worldly. 


## Remark

Kudos to DeepSeek AI for contributing such an amazing library for the challenging expert communication. 
Beyond DeepEP, DeepSeek also releases DeepGEMM that are also widely used for serving, along with its MegaMoE that fuses GroupGEMM and EP communication within a NVLink domain. 
