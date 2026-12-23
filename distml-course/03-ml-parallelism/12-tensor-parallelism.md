---
slug: ml-parallelism/tensor-parallelism
title: "Tensor Parallelism"
author: "Yang Zhou and the UCCL community"
description: ""
part: 3
order: 2
---

## Introduction

Tensor parallelism (TP) aims to address the most basic issue: what if the GEMM operation is too big to fit into a single GPU (especially considering other model states during training)? 
It shards the GEMM input across mutiple participant GPUs to reduce per-GPU HBM consumption, and running collectives to just-in-time bring needed input shards into each GPU. 
Because multiple GPU collaborately compute the same GEMM operation, it also vastly accelerates the GEMM operations compared to using a single GPU. 

This chapter will go over several commonly used concepts in TP, such as column and row parallel, how partitioned GEMM computation interact with different collectives (RS, AG, AR, etc), how TP fits into a LLM layer during forward and backward, a commonly used optimization Megatron SP atop of TP, the TP performance and compute-communication trade-offs on real hardware over NVLink. 


## 
##
##
##

## Remark

TP is a critical building block for both LLM training and serving, therefore it has been supported by various kernel libraries such as NV Cutlass (cite), Tri Dao's Quack (cite), and mKernel (cite). 
In the later kernel fusion part of this course, we will revisit TP implementation and learn how to totally hide the communication overhead with tile-level overlapping in fused kernels like mKernel. 
