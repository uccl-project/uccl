---
slug: collective-communication/primitives
title: "Collective Primitives"
author: "Yang Zhou and the UCCL community"
description: ""
part: 2
order: 1
---

## Introduction

Collective primitives such as AllReduce, AllGather, and ReduceScatter are widely used to build LLM training and serving systems to exchange and combine data across distributed GPUs. 
For example, if every GPU wants to get the sum of gradients from all participant GPUs, an AllReduce will be the collective primitive to use. 
These primitives represent a set of well-defined operations and effectively hide the implementation details from upper-layer LLM infra developers. 
Under the hood, collective primitives are basically a series of GPU communication operations (ie, NVLink and RDMA operations we covered in the last part of the course) + a series of data copy and reduce operations. 
This chapter will talk about what the interface and semantics of these primitives look like, and how to correctly use the collective primitives from the mostly-used NCCL library. 

## Common Interface

Using NCCL allreduce in python as an example. Touching on the several bullet: 
* It is running as a normal GPU kernel, kernel start and end mean the collective start and end (and corresponding source buffer can be reused and dest buffer can be read). 
* The input size must be a variable stored in the host CPU, rather than stored in the GPU HBM. Therefore, if the input size is only determined by some GPU compute kernel, one need to call a cudaSynchronize(Device) to read that size into CPU and then call the NCCL collective. In torch, that's usually the `.item()`, `.cpu()` functions. Thus, when handling dynamic inputsize, NCCL collectives are not compatible with CUDA graph. 
* The input size from different ranks must be the same. 
* The input data must stored in GPU HBM, not CPU memory or GPU smem. 

## Copy-Only Collectives

Draw a single diagram with three pieces each for one collective in Broadcast, AllGather, and AlltoAll: in each piece, with 4 ranks each with a value 1, and draw how each collective works for these value 1. 

Broadcast, AllGather, and AlltoAll are commonly-used copy-only collectives, which does not involve reduce operations, thus implementable in a SM-free manner. 
Mentioning it is possible to make it SM-free, there is a recent paper from NVIDIA & Torsen from ETH. Talk about that paper briefly and what is their main techniques in two bullets. 

AllGather operation is probably used more often, especially in the FSDP forward process where it prefetch model weight from other GPUs. 

## Reduce Collectives

Draw similar diagram. 

Reduce, AllReduce, and ReduceScatter are the more complex collectives, mostly because they invovle reduce operations, therefore they need GPU SMs for the compute. 

AllReduce and ReduceScatter are used very offten. 
AllReduce typically happen when you need to apply tensor parallelism (TP) to collaborately compute a GEMM across multiple GPUs. 
ReduceScatter is heavily used in the FSDP backward process where you need each GPU to get its own shard of fully reduce weight gradients. 

## BusBw and AlgoBw

BusBw calculates the limiting hardware bandwidth for the specific collectives. 
For example, in 2 H100x8 DGX nodes, each H100 has 450GB/s NVLink (practically achievable 350GB/s) and 50GB/s RDMA bandwidth. 
* For alltoall, after it finishes, 1 unit of data will have 7/15 going to the GPUs in the same DGX box, while 8/15 going to GPUs in the other DGX box. Thus the 8/15 portion of the data tranmission is the system bottleneck which runs at 50GB/s, thus the actually max BusBw achievable is 50GB/s / (8/15) ~= 94GB/s.
* For allreduce, after it finishes, do similar analysis

AlgoBw calculates xxx

BusBw and AlgoBw calculation for these primitives: their relationship between these two for different collectives. Put it into a table for cleaner and more structured view. 

## NCCL Python Ops

Talk about how to use NCCL Python Ops, touching on the following points: 
* Async and sync
* In-place or out-of-place
* SendRecv primitive: must match the order between send and recv. 

## Remark

Collective primitives are great abstraction to simplify building distributed ML systems. However, as we will talk more in later chapters of NCCL and DeepEP, regular collective primitives also sacriface efficiency for emerging MoE workloads in some cases. 
Nevertheless, collective primitives are widely used in ML workloads, so we will look at their specific implementation algorithms in the next chapter. 
