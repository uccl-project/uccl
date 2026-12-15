---
slug: collective-communication/nccl
title: "NCCL"
author: "Yang Zhou and the UCCL community"
description: ""
part: 2
order: 3
---

## Introduction

NCCL (NVIDIA Collective Communication Library) turns collective primitives and algorithms into communication kernels running across GPUs. 
It is the central cornel stone of multi-GPU communication for LLM training and serving workloads, and this is not only for NVIDIA GPUs, but also for AMD GPUs, as AMD's RCCL is literately a porting of NCCL on AMD architecture. 

However, personally I think NCCL is not a good-written library, and wheneven possible, we should replace it with a better-engineered communication library like MSCCLPP. 
Nevertheless, NCCL is still widely-used and thus learning its internals would greatly help real-world trouble-shooting. 
This chapter will cover the following topics in the NCCL implementation: 
overall architecture (communicator, semi-persistent kernel + host proxy), kernel-proxy interaction (shared step variables), kernel primitives (to compose collective algorithms), proxy operations (ready-to-write signal, RDMA write and write-with-imm), and finally an alternative/better architecture for NCCL (GPU-initiated networking or GIN). 

We will not cover the lengthy topology and path discovery, misleading environmental variable configuration, or misterious algorithm auto-tuning process in NCCL, as I believe these are wrong practice in the NCCL design, and should be made clear rather than lengthy, misleanding, and misterious. 

## Overall Architecture

Communicator
* One communicator corresponds to one GPU and one host proxy thread

Semi-persistent kernel + host proxy
* For NVLink communication, host proxy allocate transport scratch buffer and setup the CUDA IPC for these scratch buffer. Then the kernel will be responsible for read and write across NVLink
* For RDMA communication, host proxy allocate transport scratch buffer, register buffers on the RDMA NICs, then collaborate with the collective semi-persistent kernel to finish the collective operations. 
  * It involves buffer reuse and free-up
  * NCCL channels and how does it map to QPs and SMs. Give an example on how to use multipel channels to saturate both RDMA and NVLink bandwidth when handling two H100x8 servers allreduce. 

## Kernel-Proxy interaction

Step counter accessible to both GPU kernel and host proxy

## Kernel Primitives

Check NCCL code source. 

NCCL group operations fuses multiple sendrecv and collective operaions into a single semi-persistent kernel. Multiple sendrecv inside a group operations are fused together.

## Proxy Operations

NCCL has MAX_STEPS to control how many chunks we can have per channel.

Sender needs to get a receiver-ready signal then it can do write. 

Finally use write with imm to inform remote side finishment. 

Proxy flush to guarantee memory consistency on GPU HBM.

## Alternative Architecture (GIN)

MSCCLPP and NCCL-GIN both adopt a design that put all the buffer management and RDMA initiation onto the GPU kernel. This heavily simply the complex and costly interactions between GPU kernels and proxy. 

Talk about MSCCLPP interface: put, signal, wait etc. 

Writing a collective now is purely about writing cuda kernel that leverages special IBGDA or proxy-based IBGDA mechanism to operate the RDMA NICs. 

## Remark

NCCL implementation is very complex, partially because it needs to support all legacy GPU devices (eg, thoes that do not support NVLink or GPUDirect RDMA), and also because it adopts a split-control designs mixing kernel and proxy controls. 
If you just want to do collective communication among Hopper/Blackwell/Rubin GPUs, I would suggest start from the MSCCLPP/NCCL-GIN framework and implement these collectives as more maintainable standalone kernels, rather than directly modifying NCCL. 
Collective-as-kernel will greatly reduce your maintenance burden and even bring you performance and numerics benefits (eg, NCCL does not support Direct AlltoAll based AllReduce yet). 
