---
slug: gpu-communication/topology
title: "Hardware Topology"
author: "Yang Zhou and the UCCL community"
description: ""
part: 1
order: 4
---

## Introduction

We have talked a lot of how to programm NVLink and RDMA in the last three chapters, but only knowing these is not enough to get extreme performance. 
One importance piece of knowledge is the hardware topology, how hundreds thousands of GPUs are stiched together to perform like a giant computer. 
Topology is important as it largely decides the data proximity and locality, which further determines the overall achieved TFLOPs. 
Now, let's look at these hardware topology from a multi-GPU server to a NVL72 rack, then to a GPU cluster. 

## A multi-GPU server

**NVLink-based 8xGPU server:** Taking Hopper and Blackwell GPUs as the example. 
https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory-h100-h200-b200/latest/components.html#figure-3

A block diagram like the blog has about the Hopperx8 server internals (using CX7). 
A block diagram like the blog has about the Blackwellx8 server internals (highlighting CX8 dual PCIe). 

Talk about how their PCIe switch guarantee full network bandwidth between GPU and its pair NIC. 
One GPU cannot talk with unpaired NIC at full bandwidth. 

Blackwell GPU allows 800Gb/s RDMA using the CX8 NIC, but CX-8 and later generation NICs have an embedded PCIe switch that connect to GPU and host with different PCIe generations. CX-8 talks to the GPU via PCIe6, allowing 800Gb/s, but talks to the CPU via PCIe5, only allowing 400Gb/s. 

The NIC bandwidth in total is usually higher than CPU's PCIe root complex bandwidth, thus NIC bandwidth cannot be saturated if you transfer between CPU memory. 

Thus hidden note is that: if you RDMA write data from GPU memory to remote CPU memory, it is very likely that the remote CPU PCIe root complex might hit congestion and backpressure the sender side via the notorious PFC (priority flow control that we will talk about more in the next chapter). Be carefull to add enough congestion control or flow control in that scenarios. 

NVLink topology: Use a real figure to show how these 8 GPUs get connected to NVLink and NVSwitch. 

**PCIe-based 8xGPU server:** Taking RTX pro 6000 x 8 as the example. 
https://docs.nvidia.com/enterprise-reference-architectures/rtx-pro-ai-factory/latest/components.html#figure-3

A block diagram like the blog has about the RTX pro 6000x8 server internals. 

Talk about their PCIe bandwidth management is becoming very important, as their RDMA NIC shares the same PCIe bandwidth resource with the GPU peer-to-peer direct read/write (like NVLink LD/ST just not going through NVLink)

**NVL72-series 4xGPU server:** GB300 x 4 and VR200 x 4 as example. 
https://wccftech.com/nvidia-technical-details-blackwell-gb200-gb300-nvl-racks-trays-mgxs-open-compute/
and 
https://docs.nvidia.com/enterprise-reference-architectures/white-paper/latest/reference-architectures-deep-dive.html#figure-7

A block diagram like the blog has about the GB300x4 server internals. 

Adding the NVLink-C2C which around 300GB/s bandwidth between GPU and the CPU, this is much higher than the normal 8xGPU server setting, which the GPU-CPU PCIe bandwidth is usually 64GB/s for PCIe5. 
Clinks interconnects the two Grace CPUs, with lower bandwidth than than NVLink C2C. 

## A NVL72 rack

**Many trays:** 9 NVLink switch trays, and 18 compute trays
https://docs.nvidia.com/enterprise-reference-architectures/nvl72-ai-factory/latest/components.html#figure-1
* Use a real figure to show how these 72 GPUs get connected to NVLink and NVSwitch. 
* Why there seems to be 8 extra GPUs? I think they are mostly for hot standby. 

**Practical deployment:** In practice, industry usually deploy these power hungry 72 GPUs across multiple racks: https://engineering.fb.com/2026/10/19/data-center-engineering/inside-prometheus-meta-gigawatt-scale-supercluster/ Check the blog for reason and any other interesting notes. 

## A GPU cluster

**Network topology:** 
* fattree topology, 
* rail-optimized fattree topology: Alibaba's network topology: https://ennanzhai.github.io/pub/sigcomm24-hpn.pdf.
* multi-plane topology: OpenAI MRC network topology: https://openai.com/index/mrc-supercomputer-networking/. Using OpenAI's topology as a deepdive. 

Needs three figures about these different topologies. 

**Deep vs. flat topology:** 
* OpenAI adopts flat network to save network latency. Of course, if you want to connect over 128k GPUs, you need to add another tier's switches. 

**Path diversity:**
* If a switch is down, it should only impact a small percent of traffic, given the path idversity. The routing is recalculated in the switch control plan in a decentralized or centralized way (the so-called SDN). 

