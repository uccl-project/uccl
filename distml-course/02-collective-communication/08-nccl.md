---
slug: collective-communication/nccl
title: "NCCL"
author: "Yang Zhou and the UCCL community"
description: ""
part: 2
order: 3
---

## Introduction

NCCL turns collective operations into communication across GPUs. This chapter will follow a collective from the application call through the communicator, execution schedule, and transport, then show how to measure and debug it.

We will cover:

* **Collective primitives:** Using NCCL's collective interfaces and understanding their inputs and outputs. Multiple sendrecv inside a group operations are fused together.
* **Communicators and execution:** Creating rank groups and coordinating collective execution.
* **Algorithms and transports:** Connecting collective schedules to the underlying communication paths.
* **Topology awareness:** Because of the high complexity of GPU server topologies (as shown in the [topology chapter](/distml/gpu-communication/topology/)), collective algorithms need to be topology-aware for the highest efficiency.
* **Measurement and debugging:** Measuring performance and investigating unexpected behavior.

Stay tuned for the full chapter!

<video class="block mx-auto" src="/distml/media/remy.mp4" autoplay loop muted playsinline width="480" aria-label="Remy animation"></video>
