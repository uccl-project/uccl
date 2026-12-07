---
slug: collective-communication/fault-tolerance
title: "Fault Tolerance"
author: "Yang Zhou and the UCCL community"
description: ""
part: 2
order: 5
---

## Introduction

A stalled collective can leave other ranks waiting and prevent the whole job from making progress. This chapter will cover how to detect that situation, stop the affected communication, and rebuild the communication group after a failure.

We will cover:

* **Stall detection:** Identifying collectives that are no longer making progress.
* **Aborting in-flight collectives:** Stopping outstanding work and coordinating cleanup across ranks.
* **Communicator recovery:** Rebuilding the communicator after a rank failure and resuming communication.

Stay tuned for the full chapter!

<video class="block mx-auto" src="/distml/media/remy.mp4" autoplay loop muted playsinline width="480" aria-label="Remy animation"></video>
