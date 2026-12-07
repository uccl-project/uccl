---
slug: kernel-fusion/buffer-management
title: "Buffer Management"
author: "Yang Zhou and the UCCL community"
description: ""
part: 4
order: 4
---

## Introduction

Communication buffers need clear lifetimes when transfers and computation overlap. This chapter will cover how to register and reuse those buffers, including the coordination needed before a producer overwrites data that a consumer is still reading.

We will cover:

* **Registered communication buffers:** Buffer registration, lifetime, and reuse across transfers.
* **Double buffering:** Letting communication fill one buffer while computation consumes the other, with signals to make reuse safe.

Stay tuned for the full chapter!

<video class="block mx-auto" src="/distml/media/remy.mp4" autoplay loop muted playsinline width="480" aria-label="Remy animation"></video>
