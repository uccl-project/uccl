---
slug: kernel-fusion/buffer-management
title: "Buffer Management"
author: "Yang Zhou and the UCCL community"
description: "Register communication buffers and reuse them safely across overlapping transfers."
part: 4
order: 4
---

## Registered communication buffers

<!-- TODO: Cover buffer registration, lifetime, and reuse across transfers. -->

## Double buffering

With two buffers, communication can fill one buffer while compute consumes the other. Before the producer reuses a buffer, it needs a signal that the consumer has finished reading it.
