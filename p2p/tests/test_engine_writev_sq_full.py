#!/usr/bin/env python3
"""
writev() while the send queues are full of write_async() WRs that have not been
polled yet: it has to return, and every iov has to arrive.

  python3 p2p/tests/test_engine_writev_sq_full.py [chunked|flush|raw|threads ...]
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import threading
import time

os.environ["UCCL_P2P_DISABLE_IPC"] = "1"  # the writes have to go through the NIC

# You must first import torch before importing uccl for AMD GPUs
import torch
from uccl import p2p

KiB, MiB = 1 << 10, 1 << 20
TIMEOUT_S = 120

# mode: (number of write_async calls, their size, writev iov sizes)
THREADS = {"threads": 8}  # concurrent writev() calls that share the iovs
CASES = {
    # Chunked iovs only, each chunk posted on its own and retried.
    "chunked": (3000, 256 * KiB, [8 * MiB] * 128),
    # Chunked iovs mixed with single-WR iovs, which are queued and posted by a
    # batched flush.
    "flush": (
        3000,
        256 * KiB,
        [64 * KiB if i % 4 == 3 else 8 * MiB for i in range(256)],
    ),
    # Small iovs only: posted as one raw batch per QP.
    "raw": (4080, 4 * KiB, [4 * KiB] * 32),
    # Many queued WRs per QP, so that lists get more than one signaled WR.
    "threads": (4080, 256 * KiB, ([64 * KiB] * 255 + [8 * MiB]) * 8),
}


def layout(async_size, sizes):
    """The async writes share offset 0; each iov gets a region of its own, so
    that a lost write cannot go unnoticed."""
    offsets, end = [], async_size
    for size in sizes:
        offsets.append(end)
        end += size
    return offsets, end


def pattern(n):
    buf = torch.empty(n, dtype=torch.uint8, device="cuda:0")
    for i in range(0, n, 64 * MiB):  # arange is int64: build it in pieces
        buf[i : i + 64 * MiB] = (
            torch.arange(i, min(n, i + 64 * MiB), device="cuda:0") % 251
        )
    return buf


def receiver(chan, mode):
    _, async_size, sizes = CASES[mode]
    offsets, total = layout(async_size, sizes)
    ep = p2p.Endpoint(local_gpu_idx=0)
    buf = torch.zeros(total, dtype=torch.uint8, device="cuda:0")
    torch.cuda.synchronize()
    ok, mr_id = ep.reg(buf.data_ptr(), total)
    assert ok, "reg failed"
    chan.send(bytes(ep.get_metadata()))
    ok, _, _, _ = ep.accept()
    assert ok, "accept failed"

    def advertise(offset, size):
        ok, blob = ep.advertise(mr_id, buf.data_ptr() + offset, size)
        assert ok, "advertise failed"
        return bytes(blob)

    chan.send(
        (advertise(0, async_size), [advertise(o, s) for o, s in zip(offsets, sizes)])
    )
    chan.recv()  # the sender is done
    bad = int((buf != pattern(total)).sum())
    assert bad == 0, f"{bad} of {total} bytes are wrong"
    chan.send("checked")


def sender(chan, mode):
    count, async_size, sizes = CASES[mode]
    offsets, total = layout(async_size, sizes)
    ep = p2p.Endpoint(local_gpu_idx=0)
    ip, port, gpu = p2p.Endpoint.parse_metadata(chan.recv())
    ok, conn_id = ep.connect(ip, gpu, remote_port=port)
    assert ok, "connect failed"
    src = pattern(total)
    torch.cuda.synchronize()
    ok, mr_id = ep.reg(src.data_ptr(), total)
    assert ok, "reg failed"
    async_slot, slots = chan.recv()

    transfers = []
    for _ in range(count):
        ok, tid = ep.write_async(conn_id, mr_id, src.data_ptr(), async_size, async_slot)
        assert ok, "write_async failed"
        transfers.append(tid)
    threads = THREADS.get(mode, 1)
    n = len(sizes) // threads
    ptrs = [src.data_ptr() + o for o in offsets]
    results = []

    def writev(part):
        ok = ep.writev(conn_id, [mr_id] * n, ptrs[part], sizes[part], slots[part], n)
        results.append(ok)

    workers = [
        threading.Thread(target=writev, args=(slice(i, i + n),))
        for i in range(0, len(sizes), n)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert results == [True] * threads, "writev failed"
    print(f"[{mode}] writev returned", flush=True)

    deadline = time.monotonic() + TIMEOUT_S
    for tid in transfers:
        done = False
        while not done:
            ok, done = ep.poll_async(tid)
            assert ok, "write_async transfer failed"
            assert time.monotonic() < deadline, "write_async never completed"
    chan.send("done")
    assert chan.recv() == "checked"


def run(mode):
    ctx = multiprocessing.get_context("spawn")
    a, b = ctx.Pipe()
    procs = [
        ctx.Process(target=receiver, args=(a, mode)),
        ctx.Process(target=sender, args=(b, mode)),
    ]
    for proc in procs:
        proc.start()
    a.close()
    b.close()
    deadline = time.monotonic() + TIMEOUT_S
    # Stop at the first failure: the peer would wait for it forever.
    while time.monotonic() < deadline:
        codes = [proc.exitcode for proc in procs]
        if any(codes) or codes == [0, 0]:
            break
        time.sleep(0.2)
    codes = [proc.exitcode for proc in procs]
    for proc in procs:
        if proc.exitcode is None:
            proc.kill()
            proc.join()
    assert codes == [0, 0], f"{mode}: receiver/sender exit codes {codes}"
    print(f"[{mode}] passed", flush=True)


if __name__ == "__main__":
    for mode in sys.argv[1:] or list(CASES):
        run(mode)
