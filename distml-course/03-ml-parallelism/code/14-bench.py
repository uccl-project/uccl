"""Time one dense attention forward pass on NVLink GPUs (PyTorch 2.13, CUDA).

Run with torchrun --standalone --nproc-per-node=3 14-bench.py.
Input tensors are local Q and packed KV. Output has the same layout as Q.
Use all query-key pairs to isolate communication from causal load imbalance.
"""

import csv
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
import triton
import triton.language as tl


def attention(q, kv):
    # PyTorch's internal FlashAttention op returns logsumexp for the ring merge.
    k, v = kv.unbind(1)
    out, lse, *_ = torch.ops.aten._flash_attention_forward(
        q[None], k[None], v[None], None, None, len(q), len(k), 0.0, False, False
    )
    return out[0], lse[0]


def gather(x):
    full = x.new_empty((len(x) * dist.get_world_size(), *x.shape[1:]))
    dist.all_gather_single(full, x)
    return full


def allgather(q, kv):
    return attention(q, gather(kv))[0]


@triton.jit
def merge(
    acc, log_total, part, log_part, out, log_out, S, N: tl.constexpr, D: tl.constexpr
):
    # Outputs are [S, N, D], log-normalizers are [N, S]. Combine 16 rows.
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    live = rows < S * N
    idx = (rows % N) * S + rows // N
    a = tl.load(log_total + idx, live, -float("inf"))
    b = tl.load(log_part + idx, live, -float("inf"))
    m = tl.maximum(a, b)
    z = m + tl.log(tl.exp(a - m) + tl.exp(b - m))
    tl.store(log_out + idx, z, live)
    offsets = rows[:, None] * D + tl.arange(0, D)[None, :]
    x = tl.load(acc + offsets, live[:, None], 0.0).to(tl.float32)
    y = tl.load(part + offsets, live[:, None], 0.0).to(tl.float32)
    tl.store(
        out + offsets,
        x * tl.exp(a - z)[:, None] + y * tl.exp(b - z)[:, None],
        live[:, None],
    )


def ring(q, kv):
    rank, p = dist.get_rank(), dist.get_world_size()
    s, n, d = q.shape
    buffers = [torch.empty_like(kv) for _ in range(min(2, p - 1))]
    for step in range(p):
        last = step == p - 1
        if not last:
            incoming = buffers[step % 2]
            pending = dist.batch_isend_irecv(
                [
                    dist.P2POp(dist.isend, kv, (rank + 1) % p),
                    dist.P2POp(dist.irecv, incoming, (rank - 1) % p),
                ]
            )
        part, log_part = attention(q, kv)
        if step == 0:
            acc, log_total = part.float(), log_part
        else:
            out = part if last else acc
            # Keep the old normalizers live until every lane has read them.
            log_out = torch.empty_like(log_total)
            merge[(triton.cdiv(s * n, 16),)](
                acc, log_total, part, log_part, out, log_out, s, n, d
            )
            log_total = log_out
        if not last:
            del part, log_part
            for work in pending:
                work.wait()
            kv = incoming
    return out


def exchange(x):
    y = torch.empty_like(x)
    dist.all_to_all_single(y, x)
    return y


def ulysses(q, kv):
    p = dist.get_world_size()
    s, n, d = q.shape
    h = n // p
    # Pack QKV by destination head group for one AlltoAll.
    send = q.new_empty((p, s, 3, h, d))
    send[:, :, 0] = q.view(s, p, h, d).transpose(0, 1)
    send[:, :, 1:] = kv.view(s, 2, p, h, d).movedim(2, 0)
    full = exchange(send).view(p * s, 3, h, d)
    del send
    out, _ = attention(full[:, 0], full[:, 1:])
    del full
    shards = exchange(out.view(p, s, h, d))
    return shards.transpose(0, 1).reshape(s, n, d)


def measure(fn, q, kv):
    for _ in range(5):
        fn(q, kv)
    dist.barrier()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(15):
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        fn(q, kv)
        stop.record()
        samples.append((start, stop))
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - base
    times = torch.tensor([a.elapsed_time(b) for a, b in samples], device="cuda")
    peak = torch.tensor(extra, device="cuda")
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    return median(times.tolist()), peak.item() / 2**20


@torch.no_grad()
def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", torch.cuda.current_device())
    )
    rank, p = dist.get_rank(), dist.get_world_size()
    assert p >= 2 and 24 % p == 0
    torch.manual_seed(14 + rank)
    results = []
    for length in (3072, 12288, 49152):
        s = length // p
        q = torch.randn(s, 24, 128, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(s, 2, 24, 128, device="cuda", dtype=torch.bfloat16)
        # Check against a single-GPU forward pass with the full sequence.
        ref = attention(gather(q), gather(kv))[0].chunk(p)[rank].clone()
        for fn in (allgather, ring, ulysses):
            for _ in range(3):
                actual = fn(q, kv)
                torch.testing.assert_close(actual, ref, atol=0.002, rtol=0.02)
                del actual
            ms, mib = measure(fn, q, kv)
            if rank == 0:
                row = (length, fn.__name__, f"{ms:.4f}", f"{mib:.2f}")
                print(*row, flush=True)
                results.append(row)
        del ref, q, kv
    if rank == 0:
        with Path(__file__).with_name("14-results.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["tokens", "method", "median_ms", "peak_extra_mib"])
            writer.writerows(results)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
