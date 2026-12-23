"""Chapter 11. Run once per GPU count (1, 2, 4) on a single NVLink node.

    torchrun --standalone --nproc-per-node=4 11-bench.py

Keep the CSV rows printed by rank 0. Tested on four GB300s, driver 610.57.04,
PyTorch 2.13.0+cu130, NCCL 2.29.7. The 7.046B model requires large-memory GPUs.
The ZeRO-1/2 schedules below are teaching implementations, not DeepSpeed.
"""

import csv
import gc
import os
import statistics
import sys

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from torch.nn.parallel import DistributedDataParallel as DDP

WIDTH, HIDDEN, DEPTH = 4096, 14336, 40
WARMUP, STEPS = 5, 15
DTYPE = torch.bfloat16


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(WIDTH, 2 * HIDDEN, bias=False, device="cuda", dtype=DTYPE)
        self.down = nn.Linear(HIDDEN, WIDTH, bias=False, device="cuda", dtype=DTYPE)

    def forward(self, x):
        gate, value = self.up(x).chunk(2, dim=-1)
        return x + self.down(nn.functional.silu(gate) * value) / DEPTH**0.5


def local(t):
    return t.to_local() if isinstance(t, DTensor) else t


def shard(t):
    return t.chunk(dist.get_world_size(), dim=0)[dist.get_rank()]


def reduce_gradient(p):
    # Free the full gradient as soon as ReduceScatter has read it (stage 2).
    p.reduced = torch.empty_like(shard(p.grad))
    dist.reduce_scatter_single(p.reduced, p.grad)
    p.reduced.div_(dist.get_world_size())
    p.grad = None


class BlockAdam:
    """Use the same BF16 weights, BF16 gradients and FP32 AdamW for all modes."""

    def __init__(self, block, mode):
        self.mode = mode
        self.params = list(block.parameters())
        self.masters = [self.owned(p).detach().float() for p in self.params]
        self.optim = torch.optim.AdamW(self.masters, lr=1e-6, fused=True)
        if mode == "zero2":
            for p in self.params:
                p.register_post_accumulate_grad_hook(reduce_gradient)

    def owned(self, p):
        return shard(p) if self.mode in ("zero1", "zero2") else local(p)

    @torch.no_grad()
    def step(self):
        # Stage 1 keeps every full gradient until backward finishes.
        for p, master in zip(self.params, self.masters):
            if self.mode == "zero1":
                reduce_gradient(p)
            if self.mode in ("zero1", "zero2"):
                master.grad = p.reduced.float()
                del p.reduced
            else:
                master.grad = local(p.grad).float()
        self.optim.step()
        self.optim.zero_grad(set_to_none=True)
        for p, master in zip(self.params, self.masters):
            self.owned(p).copy_(master)
            if self.mode in ("zero1", "zero2"):
                dist.all_gather_single(p, shard(p).clone())


def setup(mode, bucket, mesh):
    torch.manual_seed(11)
    model = nn.Sequential(*(Block() for _ in range(DEPTH)))
    blocks = list(model)
    if mode == "ddp":
        model = DDP(
            model,
            device_ids=[torch.cuda.current_device()],
            bucket_cap_mb=bucket,
            gradient_as_bucket_view=True,
        )
    elif mode in ("fsdp", "keep", "prefetch", "hsdp"):
        for block in blocks:
            fully_shard(block, mesh=mesh, reshard_after_forward=mode != "keep")
        fully_shard(model, mesh=mesh)
        if mode == "prefetch":
            for i, block in enumerate(blocks[:-1]):
                block.set_modules_to_forward_prefetch(blocks[i + 1 : i + 3])
    return model, [BlockAdam(block, mode) for block in blocks]


def measure(mode, tokens, bucket, mesh):
    model, optimizers = setup(mode, bucket, mesh)
    torch.manual_seed(100 + dist.get_rank())
    x = torch.randn(tokens, WIDTH, device="cuda", dtype=DTYPE)
    # For DDP, time the tail from the last local wgrad through backward's
    # stream dependency on NCCL. Includes bucket copies and reducer overhead.
    ready = torch.cuda.Event(enable_timing=True)
    done = torch.cuda.Event(enable_timing=True)
    if mode == "ddp":
        model.module[0].up.weight.register_post_accumulate_grad_hook(
            lambda _: ready.record()
        )

    def step():
        model.zero_grad(set_to_none=True)
        loss = model(x).float().square().mean()
        loss.backward()
        if mode == "ddp":
            done.record()
        for optimizer in optimizers:
            optimizer.step()
        return loss.detach()

    for _ in range(WARMUP):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(STEPS):
        dist.barrier()
        start.record()
        loss = step()
        end.record()
        end.synchronize()
        assert torch.isfinite(loss).item()
        tail = ready.elapsed_time(done) if mode == "ddp" else 0
        samples.append([start.elapsed_time(end), tail])

    peak = torch.tensor(torch.cuda.max_memory_allocated(), device="cuda")
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    times = torch.tensor(samples, device="cuda")
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    elapsed, tail = [statistics.median(column) for column in times.T.tolist()]
    if dist.get_rank() == 0:
        csv.writer(sys.stdout, lineterminator="\n").writerow(
            [
                mode,
                dist.get_world_size(),
                tokens,
                bucket or "",
                round(peak.item() / 1e9, 3),
                round(elapsed, 3),
                round(tail, 3) if mode == "ddp" else "",
            ]
        )
        sys.stdout.flush()


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", torch.cuda.current_device())
    )
    n = dist.get_world_size()
    assert n in (1, 2, 4)
    mesh = init_device_mesh("cuda", (n,))
    hybrid = (
        init_device_mesh("cuda", (2, 2), mesh_dim_names=("replicate", "shard"))
        if n == 4
        else None
    )
    if dist.get_rank() == 0:
        print("mode,gpus,tokens_per_gpu,bucket_mib,peak_gb,step_ms,tail_ms", flush=True)
    cases = [
        ("single" if n == 1 else "ddp", t, None if n == 1 else 64) for t in (512, 2048)
    ]
    if n > 1:
        cases += [("fsdp", t, None) for t in (512, 2048)]
    if n == 4:
        cases += [
            (m, 2048, None) for m in ("zero1", "zero2", "hsdp", "keep", "prefetch")
        ]
        cases += [("ddp", 2048, b) for b in (512, 16384)]
    for mode, tokens, bucket in cases:
        measure(mode, tokens, bucket, hybrid if mode == "hsdp" else mesh)
        gc.collect()
        torch.cuda.empty_cache()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
