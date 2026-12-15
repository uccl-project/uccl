"""
Compressed writes that overlap: writev() of several distinct payloads, first
from rank 0 to rank 1, then in both directions at once over two connections.
The receiver checks every byte.

Usage (two nodes, or --nnodes=1 --nproc_per_node=2 on one):
  UCCL_P2P_COMPRESS_STRATEGY=split_only \\
  torchrun --nnodes=2 --nproc_per_node=1 \\
      --node-rank=X --master_addr=<IP> \\
      tests/test_engine_write_compress_concurrent.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("UCCL_P2P_COMPRESS_STRATEGY", "split_only")
os.environ.setdefault("UCCL_P2P_COMPRESS_BUFFER_BYTES", str(256 << 20))
os.environ.setdefault("UCCL_P2P_DISABLE_IPC", "1")  # one node: use the NIC

import torch
import torch.distributed as dist
from uccl import p2p


def payload(n, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    out = torch.empty(n, dtype=torch.float32, device="cuda")
    return out.uniform_(-1, 1, generator=gen).to(torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=16 << 20, help="bytes per iov")
    ap.add_argument("--iovs", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--phases", nargs="+", default=["one-way", "both-ways"])
    args = ap.parse_args()
    n = args.size // 2

    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    torch.cuda.set_device(0)
    ep = p2p.Endpoint(local_gpu_idx=0)

    metas = [None, None]
    dist.all_gather_object(metas, bytes(ep.get_metadata()))
    ip, port, r_gpu = p2p.Endpoint.parse_metadata(metas[1 - rank])
    conn_id = None
    for connecting_rank in (0, 1):
        if rank == connecting_rank:
            ok, conn_id = ep.connect(ip, r_gpu, remote_port=port)
        else:
            ok = ep.accept()[0]
        assert ok, "connect or accept failed"

    def make():
        tensors, mr_ids = [], []
        for _ in range(args.iovs):
            t = torch.zeros(n, dtype=torch.bfloat16, device="cuda")
            ok, mr_id = ep.reg(t.data_ptr(), t.nbytes, p2p.FloatType.kBFloat16)
            assert ok, "reg failed"
            tensors.append(t)
            mr_ids.append(mr_id)
        return tensors, mr_ids

    src, src_ids = make()
    dst, dst_ids = make()
    mine = []
    for t, mr_id in zip(dst, dst_ids):
        ok, blob = ep.advertise(mr_id, t.data_ptr(), t.nbytes)
        assert ok, "advertise failed"
        mine.append(bytes(blob))
    blobs = [None, None]
    dist.all_gather_object(blobs, mine)

    bad_total = 0
    for phase in args.phases:
        senders = (0,) if phase == "one-way" else (0, 1)
        for r in range(args.rounds):

            def expected(sender, i):
                return payload(n, 1 + 2 * (r * args.iovs + i) + sender)

            for i in range(args.iovs):
                src[i].copy_(expected(rank, i))
                dst[i].zero_()
            torch.cuda.synchronize()
            dist.barrier()
            if rank in senders:
                ok = ep.writev(
                    conn_id,
                    src_ids,
                    [t.data_ptr() for t in src],
                    [t.nbytes for t in src],
                    blobs[1 - rank],
                    args.iovs,
                )
                assert ok, "writev failed"
            dist.barrier()
            if 1 - rank in senders:
                want = [expected(1 - rank, i) for i in range(args.iovs)]
                # writev() can return before the receiver has decompressed.
                deadline = time.monotonic() + 30
                while True:
                    torch.cuda.synchronize()
                    bad = [
                        i
                        for i in range(args.iovs)
                        if not torch.equal(
                            dst[i].view(torch.uint8), want[i].view(torch.uint8)
                        )
                    ]
                    if not bad or time.monotonic() >= deadline:
                        break
                    time.sleep(0.01)
                if bad:
                    bad_total += len(bad)
                    print(
                        f"[rank {rank}] FAIL {phase} round {r}: iovs {bad} differ",
                        flush=True,
                    )
            dist.barrier()
        print(f"[rank {rank}] {phase} done", flush=True)

    total = torch.tensor([bad_total])
    dist.all_reduce(total)
    dist.barrier()
    dist.destroy_process_group()
    if total.item():
        sys.exit(1)
    print(f"[rank {rank}] all payloads arrived intact", flush=True)


if __name__ == "__main__":
    main()
