"""Replay the first row group of the FLAME-MoE-290M training trace on CPU.

Requires NumPy and PyArrow >= 18. Run python 13-bench.py layer_02.parquet
with the following file (only the expert indices in row group 0 are read).
https://huggingface.co/datasets/CMU-FLAME/FLAME-MoE-Traces/resolve/394919b1ce3b166ce364d6749ba35d3a04ea358e/flame-moe-290m/actives/iter_5473/layer_02.parquet

This counts token assignments and 128-row GEMM tiles, not GPU run time.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def plan(counts):
    """Pair the busiest rank with the least busy, then the next pair, etc."""
    ranks = counts.sum(axis=1).argsort(kind="stable")
    return [
        (src, dst, counts[src].argmax())
        for src, dst in zip(ranks[::-1], ranks[: len(ranks) // 2])
    ]


def rebalance(counts, pairs):
    """Give each pair one replica. Use this batch's counts even for fixed pairs."""
    work = np.pad(counts, ((0, 0), (0, 1)))
    for src, dst, expert in pairs:
        gap = work[src].sum() - work[dst].sum()
        moved = min(work[src, expert], max(0, gap // 2))
        work[src, expert] -= moved
        work[dst, -1] = moved
    assert work.sum() == counts.sum()
    return work


def replay(routes, ranks, tokens):
    def histogram(batch):
        return np.bincount(batch.ravel(), minlength=64).reshape(ranks, -1)

    split = 131072
    fixed = plan(histogram(routes[:split]))
    metrics = []
    for batch in routes[split:].reshape(-1, tokens, 6):
        counts = histogram(batch)
        layouts = [counts, rebalance(counts, fixed), rebalance(counts, plan(counts))]
        peak = [work.sum(axis=1).max() / (batch.size / ranks) for work in layouts]
        tiles = [((work + 127) // 128).sum(axis=1).max() for work in layouts]
        metrics.append([*peak, *tiles])
    return np.mean(metrics, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    table = pq.ParquetFile(args.trace).read_row_group(0, columns=["indices"])
    ids = table["indices"].combine_chunks().flatten().to_numpy()
    routes = ids.reshape(1048576, 6)
    assert routes.min() == 0 and routes.max() == 63
    assert np.all(np.diff(np.sort(routes, axis=1), axis=1) > 0)

    with Path(__file__).with_name("13-results.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "tokens",
                "ep",
                "home",
                "static",
                "dynamic",
                "home_tiles",
                "static_tiles",
                "dynamic_tiles",
            ]
        )
        ranks = 16
        for tokens in (512, 4096):
            values = replay(routes, ranks, tokens)
            writer.writerow([tokens, ranks, *(f"{v:.5f}" for v in values)])


if __name__ == "__main__":
    main()
