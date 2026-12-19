"""Estimate standard LL RDMA scratch only. Supply a supported hidden size,
topology and token limits that fit the build's signaling buffers.
"""

import argparse
import json
import sys
from bisect import bisect_right

import torch  # noqa: F401 - Load libc10 before importing the native extension.

from uccl import ep


def plan(hidden, ranks, experts, candidates, budgets):
    """Bracket an engine's proposed token limits using a common RDMA budget."""
    if hidden <= 0 or hidden % 128:
        raise ValueError("hidden must be a positive multiple of 128")
    if ranks <= 0 or experts <= 0 or experts % ranks:
        raise ValueError("experts must divide evenly among positive ranks")
    if len(budgets) not in (1, ranks) or min(budgets) < 0:
        raise ValueError("provide one nonnegative budget or one per rank")
    if max(budgets) > sys.maxsize:
        raise ValueError("RDMA budget exceeds the signed Buffer byte limit")

    tokens = sorted(set(candidates))
    if not tokens or any(t <= 0 or ranks * t % 4 for t in tokens):
        raise ValueError("each positive token limit times ranks must be divisible by 4")

    # Bound native int products and the BF16 row width before calling the hint.
    if max(ranks * ranks, (experts + 1) * tokens[-1], 2 * hidden) >= 1 << 31:
        raise ValueError("shape exceeds the planner's signed 32-bit indexing limits")

    def size(limit):
        nbytes = ep.get_low_latency_rdma_size_hint(limit, hidden, ranks, experts)
        if not 0 < nbytes <= sys.maxsize:
            raise ValueError("RDMA layout exceeds the signed Buffer byte limit")
        return nbytes

    # For a fixed layout each send and receive region grows with the token limit.
    budget = min(budgets)
    first_over = bisect_right(tokens, budget, key=size)
    if not first_over:
        raise ValueError(
            f"{tokens[0]} tokens per rank need {size(tokens[0])} RDMA bytes, "
            f"exceeding the group budget of {budget} bytes per rank"
        )
    fits = tokens[first_over - 1]
    result = {"tokens_per_rank": fits, "rdma_bytes": size(fits), "budget_bytes": budget}
    if first_over < len(tokens):
        result["next_tokens_per_rank"] = tokens[first_over]
        result["next_rdma_bytes"] = size(tokens[first_over])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument("--num-ranks", type=int, required=True)
    parser.add_argument("--num-experts", type=int, required=True)
    parser.add_argument(
        "--tokens-per-rank",
        type=int,
        nargs="+",
        required=True,
        help="Candidate token limits supported by the engine and the LL kernels",
    )
    parser.add_argument(
        "--rdma-budget-bytes",
        type=int,
        nargs="+",
        required=True,
        help="Bytes reserved for LL RDMA scratch only, common or one value per rank",
    )
    args = parser.parse_args()
    try:
        result = plan(
            args.hidden,
            args.num_ranks,
            args.num_experts,
            args.tokens_per_rank,
            args.rdma_budget_bytes,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result))
