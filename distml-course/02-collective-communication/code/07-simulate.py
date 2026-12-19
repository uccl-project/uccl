"""Simulate FP32 SUM AllReduce orders, without timing GPU communication.

Run with Python and NumPy. Each row of x is one rank's input. Reduce only
once per output element: circulating or broadcasting the result is a copy.
Use power-of-two rank counts and equal shards throughout.
"""

import csv
from pathlib import Path

import numpy as np

ELEMENTS = 32768
SEED = 7
RESULTS = Path(__file__).with_name("07-error.csv")


def rotated_inputs(x):
    """For shard j, line up the inputs from ranks j+1, ..., j-1, j."""
    n = len(x)
    owners = np.arange(n)
    shards = x.reshape(n, n, -1)
    return (shards[(owners + step) % n, owners] for step in range(1, n + 1))


def ring(x):
    inputs = rotated_inputs(x)
    total = next(inputs)
    for chunk in inputs:
        total += chunk
    return total.ravel()


def tree(x):
    """Two mirrored binary trees, each handling half the output.

    Model the rank layout in NCCL src/graph/trees.cc for powers of two.
    At a parent, add the left and then the right subtree to the local input.
    """

    def subtree(data, rank, stride):
        if stride == 0:
            return data[rank]
        left = subtree(data, rank - stride, stride // 2)
        right = subtree(data, rank + stride, stride // 2)
        return (data[rank] + left) + right

    def reduce_to_root(data):
        return data[0] + subtree(data, len(data) // 2, len(data) // 4)

    first, second = np.hsplit(x, 2)
    return np.concatenate((reduce_to_root(first), reduce_to_root(second[::-1])))


def pat(x):
    """Fully aggregated shifted binomial trees, nearest dimension first.

    For shard j, virtual rank k is physical rank (j+k) mod n. Odd virtual
    ranks send to their predecessors. Halve the group and double the stride.
    """
    n = len(x)
    owners = np.arange(n)
    ranks = (owners[:, None] + owners[None, :]) % n
    partials = x.reshape(n, n, -1)[ranks, owners]
    while len(partials) > 1:
        partials = partials[::2] + partials[1::2]
    return partials.ravel()


def direct(x):
    """Each owner has all its inputs. Process all shards side by side.

    Use Sum2 in rank order (Ogita et al., Alg. 4.4).
    TwoSum recovers the rounding residual of each addition in FP32.
    """
    total = x[0]
    correction = np.zeros_like(total)
    for value in x[1:]:
        rounded = total + value
        part = rounded - total
        correction += (total - (rounded - part)) + (value - part)
        total = rounded
    return total + correction


def simulate(x):
    return {
        "ring": ring(x),
        "tree": tree(x),
        "pat": pat(x),
        "direct_sum2": direct(x),
    }


def main():
    rng = np.random.default_rng(SEED)
    with RESULTS.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["ranks", "algorithm", "relative_l2_error"])
        for exponent in range(2, 11):
            n = 2**exponent
            x = rng.standard_normal((n, ELEMENTS), dtype=np.float32)
            reference = x.sum(axis=0, dtype=np.float64)
            norm = np.linalg.norm(reference)
            for algorithm, result in simulate(x).items():
                assert result.dtype == np.float32
                error = np.linalg.norm(result - reference) / norm
                writer.writerow([n, algorithm, f"{error:.9e}"])


if __name__ == "__main__":
    main()
