"""Draw the collective schedules and the FP32 error plot for Chapter 7.

Run 07-simulate.py first. In each step, all sends use the same snapshot.
A cell records the ranks whose inputs contributed to that shard.
"""

import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path as DrawingPath
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "images"
INK = "#24272b"
BLUE = "#245e90"
RED = "#b3261e"
YELLOW = "#fff1a4"
RANKS = "abcd"
GPU = range(4)
ALL = frozenset(GPU)
LEFT = 124
PITCH = 172
WIDTH = 137
HEADER = 23
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 18})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"07-{name}.png", dpi=300, facecolor="white")
    plt.close(fig)


def schedules():
    """List every (source, destination, shard) for each simultaneous step."""
    ring = [[(r, (r + 1) % 4, (r - 1 - t) % 4) for r in GPU] for t in range(6)]
    yield "ring", ring

    # All four shards pass through c on their way to the root, a.
    single_tree = [
        [(r, 2, j) for r in (1, 3) for j in range(4)],
        [(2, 0, j) for j in range(4)],
    ]
    # Two mirrored trees, rooted at a for shards 0-1 and d for shards 2-3.
    tree = [
        [(r, 2, j) for r in (1, 3) for j in (0, 1)]
        + [(r, 1, j) for r in (0, 2) for j in (2, 3)],
        [(2, 0, 0), (2, 0, 1), (1, 3, 2), (1, 3, 3)],
    ]
    pat = [
        [(r, (r - 1) % 4, (r + offset) % 4) for r in GPU for offset in (1, 3)],
        [(r, (r + 2) % 4, (r + 2) % 4) for r in GPU],
    ]
    direct = [[(r, j, j) for r in GPU for j in GPU if r != j]]
    for name, steps in (
        ("single-tree", single_tree),
        ("tree", tree),
        ("pat", pat),
        ("direct", direct),
    ):
        reverse = [
            [(dst, src, j) for src, dst, j in sends] for sends in reversed(steps)
        ]
        yield name, steps + reverse

    # Butterfly dependencies for rank 0. Only the receiver of a pair continues.
    yield "reduce", [
        [
            (src, src - stride, j)
            for src in range(stride, 4, 2 * stride)
            for j in range(4)
        ]
        for stride in (1, 2)
    ]

    # GPU a alternates between b and c. A receiver forwards to d in
    # the next step, then to the other forwarder one step later.
    broadcast = [[] for _ in range(6)]
    for j in range(4):
        relay = 1 + j % 2
        broadcast[j].append((0, relay, j))
        broadcast[j + 1].append((relay, 3, j))
        broadcast[j + 2].append((relay, 3 - relay, j))
    yield "broadcast", broadcast


def advance(state, sends, reduce, target):
    """Reduce adds disjoint contributions. Gather overwrites the old slot."""
    result = [row.copy() for row in state]
    for src, dst, shard in sends:
        value = state[src][shard]
        if reduce:
            assert result[dst][shard].isdisjoint(value)
            result[dst][shard] |= value
        else:
            assert value == target and result[dst][shard] != target
            result[dst][shard] = value
    return result


def label(ax, x, y, value, color=INK, size=18):
    ax.text(x, y, value, ha="center", va="center", fontsize=size, color=color)


def cell(ax, x, y, height, text, fill="white", color=INK):
    ax.add_patch(
        Rectangle((x, y), WIDTH, height, facecolor=fill, edgecolor="#9fa4a9", lw=0.95)
    )
    label(ax, x + WIDTH / 2, y + height / 2, text, color)


def tables(ax, y, height, state, changed, target, show_equations):
    for r in GPU:
        x = LEFT + PITCH * r
        cell(ax, x, y, HEADER, "GPU " + RANKS[r], fill="#eaebed")
        for j, contributors in enumerate(state[r]):
            index = "₀₁₂₃"[j]
            value = "+".join(RANKS[i] + index for i in sorted(contributors))
            full = contributors == target
            if contributors == ALL:
                value = f"s{index}={value}" if show_equations else f"s{index}"
            cell(
                ax,
                x,
                y + HEADER + j * height,
                height,
                value,
                fill=YELLOW if full else "white",
                color=RED if full or (r, j) in changed else INK,
            )


def arrow(ax, points):
    ax.add_patch(
        FancyArrowPatch(
            path=DrawingPath(points),
            arrowstyle="-|>",
            mutation_scale=15,
            lw=1.65,
            color=INK,
            joinstyle="round",
            zorder=4,
        )
    )


def transfers(ax, name, y, height, sends):
    bottom = y + HEADER + 4 * height
    for src, dst, j in sends:
        distance = abs(dst - src)
        wrap = distance == 3 and name != "direct"
        right = dst < src if wrap else dst > src
        sign = 1 if right else -1
        a = LEFT + src * PITCH + (WIDTH if right else 0)
        b = LEFT + dst * PITCH + (0 if right else WIDTH)
        row = y + HEADER + (j + 0.5) * height
        if wrap:
            # Close the ring below the tables, nesting PAT's two wraparounds.
            margin = 14 + (7 if name == "pat" and j == 1 else 0)
            arrow(
                ax,
                [
                    (a, row),
                    (a + sign * margin, row),
                    (a + sign * margin, bottom + margin),
                    (b - sign * margin, bottom + margin),
                    (b - sign * margin, row),
                    (b - sign * 2, row),
                ],
            )
        elif distance == 1 or name in ("reduce", "broadcast"):
            # In the standalone schedules, any intervening cells are empty.
            arrow(ax, [(a, row), (b - sign * 2, row)])
        else:
            # Pass above or below intervening cells' text. Spread the
            # endpoints of simultaneous direct transfers to the same peer.
            offset = 12 if distance == 2 else -12
            end = row + (offset * 0.8 if name == "direct" else 0)
            arrow(
                ax,
                [
                    (a, end),
                    (a + sign * 32, row + offset),
                    (b - sign * 32, row + offset),
                    (b - sign * 2, end),
                ],
            )


def row_height(name, sends):
    if name in ("reduce", "broadcast"):
        return 23
    if name == "direct" and sends:
        return 38
    if any(abs(src - dst) == 2 for src, dst, _ in sends):
        return 36
    return 23


def diagram(name, steps):
    is_tree = name in ("single-tree", "tree")
    if name in ("reduce", "broadcast"):
        phases = (name.capitalize(),)
    elif is_tree:
        phases = ("Reduce", "Broadcast")
    else:
        phases = ("ReduceScatter", "AllGather")
    phase_length = len(steps) // len(phases)
    rows = steps + [[]]
    heights = [row_height(name, sends) for sends in rows]
    gap = 32
    height = sum(HEADER + 4 * h for h in heights) + gap * len(steps) + 12
    if is_tree:
        height += 50
    fig = plt.figure(figsize=(12.8, height * 0.016))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 800), ylim=(height, 0))
    ax.axis("off")
    # A standalone Broadcast copies a's original shards without reducing.
    target = frozenset([0]) if name == "broadcast" else ALL
    state = [[frozenset([r]) if r in target else frozenset() for _ in GPU] for r in GPU]
    changed = set()
    y = 6
    for t, (sends, h) in enumerate(zip(rows, heights)):
        # Each owner first holds its completed sum at the phase boundary.
        tables(ax, y, h, state, changed, target, show_equations=t == phase_length)
        mid = y + (HEADER + 4 * h) / 2
        if not sends:
            label(ax, 51, mid, "Output", size=17)
            break
        phase = phases[t // phase_length]
        label(ax, 51, mid - 10, phase, size=15)
        label(
            ax,
            51,
            mid + 10,
            "Step " + str(t % phase_length + 1),
            color="#606771",
            size=15,
        )
        transfers(ax, name, y, h, sends)
        state = advance(state, sends, phase in ("Reduce", "ReduceScatter"), target)
        if name == "reduce":
            # Hide contributions once they have been folded into the parent.
            for src, _, j in sends:
                state[src][j] = frozenset()
        changed = {(d, j) for _, d, j in sends}
        y += HEADER + 4 * h + gap
    for r, row in enumerate(state):
        expected = frozenset() if name == "reduce" and r != 0 else target
        assert all(value == expected for value in row)
    if is_tree:
        # Each arrow represents one 1 MB shard sent to one peer.
        sent = Counter(src for step in steps[phase_length:] for src, _, _ in step)
        label(ax, 51, height - 33, "Sent during", size=15)
        label(ax, 51, height - 15, "Broadcast", size=15)
        for r in GPU:
            label(ax, LEFT + r * PITCH + WIDTH / 2, height - 24, f"{sent[r]} MB")
    save(fig, name)


def error_plot():
    with (HERE / "07-error.csv").open() as data:
        rows = list(csv.DictReader(data))
    styles = [
        ("ring", "Ring", BLUE, "o", 12),
        ("tree", "Tree", "#aa4938", "^", 10),
        ("pat", "PAT", "#167765", "D", 9),
        ("direct_sum2", "Direct AlltoAll (Sum2)", "#654d91", "s", 9),
    ]
    fig, ax = plt.subplots(figsize=(12.8, 5.9))
    for key, name, color, marker, size in styles:
        series = [row for row in rows if row["algorithm"] == key]
        ranks = [int(row["ranks"]) for row in series]
        errors = [float(row["relative_l2_error"]) * 1e8 for row in series]
        ax.plot(
            ranks,
            errors,
            label=name,
            color=color,
            marker=marker,
            markersize=size,
            markerfacecolor="white",
            markeredgewidth=1.8,
            linewidth=1.8,
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ranks, [str(n) for n in ranks])
    ticks = [2, 3, 5, 10, 20, 40, 60]
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(2, 70)
    ax.set_xlabel("Number of ranks")
    ax.set_ylabel("Relative L₂ error (×10⁻⁸)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dfe4e8", linewidth=0.8)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        frameon=False,
        ncol=4,
        fontsize=16,
        columnspacing=1.25,
        handletextpad=0.5,
        handlelength=2,
    )
    fig.tight_layout(pad=0.6)
    save(fig, "error")


if __name__ == "__main__":
    for name, steps in schedules():
        diagram(name, steps)
    error_plot()
