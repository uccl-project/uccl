#!/usr/bin/env python3
"""Draw chapter 6's collective semantics and CUDA stream ordering as PNGs.

Run with Python and Matplotlib installed:
    python 06-plot.py

Source for the operation semantics:
https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html

These are original input/output illustrations, not measured results or physical
communication schedules. Every input element is 1. Blue highlights rank 0's
contribution in copy collectives and the selected result in reduction collectives.

The stream diagram shows the ordinary AllReduce path in PyTorch 2.15.0:
https://github.com/pytorch/pytorch/blob/v2.15.0/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp
Its timelines are schematic; block widths are not measured execution times.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parent.parent / "images"
INK = "#292d32"
GRAY = "#edf0f2"
MUTED = "#69747d"
EDGE = "#88939c"
BLUE = "#356a94"
PALE_BLUE = "#dce9f3"
RANK_X = (3.0, 6.6, 10.2, 13.8)
CELL_W = 0.57
CELL_H = 0.58

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 18})


def text(ax, x, y, value, size=18, color=INK, **kwargs):
    kwargs.setdefault("ha", "center")
    ax.text(x, y, value, va="center", fontsize=size, color=color, zorder=5, **kwargs)


def canvas():
    fig, ax = plt.subplots(figsize=(12.8, 11.5))
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.015, top=0.985)
    ax.set(xlim=(0, 16), ylim=(0, 14.6))
    ax.set_axis_off()
    for y in (4.85, 9.65):
        ax.plot([0.2, 15.75], [y, y], color="#dde2e6", lw=0.8)
    return fig, ax


def panel(ax, base, name, root=False):
    text(ax, 0.2, base + 4.5, name, size=21, ha="left")
    for rank, x in enumerate(RANK_X):
        label = f"Rank {rank}" + (" (root)" if root and rank == 0 else "")
        text(ax, x, base + 3.85, label, size=17)
    text(ax, 0.2, base + 3.05, "Before", size=17, color=MUTED, ha="left")
    text(ax, 0.2, base + 1.15, "After", size=17, color=MUTED, ha="left")
    return base + 3.05, base + 1.15


def cells(ax, x, y, values, highlights=()):
    centers = [x + (i - (len(values) - 1) / 2) * CELL_W for i in range(len(values))]
    for i, (cx, value) in enumerate(zip(centers, values)):
        active = i in highlights
        ax.add_patch(
            Rectangle(
                (cx - CELL_W / 2, y - CELL_H / 2),
                CELL_W,
                CELL_H,
                facecolor=PALE_BLUE if active else GRAY,
                edgecolor=BLUE if active else EDGE,
                linewidth=1.15,
                zorder=3,
            )
        )
        text(ax, cx, y, str(value), size=20, color=BLUE if active else INK)
    return centers


def arrow(ax, source, target):
    ax.add_patch(
        FancyArrowPatch(
            source,
            target,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.5,
            color=BLUE,
            shrinkA=3,
            shrinkB=3,
            zorder=2,
        )
    )


def sum_node(ax, x, y):
    ax.add_patch(
        Circle((x, y), 0.19, facecolor="white", edgecolor=BLUE, lw=1.2, zorder=3)
    )
    text(ax, x, y, "+", size=19, color=BLUE)


def copy_collectives():
    fig, ax = canvas()
    for base, name in ((9.6, "Broadcast"), (4.8, "AllGather"), (0, "AlltoAll")):
        before, after = panel(ax, base, name, root=name == "Broadcast")
        inputs, outputs = [], []
        for rank, x in enumerate(RANK_X):
            n_input = 4 if name == "AlltoAll" else 1
            n_output = 1 if name == "Broadcast" else 4
            inputs.append(
                cells(ax, x, before, [1] * n_input, range(n_input) if rank == 0 else ())
            )
            outputs.append(cells(ax, x, after, [1] * n_output, (0,)))
        for rank in range(4):
            source = inputs[0][rank if name == "AlltoAll" else 0]
            arrow(
                ax,
                (source, before - CELL_H / 2),
                (outputs[rank][0], after + CELL_H / 2),
            )
        if name == "AllGather":
            text(ax, 8.4, base + 0.35, "Output slots: source 0–3", size=16, color=MUTED)
        elif name == "AlltoAll":
            text(
                ax,
                8.4,
                base + 0.35,
                "Input slots: destination 0–3     ·     Output slots: source 0–3",
                size=16,
                color=MUTED,
            )
    save(fig, "copy-collectives")


def reduce_collectives():
    fig, ax = canvas()
    for base, name in ((9.6, "Reduce"), (4.8, "AllReduce"), (0, "ReduceScatter")):
        before, after = panel(ax, base, name + "  (SUM)", root=name == "Reduce")
        middle = base + 2.1
        sum_x = 8.4 if name == "AllReduce" else RANK_X[0]
        for rank, x in enumerate(RANK_X):
            n_input = 4 if name == "ReduceScatter" else 1
            inputs = cells(ax, x, before, [1] * n_input, (0,))
            arrow(ax, (inputs[0], before - CELL_H / 2), (sum_x, middle + 0.19))
            if name == "Reduce" and rank != 0:
                text(ax, x, after, "—", size=20, color=MUTED)
                continue
            active = name != "ReduceScatter" or rank == 0
            cells(ax, x, after, [4], (0,) if active else ())
            if active:
                arrow(ax, (sum_x, middle - 0.19), (x, after + CELL_H / 2))
            if name == "ReduceScatter":
                text(ax, x, base + 0.58, f"Shard {rank}", size=16, color=MUTED)
        sum_node(ax, sum_x, middle)
    save(fig, "reduce-collectives")


def stream_ordering():
    fig, ax = plt.subplots(figsize=(13, 8))
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.02, top=0.98)
    ax.set(xlim=(0, 16.6), ylim=(0, 9.4))
    ax.set_axis_off()

    def lane(y, label):
        text(ax, 0.1, y, label, size=17, ha="left")
        ax.plot([3.4, 16.3], [y, y], color="#cbd2d8", lw=1, zorder=0)

    def block(start, end, y, label, communication=False, wait=False):
        ax.add_patch(
            Rectangle(
                (start, y - 0.36),
                end - start,
                0.72,
                facecolor="white" if wait else PALE_BLUE if communication else GRAY,
                edgecolor=BLUE if communication else EDGE,
                linewidth=1.2,
                hatch="///" if wait else None,
                zorder=2,
            )
        )
        if label:
            text(ax, (start + end) / 2, y, label, size=18)

    def event(x, y):
        ax.plot([x], [y], "o", ms=6, mfc="white", mec=BLUE, mew=1.3, zorder=6)

    text(ax, 0.1, 8.95, "Synchronous  ·  async_op=False", size=21, ha="left")
    lane(7.8, "Current CUDA\nstream")
    lane(6.4, "Internal PyTorch\nstream")
    block(3.5, 5.3, 7.8, "x = a @ b")
    block(5.3, 9.7, 7.8, "AllReduce(x)", communication=True)
    block(9.7, 12.8, 7.8, "z = c @ d")
    block(12.8, 15.9, 7.8, "Use x")
    text(
        ax,
        9.7,
        6.4,
        "Not used for this call",
        size=17,
        color=MUTED,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 5},
    )
    ax.plot([0.1, 16.3], [5.65, 5.65], color="#dde2e6", lw=0.8)

    text(ax, 0.1, 5.1, "Asynchronous  ·  async_op=True", size=21, ha="left")
    lane(3.65, "Current CUDA\nstream")
    lane(1.8, "Internal PyTorch\nstream")
    block(3.5, 5.3, 3.65, "x = a @ b")
    block(5.3, 8.3, 3.65, "z = c @ d")
    block(8.3, 9.7, 3.65, "", wait=True)
    block(9.7, 12.8, 3.65, "Use x")
    block(5.3, 9.7, 1.8, "AllReduce(x)", communication=True)

    event(5.3, 3.65 - 0.36)
    arrow(ax, (5.3, 3.65 - 0.36), (5.3, 1.8 + 0.36))
    text(ax, 4.95, 2.72, "Input ready", size=16, ha="right", color=BLUE)
    event(9.7, 1.8 + 0.36)
    arrow(ax, (9.7, 1.8 + 0.36), (9.7, 3.65 - 0.36))
    text(ax, 10.05, 2.72, "Result ready", size=16, ha="left", color=BLUE)
    text(ax, 9.0, 4.53, "work.wait()", size=17)
    text(ax, 9.0, 4.18, "queues a GPU wait", size=14, color=MUTED)

    ax.add_patch(
        FancyArrowPatch(
            (3.4, 0.65),
            (16.3, 0.65),
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1,
            color=MUTED,
        )
    )
    text(ax, 9.8, 0.23, "GPU execution time (schematic)", size=16, color=MUTED)
    save(fig, "stream-ordering")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"06-{name}.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    copy_collectives()
    reduce_collectives()
    stream_ordering()
