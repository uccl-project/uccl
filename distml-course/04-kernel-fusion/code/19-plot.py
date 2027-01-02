"""Draw buffer lifetimes, the MSCCL++ RSAG scratch layout, and an idealized timeline."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parents[1] / "images"
INK, GRAY, GRID = "#24272b", "#5d6e7e", "#bdc8d2"
BLUE, ORANGE = "#245e90", "#b4561c"
COMM, COMPUTE = ("#e6f0f8", BLUE), ("#fbeadd", ORANGE)
PLAIN, EMPTY = ("#f2f4f6", INK), ("white", GRID)


def canvas(height):
    fig = plt.figure(figsize=(768 / 60, height / 60))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 768), ylim=(height, 0))
    ax.axis("off")
    return ax


def label(ax, x, y, text, color=INK, size=17, align="center", bold=False):
    ax.text(
        x,
        y,
        text,
        ha=align,
        va="center",
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
    )


def box(ax, x, y, w, h, colors, text="", size=16):
    face, edge = colors
    ax.add_patch(Rectangle((x, y), w, h, fc=face, ec=edge, lw=1.3))
    if text:
        label(ax, x + w / 2, y + h / 2, text, edge, size)


def arrow(ax, x, y, ex, ey, color=BLUE):
    ax.annotate(
        "",
        xy=(ex, ey),
        xytext=(x, y),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, mutation_scale=14),
    )


def save(ax, name):
    ax.figure.savefig(OUT / f"19-{name}.png", dpi=300, facecolor="white")
    plt.close(ax.figure)


def double_buffer():
    """Keep the duration of the four transfers and four GEMMs fixed."""
    ax = canvas(314)
    x0, stride = 138, 77
    for depth, y in [(1, 54), (2, 204)]:
        label(
            ax,
            x0,
            y - 36,
            "Single buffer" if depth == 1 else "Double buffer",
            bold=True,
            align="left",
        )
        for row, role in enumerate(("GPU 0 writes", "GPU 1 reads")):
            label(ax, x0 - 12, y + row * 48, role, align="right", size=16)
        for i, tile in enumerate("ABCD"):
            x = x0 + stride * (2 * i if depth == 1 else i)
            slot = f"slot {i % depth}"
            box(ax, x, y - 16, 73, 32, COMM, f"{tile} → {slot}", 15)
            box(ax, x + stride, y + 32, 73, 32, COMPUTE, f"{tile} ← {slot}", 15)
            arrow(ax, x + stride - 1, y + 16, x + stride + 9, y + 32)
            if i + depth < 4:
                arrow(
                    ax, x + 2 * stride - 14, y + 32, x + 2 * stride - 4, y + 16, ORANGE
                )
        arrow(ax, x0, y + 78, 748, y + 78, GRAY)
    label(ax, 743, 300, "Time", GRAY, 15, "right")
    ax.plot([12, 756], [148, 148], lw=1, color=GRID)
    save(ax, "double-buffer")


def layout():
    """Four ranks. GPU a reads its own input directly and stores s0 locally."""
    ax = canvas(337)
    left, slot_width, gap = 19, 230, 20
    half = slot_width / 2
    for i in range(3):
        x = left + (slot_width + gap) * i
        label(ax, x + half, 16, f"Slot {i}", bold=True)
        box(ax, x, 34, half, 35, COMM, "RS inputs")
        box(ax, x + half, 34, half, 35, COMPUTE, "AG results")
    for x, x2 in [(left, left), (left + slot_width, 749)]:
        ax.plot([x, x2], [70, 127], color=GRAY, lw=1, ls=(0, (4, 3)))
    label(ax, 199, 109, "GPU a · Slot 0", bold=True)
    for j, (values, style) in enumerate(
        [
            (("–", "b₀", "c₀", "d₀"), COMM),
            (("–", "s₁", "s₂", "s₃"), COMPUTE),
        ]
    ):
        x = 19 + j * 374
        for i, value in enumerate(values):
            box(ax, x + 89 * i, 128, 89, 41, style if i else PLAIN, value, 20)
            if i:
                cx = x + 89 * (i + 0.5)
                arrow(ax, cx, 171, cx, 219 if j == 0 else 285, style[1])
    label(ax, 62, 201, "Local input", GRAY, 16)
    box(ax, 30, 221, 64, 38, PLAIN, "a₀", 19)
    arrow(ax, 96, 240, 139, 240, GRAY)
    box(ax, 141, 221, 324, 38, COMPUTE, "s₀ = a₀ + b₀ + c₀ + d₀", 19)
    arrow(ax, 437.5, 260, 437.5, 285, ORANGE)
    label(ax, 375, 307, "Output", GRAY, 16, "right")
    for i, v in enumerate(("s₀", "s₁", "s₂", "s₃")):
        box(ax, 393 + 89 * i, 287, 89, 39, COMPUTE, v, 19)
    save(ax, "scratch-layout")


def schedule(n, depth):
    """Earliest start with three unit-time stages and one credit per slot."""
    free = [0] * depth
    next_put = 0
    for i in range(n):
        slot = i % depth
        start = max(next_put, free[slot])
        next_put = start + 1
        free[slot] = start + 3
        yield start, slot


def pipeline():
    ax = canvas(382)
    for d, y in [(2, 41), (3, 230)]:
        label(ax, 10, y - 24, f"{d} slots", bold=True, align="left")
        label(ax, 748, y - 24, "Numbers = iterations", GRAY, 15, "right")
        for row, (name, style) in enumerate(
            [("PUT", COMM), ("REDUCE", COMPUTE), ("RECV", COMM)]
        ):
            label(ax, 112, y + row * 37 + 15, name, size=16, align="right")
            for t in range(10):
                box(ax, 126 + 62 * t, y + row * 37, 58, 31, EMPTY)
            for i, (start, _) in enumerate(schedule(6, d)):
                box(
                    ax,
                    126 + 62 * (start + row),
                    y + row * 37,
                    58,
                    31,
                    style,
                    str(i),
                    17,
                )
        for t in range(11):
            label(ax, 124 + 62 * t, y + 124, str(t), GRAY, 14)
    ax.plot([10, 758], [188, 188], color=GRID, lw=1)
    label(ax, 748, 373, "Time", GRAY, 15, "right")
    save(ax, "pipeline")


if __name__ == "__main__":
    double_buffer()
    layout()
    pipeline()
