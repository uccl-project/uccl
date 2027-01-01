"""Draw the tile handoff, remote signaling, and local NVLS flag replicas."""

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
    ax.figure.savefig(OUT / f"18-{name}.png", dpi=300, facecolor="white")
    plt.close(ax.figure)


def publication():
    """Follow one generation of a peer-memory tile. Arrows show dependencies."""
    ax = canvas(168)
    for y, gpu, role in [(36, "GPU 0", "Producer"), (112, "GPU 1", "Consumer")]:
        label(ax, 105, y - 7, gpu, align="right", bold=True)
        label(ax, 105, y + 14, role, GRAY, 15, "right")
    box(ax, 128, 15, 152, 42, COMM, "Write tile")
    arrow(ax, 282, 36, 318, 36)
    box(ax, 320, 15, 170, 42, COMM, "Release: ready = 7")
    box(ax, 195, 91, 170, 42, PLAIN, "Poll local flag")
    arrow(ax, 367, 112, 401, 112, GRAY)
    box(ax, 403, 91, 168, 42, COMM, "Acquire: read 7")
    arrow(ax, 440, 58, 474, 89)
    arrow(ax, 573, 112, 604, 112, ORANGE)
    box(ax, 606, 91, 142, 42, COMPUTE, "Read tile")
    arrow(ax, 128, 152, 690, 152, GRAY)
    label(ax, 723, 152, "Time", GRAY, 15)
    save(ax, "publication")


def fanout():
    """Show P0's fan-out and C1's fan-in, with arrows for remote accesses."""
    ax = canvas(230)
    ax.plot([384, 384], [5, 224], color=GRID, lw=1)
    for x, title in [(0, "Consumer-side counters"), (384, "Producer-side flags")]:
        label(ax, x + 192, 18, title, bold=True)
        polling = x != 0
        for cx, producer, consumer, src, dst in [
            (x + 96, "P₀", "C₁", 0, 1),
            (x + 288, "P₂", "C₂", 2, 2),
        ]:
            label(ax, cx, 48, f"GPU {src}", GRAY, 16)
            label(ax, cx, 215, f"GPU {dst}", GRAY, 16)
            top = f"{producer} flag" if polling else producer
            bottom = consumer if polling else f"{consumer} count"
            box(ax, cx - 70, 64, 140, 34, COMM, top)
            box(ax, cx - 70, 165, 140, 34, COMPUTE, bottom)
        color = ORANGE if polling else BLUE
        for start, end, tx in [
            (76, 76, 45),
            (133, 251, 132),
            (251, 133, 252),
        ]:
            if start > end:
                # Leave a small gap where the two independent transfers cross.
                ax.plot([x + 199, x + 185], [128, 135], color="white", lw=6, zorder=3)
            a, b = (x + start, 100), (x + end, 163)
            if polling:
                a, b = b, a
            arrow(ax, *a, *b, color)
            label(ax, x + tx, 131, "Poll" if polling else "+1", color, 16)
    save(ax, "fanout")


def multicast():
    """Each producer owns one flag. Only producer 0 has published this round."""
    ax = canvas(264)
    label(ax, 384, 16, "GPU 0 · Producer 0", bold=True)
    arrow(ax, 384, 33, 384, 76)
    label(ax, 398, 54, "multimem.st", BLUE, 16, "left")
    box(ax, 26, 78, 716, 34, COMM, "NVSwitch")
    for gpu, cx in enumerate([122, 384, 646]):
        arrow(ax, cx - 64, 114, cx - 64, 141)
        for j in range(3):
            x = cx - 96 + 64 * j
            box(ax, x, 143, 64, 36, COMM if j == 0 else EMPTY)
            label(ax, x + 32, 161, "1" if j == 0 else "0", BLUE if j == 0 else GRAY, 18)
            label(ax, x + 32, 196, ("P₀", "P₁", "P₂")[j], GRAY, 16)
        label(ax, cx, 226, f"GPU {gpu}", bold=True)
        label(
            ax,
            cx,
            248,
            ("C₀ needs P₁, P₂", "C₁ needs P₀, P₂", "C₂ needs P₀, P₁")[gpu],
            ORANGE,
            16,
        )
    save(ax, "multicast")


if __name__ == "__main__":
    publication()
    fanout()
    multicast()
