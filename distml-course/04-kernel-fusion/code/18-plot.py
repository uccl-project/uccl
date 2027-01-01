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
    """Isolate the edges from producer P0 in the three-GPU example."""
    ax = canvas(230)
    ax.plot([384, 384], [5, 224], color=GRID, lw=1)
    for x, title in [(0, "Consumer counters"), (384, "Producer flags")]:
        label(ax, x + 192, 18, title, bold=True)
        label(ax, x + 192, 49, "GPU 0", GRAY)
        box(ax, x + 123, 65, 138, 38, COMM, "P₀" if not x else "P₀   ready")
        for i, cx in enumerate([x + 96, x + 288]):
            delta = 1 if i == 0 else -1
            label(ax, cx, 215, f"GPU {i+1}", GRAY)
            box(
                ax,
                cx - 74,
                172,
                148,
                32,
                COMPUTE,
                ("C₁   count", "C₂   count")[i] if not x else ("C₁", "C₂")[i],
            )
            a, b = (cx + delta * 53, 105), (cx + delta * 8, 171)
            if x:
                arrow(ax, *b, *a, ORANGE)
            else:
                arrow(ax, *a, *b)
            label(ax, cx - delta * 8, 137, "Poll" if x else "+1", ORANGE if x else BLUE)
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
