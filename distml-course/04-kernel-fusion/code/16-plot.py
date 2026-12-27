"""Draw the two-batch prefill timeline and the two dispatch launch orders."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parents[1] / "images"
INK = "#24272b"
BLUE = "#245e90"
GRAY = "#687683"
PALE = "#e6f0f8"
ORANGE = "#b4561c"
PALE_ORANGE = "#fbeadd"
WIDTH = 768
COLORS = {"A": (PALE, BLUE), "B": (PALE_ORANGE, ORANGE), "-": ("white", GRAY)}


def canvas(height):
    fig = plt.figure(figsize=(WIDTH / 60, height / 60))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
    ax.axis("off")
    return ax


def save(ax, name):
    OUT.mkdir(exist_ok=True)
    ax.figure.savefig(OUT / f"16-{name}.png", dpi=300, facecolor="white")
    plt.close(ax.figure)


def label(ax, x, y, text, color=INK, size=16, align="center", weight="normal"):
    ax.text(
        x, y, text, ha=align, va="center", fontsize=size, color=color, fontweight=weight
    )


def task(ax, x, y, w, text, batch, dashed=False):
    face, edge = COLORS[batch]
    style = (0, (4, 3)) if dashed else "-"
    ax.add_patch(Rectangle((x, y), w, 46, fc=face, ec=edge, lw=1.5, linestyle=style))
    label(ax, x + w / 2, y + 23, text, color=edge, size=14)


def time_axis(ax, y):
    ax.annotate(
        "",
        xy=(750, y),
        xytext=(120, y),
        arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.4, mutation_scale=14),
    )
    label(ax, 735, y + 16, "Time", color=GRAY, size=14)


def prefill():
    ax = canvas(212)
    label(ax, 108, 63, "Compute\nstream", size=15, align="right")
    label(ax, 108, 133, "Comm.\nstream", size=15, align="right")
    starts = [120, 246, 372, 498, 624]
    for x, text, batch in zip(
        starts,
        ["A: Attn", "B: Attn", "A: MoE", "B: MoE", "A: shared,\nnext Attn"],
        "ABABA",
    ):
        task(ax, x, 40, 122, text, batch)
    for x, text, batch in zip(
        starts[1:],
        ["A: dispatch", "B: dispatch", "A: combine", "B: combine"],
        "ABAB",
    ):
        task(ax, x, 110, 112, text, batch)
    time_axis(ax, 178)
    save(ax, "prefill")


def launch():
    ax = canvas(508)

    def rows(top, title):
        label(ax, 120, top, title, align="left", weight="bold")
        for i, name in enumerate(["CPU", "Compute\nstream", "Comm.\nstream"]):
            label(ax, 108, top + 43 + 60 * i, name, size=15, align="right")

    rows(20, "Dispatch launched first")
    task(ax, 276, 40, 100, "Blocked", "-")
    task(ax, 120, 100, 150, "A: Attn", "A")
    task(ax, 276, 100, 100, "Idle", "-", dashed=True)
    task(ax, 382, 100, 150, "B: Attn", "B")
    task(ax, 538, 100, 150, "A: MoE", "A")
    task(ax, 276, 160, 150, "A: dispatch", "A")
    time_axis(ax, 224)

    rows(272, "B's attention launched first")
    task(ax, 276, 292, 100, "Blocked", "-")
    task(ax, 120, 352, 150, "A: Attn", "A")
    task(ax, 276, 352, 150, "B: Attn", "B")
    task(ax, 432, 352, 150, "A: MoE", "A")
    task(ax, 276, 412, 150, "A: dispatch", "A")
    time_axis(ax, 476)
    save(ax, "launch")


if __name__ == "__main__":
    prefill()
    launch()
