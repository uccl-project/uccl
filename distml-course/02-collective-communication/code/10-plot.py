"""Draw the replica catch-up and NCCL rank changes in Chapter 10."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parents[1] / "images"
INK = "#24272b"
BLUE = "#245e90"
GRAY = "#62717e"
PALE = "#e6f0f8"
RUST = "#a54530"
WIDTH = 768


def canvas(height):
    fig = plt.figure(figsize=(WIDTH / 60, height / 60))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
    ax.axis("off")
    return ax


def save(ax, name):
    OUT.mkdir(exist_ok=True)
    ax.figure.savefig(OUT / f"10-{name}.png", dpi=300, facecolor="white")
    plt.close(ax.figure)


def label(ax, x, y, text, color=INK, align="center"):
    ax.text(x, y, text, ha=align, va="center", fontsize=19, color=color)


def box(ax, x, y, width, text, color=INK, fill="white"):
    ax.add_patch(
        Rectangle((x - width / 2, y - 20), width, 40, fc=fill, ec=color, lw=1.3)
    )
    label(ax, x, y, text, color)


def arrow(ax, start, end, color=GRAY):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=1.6,
            mutation_scale=15,
            shrinkA=1,
            shrinkB=1,
        ),
    )


def catch_up():
    ax = canvas(242)
    for left, right, text in [
        (127, 251, "After step 104"),
        (277, 618, "Step 105"),
        (644, 756, "Step 106"),
    ]:
        label(ax, (left + right) / 2, 17, text)
        ax.hlines(36, left, right, color=GRAY, lw=1)

    for y, name, gradient in [(75, "Replicas 0, 2", "g₀, g₂"), (207, "Replica 1", "0")]:
        label(ax, 10, y, name, align="left")
        box(ax, 189, y, 114, "State")
        arrow(ax, (246, y), (279, y))
        box(ax, 320, y, 82, gradient)
        port = 131 if y < 141 else 151
        arrow(ax, (361, y), (405, port))
        arrow(ax, (483, port), (520, y), BLUE)
        box(ax, 568, y, 96, "Apply g", BLUE, PALE)
        arrow(ax, (616, y), (650, y))
        box(ax, 700, y, 100, "Train")

    arrow(ax, (189, 95), (189, 187), BLUE)
    label(ax, 179, 141, "Copy", BLUE, "right")
    box(ax, 444, 141, 78, "FTAR")
    save(ax, "catch-up")


def membership():
    ax = canvas(280)
    columns = [223, 380, 537, 694]
    for rank, x in enumerate(columns):
        label(ax, x, 17, f"Rank {rank}")
        ax.hlines(36, x - 57, x + 57, color=GRAY, lw=1)

    for y, name, gpus in [
        (72, "Original", "abcd"),
        (158, "After shrink", "acd"),
        (244, "After grow", "acde"),
    ]:
        label(ax, 14, y, name, align="left")
        for x, gpu in zip(columns, gpus):
            color = {"b": RUST, "e": BLUE}.get(gpu, INK)
            fill = PALE if gpu == "e" else "white"
            box(ax, x, y, 114, f"GPU {gpu}", color, fill)

    for i, old_rank in enumerate([0, 2, 3]):
        x = columns[i]
        arrow(ax, (columns[old_rank], 92), (x, 138))
        arrow(ax, (x, 178), (x, 224))
    label(ax, columns[1], 110, "Excluded", RUST)
    label(ax, columns[3], 185, "New rank", BLUE)
    arrow(ax, (columns[3], 198), (columns[3], 224), BLUE)
    save(ax, "membership")


if __name__ == "__main__":
    catch_up()
    membership()
