"""Regenerate the context parallelism diagrams with Matplotlib."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

IMAGES = Path(__file__).resolve().parents[1] / "images"
INK, GRAY, LINE = "#252b33", "#546675", "#cbd3da"
COLORS = ["#195988", "#a0442b", "#166c5f", "#675292"]
FILLS = ["#e2effa", "#fff0e5", "#ddf2eb", "#eee9fa"]
SUB = "₀₁₂₃₄₅₆₇"
GPUS = "abcd"


def canvas(height):
    fig = plt.figure(figsize=(768 / 60, height / 60))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 768), ylim=(height, 0))
    ax.axis("off")
    return ax


def save(ax, name):
    IMAGES.mkdir(exist_ok=True)
    ax.figure.savefig(IMAGES / f"14-{name}.png", dpi=300, facecolor="white")
    plt.close(ax.figure)


def label(ax, x, y, txt, ink=INK, size=19, bold=False):
    ax.text(
        x,
        y,
        txt,
        ha="center",
        va="center",
        color=ink,
        fontsize=size,
        fontweight="bold" if bold else "normal",
    )


def box(ax, x, y, w, h, txt="", gpu=None, size=18, faded=False):
    edge, fill = (GRAY, "white") if gpu is None else (COLORS[gpu], FILLS[gpu])
    if faded:
        edge, fill = LINE, "white"
    ax.add_patch(
        Rectangle(
            (x - w / 2, y - h / 2),
            w,
            h,
            edgecolor=edge,
            facecolor=fill,
            lw=1.35,
            linestyle="--" if faded else "-",
        )
    )
    if txt:
        label(ax, x, y, txt, GRAY if faded else edge, size)


def arrow(ax, x, y, end_x, end_y, color=GRAY):
    ax.annotate(
        "",
        xy=(end_x, end_y),
        xytext=(x, y),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, mutation_scale=16),
    )


def rule(ax, x1, x2, y):
    ax.plot([x1, x2], [y, y], color=LINE, lw=1.2)


def triangle(ax, x, y, pitch, owners, highlight=None):
    """A square denotes one unmasked query-key pair, including self."""
    for j in range(8):
        label(ax, x + j * pitch, y - pitch * 1.12, "k" + SUB[j], GRAY, 18)
    for i, gpu in enumerate(owners):
        cy = y + i * pitch
        label(ax, x - pitch * 1.15, cy, "q" + SUB[i], COLORS[gpu], 18, i == highlight)
        for j in range(i + 1):
            box(ax, x + j * pitch, cy, pitch - 2, pitch - 2, gpu=gpu)
    if highlight is not None:
        cy = y + highlight * pitch
        ax.add_patch(
            Rectangle(
                (x - pitch / 2 - 1, cy - pitch / 2 - 1),
                (highlight + 1) * pitch + 2,
                pitch + 2,
                lw=2.2,
                edgecolor=INK,
                facecolor="none",
            )
        )


def dependency():
    ax = canvas(282)
    triangle(ax, 55, 48, 30, [i // 2 for i in range(8)], 5)
    label(ax, 534, 24, "Query 5 on GPU c", COLORS[2], 20)
    # Show KV ownership in the same order as the columns on the left.
    for i in range(4):
        x = 354 + 119 * i
        label(ax, x, 75, "GPU " + GPUS[i], COLORS[i])
        for j, key in enumerate(("k", "v")):
            text = ", ".join(key + SUB[2 * i + t] for t in range(2))
            box(ax, x, 111 + 36 * j, 100, 36, text, i, faded=i == 3)
        label(ax, x, 189, ("Remote", "Remote", "Local", "Masked")[i], GRAY, 18)
    arrow(ax, 226, 198, 283, 198)
    rule(ax, 301, 764, 218)
    label(ax, 532, 248, "6 scores → 1 softmax → 1 output")
    save(ax, "dependency")


def gather():
    ax = canvas(280)
    label(ax, 194, 18, "Forward", size=20)
    label(ax, 572, 18, "Backward", size=20)
    label(ax, 194, 53, "AllGather", bold=True)
    label(ax, 572, 53, "ReduceScatter", bold=True)
    for i in range(4):
        y = 94 + 43 * i
        label(ax, 44, y, "GPU " + GPUS[i], COLORS[i])
        box(ax, 121, y, 61, 32, f"{2*i}, {2*i+1}", i)
        arrow(ax, 154, y, 190, y)
        for j in range(4):
            text = f"{2*j}, {2*j+1}"
            box(ax, 216 + 45 * j, y, 45, 32, text, j, 16)
            box(
                ax, 410 + 45 * j, y, 45, 32, text if j <= i else "0", j, 16, faded=j > i
            )
        arrow(ax, 569, y, 612, y)
        box(ax, 646, y, 61, 32, f"{2*i}, {2*i+1}", i)
        label(ax, 725, y, "GPU " + GPUS[i], COLORS[i])
    label(ax, 121, 265, "Local KV", GRAY, 17)
    label(ax, 284, 265, "Full KV", GRAY, 17)
    label(ax, 475, 265, "Partial dK, dV", GRAY, 17)
    label(ax, 650, 265, "Summed dK, dV", GRAY, 17)
    ax.plot([380] * 2, [5, 277], color=LINE, lw=1.2)
    save(ax, "allgather")


def ring():
    ax = canvas(254)
    for i in range(4):
        y = 64 + i * 53
        label(ax, 40, y, "GPU " + GPUS[i], COLORS[i])
        label(ax, 128, y, f"q{SUB[2*i]}, q{SUB[2*i+1]}")
    label(ax, 128, 17, "Queries", GRAY)
    for step in range(4):
        x = 251 + 147 * step
        label(ax, x, 17, "Local" if not step else f"Hop {step}", GRAY)
        for i in range(4):
            source = (i - step) % 4
            y = 64 + i * 53
            box(
                ax,
                x,
                y,
                109,
                35,
                f"KV {2*source}, {2*source+1}",
                source,
                faded=source > i,
            )
            if step < 3 and i < 3:
                arrow(
                    ax,
                    x + 56,
                    y + 13,
                    x + 89,
                    y + 41,
                    COLORS[source] if source <= i else LINE,
                )
    save(ax, "ring")


def ulysses():
    ax = canvas(312)
    for stage, x in enumerate((60, 345, 630)):
        label(ax, x + 39, 14, ("Local Q, K, V", "Attention", "Local output")[stage])
        for j in range(4):
            label(ax, x + 26 * j, 47, f"h{SUB[j]}", GRAY, 17)
            for i in range(8):
                y = 74 + 23 * i
                if j == 0:
                    label(ax, x - 32, y, f"x{SUB[i]}", GRAY, 17)
                gpu = j if stage == 1 else i // 2
                box(ax, x + 26 * j, y, 26, 23, GPUS[gpu], gpu, 17)
        label(ax, x + 39, 270, "8 × 1 × 2" if stage == 1 else "2 × 4 × 2", GRAY)
    for x in [241, 526]:
        label(ax, x, 123, "AlltoAll", bold=True)
        arrow(ax, x - 70, 153, x + 59, 153)
    label(ax, 384, 298, "Per tensor per GPU   (tokens × heads × features)", GRAY, 17)
    save(ax, "ulysses")


def zigzag():
    ax = canvas(309)
    for i, owners in enumerate(([j // 2 for j in range(8)], [0, 1, 2, 3, 3, 2, 1, 0])):
        start = 392 * i
        label(ax, start + 182, 16, "Zigzag" if i else "Contiguous", size=20)
        triangle(ax, start + 49, 76, 25, owners)
        label(ax, start + 308, 49, "Pairs", GRAY, 18)
        for j in range(4):
            y = 90 + 45 * j
            pairs = sum(k + 1 for k, rank in enumerate(owners) if rank == j)
            label(ax, start + 280, y, "GPU " + GPUS[j], COLORS[j], 18)
            label(ax, start + 350, y, str(pairs), COLORS[j], 19, True)
        rule(ax, start + 10, start + 374, 272)
        label(ax, start + 188, 292, "9 pairs per GPU" if i else "3 to 15 pairs per GPU")
    ax.plot([383] * 2, [3, 304], color=LINE, lw=1.25)
    save(ax, "zigzag")


def packing():
    ax = canvas(254)
    # Sequence A has eight tokens. B, C, D and E have two tokens each.
    for i in range(2):
        start = 390 * i
        label(ax, start + 190, 16, "After packing" if i else "Whole sequences", size=20)
        label(ax, start + 328, 54, "Pairs", GRAY, 18)
        for gpu in range(2):
            y = 91 + 98 * gpu
            label(ax, start + 40, y, "GPU " + GPUS[gpu], GRAY, 18)
            a_tokens = (
                ([2, 3, 4, 5] if gpu else [0, 1, 6, 7])
                if i
                else ([] if gpu else list(range(8)))
            )
            shorts = ("DE" if gpu else "BC") if i else ("BCDE" if gpu else "")
            left = start + 84
            for j, t in enumerate(a_tokens):
                box(ax, left + 13 + 26 * j, y, 26, 35, "A" + SUB[t], 0, 16)
            left += 26 * len(a_tokens)
            for j, letter in enumerate(shorts):
                box(ax, left + 26 + 52 * j, y, 52, 35, letter, 1, 18)
            pairs = sum(t + 1 for t in a_tokens) + 3 * len(shorts)
            label(ax, start + 328, y, str(pairs), INK, 20, True)
        if i:
            for j in range(2):
                label(ax, start + 136 + 104 * j, 55, "4 tokens", GRAY, 16)
    ax.plot([382] * 2, [5, 218], color=LINE, lw=1.25)
    label(ax, 384, 238, "A has 8 tokens. B, C, D and E each have 2.", GRAY, 18)
    save(ax, "packing")


if __name__ == "__main__":
    dependency()
    gather()
    ring()
    ulysses()
    zigzag()
    packing()
