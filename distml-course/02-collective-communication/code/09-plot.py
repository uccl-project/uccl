"""Draw the dispatch, combine, token layout, and replication examples in Chapter 9."""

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
LIGHT = "#e0e5ea"
WIDTH = 768


def canvas(height):
    fig = plt.figure(figsize=(WIDTH / 60, height / 60))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
    ax.axis("off")
    return ax


def save(ax, name):
    OUT.mkdir(exist_ok=True)
    ax.figure.savefig(OUT / f"09-{name}.png", dpi=300, facecolor="white")
    plt.close(ax.figure)


def label(ax, x, y, text, color=INK, size=19, align="center"):
    ax.text(x, y, text, ha=align, va="center", fontsize=size, color=color)


def box(ax, x, y, width, height, text="", fill="white", edge=INK, size=19):
    ax.add_patch(
        Rectangle((x, y - height / 2), width, height, fc=fill, ec=edge, lw=1.3)
    )
    if text:
        label(ax, x + width / 2, y, text, size=size)


def arrow(ax, start, end, color=INK):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=1.7,
            mutation_scale=15,
            shrinkA=1,
            shrinkB=1,
        ),
    )


def high_throughput():
    ax = canvas(282)
    for left, right, name in [(16, 270, "Server A"), (292, 752, "Server B")]:
        label(ax, (left + right) / 2, 17, name)
        ax.hlines(36, left, right, color=GRAY, lw=1)

    box(ax, 25, 153, 98, 86, "GPU A0")
    box(ax, 314, 153, 98, 86, "GPU B0")
    for y, gpu, experts in [(91, "B1", "E₁, E₂"), (215, "B2", "E₃")]:
        box(ax, 621, y, 114, 82)
        label(ax, 678, y - 14, f"GPU {gpu}")
        label(ax, 678, y + 14, experts, BLUE)

    label(ax, 219, 55, "RDMA", GRAY)
    arrow(ax, (123, 132), (314, 132), BLUE)
    label(ax, 219, 114, "x", BLUE)
    arrow(ax, (314, 174), (123, 174))
    label(ax, 219, 193, "s₁ + s₂ + s₃")

    label(ax, 516, 55, "NVLink", GRAY)
    for sign, partial in [(-1, "s₁ + s₂"), (1, "s₃")]:
        a, b = 153 + sign * 26, 153 + sign * 62
        arrow(ax, (412, a - 13), (621, b - 13), BLUE)
        arrow(ax, (621, b + 13), (412, a + 13))
        label(ax, 516, (a + b) / 2 - 31, "x", BLUE)
        label(ax, 516, (a + b) / 2 + 31, partial)
    arrow(ax, (85, 256), (139, 256), BLUE)
    label(ax, 150, 256, "Dispatch", BLUE, align="left")
    arrow(ax, (322, 256), (268, 256))
    label(ax, 333, 256, "Combine", align="left")
    save(ax, "ht")


def low_latency():
    ax = canvas(258)
    label(ax, 170, 19, "RDMA writes", BLUE)
    label(ax, 464, 19, "Slots reserved for A0")
    label(ax, 682, 19, "Count signal")
    box(ax, 14, 129, 94, 78, "GPU A0")
    for y, expert in [(65, "B1 · E₁"), (129, "B1 · E₂"), (203, "B2 · E₃")]:
        arrow(ax, (108, 129 + (y - 129) / 3), (241, y), BLUE)
        label(ax, 286, y, expert)
        for i in range(4):
            box(
                ax,
                338 + i * 63,
                y,
                63,
                39,
                "x" if i == 0 else "",
                PALE if i == 0 else "white",
            )
        label(ax, 682, y, "−2")
    ax.hlines(165, 251, 745, colors=GRAY, lw=1, linestyles=(0, (4, 4)))
    save(ax, "ll")


def layout():
    ax = canvas(217)
    label(ax, 121, 24, "Router choices")
    for y, token, experts in [(73, "x", "E₁, E₂"), (124, "y", "E₁"), (175, "z", "E₂")]:
        box(ax, 33, y, 46, 35, token, PALE if token == "x" else "white")
        arrow(ax, (86, y), (134, y), GRAY)
        label(ax, 175, y, experts)
    ax.vlines(246, 12, 204, colors=LIGHT, lw=1.6)
    for y, title, tokens in [
        (72, "do_expand=False", "xyz"),
        (169, "do_expand=True", "xyxz"),
    ]:
        label(ax, 365, y, title, size=17)
        for i, token in enumerate(tokens):
            x = 470 + i * 59 + (13 if len(tokens) == 4 and i >= 2 else 0)
            box(ax, x, y, 59, 43, token, PALE if token == "x" else "white")
    label(ax, 558.5, 28, "GPU B1", GRAY)
    label(ax, 529, 129, "E₁", GRAY)
    label(ax, 660, 129, "E₂", GRAY)
    save(ax, "layout")


def replication():
    ax = canvas(225)
    for x, title, loads in [
        (90, "Original placement", (6, 0)),
        (476, "One replica of E₁", (4, 2)),
    ]:
        label(ax, x + 96, 22, title)
        for y, gpu, count in [(71, "B1", loads[0]), (126, "B2", loads[1])]:
            label(ax, x - 12, y, f"GPU {gpu}", align="right", size=17)
            local = 2 if gpu == "B2" else 0
            for i in range(local + count):
                box(ax, x + i * 32, y, 32, 34, fill=LIGHT if i < local else "#a8cce8")
            label(
                ax,
                x + (local + count) * 32 + 10,
                y,
                str((local + count) * 128),
                align="left",
            )
    ax.vlines(371, 8, 157, colors=LIGHT, lw=1.6)
    for x, fill, name in [(172, "#a8cce8", "E₁"), (257, LIGHT, "E₃")]:
        box(ax, x, 190, 29, 29, fill=fill)
        label(ax, x + 51, 190, name)
    label(ax, 483, 190, "One block = 128 assignments", GRAY)
    save(ax, "replication")


if __name__ == "__main__":
    high_throughput()
    low_latency()
    layout()
    replication()
