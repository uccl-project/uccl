"""Draw the tile-level timeline, the three tile sizes, and the throughput chart."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

CODE = Path(__file__).resolve().parent
OUT = CODE.parent / "images"
INK = "#24272b"
BLUE = "#245e90"
GRAY = "#687683"
PALE = "#e6f0f8"
ORANGE = "#b4561c"
PALE_ORANGE = "#fbeadd"
WIDTH = 768
COMM = (PALE, BLUE)
COMPUTE = (PALE_ORANGE, ORANGE)
REMOTE_COMM = ("#8fb4d6", BLUE)
REMOTE_COMPUTE = ("#eba77f", ORANGE)


def canvas(height):
    fig = plt.figure(figsize=(WIDTH / 60, height / 60))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
    ax.axis("off")
    return ax


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"17-{name}.png", dpi=300, facecolor="white")
    plt.close(fig)


def label(ax, x, y, text, color=INK, size=16, align="center", weight="normal"):
    ax.text(
        x, y, text, ha=align, va="center", fontsize=size, color=color, fontweight=weight
    )


def box(ax, x, y, w, h, colors, text="", size=14, lw=1.5):
    face, edge = colors
    ax.add_patch(Rectangle((x, y), w, h, fc=face, ec=edge, lw=lw))
    if text:
        label(ax, x + w / 2, y + h / 2, text, color=edge, size=size)


def time_axis(ax, y):
    ax.annotate(
        "",
        xy=(750, y),
        xytext=(120, y),
        arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.4, mutation_scale=14),
    )
    label(ax, 735, y + 16, "Time", color=GRAY, size=14)


def timeline():
    ax = canvas(328)
    label(ax, 120, 18, "Separate kernels", align="left", weight="bold")
    label(ax, 108, 59, "GPU", size=15, align="right")
    box(ax, 120, 36, 270, 46, COMM, "AllGather")
    box(ax, 396, 36, 330, 46, COMPUTE, "GEMM")

    label(ax, 120, 116, "One fused kernel", align="left", weight="bold")
    label(ax, 108, 157, "RDMA", size=15, align="right")
    label(ax, 108, 207, "NVLink", size=15, align="right")
    label(ax, 108, 257, "Compute", size=15, align="right")
    for i in range(5):
        box(ax, 120 + 54 * i, 134, 50, 46, REMOTE_COMM)
    for i in range(6):
        box(ax, 120 + 25 * i, 184, 21, 46, COMM)
    for x in (274, 299, 324, 349, 390):
        box(ax, x, 184, 21, 46, REMOTE_COMM)
    for i in range(10):
        box(ax, 145 + 33 * i, 234, 29, 46, COMPUTE if i < 5 else REMOTE_COMPUTE)
    for y, comm, compute, text in (
        (167, COMM, COMPUTE, "Rows from this node"),
        (207, REMOTE_COMM, REMOTE_COMPUTE, "Rows from the other node"),
    ):
        box(ax, 510, y - 11, 18, 22, comm)
        box(ax, 532, y - 11, 18, 22, compute)
        label(ax, 560, y, text, size=14, align="left")
    time_axis(ax, 296)
    save(ax.figure, "timeline")


def tiles():
    ax = canvas(256)
    x0, y0, w, half = 120, 50, 600, 80
    label(ax, x0 + w / 2, 18, "32,768 columns", color=GRAY, size=15)
    label(ax, 108, y0 + half / 2, "128 rows", size=15, align="right")
    label(ax, 108, y0 + half * 1.5, "128 rows", size=15, align="right")
    for i in range(2):
        box(ax, x0, y0 + half * i, w, half, ("white", GRAY))
        label(ax, 500, y0 + half * (i + 0.5), "One RDMA write: 8 MiB", color=GRAY)
    box(ax, x0, y0, 220, 2 * half, COMM, lw=2.2)
    label(ax, x0 + 165, y0 + half, "One NVLink\ntile: 64 KiB", color=BLUE, size=14)
    box(ax, x0, y0, 110, half, COMPUTE, "One compute\nload: 16 KiB", size=14, lw=2.2)
    label(ax, x0 + 55, y0 + 2 * half + 20, "64 columns", color=ORANGE, size=14)
    label(ax, x0 + 165, y0 + 2 * half + 20, "64 columns", color=BLUE, size=14)
    save(ax.figure, "tiles")


def throughput():
    with open(CODE / "17-ag-gemm-cx7.csv") as f:
        rows = list(csv.DictReader(f))
    colors = {
        "cuBLAS + NCCL": "#a9b4be",
        "FLUX": "#7fb0a6",
        "Triton-distributed": BLUE,
        "mKernel": "#d9772f",
    }
    fig = plt.figure(figsize=(WIDTH / 60, 340 / 60))
    ax = fig.add_axes((0.09, 0.15, 0.89, 0.75))
    for i, (name, color) in enumerate(colors.items()):
        done = [(j, int(r[name])) for j, r in enumerate(rows) if r[name]]
        xs = [j + (i - 1.5) * 0.21 for j, _ in done]
        bars = ax.bar(xs, [v for _, v in done], 0.2, color=color, label=name)
        ax.bar_label(bars, fontsize=14, color=INK, padding=2)
    ax.set_xticks(range(len(rows)), [f"{int(r['M']):,}" for r in rows], fontsize=15)
    ax.set_xlabel("M", fontsize=16, color=INK)
    ax.set_ylabel("TFLOPS per GPU", fontsize=16, color=INK)
    ax.set_ylim(0, 550)
    ax.tick_params(axis="y", labelsize=14, colors=GRAY)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color="#e3e7ea")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=15)
    save(fig, "throughput")


if __name__ == "__main__":
    timeline()
    tiles()
    throughput()
