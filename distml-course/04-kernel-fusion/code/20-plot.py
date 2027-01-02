"""Compare SM and warp assignments, fused execution, and prefill throughput."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parents[1] / "images"
INK, GRAY, GRID = "#24272b", "#5d6e7e", "#bdc8d2"
BLUE, ORANGE = "#245e90", "#b4561c"
COMM, COMPUTE = ("#e6f0f8", BLUE), ("#fbeadd", ORANGE)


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


def save(ax, name):
    ax.figure.savefig(OUT / f"20-{name}.png", dpi=300, facecolor="white")
    plt.close(ax.figure)


def roles():
    """Show NVLS CTA and warp IDs at eight ranks, assuming one CTA per SM on top."""
    ax = canvas(267)
    for y, title, unit, n, groups in [
        (
            43,
            "SM pipeline · 40 SMs per GPU, one CTA per SM",
            "CTA",
            40,
            [
                (16, "Copy in · 16 SMs", COMM),
                (8, "Reduce · 8 SMs", COMPUTE),
                (16, "Copy out · 16 SMs", COMM),
            ],
        ),
        (
            180,
            "Warp pipeline · 32 warps per CTA",
            "Warp",
            32,
            [(14, "Copy in", COMM), (14, "Copy out", COMM), (4, "Reduce", COMPUTE)],
        ),
    ]:
        label(ax, 384, y - 26, title, bold=True)
        step = 710 / n
        first = 0
        for count, role, colors in groups:
            x = 24 + first * step
            w = count * step - 4
            box(ax, x, y, w, 35, colors, role, 16)
            for i in range(count):
                box(ax, x + i * step, y + 40, step - 4, 14, colors)
            last = first + count - 1
            label(ax, x + w / 2, y + 72, f"{unit} {first}–{last}", GRAY, 15)
            first += count
    ax.plot([22, 741], [133, 133], color=GRID, lw=1)
    save(ax, "specialization")


def hybrid():
    """Illustrate one possible split, not a reported optimum."""
    ax = canvas(286)
    label(ax, 174, 19, "132 SMs · 1 CTA per SM", bold=True)
    for row in range(11):
        for col in range(12):
            box(ax, 22 + col * 26, 42 + row * 18, 22, 14, COMM if row == 0 else COMPUTE)
    box(ax, 308, 42, 22, 14, (BLUE, BLUE))
    for y, y2 in [(42, 42), (56, 232)]:
        ax.plot([330, 440], [y, y2], ls=(0, (4, 3)), lw=1.1, color=GRAY, zorder=0)
    label(ax, 590, 19, "One communication CTA", bold=True)
    box(ax, 440, 42, 300, 190, ("white", BLUE))
    for i, name in enumerate(["RDMA TX warps", "RDMA RX warps", "NVLink fetch warps"]):
        box(ax, 454, 54 + i * 59, 272, 48, COMM, name)
    for x, style, txt in [
        (60, COMM, "12 communication SMs"),
        (430, COMPUTE, "120 GroupGEMM SMs"),
    ]:
        box(ax, x, 254, 22, 15, style)
        label(ax, x + 32, 262, txt, style[1], 16, "left")
    save(ax, "hybrid")


def fused():
    """An idealized pipeline with four stages, each taking one time step."""
    ax = canvas(251)
    x0, step = 228, 64
    for i in range(8):
        label(ax, x0 + step * i + 29, 18, str(i), GRAY, 15)
    label(ax, x0 - 14, 18, "Time step", GRAY, 15, "right")
    for j, (name, style) in enumerate(
        [
            ("GEMM", COMPUTE),
            ("NVSwitch Reduce", COMM),
            ("RDMA exchange", COMM),
            ("Add + Multicast", COMM),
        ]
    ):
        y = 42 + j * 47
        label(ax, x0 - 14, y + 17, name, align="right", size=16)
        for i in range(5):
            box(ax, x0 + step * (i + j), y, 58, 34, style, str(i))
    ax.add_patch(
        Rectangle(
            (x0 + step * 3 - 3, 35),
            64,
            190,
            fill=False,
            ec=INK,
            lw=1.35,
            ls=(0, (4, 3)),
        )
    )
    label(ax, 483, 241, "Numbers = chunks", GRAY, 15)
    save(ax, "fused-pipeline")


def speedup():
    """UCCL-Fuse throughput ratios at 1 s mean TTFT on ShareGPT."""
    with (OUT.parent / "code" / "20-prefill.csv").open(newline="") as f:
        data = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(12.8, 5.2))
    fig.subplots_adjust(left=0.105, right=0.98, bottom=0.16, top=0.85)
    xs = [0, 1, 2.4, 3.4, 4.4]
    heights = [float(d["speedup"]) for d in data]
    ax.set_ylim(0, 2.01)
    ax.set_xlim(-0.6, 5)
    ax.set_xticks(xs, [d["baseline"] for d in data])
    ax.set_yticks([0, 0.5, 1, 1.5, 2])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e7ec", lw=1)
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_ylabel("Throughput speedup", fontsize=17)
    ax.tick_params(labelsize=15, pad=7)
    ax.axhline(1, color=GRAY, linestyle="--", lw=1.3)
    ax.axvline(1.7, color=GRID, lw=1.25)
    bars = ax.bar(
        xs,
        heights,
        width=0.65,
        color=[BLUE if d["nodes"] == "2" else ORANGE for d in data],
    )
    ax.bar_label(bars, labels=[f"{h:.2f}×" for h in heights], padding=4, fontsize=16)
    for x, txt in [
        (0.5, "2 nodes · UCCL-Fuse TP16"),
        (3.4, "4 nodes · UCCL-Fuse TP32"),
    ]:
        ax.text(x, 2.13, txt, ha="center", fontsize=17, color=INK, weight="bold")
    save(ax, "prefill")


if __name__ == "__main__":
    roles()
    hybrid()
    fused()
    speedup()
