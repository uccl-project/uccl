"""Reproduce the Trainium diagrams and the 16-rank FP32 AllReduce plot.

Topology and NKI sources are cited in the chapter. The time and algorithm
columns in 22-allreduce.csv are from "Example results with --show-algorithm
flag" in the AWS NCCOM-TEST User Guide. AWS does not identify the chip there.
https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-sys-tools/nccom-test.html
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parents[1] / "images"
INK, GRAY, GRID = "#24272b", "#556878", "#bec9d3"
BLUE, ORANGE = "#245e90", "#ad4d19"
LOCAL, PEER, PLAIN = ("#e6f0f8", BLUE), ("#fbeadd", ORANGE), ("white", INK)


def canvas(height):
    fig = plt.figure(figsize=(768 / 60, height / 60))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 768), ylim=(height, 0))
    ax.axis("off")
    return ax


def label(ax, x, y, text, color=INK, size=17, align="center"):
    ax.text(x, y, text, ha=align, va="center", fontsize=size, color=color)


def box(ax, x, y, w, h, text, colors=PLAIN, size=17):
    face, edge = colors
    ax.add_patch(
        Rectangle((x - w / 2, y - h / 2), w, h, fc=face, ec=edge, lw=1.4, zorder=2)
    )
    label(ax, x, y, text, edge, size)


def line(ax, a, b, color=GRAY, lw=1.6, style="-"):
    ax.plot(*zip(a, b), color=color, lw=lw, ls=style, zorder=1)


def arrow(ax, a, b, color=GRAY, both=False):
    ax.annotate(
        "",
        xy=b,
        xytext=a,
        arrowprops=dict(
            arrowstyle="<|-|>" if both else "-|>",
            color=color,
            lw=1.6,
            mutation_scale=14,
            shrinkA=0,
            shrinkB=0,
        ),
    )


def save(ax, name):
    ax.figure.savefig(OUT / f"22-{name}.png", dpi=300, facecolor="white")
    plt.close(ax.figure)


def torus():
    """One wraparound link and one shortest path through a 4 x 4 server."""
    ax = canvas(245)
    line(ax, (384, 5), (384, 240), GRID, 1)
    for start, title in [(69, "One hop"), (453, "Four hops")]:
        label(ax, start + 123, 15, title)
        xs = [start + 82 * i for i in range(4)]
        ys = [77 + 49 * i for i in range(4)]
        for x in xs:
            line(ax, (x, ys[0]), (x, ys[-1]), GRID)
        for y in ys:
            line(ax, (xs[0], y), (xs[-1], y), GRID)
        if start == 69:
            path = [(3, 0), (0, 0)]
            ax.plot([xs[3], xs[3], xs[0], xs[0]], [61, 42, 42, 50], color=BLUE, lw=1.65)
            arrow(ax, (xs[0], 49), (xs[0], 60), BLUE)
        else:
            path = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)]
            for (i, j), (u, v) in zip(path, path[1:]):
                dx, dy = (u - i) * 28, (v - j) * 17
                arrow(ax, (xs[i] + dx, ys[j] + dy), (xs[u] - dx, ys[v] - dy), BLUE)
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                box(
                    ax,
                    x,
                    y,
                    51,
                    29,
                    f"{i},{j}",
                    LOCAL if (i, j) in path else ("white", GRAY),
                    16,
                )
    save(ax, "torus")


def servers():
    """The third axis of a Trn2 UltraServer connects matching coordinates."""
    ax = canvas(222)
    centers = [102, 290, 478, 666]
    for i, x in enumerate(centers):
        label(ax, x, 15, f"Server {i}")
        for j in range(4):
            off = 34 * j - 51
            line(ax, (x + off, 49), (x + off, 151), GRID)
            line(ax, (x - 51, 100 + off), (x + 51, 100 + off), GRID)
        for j in range(4):
            for k in range(4):
                picked = (j, k) == (2, 3)
                box(
                    ax,
                    x + 34 * j - 51,
                    49 + 34 * k,
                    20,
                    20,
                    "",
                    PEER if picked else LOCAL,
                )
        line(ax, (x + 17, 161), (x + 17, 181), ORANGE, 2)
    line(ax, (119, 181), (683, 181), ORANGE, 2)
    ax.plot([119, 119, 683, 683], [181, 212, 212, 181], color=ORANGE, lw=2)
    label(ax, 401, 197, "Ring through four chips at (2, 3)", ORANGE, 16)
    save(ax, "servers")


def neuronlink():
    """The three budgets of one chip, using destinations on actual links."""
    ax = canvas(232)
    line(ax, (384, 4), (384, 225), GRID, 1)
    for offset, gen, n, local, rate, peer in [
        (0, 1, 64, "Chip 1", "1,024", "512"),
        (384, 2, 144, "Switch", "1,280", "256"),
    ]:
        label(ax, offset + 192, 15, f"Trn3 Gen{gen}   ·   {n} chips")
        box(ax, offset + 49, 131, 77, 164, "Chip 0", LOCAL)
        for y, path, target, speed in [
            (66, "Same server", local, "1,024"),
            (131, "Other server in rack", "Switch", rate),
            (196, "Other rack", "Peer chip", peer),
        ]:
            color = ORANGE if y == 196 else BLUE
            arrow(ax, (offset + 92, y), (offset + 267, y), color, True)
            label(ax, offset + 180, y - 15, speed + " GB/s", color, 16)
            label(ax, offset + 180, y + 16, path, GRAY, 16)
            box(ax, offset + 322, y, 101, 34, target, PEER if y == 196 else PLAIN)
    save(ax, "neuronlink")


def rack():
    """A slice of one Gen2 rack with one highlighted path across servers."""
    ax = canvas(240)
    for side, center in enumerate((198, 570)):
        label(ax, center, 15, f"Server {side}")
        switch = 72 if not side else 696
        box(ax, switch, 132, 118, 188, "Local switch", PLAIN, 16)
        for chip in range(4):
            y = 60 + chip * 48
            path = chip == side
            line(ax, (switch, y), (center, y), GRAY)
            box(ax, center, y, 86, 32, f"Chip {chip}", PEER if path else LOCAL, 16)
            if not side:
                a, b = (244, y), (302, y)
            else:
                a, b = (466, y), (524, y)
            if path:
                arrow(ax, a, b, ORANGE)
            else:
                line(ax, a, b)
    for j in (0, 1):
        box(
            ax, 384, 84 + 96 * j, 156, 78, f"Rack switch {j}", PEER if j == 0 else PLAIN
        )
    save(ax, "rack")


def chip():
    """Logical grouping, with one LNC enlarged at right."""
    ax = canvas(310)
    label(ax, 157, 15, "One Trainium3 chip")
    label(ax, 554, 15, "Inside LNC 0")
    for i in range(4):
        y = 56 + 48 * i
        label(ax, 40, y, f"LNC {i}", GRAY, 16)
        for j in (0, 1):
            box(ax, 104 + j * 54, y, 48, 33, f"C{j}", LOCAL if i == 0 else PLAIN)
        line(ax, (183, y), (212, y))
        box(ax, 254, y, 89, 33, f"HBM {i}", PEER if i == 0 else PLAIN, 16)
    line(ax, (337, 10), (337, 229), GRID, 1)
    for i, x in enumerate((456, 652)):
        label(ax, x, 52, f"Core {i}", BLUE)
        box(ax, x, 90, 156, 34, "PSUM", PLAIN)
        box(ax, x, 145, 156, 34, "SBUF", LOCAL)
        arrow(ax, (x, 109), (x, 126))
        arrow(ax, (x, 164), (x, 199), ORANGE, True)
    arrow(ax, (537, 145), (571, 145), BLUE, True)
    box(ax, 554, 218, 352, 32, "Shared HBM stack", PEER)
    label(ax, 554, 182, "DMA", ORANGE, 16)
    line(ax, (12, 247), (754, 247), GRID, 1)
    for x, desc in [(88, "CC-Cores"), (386, "DMA engines"), (680, "NeuronLink")]:
        box(ax, x, 285, 149, 34, desc)
    for x, y, desc, clr in [(166, 308, "Control", GRAY), (464, 602, "Data", BLUE)]:
        arrow(ax, (x, 285), (y, 285), clr)
        label(ax, (x + y) / 2, 268, desc, clr, 16)
    save(ax, "chip")


def exchange():
    """Each row follows only core 0's outgoing tile in the exchange."""
    ax = canvas(234)
    for x, t in [(213, "Core 0"), (455, "Transfer"), (688, "Core 1")]:
        label(ax, x, 16, t, GRAY)
    for i, (name, caption) in enumerate(
        [
            ("Shared HBM", "Barrier before read"),
            ("Main DMA", "CoreBarrier"),
            ("GPSIMD DMA", "Integrated DMA"),
        ]
    ):
        y = 64 + 72 * i
        label(ax, 132, y, name, INK, 16, "right")
        for x in (213, 688):
            box(ax, x, y, 97, 34, "SBUF", LOCAL)
        if i == 0:
            box(ax, 475, y, 92, 31, "HBM", PEER)
            arrow(ax, (265, y), (425, y), ORANGE)
            arrow(ax, (524, y), (636, y), ORANGE)
            label(ax, 345, y - 15, "Write", ORANGE, 16)
            label(ax, 580, y - 15, "Read", ORANGE, 16)
            label(ax, 475, y + 29, caption, GRAY, 16)
        else:
            arrow(ax, (265, y), (636, y), BLUE)
            label(ax, 454, y - 16, caption, BLUE, 16)
    save(ax, "exchange")


def kangaring():
    """Forward an already received AllGather chunk to two destinations."""
    ax = canvas(222)
    for x in (181, 549):
        line(ax, (x, 3), (x, 79), GRID, 1, "--")
    for x, name in [(67, "Rank 0"), (360, "Rank 1"), (662, "Rank 2")]:
        label(ax, x, 16, name, GRAY)
    for y in (59, 164):
        box(ax, 67, y, 104, 32, "Read", LOCAL)
        box(ax, 300, y, 99, 32, "Write", PEER)
        box(ax, 662, y, 99, 32, "Write", PEER)
    arrow(ax, (122, 59), (247, 59))
    box(ax, 437, 59, 99, 32, "Read", LOCAL)
    arrow(ax, (353, 59), (384, 59))
    arrow(ax, (490, 59), (609, 59))
    label(ax, 384, 95, "Ring    ·    2 reads + 2 writes")
    line(ax, (8, 116), (760, 116), GRID, 1)
    arrow(ax, (122, 164), (247, 164))
    ax.plot([182, 182, 560, 560], [164, 133, 133, 164], lw=1.6, color=GRAY)
    arrow(ax, (559, 164), (609, 164))
    label(ax, 384, 205, "KangaRing    ·    1 read + 2 writes")
    save(ax, "kangaring")


def shards():
    """Fixed local core IDs across four ranks, followed by one local swap."""
    ax = canvas(309)
    for x, desc in [(166, "Projection"), (400, "AllReduce"), (650, "Local gather")]:
        label(ax, x, 14, desc)
    for x in (166, 400, 650):
        off = 52 if x == 650 else 39
        label(ax, x - off, 43, "Core 0", BLUE, 16)
        label(ax, x + off, 43, "Core 1", ORANGE, 16)
    for x, color in [(361, BLUE), (439, ORANGE)]:
        line(ax, (x, 71), (x, 255), color, 2)
    for i in range(4):
        y = 77 + 57 * i
        label(ax, 40, y, f"Rank {i}", size=17)
        for j, (letter, colors) in enumerate([("a", LOCAL), ("b", PEER)]):
            box(ax, 127 + j * 78, y, 68, 34, rf"${letter}_{i}$", colors, 19)
            box(ax, 361 + j * 78, y, 68, 34, rf"${letter}$", colors, 19)
            for core in (0, 1):
                box(
                    ax, 575 + core * 104 + j * 46, y, 46, 34, rf"${letter}$", colors, 18
                )
        arrow(ax, (246, y), (315, y))
        arrow(ax, (480, y), (545, y))
    label(ax, 257, 292, r"$a=a_0+a_1+a_2+a_3$", BLUE, 18)
    label(ax, 534, 292, r"$b=b_0+b_1+b_2+b_3$", ORANGE, 18)
    save(ax, "shards")


def residual():
    """Trace the output of attention until the MLP consumes it."""
    ax = canvas(246)
    for y, title in [(14, "AllReduce in HBM"), (139, "AllReduce in SBUF")]:
        label(ax, 384, y, title)
        for off, buf in [(35, "SBUF"), (83, "HBM")]:
            label(ax, 40, y + off, buf, GRAY, 16)
        top, bottom = y + 35, y + 83
        for x, t, w in [(147, "Projection", 113), (542, "Add", 74), (704, "MLP", 91)]:
            box(ax, x, top, w, 31, t, LOCAL, 16)
        if y == 14:
            box(ax, 345, bottom, 132, 32, "AllReduce", PEER, 16)
            for a, b in [((203, top), (276, bottom)), ((414, bottom), (501, top))]:
                arrow(ax, a, b, ORANGE)
            box(ax, 618, bottom, 102, 32, "Residual", PEER, 16)
            arrow(ax, (542, top + 18), (579, bottom - 18), ORANGE)
            arrow(ax, (657, bottom - 18), (702, top + 18), ORANGE)
        else:
            box(ax, 286, top, 115, 31, "AllReduce", LOCAL, 16)
            box(ax, 424, top, 115, 31, "Local gather", LOCAL, 15)
            for x, x2 in [(207, 225), (347, 363), (485, 502), (582, 655)]:
                arrow(ax, (x, top), (x2, top), BLUE)
            line(ax, (89, bottom), (750, bottom), GRID, 1, "--")
    line(ax, (6, 115), (762, 115), GRID, 1)
    save(ax, "residual")


def allreduce():
    """Use published timings. Points are samples, not decision thresholds."""
    with Path(__file__).with_name("22-allreduce.csv").open() as f:
        rows = list(csv.DictReader(f))
    x = [int(r["bytes_per_rank"]) for r in rows]
    y = [float(r["mean_us"]) / 1000 for r in rows]
    fig = plt.figure(figsize=(768 / 60, 345 / 60))
    ax = fig.add_axes((0.102, 0.19, 0.836, 0.755))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_xticks(
        x, ["4 B", "32 B", "512 B", "8 KiB", "128 KiB", "2 MiB", "32 MiB", "512 MiB"]
    )
    ax.set_yticks([0.3, 0.5, 1, 2, 5, 10], ["0.3", "0.5", "1", "2", "5", "10"])
    ax.set_ylim(0.22, 13)
    ax.set_xlim(2**1.4, 2**29.4)
    ax.tick_params(labelsize=15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dce3ea")
    ax.set_xlabel("AllReduce input per rank", fontsize=18, labelpad=9)
    ax.set_ylabel("Time (ms)", fontsize=18, labelpad=8)
    ax.plot(x, y, color=GRAY, lw=2, zorder=2)
    for name, color, marker in [
        ("Mesh", BLUE, "o"),
        ("RDH", ORANGE, "s"),
        ("KangaRing", INK, "^"),
    ]:
        idx = [i for i, r in enumerate(rows) if r["algorithm"] == name]
        ax.plot(
            [x[i] for i in idx],
            [y[i] for i in idx],
            marker=marker,
            ls="none",
            label=name,
            mfc="white",
            color=color,
            ms=11,
            mew=2,
            zorder=3,
        )
    ax.legend(loc="upper left", fontsize=16, frameon=False, handletextpad=0.3)
    save(ax, "allreduce")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torus()
    servers()
    neuronlink()
    rack()
    chip()
    exchange()
    kangaring()
    shards()
    residual()
    allreduce()
