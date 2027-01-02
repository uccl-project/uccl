"""TPU interconnect diagrams and published AllGather and TPU Sync measurements.

21-allgather.csv contains approximate points read from the orange curve in
https://jax-ml.github.io/scaling-book/assets/img/all-gather-bandwidth.png
(How To Scale Your Model, "Sharded Matrices and How to Multiply Them").
The link rate is derived, not an independent measurement.

21-tpu-sync.csv is the 16 MB end-to-end table (not the host-only test) in
https://github.com/google/tpu-sync/blob/76ead22751c07b9f31ebd969436ca666a102044f/examples/microbenchmarks/H2H.md
"""

import csv
from itertools import combinations
from math import cos, pi, sin
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

OUT = Path(__file__).resolve().parents[1] / "images"
INK, GRAY, GRID = "#24272b", "#556878", "#bec9d3"
BLUE, ORANGE = "#245e90", "#ad4d19"
ICI, OTHER, PLAIN = ("#e6f0f8", BLUE), ("#fbeadd", ORANGE), ("white", INK)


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
    ax.figure.savefig(OUT / f"21-{name}.png", dpi=300, facecolor="white")
    plt.close(ax.figure)


def chip():
    """Logical view of the two JAX devices on an Ironwood chip."""
    ax = canvas(320)
    for i, x in enumerate((165, 603)):
        ax.add_patch(Rectangle((x - 159, 5), 318, 239, fc="none", ec=GRAY, lw=1.4))
        label(ax, x, 24, f"Chiplet {i}")
        box(ax, x - 55, 97, 186, 108, "", ICI)
        label(ax, x - 55, 61, "TensorCore", BLUE)
        label(ax, x - 55, 87, "2 MXUs + VPU", BLUE)
        box(ax, x - 55, 124, 164, 32, "64 MiB VMEM", ("white", BLUE))
        for y in (68, 126):
            box(ax, x + 99, y, 99, 50, "SparseCore", OTHER, 16)
        arrow(ax, (x - 55, 155), (x - 55, 195), BLUE, both=True)
        label(ax, x - 23, 175, "DMA", BLUE, align="left")
        arrow(ax, (x + 99, 155), (x + 99, 195), ORANGE, both=True)
        box(ax, x, 216, 296, 34, "96 GiB HBM")
        arrow(ax, (x, 248), (x, 268), both=True)
    arrow(ax, (328, 120), (440, 120), both=True)
    label(ax, 384, 102, "D2D")
    box(ax, 384, 290, 606, 36, "ICI router")
    for y in (278, 290, 302):
        arrow(ax, (77, y), (9, y), BLUE, both=True)
        arrow(ax, (691, y), (759, y), BLUE, both=True)
    save(ax, "chip")


def neighbors():
    """Show a shared switch and the direct neighbors of a single TPU."""
    ax = canvas(220)
    for x, title in [(122, "NVLink"), (384, "2D ICI"), (646, "3D ICI")]:
        label(ax, x, 16, title)
    for x in (253, 515):
        line(ax, (x, 5), (x, 215), GRID, 1)
    for x in (49, 122, 195):
        for y in (55, 181):
            line(ax, (x, y), (x, 117), BLUE)
            box(ax, x, y, 58, 29, "GPU", ICI, 16)
    box(ax, 122, 117, 210, 34, "NVSwitch fabric")
    for x in (384, 646):
        neighbors = [(-81, 0, "−x"), (81, 0, "+x"), (0, -67, "+y"), (0, 67, "−y")]
        if x == 646:
            neighbors += [(-65, 55, "−z"), (65, -55, "+z")]
        for dx, dy, name in neighbors:
            line(ax, (x, 117), (x + dx, 117 + dy), BLUE)
            box(ax, x + dx, 117 + dy, 48, 29, name, ICI)
        box(ax, x, 117, 60, 33, "TPU")
    save(ax, "neighbors")


def cubes():
    """Follow one of 16 parallel lines of chips along one axis of two cubes."""
    ax = canvas(255)
    for x, title in [(189, "Cube 0"), (579, "Cube 1")]:
        label(ax, x, 14, title)
    for y in (71, 173):
        for left in (48, 438):
            line(ax, (left, y), (left + 282, y), GRAY, 2.8)
            for i in range(4):
                box(ax, left + i * 94, y, 52, 28, f"TPU {i}", PLAIN, 15)
    for left, right, y in [(48, 330, 71), (438, 720, 71), (48, 720, 173)]:
        ax.plot(
            [left, left, right, right],
            [y - 15, y - 34, y - 34, y - 15],
            color=BLUE,
            lw=2,
        )
    line(ax, (357, 173), (411, 173), BLUE, 2)
    label(ax, 384, 104, "Two 4 × 4 × 4 slices")
    label(ax, 384, 205, "One 4 × 4 × 8 slice")
    for x, text, color in [
        (181, "Copper inside a cube", GRAY),
        (414, "Optical circuit", BLUE),
    ]:
        line(ax, (x, 239), (x + 37, 239), color, 2.5)
        label(ax, x + 46, 239, text, color, 16, "left")
    save(ax, "cubes")


def twist():
    """Unroll one wrap as in the 2D example in the TPU v4 paper, Fig. 5."""
    ax = canvas(238)
    for x0, name, shift in [(63, "Regular torus", 0), (456, "Twisted torus", 2)]:
        label(ax, x0 + 123, 15, name)
        for i in range(4):
            x = x0 + 82 * i
            if i < 3:
                for y in (54, 110):
                    line(ax, (x, y), (x + 82, y), GRAY if i != 1 else BLUE, 2)
            line(ax, (x, 54), (x, 110))
            arrow(ax, (x, 127), (x, 166), ORANGE)
            box(ax, x, 54, 58, 32, f"{i},0", ICI)
            box(ax, x, 110, 58, 32, f"{i},1")
            box(ax, x, 184, 58, 32, f"{(i+shift)%4},0", ICI)
    line(ax, (384, 4), (384, 204), GRID, 1)
    for x, text, color in [
        (129, "Copper", GRAY),
        (303, "Optical", BLUE),
        (476, "Optical wrap", ORANGE),
    ]:
        line(ax, (x, 223), (x + 34, 223), color, 2.3)
        label(ax, x + 42, 223, text, color, 16, "left")
    save(ax, "twist")


def boardfly():
    """Only draw complete graphs at the first two levels, then a few groups."""
    ax = canvas(230)
    for x, n, title, foot, r in [
        (109, 4, "One board", "4 chips", 63),
        (378, 8, "One group", "8 boards", 75),
        (654, 5, "One Pod", "5 of 36 groups", 77),
    ]:
        label(ax, x, 15, title)
        pts = [
            (x + r * sin(2 * pi * (i + 0.5) / n), 112 - r * cos(2 * pi * (i + 0.5) / n))
            for i in range(n)
        ]
        for a, b in combinations(pts, 2):
            line(ax, a, b, ORANGE if n == 5 else GRAY, 1.4)
        for u, v in pts:
            if n == 4:
                box(ax, u, v, 38, 30, "", ICI)
            else:
                ax.add_patch(
                    Circle(
                        (u, v),
                        12 if n == 8 else 15,
                        fc=ICI[0] if n == 8 else OTHER[0],
                        ec=BLUE if n == 8 else ORANGE,
                        lw=1.5,
                        zorder=2,
                    )
                )
        label(ax, x, 214, foot, GRAY)
    for x in [213, 488]:
        arrow(ax, (x, 112), (x + 44, 112))
    save(ax, "boardfly")


def paths():
    ax = canvas(198)
    for x, caption in [(163, "Sending host"), (605, "Receiving host")]:
        label(ax, x, 15, caption, GRAY)
    for y, title in [(63, "Host staging"), (151, "TPUDirect RDMA")]:
        for x, name, spec in [
            (49, "HBM", ICI),
            (273, "NIC", PLAIN),
            (495, "NIC", PLAIN),
            (719, "HBM", ICI),
        ]:
            box(ax, x, y, 74, 37, name, spec)
        arrow(ax, (313, y), (455, y), ORANGE)
        label(ax, 384, y - 17, "DCN", ORANGE, 16)
        label(ax, 384, y + 23, title, INK, 16)
        for a, b in [(88, 233), (535, 680)]:
            if y == 63:
                x = (a + b) / 2
                box(ax, x, y, 86, 37, "DRAM", OTHER)
                arrow(ax, (a, y), (x - 46, y))
                arrow(ax, (x + 46, y), (b, y))
            else:
                arrow(ax, (a, y), (b, y), BLUE)
                label(ax, (a + b) / 2, y - 16, "DMA", BLUE, 16)
    line(ax, (8, 106), (760, 106), GRID, 1)
    save(ax, "paths")


def multislice():
    ax = canvas(251)
    for x, sl, direction in [(173, "a", 1), (595, "b", -1)]:
        label(ax, x, 14, f"Slice {sl}")
        label(ax, x, 40, "ReduceScatter over ICI", BLUE)
        for j in range(4):
            y = 72 + 32 * j
            box(ax, x + 96 * direction, y, 76, 27, rf"${sl}_{j}$", ICI, 18)
            box(ax, x - 96 * direction, y, 73, 27, f"TPU {j}", PLAIN, 16)
            box(ax, x, y, 100, 27, rf"$a_{j}+b_{j}$", OTHER, 17)
        label(ax, x, 205, "AllGather over ICI", BLUE)
        label(ax, x, 232, r"Each chip gets  $[s_0, s_1, s_2, s_3]$")
    label(ax, 384, 40, "DCN", ORANGE)
    for j in range(4):
        y = 72 + 32 * j
        arrow(ax, (311, y), (457, y), ORANGE, True)
    label(ax, 384, 205, r"$s_i=a_i+b_i$", ORANGE, 18)
    save(ax, "multislice")


def pipeline():
    ax = canvas(233)
    label(ax, 78, 19, "TPU 0", align="center")
    for i in range(4):
        x = 233 + 149 * i
        label(ax, x, 19, f"Step {i+1}", GRAY)
        if i > 0:
            line(ax, (x - 74.5, 5), (x - 74.5, 215), GRID, 1, "--")
    for y, row in [
        (60, "Send to TPU 1"),
        (101, "From TPU 3"),
        (160, "MXU"),
        (201, "Read slot"),
    ]:
        label(ax, 142, y, row, INK, 16, "right")
    for i, j in enumerate((0, 3, 2, 1)):
        x = 233 + 149 * i
        if i < 3:
            box(ax, x, 60, 141, 35, rf"$A_{j}$", ICI)
            box(
                ax,
                x,
                101,
                141,
                35,
                rf"$A_{j-1 if j else 3}$   →   slot {1-i%2}",
                ICI,
                16,
            )
        box(ax, x, 160, 141, 35, rf"$A_{j} B_0$", OTHER, 19)
        label(ax, x, 201, f"Slot {i%2}", GRAY)
    save(ax, "pipeline")


def kv():
    ax = canvas(182)
    for i, title in enumerate(
        ["Prefill TPU → host", "Host → host", "Host → decode TPU"]
    ):
        y = 32 + 48 * i
        label(ax, 163, y, title, INK, 16, "right")
        for j in range(3):
            box(
                ax,
                223 + (i + j) * 110,
                y,
                105,
                39,
                f"Block {j}",
                OTHER if i == 1 else ICI,
            )
    arrow(ax, (172, 163), (719, 163))
    label(ax, 143, 163, "Time", GRAY, 16, "right")
    save(ax, "kv")


def bandwidth(x, series, xlabel, unit):
    fig = plt.figure(figsize=(768 / 60, 369 / 60))
    ax = fig.add_axes((0.104, 0.18, 0.873, 0.78))
    ax.set_xscale("log", base=2)
    ax.tick_params(labelsize=16)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dce3ea")
    ax.set_xlabel(xlabel, fontsize=18, labelpad=9)
    ax.set_ylabel(f"Bandwidth ({unit})", fontsize=18)
    for rates, marker, color, name in series:
        ax.plot(
            x,
            rates,
            label=name,
            color=color,
            marker=marker,
            mfc="white",
            ms=10,
            mew=2,
            lw=2.6,
            clip_on=False,
            zorder=3,
        )
    ax.legend(loc="upper left", fontsize=16, frameon=False)
    return ax


def allgather():
    with Path(__file__).with_name("21-allgather.csv").open() as f:
        data = list(csv.DictReader(f))
    n = 16
    size = [int(row["gathered_bytes"]) for row in data]
    rate = [float(row["approx_gathered_GB_per_s"]) for row in data]
    link = [y * (n - 1) / (2 * n) for y in rate]
    ax = bandwidth(
        size,
        [
            (rate, "s", ORANGE, "Output bytes / time"),
            (link, "o", BLUE, "One direction per link"),
        ],
        "AllGather output per chip",
        "GB/s",
    )
    ax.set_xticks(
        [2**k for k in (13, 16, 19, 22, 25, 28, 31)],
        ["8 KiB", "64 KiB", "512 KiB", "4 MiB", "32 MiB", "256 MiB", "2 GiB"],
    )
    ax.set_ylim(0, 100)
    ax.set_xlim(2**12.2, 2**32.7)
    ax.axhline(45, color=GRAY, ls="--", lw=1.7)
    ax.text(2**26, 48, "45 GB/s reference", color=GRAY, fontsize=15)
    save(ax, "allgather")


def tpu_sync():
    with Path(__file__).with_name("21-tpu-sync.csv").open() as f:
        data = list(csv.DictReader(f))
    streams = [int(row["streams_per_nic"]) for row in data]
    single = [float(row["single_nic_Gbps"]) for row in data]
    multi = [float(row["multi_nic_Gbps"]) for row in data]
    ax = bandwidth(
        streams,
        [
            (single, "o", BLUE, "Single NIC"),
            (multi, "s", ORANGE, "Multiple NICs"),
        ],
        "TCP streams per NIC",
        "Gb/s",
    )
    ax.set_xticks(streams, [str(x) for x in streams])
    ax.set_ylim(0, 400)
    save(ax, "tpu-sync")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    chip()
    neighbors()
    cubes()
    twist()
    boardfly()
    paths()
    multislice()
    pipeline()
    kv()
    allgather()
    tpu_sync()
