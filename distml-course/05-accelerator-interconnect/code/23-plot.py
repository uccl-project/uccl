"""Draw the MTIA and Maia examples and replot Meta's HCCL results.

The two CSVs are approximate readings from Bland et al., HCCL, arXiv:2608.00358v1.
23-bandwidth.csv uses the last point (2 GB) for each series in Fig. 11, p. 8.
The paper gives 838 GB/s in the text for the 128-rank AllGather.
23-latency.csv uses the AllReduce insets in Fig. 16, p. 10 (logarithmic y).
KB and GB follow the labels in the paper. No local benchmark is involved.
Source: https://arxiv.org/pdf/2608.00358v1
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
    ax.figure.savefig(OUT / f"23-{name}.png", dpi=300, facecolor="white")
    plt.close(ax.figure)


def outline(ax, x, y, w, h):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=GRID, lw=1.5))


def mtia_chip():
    """Separate the work submission path from the tensor data path."""
    ax = canvas(237)
    box(ax, 96, 57, 168, 48, "12 × 6 PE grid", LOCAL)
    box(ax, 356, 57, 180, 48, "HBM and cache")
    arrow(ax, (184, 57), (262, 57), BLUE, True)
    label(ax, 223, 35, "Tiles", BLUE)
    outline(ax, 12, 115, 434, 114)
    label(ax, 229, 138, "16 message engines")
    box(ax, 104, 190, 150, 47, "RISC-V core", PEER)
    box(ax, 349, 190, 158, 47, "Near-memory\ncompute", PEER)
    arrow(ax, (183, 190), (266, 190), ORANGE)
    label(ax, 224, 171, "Add", ORANGE)
    arrow(ax, (356, 85), (356, 163), BLUE, True)
    outline(ax, 557, 7, 205, 222)
    label(ax, 659, 27, "Network chiplets")
    for i, y in enumerate((82, 166)):
        box(ax, 659, y, 168, 62, f"Chiplet {i}\n6 × 800 Gb/s", LOCAL)
    arrow(ax, (450, 57), (553, 57), BLUE, True)
    label(ax, 502, 35, "Data", BLUE)
    arrow(ax, (450, 190), (553, 190), ORANGE)
    label(ax, 502, 168, "NIC work", ORANGE)
    save(ax, "mtia-chip")


def maia_chip():
    """One cluster with two example tiles and its network and memory paths."""
    ax = canvas(264)
    outline(ax, 193, 6, 568, 251)
    label(ax, 477, 23, "One cluster")
    box(ax, 83, 59, 142, 37, "HBM")
    box(ax, 83, 228, 142, 53, "NIC +\nnetwork DMA", PEER)
    box(ax, 283, 59, 140, 37, "Cluster DMA")
    box(ax, 477, 228, 528, 34, "CSRAM", LOCAL)
    arrow(ax, (158, 59), (209, 59), both=True)
    arrow(ax, (158, 228), (209, 228), ORANGE, True)
    arrow(ax, (283, 81), (283, 207), both=True)
    for i, x in enumerate((469, 661)):
        box(ax, x, 59, 160, 37, f"Tile {i} compute")
        box(ax, x, 116, 128, 32, "TSRAM", LOCAL)
        box(ax, x, 172, 128, 32, "Tile DMA")
        arrow(ax, (x, 81), (x, 97), BLUE, True)
        arrow(ax, (x, 135), (x, 153), BLUE, True)
        arrow(ax, (x, 191), (x, 208), BLUE, True)
    arrow(ax, (537, 116), (593, 116), BLUE, True)
    save(ax, "maia-chip")


def scale_up():
    """Show one MTIA source's ports and the six edges of a Maia quad."""
    ax = canvas(245)
    label(ax, 189, 17, "MTIA 300")
    label(ax, 580, 17, "Maia 200")
    line(ax, (385, 6), (385, 239), GRID, 1)
    for i, x in enumerate((46, 140, 234, 328)):
        box(ax, x, 69, 84, 48, f"Tahan {i}", PLAIN, 16)
        for dx in (-5, 5):
            line(ax, (x + dx, 94), (x + dx, 153), BLUE)
    box(ax, 187, 173, 362, 39, "One accelerator", LOCAL)
    label(ax, 187, 221, "8 × 800 Gb/s within the rack", GRAY)
    coords = [(496, 66), (666, 66), (496, 171), (666, 171)]
    for i, (x, y) in enumerate(coords):
        for j in range(i + 1, len(coords)):
            line(ax, (x, y), coords[j], BLUE if i == 0 else GRAY)
    for i, (x, y) in enumerate(coords):
        box(ax, x, y, 87, 41, f"Chip {i}", LOCAL if i == 0 else PLAIN)
    label(ax, 581, 221, "3 direct peers per chip", GRAY)
    save(ax, "scale-up")


def allgather():
    """Illustrative two-level AllGather, following a single source shard."""
    ax = canvas(310)
    label(ax, 221, 17, "1. Across racks (0, 16, …, 112)", ORANGE)
    label(ax, 563, 17, "2. Within rack 1 (16–31)", BLUE)
    # In rack r, rank 16r+i first talks to its counterparts in column i.
    for rack in range(8):
        y = 55 + 33 * rack
        label(ax, 67, y, f"Rack {rack}", GRAY, align="right")
        for col in range(16):
            x = 110 + 42 * col
            color = PEER if col == 0 else LOCAL if rack == 1 else ("white", GRID)
            box(ax, x, y, 37, 27, "", color)
            label(
                ax,
                x,
                y,
                str(16 * rack + col),
                color[1] if color[1] != GRID else GRAY,
                15,
            )
    save(ax, "allgather")


def maia_network():
    """Compare three paths on Maia 300. Show only switches on each path."""
    ax = canvas(203)
    for i, (name, count) in enumerate(
        [("Same tray", 0), ("Same rack", 1), ("Other rack", 3)]
    ):
        y = 36 + 65 * i
        label(ax, 8, y, name, align="left")
        box(ax, 176, y, 88, 37, "Chip 0", LOCAL)
        box(ax, 707, y, 94, 37, ("Chip 1", "Chip 2", "Chip 96")[i], PEER)
        last = 224
        hops = {
            0: [],
            1: [(441, "Switch 0")],
            3: [(291, "Switch 0"), (441, "Tier 2"), (591, "Switch 1")],
        }[count]
        for x, s in hops:
            arrow(ax, (last, y), (x - 54, y))
            box(ax, x, y, 100, 36, s)
            last = x + 54
        arrow(ax, (last, y), (656, y))
    save(ax, "maia-network")


def reduction():
    """Follow shard 0 through a four-rank ring and expand rank 1's work."""
    ax = canvas(231)
    for i, x in enumerate((62, 248, 455, 694)):
        label(ax, x, 19, f"Rank {i}")
        box(
            ax,
            x,
            61,
            [92, 126, 158, 134][i],
            39,
            ["a₀", "a₀ + b₀", "a₀ + b₀ + c₀", "s₀"][i],
            LOCAL if i == 1 else PLAIN,
        )
    for a, b in ((111, 182), (314, 373), (537, 624)):
        arrow(ax, (a, 61), (b, 61))
    line(ax, (185, 81), (113, 127), GRID, 1.4)
    line(ax, (311, 81), (651, 127), GRID, 1.4)
    outline(ax, 10, 127, 748, 95)
    for x, op, engine in (
        (116, "Receive a₀", "NIC"),
        (383, "Add b₀", "Near-memory compute"),
        (650, "Send a₀ + b₀", "NIC"),
    ):
        box(ax, x, 162, 170, 37, op, PEER if x == 383 else LOCAL)
        label(ax, x, 200, engine, GRAY, 16)
    for x in (205, 472):
        arrow(ax, (x, 162), (x + 89, 162))
    save(ax, "reduction")


def trigger():
    """Which operation does the PE issue when the tokens are ready?"""
    ax = canvas(267)
    for y, name in [
        (59, "Offloaded"),
        (126, "Device-triggered"),
        (193, "PE-initiated"),
    ]:
        label(ax, 6, y, name, align="left")
    label(ax, 238, 16, "PE grid", BLUE)
    label(ax, 457, 16, "Message engine", ORANGE)
    label(ax, 690, 16, "NIC")
    box(ax, 238, 59, 147, 38, "Finish kernel", LOCAL)
    box(ax, 457, 59, 164, 38, "Start collective", PEER)
    box(ax, 690, 59, 133, 38, "Transfer")
    arrow(ax, (315, 59), (371, 59))
    arrow(ax, (543, 59), (620, 59))
    box(ax, 238, 126, 147, 38, "Signal ready", LOCAL)
    box(ax, 457, 126, 164, 38, "Resume work", PEER)
    box(ax, 690, 126, 133, 38, "Transfer")
    arrow(ax, (315, 126), (371, 126))
    arrow(ax, (543, 126), (620, 126))
    box(ax, 238, 193, 147, 38, "Write WQE", LOCAL)
    box(ax, 690, 193, 133, 38, "Transfer")
    arrow(ax, (315, 193), (620, 193), BLUE)
    label(ax, 461, 179, "Express doorbell", BLUE, 16)
    line(ax, (690, 213), (690, 241), GRAY)
    arrow(ax, (690, 241), (544, 241))
    box(ax, 457, 241, 164, 35, "Count CQEs", PEER, 16)
    for y in (92, 159):
        line(ax, (0, y), (768, y), GRID, 1)
    save(ax, "trigger")


def gemm():
    """Four shards along K. Show one possible transfer order on Maia 0."""
    ax = canvas(202)
    for i in range(4):
        x = 211 + i * 156
        label(ax, x, 17, f"Phase {i}")
        if i < 3:
            box(ax, x, 62, 146, 38, "Receive X" + "₁₂₃"[i], PEER)
            arrow(ax, (x + 57, 84), (x + 105, 101), ORANGE)
        sub = "₀₁₂₃"[i]
        box(ax, x, 124, 146, 38, f"X{sub} @ W{sub}₀", LOCAL)
        label(ax, x, 174, "Y₀ = P₀" if i == 0 else f"Y₀ += P{sub}")
    for y, s in ((62, "Network"), (124, "GEMM"), (174, "Accumulate")):
        label(ax, 7, y, s, GRAY, align="left")
    for x in (289, 445, 601):
        line(ax, (x, 4), (x, 193), GRID, 1, "--")
    save(ax, "gemm")


def plot(name, xkey, series, xlabel, ylabel, limits, ticks):
    """Use evenly spaced positions for the doubling sweeps in both figures."""
    with Path(__file__).with_name(f"23-{name}.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig = plt.figure(figsize=(768 / 60, 337 / 60))
    ax = fig.add_axes((0.105, 0.185, 0.865, 0.765))
    xs = range(len(rows))
    ax.set_xticks(xs, [r[xkey] for r in rows])
    ax.set_xlim(-0.16, len(rows) - 0.84)
    ax.set_ylim(*limits)
    ax.set_yticks(ticks)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=16)
    ax.grid(axis="y", color="#dce3ea")
    ax.set_xlabel(xlabel, fontsize=18, labelpad=9)
    ax.set_ylabel(ylabel, fontsize=18, labelpad=8)
    for (key, label_text), (c, m) in zip(
        series, [(BLUE, "o"), (ORANGE, "s"), (INK, "^")]
    ):
        ax.plot(
            xs,
            [float(r[key]) for r in rows],
            label=label_text,
            color=c,
            lw=2.2,
            marker=m,
            mfc="white",
            ms=10,
            mew=2,
        )
    ax.legend(
        frameon=False,
        fontsize=16,
        loc="upper left",
        ncol=len(series),
        handlelength=2,
        columnspacing=1.2,
    )
    save(ax, name)


def measurements():
    plot(
        "bandwidth",
        "ranks",
        [
            ("allgather_gb_s", "AllGather"),
            ("allreduce_gb_s", "AllReduce"),
            ("alltoallv_gb_s", "AlltoAllv"),
        ],
        "Ranks (16 per rack)",
        "Bus bandwidth (GB/s)",
        (0, 1175),
        range(0, 1001, 200),
    )
    plot(
        "latency",
        "size_kb",
        [("allreduce_8_us", "8 ranks"), ("allreduce_16_us", "16 ranks")],
        "AllReduce size (KB)",
        "Latency (µs)",
        (5, 9.2),
        range(5, 10),
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    mtia_chip()
    maia_chip()
    scale_up()
    allgather()
    maia_network()
    reduction()
    trigger()
    gemm()
    measurements()
