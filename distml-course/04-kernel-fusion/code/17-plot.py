"""Draw the tile-level timeline, data movement diagrams, and throughput plots."""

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
    """Illustrate the default prologue and fused kernel on one CUDA stream."""
    ax = canvas(288)
    start = 286
    label(ax, 120, 16, "Start RDMA early", align="left", weight="bold")
    label(ax, start + 12, 16, "Fused AllGather + GEMM", align="left", weight="bold")
    ax.plot([start, start], [5, 248], color=GRAY, lw=1.1, ls=(0, (4, 4)), zorder=0)

    for i, name in enumerate(("GPU prologue", "CPU proxy", "RDMA", "NVLink", "GEMM")):
        label(ax, 108, 51 + i * 44, name, size=16, align="right")

    # The proxy can start posting as soon as the first requests are queued.
    control = ("#f2f4f6", INK)
    box(ax, 120, 33, 158, 36, control, "Queue writes", size=16, lw=1.1)
    box(ax, 160, 77, 184, 36, control, "Post writes", size=16, lw=1.1)
    for i in range(6):
        box(ax, 208 + 56 * i, 121, 52, 36, REMOTE_COMM)

    # Local inputs can feed GEMM before remote rows have all arrived.
    for i in range(12):
        box(ax, start + 25 * i, 165, 21, 36, COMM if i < 6 else REMOTE_COMM)
        box(ax, start + 25 + 36 * i, 209, 32, 36, COMPUTE if i < 6 else REMOTE_COMPUTE)

    for y, comm, compute, text in (
        (51, COMM, COMPUTE, "Rows from this node"),
        (88, REMOTE_COMM, REMOTE_COMPUTE, "Rows from the other node"),
    ):
        box(ax, 510, y - 11, 18, 22, comm)
        box(ax, 532, y - 11, 18, 22, compute)
        label(ax, 560, y, text, size=15, align="left")
    time_axis(ax, 258)
    save(ax.figure, "timeline")


# All three data paths use the same two eight-GPU nodes.
NODES = (180, 588)
STRIDE = 42
GRID = "#bbc6cf"
TILE_BLUE = ("#a8cdec", BLUE)
TILE_ORANGE = ("#f7c69f", ORANGE)


def arrow(ax, x0, y0, x1, y1, *, both=False, color=BLUE):
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="<|-|>" if both else "-|>",
            color=color,
            lw=1.65,
            mutation_scale=14,
            shrinkA=1,
            shrinkB=1,
        ),
    )


def grid(ax, cx, y, w, h, rows, cols, colors=("white", GRID)):
    """A schematic matrix or a contiguous strip of tiles, centered on cx."""
    x = cx - w / 2
    box(ax, x, y, w, h, colors, lw=1.25)
    for i in range(1, rows):
        dy = y + h * i / rows
        ax.plot([x, x + w], [dy, dy], color=colors[1], lw=1)
    for i in range(1, cols):
        dx = x + w * i / cols
        ax.plot([dx, dx], [y, y + h], color=colors[1], lw=1)


def gpu_centers(cx):
    return [cx + (i - 3.5) * STRIDE for i in range(8)]


def input_tile(ax, cx, y, width):
    """One 256 × 128 tile, with its first 128 × 64 load highlighted."""
    grid(ax, cx, y, width, 2 * width, 2, 2, COMM)
    grid(ax, cx - width / 4, y, width / 2, width, 1, 1, TILE_BLUE)


def chunk(ax, cx, cy, width):
    """Four 128 × 256 output tiles side by side form one 128 × 1,024 chunk."""
    grid(ax, cx, cy - width / 16, width, width / 8, 1, 4, TILE_ORANGE)


def gpu_row(ax, cx, y, *, partials=None):
    """Show one partial or reduced chunk per GPU."""
    for gpu, x in enumerate(gpu_centers(cx)):
        if partials:
            label(ax, x, y - 16, partials + "₀₁₂₃₄₅₆₇"[gpu], size=18)
            arrow(ax, x, y + 6, x, y + 39)
        else:
            arrow(ax, x, y - 22, x, y)
        chunk(ax, x, y + 3, 36)
        if not partials:
            label(ax, x, y + 22, str(gpu), color=GRAY)


def zoom_guides(ax, source, target, width, color):
    """Connect a small location marker to both corners of its enlargement."""
    x, y = source
    cx, top = target
    for side in (-1, 1):
        ax.plot(
            [x + side * 2.5, cx + side * width / 2],
            [y + 2, top],
            color=color,
            lw=1.2,
            linestyle=(0, (3, 2.5)),
            alpha=0.68,
            zorder=3,
        )
    ax.plot(x, y, marker="s", ms=6, mfc=color, mec="white", mew=0.7, zorder=4)


def gemm(ax, *, sources, gather=True):
    """Use one scale within each row. Width is columns, height is rows."""
    if gather:
        scale, cy = 24 / 64, 320
        tile, a, b, c = 102, 303, 498, 667
        for source, center, rows, cols, color in (
            (sources[0], tile, 256, 128, BLUE),
            (sources[1], b, 64, 256, BLUE),
            (sources[2], c, 128, 256, ORANGE),
        ):
            zoom_guides(
                ax, source, (center, cy - rows * scale / 2), cols * scale, color
            )
        input_tile(ax, tile, cy - 128 * scale, 128 * scale)
        arrow(ax, tile, cy - 24, a - 18, cy, color=INK)
        label(ax, 206, cy - 31, "Load 16 KiB", size=15, color=GRAY)
        extra = (tile, "NVLink tile", "256 × 128", BLUE)
        steps = 512
    else:
        scale, cy = 16 / 64, 299
        a, b, c = 70, 201, 375
        for source, center, rows, cols, color in (
            (sources[0], a, 128, 64, BLUE),
            (sources[1], b, 64, 256, BLUE),
            (sources[2], 620, 128, 1024, ORANGE),
        ):
            zoom_guides(
                ax, source, (center, cy - rows * scale / 2), cols * scale, color
            )
        grid(ax, 620, cy - 64 * scale, 1024 * scale, 128 * scale, 1, 4, COMPUTE)
        box(
            ax,
            620 - 512 * scale,
            cy - 64 * scale,
            256 * scale,
            128 * scale,
            TILE_ORANGE,
        )
        arrow(ax, 417, cy, 481, cy, color=INK)
        label(ax, 449, cy - 16, "4 tiles", size=15, color=GRAY)
        extra = (620, "Partial chunk", "128 × 1,024", ORANGE)
        steps = 32
    baseline = cy + (68 if gather else 46)
    for x, name, dims, color in (
        (a, "A · input block", "128 × 64", BLUE),
        (b, "B · weight block", "64 × 256", BLUE),
        (c, "C · output tile" if gather else "Partial tile", "128 × 256", ORANGE),
        extra,
    ):
        label(ax, x, baseline, name, size=17)
        label(ax, x, baseline + 23, dims, size=17, color=color)
    for x, rows, cols, colors in (
        (a, 128, 64, TILE_BLUE),
        (b, 64, 256, TILE_BLUE),
        (c, 128, 256, TILE_ORANGE),
    ):
        box(
            ax,
            x - cols * scale / 2,
            cy - rows * scale / 2,
            cols * scale,
            rows * scale,
            colors,
            lw=1.25,
        )
    label(ax, (a + b - 96 * scale) / 2, cy, "×", size=24)
    arrow(ax, b + 128 * scale + 10, cy, c - 128 * scale - 10, cy, color=INK)
    label(ax, (b + c) / 2, cy - 16, f"{steps} steps", size=15, color=GRAY)


def allgather():
    """Show all three global matrices and zoom in on GPU 1's first tile."""
    ax = canvas(430)

    # In each full matrix, one strip represents 2,048 of 32,768 rows or columns.
    top, side = 89, 128
    shard = side / 16
    mid = top + side / 2
    a_start, a_full, b, c = 124, 353, 521, 689
    for cx, name, size in (
        (a_start, "A · row shards", "2,048 rows / GPU"),
        (a_full, "A · replicated", "32,768 × 32,768"),
        (b, "B · weights", "2,048 cols / GPU"),
        (c, "C · output", "2,048 cols / GPU"),
    ):
        label(ax, cx, 17, name, size=18)
        label(ax, cx, 40, size, color=GRAY, size=16)

    # The first eight row shards start on node 0, the rest on node 1.
    x = a_start - side / 2
    grid(ax, a_start, top, side, side, 16, 1)
    ax.plot([x, x + side], [mid, mid], color=GRAY, lw=1.7)
    for node in range(2):
        label(
            ax,
            x - 6,
            top + (node + 0.5) * side / 2,
            f"Node {node}",
            align="right",
            color=GRAY,
            size=15,
        )
    box(ax, x, top, side, shard, TILE_BLUE, lw=1.25)
    label(ax, a_start, 65, "GPU 0", color=BLUE)
    arrow(ax, a_start, 74, a_start, top)

    # AllGather replicates A. Keep the source rows highlighted.
    center = (a_start + a_full) / 2
    arrow(ax, x + side + 6, mid, a_full - side / 2 - 6, mid)
    label(ax, center, mid - 18, "AllGather", color=BLUE, size=17, weight="bold")
    label(ax, center, mid + 17, "NVLink", color=GRAY, size=15)
    label(ax, center, mid + 35, "+ RDMA", color=GRAY, size=15)
    box(ax, a_full - side / 2, top, side, side, COMM, lw=1.25)
    box(ax, a_full - side / 2, top, side, shard, TILE_BLUE, lw=1.25)
    label(ax, a_full, 65, "Every GPU", color=BLUE)

    # GPU 1 on node 0 owns matching column ranges in the weight and output.
    for cx, colors in ((b, TILE_BLUE), (c, TILE_ORANGE)):
        x = cx - side / 2
        grid(ax, cx, top, side, side, 1, 16)
        ax.plot([cx, cx], [top, top + side], color=GRAY, lw=1.7)
        box(ax, x + shard, top, shard, side, colors, lw=1.25)
        gpu1 = x + 1.5 * shard
        label(ax, gpu1, 65, "GPU 1", color=colors[1])
        arrow(ax, gpu1, 74, gpu1, top, color=colors[1])
        for node in range(2):
            label(
                ax,
                x + (node + 0.5) * side / 2,
                top + side + 15,
                f"Node {node}",
                color=GRAY,
                size=15,
            )
    label(ax, (a_full + b) / 2, mid, "×", size=24)
    label(ax, (b + c) / 2, mid, "=", size=24)
    # The tiles are too small to see at full-matrix scale. Mark their origins.
    gemm(
        ax,
        sources=(
            (a_start - side / 2, top),
            (b - side / 2 + shard, top),
            (c - side / 2 + shard, top),
        ),
    )
    save(ax.figure, "tiles")


def row_parallel():
    """A and B share the same sharded dimension for both reductions."""
    ax = canvas(388)
    top, side = 81, 144
    shard = side / 16
    a, b, c = 126, 384, 642
    for cx, title, dims in (
        (a, "A · activations", "2,048 cols / GPU"),
        (b, "B · weights", "2,048 rows / GPU"),
        (c, "C · partial output", "32,768 × 32,768"),
    ):
        label(ax, cx, 17, title, size=18)
        label(ax, cx, 40, dims, color=GRAY)
        label(ax, cx, 62, "GPU 1 · node 0", color=ORANGE if cx == c else BLUE)

    # GPU 1 uses the second column shard of A and the second row shard of B.
    left = a - side / 2
    grid(ax, a, top, side, side, 1, 16)
    box(ax, left + shard, top, shard, side, TILE_BLUE, lw=1.25)
    grid(ax, b, top, side, side, 16, 1)
    box(ax, b - side / 2, top + shard, side, shard, TILE_BLUE, lw=1.25)
    box(ax, c - side / 2, top, side, side, COMPUTE, lw=1.25)
    label(ax, (a + b) / 2, top + side / 2, "×", size=24)
    label(ax, (b + c) / 2, top + side / 2, "=", size=24)
    # Chunk 1 starts at column 1,024 of B and C.
    offset = side / 32
    gemm(
        ax,
        gather=False,
        sources=(
            (left + shard, top),
            (b - side / 2 + offset, top + shard),
            (c - side / 2 + offset, top),
        ),
    )
    save(ax.figure, "row-parallel")


def allreduce_layout():
    """Follow one chunk of C through the three phases on node 0."""
    ax = canvas(337)
    top, side = 81, 112
    centers = (73, 280, 488, 695)
    for i, (cx, title, gpu, value) in enumerate(
        zip(
            centers,
            ("Partial output", "Local sum", "Global sum", "C · replicated"),
            ("GPU 1", "GPU 0", "GPU 0", "Every GPU"),
            ("a₁", "s₀ = a₀ + … + a₇", "y = s₀ + s₁", "y"),
        )
    ):
        sharded = i in (1, 2)
        label(ax, cx, 17, title, size=18)
        label(ax, cx, 40, "4,096 rows" if sharded else "32,768 rows", color=GRAY)
        label(ax, cx, 62, gpu, color=ORANGE)
        left = cx - side / 2
        if sharded:
            grid(ax, cx, top, side, side, 8, 1)
            box(ax, left, top, side, side / 8, TILE_ORANGE, lw=1.25)
        else:
            box(ax, left, top, side, side, COMPUTE, lw=1.25)
        zoom_guides(ax, (left + side / 32, top), (cx, 245), 124, ORANGE)
        chunk(ax, cx, 245 + 124 / 16, 124)
        label(ax, cx, 283, value, size=18)
        label(ax, cx, 308, "128 × 1,024", color=ORANGE, size=17)

    for left, right, link, op in zip(
        centers,
        centers[1:],
        ("NVSwitch", "RDMA", "NVSwitch"),
        ("Reduce", "Exchange", "Multicast"),
    ):
        cx, mid = (left + right) / 2, top + side / 2
        arrow(ax, left + side / 2 + 5, mid, right - side / 2 - 5, mid)
        label(ax, cx, mid - 16, link, color=BLUE)
        label(ax, cx, mid + 16, op, color=GRAY)
    save(ax.figure, "allreduce-layout")


def reduction(*, allreduce):
    """Show one chunk that ends on node 1 for RS or on both nodes for AR."""
    ax = canvas(326 if allreduce else 278)
    for node, cx in enumerate(NODES):
        label(ax, cx, 22, f"Node {node}", weight="bold", size=18)
        for gpu, x in enumerate(gpu_centers(cx)):
            label(ax, x, 46, str(gpu), color=GRAY)
        gpu_row(ax, cx, 82, partials="ab"[node])
        op = "NVSwitch Reduce" if allreduce else "NVLink adds to GPU 0"
        box(ax, cx - 164, 121, 328, 31, COMM, op, size=17)
        arrow(ax, cx, 152, cx, 179)
        chunk(ax, cx, 186, 104)
        side = 1 if node == 0 else -1
        label(ax, cx - side * 84, 186, "GPU 0", size=17)
        label(ax, cx + side * 69, 186, ("s₀", "s₁")[node], color=ORANGE, size=19)
    label(ax, 384, 46, "GPU", color=GRAY)
    label(ax, 384, 66, "Partial", color=GRAY)
    if allreduce:
        arrow(ax, 268, 186, 500, 186, both=True)
        label(ax, 384, 172, "RDMA exchange", color=BLUE, size=16)
        label(ax, 384, 201, "256 KiB each way", color=BLUE, size=15)
        for cx in NODES:
            arrow(ax, cx, 193, cx, 233)
            label(ax, cx + 14, 215, "y = s₀ + s₁", size=17, align="left")
            box(ax, cx - 164, 233, 328, 29, COMM, "NVSwitch Multicast", size=17)
            gpu_row(ax, cx, 284)
        label(ax, 384, 306, "GPU", color=GRAY)
    else:
        # Only this output shard's destination needs the remote partial.
        ax.plot([180, 180, 522], [193, 232, 232], color=BLUE, lw=1.65)
        arrow(ax, 520, 232, 574, 232)
        arrow(ax, 588, 193, 588, 218)
        label(ax, 384, 217, "RDMA · 256 KiB", color=BLUE, size=17)
        ax.add_patch(
            plt.Circle(
                (588, 232), 13, facecolor="white", edgecolor=INK, lw=1.5, zorder=3
            )
        )
        label(ax, 588, 231, "+", size=20)
        arrow(ax, 602, 232, 637, 232, color=INK)
        chunk(ax, 693, 232, 104)
        label(ax, 693, 257, "y = s₀ + s₁", size=17)
    save(ax.figure, "allreduce" if allreduce else "reducescatter")


def throughput():
    """Compare the per-GPU TFLOPS reported in the three mKernel CX7 plots."""
    with open(CODE / "17-gemm-cx7.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    sizes = sorted({int(row["M"]) for row in rows})
    operations = list(dict.fromkeys(row["Operation"] for row in rows))
    fig, axes = plt.subplots(
        len(operations), 1, figsize=(WIDTH / 60, 638 / 60), sharex=True, sharey=True
    )
    fig.subplots_adjust(left=0.095, right=0.99, top=0.916, bottom=0.09, hspace=0.23)
    for ax, operation in zip(axes, operations):
        results = {int(r["M"]): r for r in rows if r["Operation"] == operation}
        for name, color, offset in (
            ("cuBLAS + NCCL", "#99a9b8", -0.17),
            ("mKernel", "#d9772f", 0.17),
        ):
            xs = [sizes.index(m) + offset for m in results]
            bars = ax.bar(
                xs,
                [int(row[name]) for row in results.values()],
                0.31,
                color=color,
                label=name,
            )
            ax.bar_label(bars, fontsize=16, color=INK, padding=2)
        for idx, m in enumerate(sizes):
            if m not in results:
                ax.text(idx, 30, "—", ha="center", va="bottom", color=GRAY, fontsize=18)
        ax.text(
            0.015,
            0.95,
            operation,
            transform=ax.transAxes,
            ha="left",
            va="top",
            color=INK,
            fontsize=18,
            fontweight="bold",
        )
        ax.set_ylim(0, 590)
        ax.set_yticks([0, 250, 500])
        ax.tick_params(axis="y", labelsize=16, colors=GRAY, length=0, pad=7)
        ax.tick_params(axis="x", labelsize=16, length=0, pad=7)
        ax.grid(axis="y", color="#e3e7ea")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRAY)
    axes[-1].set_xlim(-0.5, len(sizes) - 0.5)
    axes[-1].set_xticks(range(len(sizes)), [f"{m:,}" for m in sizes])
    axes[-1].set_xlabel("M", fontsize=18, color=INK)
    fig.text(
        0.015,
        0.5,
        "TFLOPS per GPU",
        rotation=90,
        va="center",
        ha="center",
        fontsize=18,
        color=INK,
    )
    axes[0].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        fontsize=18,
    )
    save(fig, "throughput")


if __name__ == "__main__":
    timeline()
    allgather()
    row_parallel()
    reduction(allreduce=False)
    allreduce_layout()
    reduction(allreduce=True)
    throughput()
