"""Regenerate the Chapter 11 diagrams and GB300 throughput plot."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
IMAGES = ROOT.parent / "images"
INK = "#252b33"
GRAY = "#546675"
LINE = "#cbd3da"
BLUE = "#195988"
PALE = "#e2effa"
RUST = "#a0442b"
SAND = "#fff0e5"
WIDTH = 768
SUB = "₀₁₂₃₄₅₆₇"


def canvas(height):
    fig = plt.figure(figsize=(WIDTH / 60, height / 60))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
    ax.axis("off")
    return ax


def save(ax, name):
    IMAGES.mkdir(exist_ok=True)
    ax.figure.savefig(IMAGES / f"11-{name}.png", dpi=300, facecolor="white")
    plt.close(ax.figure)


def label(ax, x, y, text, color=INK, align="center", size=19):
    ax.text(x, y, text, ha=align, va="center", fontsize=size, color=color)


def box(ax, x, y, w, text, ink=INK, fill="white", height=32):
    ax.add_patch(
        Rectangle((x - w / 2, y - height / 2), w, height, ec=ink, fc=fill, lw=1.3)
    )
    label(ax, x, y, text, ink)


def arrow(ax, x, y, x2, y2, ink=GRAY, both=False):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x, y),
        arrowprops=dict(
            arrowstyle="<|-|>" if both else "-|>",
            color=ink,
            lw=1.5,
            mutation_scale=14,
            shrinkA=0,
            shrinkB=0,
        ),
    )


def update():
    """Follow one layer on GPUs a through d for one training step."""
    width = 29

    def phase(y, left, right, title, color):
        label(ax, (left + right) / 2, y, title, color, size=16)
        ax.hlines(y + 14, left, right, color=color, lw=1.5)

    def shards(x, y, symbol, rank=None):
        if symbol == "w":
            ink, fill = GRAY, "white"
        elif symbol == "w′":
            ink, fill = RUST, SAND
        else:
            ink, fill = BLUE, PALE
        indices = range(4) if rank is None else [rank]
        for j, index in enumerate(indices):
            cx = x + (j - (len(indices) - 1) / 2) * width
            box(ax, cx, y, width, symbol + SUB[index], ink, fill, 24)

    def flow(y, tensors):
        right = None
        for x, symbol, rank in tensors:
            half = 2 * width if rank is None else width / 2
            if right is not None:
                arrow(ax, right + 5, y, x - half - 5, y)
            shards(x, y, symbol, rank)
            right = x + half

    for stage, mode in enumerate(("DDP", "ZeRO-1", "ZeRO-2", "ZeRO-3")):
        ax = canvas(184)
        y = 15
        label(ax, 7, y, mode, align="left", size=16)
        if stage < 3:
            # ZeRO-1 reduces after backward. ZeRO-2 reduces during backward.
            forward_end = 214
            backward_end = (622, 382, 506)[stage]
            last = ("AllGather", "AdamW") if stage == 0 else ("AdamW", "AllGather")
            centers = (140, 303, 445, 559, 701)
            operations = ("X @ W", "dX, dW", "ReduceScatter", *last)
        else:
            forward_end = 250
            backward_end = 650
            centers = (164, 348, 507, 606, 704)
            operations = (
                "AllGather → X @ W",
                "AllGather",
                "dX, dW",
                "ReduceScatter",
                "AdamW",
            )
        phase(y, 66, forward_end, "Forward × # of layers", GRAY)
        phase(y, forward_end + 10, backward_end, "Backward × # of layers", BLUE)
        phase(y, backward_end + 10, 759, "Optimizer step", RUST)
        for x, op in zip(centers, operations):
            label(ax, x, y + 32, op)
        for rank, gpu in enumerate("abcd"):
            row = y + 61 + 29 * rank
            label(ax, 7, row, f"GPU {gpu}", align="left")
            if stage == 3:
                # Only the owned shard survives between the two gathers.
                flow(row, [(92, "w", rank), (192, "w", None)])
                flow(
                    row,
                    [
                        (278, "w", rank),
                        (374, "w", None),
                        (515, gpu, None),
                        (606, "g", rank),
                        (704, "w′", rank),
                    ],
                )
            else:
                mid = ("g", None) if stage == 0 else ("w′", rank)
                flow(
                    row,
                    [
                        (centers[0], "w", None),
                        (centers[1], gpu, None),
                        (centers[2], "g", rank),
                        (centers[3], *mid),
                        (centers[4], "w′", None),
                    ],
                )
        save(ax, mode.lower())


def lifecycle():
    """Compare snapshots of one layer's weight buffer on GPU a."""
    ax = canvas(234)
    forward, between, backward = 253, 473, 699

    def weights(x, y):
        for i in range(4):
            box(ax, x + (i - 1.5) * 28, y, 28, "w" + SUB[i], BLUE, PALE)
        label(ax, x, y + 31, "4 MB", BLUE)

    def transition(left, right, y, action):
        color = BLUE if action == "AllGather" else GRAY
        label(ax, (left + right) / 2, y - 13, action, color)
        arrow(ax, left, y + 6, right, y + 6, color)

    label(ax, 8, 15, "GPU a", align="left")
    for x, title in [
        (forward, "Forward"),
        (between, "Other layers run"),
        (backward, "Backward"),
    ]:
        label(ax, x, 15, title)
    ax.hlines([32, 110, 188], 8, 759, color=LINE)

    for y, mode in [(61, "Reshard"), (139, "Keep")]:
        label(ax, 8, y, mode, align="left")
        transition(91, forward - 64, y, "AllGather")
        weights(forward, y)
        if mode == "Reshard":
            transition(forward + 64, between - 64, y, "Free W")
            label(ax, between, y, "No buffer", GRAY)
            transition(between + 64, backward - 64, y, "AllGather")
        else:
            transition(forward + 64, between - 64, y, "Keep W")
            weights(between, y)
            transition(between + 64, backward - 64, y, "Reuse W")
        weights(backward, y)

    label(ax, 8, 212, "Local shard", align="left")
    box(ax, 441, 212, 628, "w₀ (1 MB) in both cases", GRAY, "#f2f5f7", 29)
    save(ax, "lifecycle")


def hybrid():
    ax = canvas(284)
    for row, name in enumerate(["Node 0", "Node 1"]):
        y = 73 + 138 * row
        label(ax, 8, y, name, align="left")
        for col in range(8):
            x = 120 + 85 * col
            box(ax, x, y, 76, "GPU " + str(row * 8 + col), BLUE, PALE)
            label(ax, x, y + (-32 if not row else 32), "g" + SUB[col], BLUE)
            if not row:
                arrow(ax, x, 94, x, 190, RUST, True)
        line = 17 if not row else 267
        label(ax, 416, line, "AllGather / ReduceScatter over NVLink", BLUE)
        for x1, x2 in [(253, 82), (579, 752)]:
            arrow(ax, x1, line, x2, line, BLUE)
    label(ax, 8, 142, "AllReduce\nover RDMA", RUST, align="left")
    save(ax, "hsdp")


def overlap():
    ax = canvas(288)
    start, length, comm = 119, 140, 81
    for i, title in enumerate(["DDP backward", "FSDP forward"]):
        y = 54 + i * 142
        label(ax, 8, y - 37, title, align="left")
        label(ax, 8, y, "Compute", align="left")
        label(ax, 8, y + 41, "AllReduce" if not i else "AllGather", align="left")
        for j in range(4):
            x = start + j * length
            k = 3 - j if not i else j
            comp = x if not i else x + comm
            link = x + length if not i else x
            box(ax, comp + length / 2, y, length - 1, f"Layer {k}")
            box(
                ax,
                link + comm / 2,
                y + 41,
                comm - 1,
                f"g{SUB[k]}" if not i else f"w{SUB[k]}",
                RUST if (not i and j == 3) or (i and not j) else BLUE,
                SAND if (not i and j == 3) or (i and not j) else PALE,
            )
        left = start if i else start + 4 * length
        ax.hlines(y + 64, left, left + comm, color=RUST, lw=1.5)
        label(ax, left + comm / 2, y + 79, "Exposed", RUST)
    save(ax, "overlap")


def scaling():
    with (ROOT / "11-results.csv").open() as f:
        rates = {}
        for row in csv.DictReader(f):
            if row["mode"] not in ("single", "ddp", "fsdp"):
                continue
            n, tokens = int(row["gpus"]), int(row["tokens_per_gpu"])
            rates[row["mode"], n, tokens] = n * tokens / float(row["step_ms"])

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH / 60, 318 / 60))
    fig.subplots_adjust(left=0.103, right=0.969, bottom=0.175, top=0.76, wspace=0.24)
    for ax, tokens, step in zip(axes, (512, 2048), (6, 20)):
        gpus = [1, 2, 4]
        base = rates["single", 1, tokens]
        ax.plot(
            gpus,
            [n * base for n in gpus],
            color=GRAY,
            ls=":",
            lw=2.1,
            label="Linear scaling",
        )
        for name, color, marker, size in [
            ("ddp", BLUE, "s", 12),
            ("fsdp", RUST, "o", 9),
        ]:
            ax.plot(
                gpus,
                [base] + [rates[name, n, tokens] for n in gpus[1:]],
                color=color,
                marker=marker,
                ms=size,
                mfc="white",
                mew=2.3,
                lw=2.5,
                label=name.upper(),
            )
        ax.set_xticks(gpus)
        ax.set_yticks([i * step for i in range(6 if step == 6 else 5)])
        ax.set_xlim(0.8, 4.2)
        ax.set_ylim(0, 31 if step == 6 else 82)
        ax.set_title(f"{tokens:,} tokens per GPU", fontsize=20, pad=8)
        ax.tick_params(labelsize=18)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e6eb")
        ax.set_xlabel("GPUs", fontsize=19)
    axes[0].set_ylabel("Tokens/s (thousands)", fontsize=19)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        frameon=False,
        ncol=3,
        fontsize=18,
        bbox_to_anchor=(0.53, 1.025),
    )
    save(axes[0], "scaling")


if __name__ == "__main__":
    update()
    lifecycle()
    hybrid()
    overlap()
    scaling()
