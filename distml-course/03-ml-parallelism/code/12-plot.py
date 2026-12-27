"""Draw the two-GPU tensor parallelism examples in Chapter 12."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

IMAGES = Path(__file__).resolve().parent.parent / "images"
INK = "#252b33"
GRAY = "#546675"
LINE = "#cbd3da"
PLAIN = (INK, "white")
SHARDS = (("#195988", "#e2effa"), ("#a0442b", "#fff0e5"))


def canvas(height):
    fig = plt.figure(figsize=(768 / 60, height / 60))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 768), ylim=(height, 0))
    ax.axis("off")
    return ax


def save(ax, name):
    IMAGES.mkdir(exist_ok=True)
    ax.figure.savefig(IMAGES / f"12-{name}.png", dpi=300, facecolor="white")
    plt.close(ax.figure)


def label(ax, x, y, text, color=INK, size=19, bold=False):
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
    )


def cell(ax, x, y, text, width=32, height=29, style=PLAIN, bold=False):
    ink, fill = style
    ax.add_patch(
        Rectangle(
            (x - width / 2, y - height / 2), width, height, ec=ink, fc=fill, lw=1.3
        )
    )
    label(ax, x, y, text, ink, bold=bold)


def vector(ax, x, y, entries, style=PLAIN, width=32):
    for i, value in enumerate(entries):
        center = x + (i - (len(entries) - 1) / 2) * width
        cell(ax, center, y, value, width, style=style)


def arrow(ax, x, y, end, target_y=None):
    ax.annotate(
        "",
        xy=(end, y if target_y is None else target_y),
        xytext=(x, y),
        arrowprops=dict(
            arrowstyle="-|>",
            color=GRAY,
            lw=1.5,
            mutation_scale=14,
            shrinkA=0,
            shrinkB=0,
        ),
    )


def gemm_example():
    """Use the same input, weights, and intermediate features in both diagrams."""
    x = [1, 2]
    w = [[1, 2, 3, 4], [5, 6, 7, 8]]
    partials = [[v * x[i] for v in row] for i, row in enumerate(w)]
    result = [sum(pair) for pair in zip(*partials)]
    return x, w, partials, result


def partitioning():
    """Compute the same four dot products by splitting either dimension of W."""
    ax = canvas(340)
    x, w, partials, result = gemm_example()
    for mode, offset in (("Column parallel", 0), ("Row parallel", 172)):
        by_column = offset == 0
        label(ax, 76, offset + 15, mode)
        for center, title in ((234, "Weight"), (405, "Local result"), (689, "Output")):
            label(ax, center, offset + 15, title, GRAY)
        cell(
            ax,
            548,
            offset + 95,
            "AllGather" if by_column else "AllReduce",
            104,
            98,
            (GRAY, "white"),
            bold=True,
        )
        for i, (gpu, style) in enumerate(zip("ab", SHARDS)):
            y = offset + 61 + i * 68
            label(ax, 34, y, f"GPU {gpu}", style[0])
            label(ax, 150, y, "@")
            label(ax, 316, y, "=")
            if by_column:
                cols = slice(2 * i, 2 * i + 2)
                # Align each shard with its columns in the full four-column grid.
                shift = -32 if i == 0 else 32
                vector(ax, 102, y, x)
                for j, row in enumerate(w):
                    vector(ax, 234 + shift, y + (j - 0.5) * 29, row[cols], style)
                vector(ax, 405 + shift, y, result[cols], style)
                arrow(ax, 443 + shift, y, 492)
            else:
                # Keep each input feature in its original position in [1, 2].
                shift = -16 if i == 0 else 16
                vector(ax, 102 + shift, y, [x[i]], style)
                vector(ax, 234, y, w[i], style)
                vector(ax, 405, y, partials[i], style)
                arrow(ax, 475, y, 492)
            arrow(ax, 604, y, 620)
            vector(ax, 689, y, result)
    ax.axhline(168, color=LINE, lw=1.4)
    save(ax, "gemm")


def avoiding_allgather():
    """Use each GPU's column-parallel output directly in its row-parallel GEMM."""
    ax = canvas(192)
    x, w, _, result = gemm_example()
    for left, right, title in (
        (67, 239, "Column-parallel GEMM"),
        (267, 395, "Output → input"),
        (409, 589, "Row-parallel GEMM"),
    ):
        label(ax, (left + right) / 2, 16, title, GRAY)
        ax.hlines(32, left, right, color=LINE, lw=1.4)
    cell(ax, 663, 112, "AllReduce", 104, 106, (GRAY, "white"), bold=True)
    for i, (gpu, style) in enumerate(zip("ab", SHARDS)):
        y = 74 + 76 * i
        cols = slice(2 * i, 2 * i + 2)
        rows = ["r₀", "r₁", "r₂", "r₃"][cols]
        a, b = result[cols]
        label(ax, 34, y, f"GPU {gpu}", style[0])
        vector(ax, 93, y, x, width=24)
        label(ax, 132, y, "@")
        for j, row in enumerate(w):
            vector(ax, 168 + 48 * i, y + (j - 0.5) * 29, row[cols], style, width=24)
        arrow(ax, 196 + 48 * i, y, 263 + 64 * i)
        vector(ax, 299 + 64 * i, y, [a, b], style)
        label(ax, 409, y, "@")
        for j, row in enumerate(rows):
            cell(ax, 444, y + (j - 0.5) * 29, row, 40, style=style)
        label(ax, 476, y, "=")
        label(ax, 535, y, f"{a}{rows[0]} + {b}{rows[1]}", style[0])
        arrow(ax, 583, y, 607)
        arrow(ax, 719, y, 740)
        label(ax, 753, y, "Y′")
    save(ax, "avoid-allgather")


def mlp():
    """Track the local weight and activation shapes for a sequence of S tokens."""
    for phase, start, mid, end in (
        ("Forward", "X", "Z", "Y"),
        ("Backward", "dY", "dZ", "dX"),
    ):
        ax = canvas(208)
        forward = phase == "Forward"
        label(ax, 48, 16, phase)
        label(ax, 195, 16, "Gate, up" if forward else "Down", GRAY)
        label(ax, 396, 16, "Down" if forward else "Gate, up", GRAY)
        cell(ax, 618, 122, "", 104, 134, (GRAY, "white"))
        label(ax, 618, 110, "AllReduce", GRAY, bold=True)
        label(ax, 618, 135, f"${end}_a + {end}_b$", GRAY)
        for i, (gpu, style) in enumerate(zip("ab", SHARDS)):
            y = 82 + 80 * i
            label(ax, 34, y, f"GPU {gpu}", style[0])
            cell(ax, 99, y, f"{start}\nS × 8", 60, 52)
            cell(ax, 291, y, f"${mid}_{gpu}$\nS × 6", 62, 52, style)
            cell(ax, 501, y, f"${end}_{gpu}$\nS × 8", 62, 52, style)
            cell(ax, 731, y, f"{end}\nS × 8", 58, 52)

            transpose = "" if forward else r"^{\top}"
            gate_up = rf"$W_{{gate,{gpu}}}{transpose},\ W_{{up,{gpu}}}{transpose}$"
            down = rf"$W_{{down,{gpu}}}{transpose}$"
            label(ax, 195, y - 19, gate_up if forward else down)
            label(ax, 396, y - 19, down if forward else gate_up)
            label(ax, 195, y + 18, "8 × 6 each" if forward else "8 × 6", GRAY)
            label(ax, 396, y + 18, "6 × 8" if forward else "6 × 8 each", GRAY)
            arrow(ax, 135, y, 255)
            arrow(ax, 328, y, 464)
            arrow(ax, 538, y, 561)
            arrow(ax, 675, y, 696)
        save(ax, f"mlp-{phase.lower()}")


def attention():
    """Split four heads across two GPUs and sum their projected outputs."""
    ax = canvas(236)
    for left, right, title in (
        (64, 213, "Column-parallel QKV"),
        (224, 372, "Local attention"),
        (384, 542, "Row-parallel output"),
    ):
        label(ax, (left + right) / 2, 16, title, GRAY)
        ax.hlines(32, left, right, color=LINE, lw=1.4)

    cell(ax, 618, 128, "", 104, 144, (GRAY, "white"))
    label(ax, 618, 116, "AllReduce", GRAY, bold=True)
    label(ax, 618, 141, "$Y_a + Y_b$", GRAY)
    for i, (gpu, style) in enumerate(zip("ab", SHARDS)):
        y = 82 + i * 92
        label(ax, 34, y, f"GPU {gpu}", style[0])
        cell(ax, 99, y, "X\nS × 8", 60, 52)
        label(ax, 177, y - 18, rf"$W_{{QKV,{gpu}}}$")
        arrow(ax, 135, y, 219)
        label(ax, 177, y + 18, "8 × 12", GRAY)

        for j in range(2):
            head = 2 * i + j
            cell(ax, 261 + 74 * j, y, f"Head {head}\nS × 2", 74, 52, style)
        label(ax, 298, y + 40, "S × 4", style[0])

        label(ax, 421, y - 18, rf"$W_{{O,{gpu}}}$")
        arrow(ax, 378, y, 464)
        label(ax, 421, y + 18, "4 × 8", GRAY)
        cell(ax, 501, y, f"$Y_{gpu}$\nS × 8", 62, 52, style)
        arrow(ax, 538, y, 561)
        arrow(ax, 675, y, 696)
        cell(ax, 731, y, "Y\nS × 8", 58, 52)
    save(ax, "attention")


def token_exchange(ax, inputs, partials, result, titles):
    """Gather the four token rows, then sum and scatter the local contributions."""
    start, operation, end = titles
    for center, title in (
        (108, start),
        (201, "AllGather"),
        (413, operation),
        (617, "ReduceScatter"),
        (725, end),
    ):
        label(ax, center, 126, title, GRAY)
    rows = (171, 249)
    for i, (gpu, style) in enumerate(zip("ab", SHARDS)):
        y = rows[i]
        label(ax, 34, y, f"GPU {gpu}", style[0])
        vector(ax, 108, y, inputs[i], style)
        for dest in rows:
            arrow(ax, 147, y, 246, dest + 16 * i - 8)
            arrow(ax, 580, y, 685, dest + 16 * i - 8)
        for j, pair in enumerate(inputs):
            vector(ax, 286 + 64 * j, y, pair, SHARDS[j])
        arrow(ax, 389, y, 438)
        vector(ax, 509, y, partials[i])
        vector(ax, 724, y, result[2 * i : 2 * i + 2], style)


def sp_overview(ax, blocks, *, backward=False):
    """Bracket the MLP and its two collectives above the token-level example."""
    height = 50 if backward else 36
    left = 6
    spans = []
    for x, name, width in blocks:
        cell(ax, x, 37, name, width, height)
        spans.append((left, x - width / 2 - 5))
        left = x + width / 2 + 5
    spans.append((left, 762))
    for (left, right), operation in zip(spans, ("AllGather", "ReduceScatter") * 2):
        label(ax, (left + right) / 2, 18, operation, GRAY, size=18)
        arrow(ax, left, 39, right)

    gather, scatter = spans[:2] if backward else spans[2:]
    a, b = gather[0], scatter[1]
    y = 71 if backward else 63
    ax.plot([a, a, b, b], [y - 7, y, y, y - 7], color=GRAY, lw=1.3)
    ax.plot([68, a], [98, y], color=LINE, lw=1.4)
    ax.plot([762, b], [98, y], color=LINE, lw=1.4)


def sequence_parallelism():
    """Show the attention-to-MLP path and expand the four-token MLP example."""
    ax = canvas(280)
    blocks = (
        (148, "Attention", 94),
        (404, "Add + LayerNorm", 156),
        (607, "MLP", 60),
    )
    sp_overview(ax, blocks)
    inputs = [["x₀", "x₁"], ["x₂", "x₃"]]
    partials = [[1, 2, 3, 4], [10, 20, 30, 40]]
    result = [sum(pair) for pair in zip(*partials)]
    token_exchange(ax, inputs, partials, result, ("MLP input", "MLP", "Output"))
    save(ax, "sequence-parallelism")


def sequence_parallelism_backward():
    """Follow dY back through the MLP to the two dX shards."""
    ax = canvas(280)
    blocks = (
        (145, "MLP\nbackward", 88),
        (378, "Norm + add\nbackward", 116),
        (584, "Attention\nbackward", 94),
    )
    sp_overview(ax, blocks, backward=True)
    dy = [["dy₀", "dy₁"], ["dy₂", "dy₃"]]
    partials = [[gpu + token for token in "₀₁₂₃"] for gpu in "ab"]
    dx = ["dx₀", "dx₁", "dx₂", "dx₃"]
    token_exchange(ax, dy, partials, dx, ("dY", "MLP backward", "dX"))
    save(ax, "sequence-parallelism-backward")


if __name__ == "__main__":
    partitioning()
    avoiding_allgather()
    mlp()
    attention()
    sequence_parallelism()
    sequence_parallelism_backward()
