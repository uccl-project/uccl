"""Regenerate the Chapter 13 diagrams."""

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
RUST = "#a0442b"
PALE = "#e2effa"
SAND = "#fff0e5"
SUB = "₀₁₂₃₄₅₆₇"


def canvas(height):
    fig = plt.figure(figsize=(768 / 60, height / 60))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 768), ylim=(height, 0))
    ax.axis("off")
    return ax


def save(fig, name):
    IMAGES.mkdir(exist_ok=True)
    fig.savefig(IMAGES / f"13-{name}.png", dpi=300, facecolor="white")
    plt.close(fig)


def label(ax, x, y, txt, ink=INK, size=19):
    ax.text(x, y, txt, ha="center", va="center", color=ink, fontsize=size)


def box(ax, x, y, w, txt, ink=INK, fill="white", h=36):
    ax.add_patch(
        Rectangle((x - w / 2, y - h / 2), w, h, edgecolor=ink, facecolor=fill, lw=1.35)
    )
    label(ax, x, y, txt, ink)


def arrow(ax, x, y, end_x, end_y, color=GRAY):
    ax.annotate(
        "",
        xy=(end_x, end_y),
        xytext=(x, y),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, mutation_scale=15),
    )


def passes():
    """Use the same two routes, b → a and b → c, for both passes."""
    for backward in (False, True):
        ax = canvas(209)
        for x, txt in (
            (61, "GPU b"),
            (184, "Dispatch"),
            (544, "Combine"),
            (685, "GPU b"),
        ):
            label(ax, x, 15, txt, GRAY)
        box(ax, 61, 115, 108, "dy" if backward else "Router(x)")
        box(ax, 685, 115, 152, "dx = v₀ + v₄ + vᵣ" if backward else "y = s₀ + s₄", h=59)
        for gpu, i, y, ink, fill in (
            ("a", "₀", 72, BLUE, PALE),
            ("c", "₄", 165, RUST, SAND),
        ):
            label(ax, 365, y - 41, "GPU " + gpu, ink)
            ax.plot([118, 159], [115, y], color=GRAY, lw=1.6)
            arrow(ax, 159, y, 251, y)
            label(ax, 202, y - 14, "dy" if backward else f"x, g{i}", GRAY)
            left = f"dz{i} = g{i} dy" if backward else f"z{i} = E{i}(x)"
            right = f"dg{i}, v{i}, dW{i}" if backward else f"s{i} = g{i} z{i}"
            box(ax, 365, y, 218, left + "\n" + right, ink, fill, 54)
            ax.plot([477, 578], [y, y], color=GRAY, lw=1.6)
            arrow(ax, 578, y, 607, 115)
            label(ax, 529, y - 14, f"dg{i}, v{i}" if backward else f"s{i}", GRAY)
        save(ax.figure, "backward" if backward else "forward")


def replication():
    """Show token assignments by expert at the same scale in both panels."""
    ax = canvas(262)
    original = [[(0, 10), (1, 2)], [(2, 4), (3, 4)], [(4, 4), (5, 4)], [(6, 2), (7, 2)]]
    split = [[(0, 6), (1, 2)], *original[1:3], [(6, 2), (7, 2), (0, 4)]]
    for x, groups, title in [
        (87, original, "One replica per expert"),
        (485, split, "Two replicas of E₀"),
    ]:
        label(ax, x + 122, 16, title)
        for j, experts in enumerate(groups):
            y = 62 + 45 * j
            label(ax, x - 47, y, "GPU " + "abcd"[j], GRAY)
            start = x
            for e, assignments in experts:
                ink, fill = (BLUE, PALE) if e == 0 else (GRAY, "white")
                if e == 0 and j == 3:
                    ink, fill = RUST, SAND
                width = assignments * 20
                box(ax, start + width / 2, y, width, "E" + SUB[e], ink, fill)
                start += width
            label(ax, start + 21, y, str(sum(n for _, n in experts)))
        ax.plot([x + 160] * 2, [37, 224], color=INK, ls="--", lw=1.2)
    ax.plot([383, 383], [0, 225], color=LINE, lw=1.25)
    label(ax, 384, 246, "Token assignments per GPU", GRAY)
    save(ax.figure, "replication")


def planning():
    """Fill the lightest rank in one move, even if the donor becomes light."""
    ax = canvas(218)
    loads = [11, 10, 9, 2]
    for j, rank in enumerate("abcd"):
        label(ax, 48, 78 + 39 * j, "GPU " + rank, GRAY)
    for step in range(4):
        x = 134 + 192 * step
        label(ax, x, 23, "Initial" if not step else f"Step {step}", GRAY)
        for j, n in enumerate(loads):
            ink, fill = (
                (RUST, SAND) if n > 8 else (BLUE, PALE) if n < 8 else (GRAY, "white")
            )
            box(ax, x, 78 + 39 * j, 58, str(n), ink, fill, h=30)
        if min(loads) == 8:
            break
        src, dst = loads.index(max(loads)), loads.index(min(loads))
        n = 8 - loads[dst]
        arrow(ax, x + 34, 136, x + 158, 136)
        label(ax, x + 96, 110, f"{'abcd'[src]} → {'abcd'[dst]}")
        moved = "1 token\nassignment" if n == 1 else f"{n} token\nassignments"
        label(ax, x + 96, 166, moved, GRAY)
        loads[src] -= n
        loads[dst] += n
    assert loads == [8] * 4
    save(ax.figure, "planning")


def folding():
    ax = canvas(219)
    for i in range(8):
        label(ax, 194 + 75 * i, 18, f"GPU {i}", GRAY, size=17)
    for y, name, degree in [(65, "Attention", 2), (126, "MoE", 4), (187, "MoE", 8)]:
        label(ax, 75, y - 11, name)
        label(
            ax,
            75,
            y + 11,
            ("TP" if degree == 2 else "EP") + f" = {degree}",
            GRAY,
            size=17,
        )
        for start in range(0, 8, degree):
            x = 194 + 75 * start
            ax.add_patch(
                Rectangle(
                    (x - 34, y - 23), 75 * degree - 7, 46, ec=GRAY, fc="white", lw=1.3
                )
            )
            for j in range(degree):
                if degree == 2:
                    txt = f"W{SUB[j]}"
                elif degree == 4:
                    txt = f"E{SUB[2*j]}, E{SUB[2*j+1]}"
                else:
                    txt = f"E{SUB[j]}"
                label(ax, x + 75 * j, y, txt, BLUE if j == 0 else INK, size=18)
    save(ax.figure, "groups")


def attention_to_ep():
    """Expand GPUs 0–3 from folding(): two TP pairs and one EP group."""
    ax = canvas(364)
    centers = [216, 372, 528, 684]
    # Each source sends both tokens to two GPUs. The even token goes to
    # the first expert on each destination, the odd token to the second.
    routes = [(0, 1), (0, 2), (1, 3), (2, 3)]

    for x in centers[::2]:
        ax.add_patch(Rectangle((x - 74, 35), 304, 58, ec=GRAY, fc="white", lw=1.3))
    ax.add_patch(Rectangle((142, 211), 616, 61, ec=GRAY, fc="white", lw=1.3))
    for x in centers[1:]:
        ax.plot([x - 78] * 2, [212, 271], color=LINE, lw=1.25)

    for y, name in [
        (53, "Attention"),
        (116, "ReduceScatter"),
        (184, "Dispatch"),
        (231, "MoE"),
        (300, "Combine"),
    ]:
        label(ax, 67, y, name)
    label(ax, 67, 76, "TP = 2", GRAY, size=17)
    label(ax, 67, 254, "EP = 4", GRAY, size=17)

    for gpu, x in enumerate(centers):
        ink = BLUE if gpu == 1 else INK
        label(ax, x, 16, f"GPU {gpu}", BLUE if gpu == 1 else GRAY)
        label(ax, x, 53, "W" + SUB[gpu % 2])
        if gpu % 2 == 0:
            label(ax, x + 78, 76, f"Tokens {2*gpu}–{2*gpu+3}", GRAY)
        arrow(ax, x, 95, x, 134)
        for y in (146, 342):
            label(ax, x, y, f"Tokens {2*gpu}, {2*gpu+1}", ink)

        sources = [
            src for src, destinations in enumerate(routes) if gpu in destinations
        ]
        for j, offset in enumerate((-35, 35)):
            label(ax, x + offset, 230, "E" + SUB[2 * gpu + j])
            for dx, src in zip((-14, 14), sources):
                token = "t" + SUB[2 * src + j]
                label(ax, x + offset + dx, 254, token, BLUE if src == 1 else GRAY)

        # Combine reverses the dispatch arrows. Separate the two arrowheads
        # at each GPU so that both incoming transfers remain visible.
        for side, src in zip((-1, 1), sources):
            lane = routes[src].index(gpu)
            start = centers[src] + (2 * lane - 1) * (7 if src == gpu else 24)
            end = x + side * 7
            color = BLUE if src == 1 else "#8c9aa7"
            arrow(ax, start, 158, end, 210, color)
            arrow(ax, end, 273, start, 330, color)
    save(ax.figure, "tp-to-ep")


if __name__ == "__main__":
    passes()
    replication()
    planning()
    folding()
    attention_to_ep()
