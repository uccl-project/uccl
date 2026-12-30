"""Draw Chapter 15's pipeline schedules and layer placements."""

from functools import cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

IMAGES = Path(__file__).resolve().parents[1] / "images"
GPUS = "abcd"
P, M = len(GPUS), 8
INK, GRAY, RULE = "#252b33", "#506171", "#cbd3da"
# Dark text and light fill, shared by every timeline.
OPS = {
    "F": ("#134f82", "#cde5fa", "Forward"),
    "B": ("#115f53", "#c5ebdf", "Backward"),
    "I": ("#594183", "#e4dbf7", "Input gradient"),
    "W": ("#894211", "#ffe0bc", "Weight gradient"),
}


def local_order(rank, schedule):
    """Yield (operation, stage, microbatch) in execution order on one GPU."""
    chunks = 2 if schedule == "interleaved" else 1

    # Megatron's interleaved order visits each chunk for a group of P
    # microbatches. Backward visits the chunks in the opposite order.
    def visits(chunk_order):
        return [
            (rank + chunk * P, m)
            for first in range(1, M + 1, P)
            for chunk in chunk_order
            for m in range(first, first + P)
        ]

    forward = visits(range(chunks))
    backward = visits(range(chunks - 1, -1, -1))
    # The first alternating pair adds one more forward before the first backward.
    warmup = {
        "gpipe": M,
        "1f1b": P - rank - 1,
        "eager-1f1b": 2 * (P - rank - 1),
        "interleaved": 2 * (P - rank - 1) + P,
        "zb-h1": P - rank - 1,
    }[schedule]

    # In ZB-H1, send the input gradient early. Keep at most P outstanding
    # forwards, then retire the oldest weight gradient before the next F.
    split = schedule == "zb-h1"
    completed = 0
    for i in range(len(forward) + warmup):
        if i < len(forward):
            yield "F", *forward[i]
        if i >= warmup:
            yield "I" if split else "B", *backward[i - warmup]
        if split and i >= P - 1:
            yield "W", *backward[completed]
            completed += 1
    if split:
        for stage, m in backward[completed:]:
            yield "W", stage, m


def timeline(schedule):
    """Start each operation as soon as its GPU and input are both ready."""
    stages = 2 * P if schedule == "interleaved" else P
    scale = P / stages
    rows = [list(local_order(rank, schedule)) for rank in range(P)]
    prev = {b: a for row in rows for a, b in zip(row, row[1:])}

    def duration(op):
        return scale * (2 if op == "B" else 1)

    @cache
    def end(op, s, m):
        start = 0
        if op == "F" and s > 0:
            start = end("F", s - 1, m)
        if op in ("B", "I"):
            start = end("F", s, m)
            if s < stages - 1:
                start = max(start, end(op, s + 1, m))
        if op == "W":
            start = end("I", s, m)
        if (op, s, m) in prev:
            start = max(start, end(*prev[op, s, m]))
        return start + duration(op)

    for row in rows:
        for op, s, m in row:
            stop = end(op, s, m)
            yield s, op, m, stop - duration(op), stop


def canvas(height):
    fig = plt.figure(figsize=(768 / 60, height / 60))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 768), ylim=(height, 0))
    ax.axis("off")
    return ax


def save(ax, name):
    IMAGES.mkdir(exist_ok=True)
    ax.figure.savefig(IMAGES / f"15-{name}.png", dpi=300, facecolor="white")
    plt.close(ax.figure)


def label(ax, x, y, text, color=INK, size=18, align="center"):
    ax.text(x, y, text, ha=align, va="center", color=color, fontsize=size)


def box(ax, x, y, w, h, edge, fill, lw=1):
    ax.add_patch(Rectangle((x, y - h / 2), w, h, edgecolor=edge, facecolor=fill, lw=lw))


def draw_schedule(name):
    loop = name == "interleaved"
    events = list(timeline(name))
    end = max(t for *_, t in events)
    assert (
        end
        == {
            "gpipe": 33,
            "1f1b": 33,
            "eager-1f1b": 33,
            "interleaved": 28.5,
            "zb-h1": 27,
        }[name]
    )

    # Two rows on the same GPU share one execution resource.
    pitch = 69 if loop else 44
    bottom = 40 + pitch * P
    ax = canvas(bottom + 47)
    # Center the chart while keeping one time unit the same width throughout.
    unit = 638 / 33
    inset = (768 - (184 if loop else 130) - end * unit) / 2
    left = inset + (120 if loop else 66)

    def x(t):
        return left + t * unit

    def y(s):
        return 40 + pitch * (s % P) + (17 + 33 * (s // P) if loop else 22)

    kinds = "FIW" if name == "zb-h1" else "FB"
    offset = 140 if len(kinds) == 3 else 238
    for op in kinds:
        edge, fill, title = OPS[op]
        box(ax, offset, 16, 20, 16, edge, fill)
        label(ax, offset + 27, 16, f"{op}  {title}", align="left")
        offset += {"F": 140, "I": 185, "B": 0, "W": 0}[op]

    if loop:
        label(ax, left - 31, 16, "Layers", GRAY, 16)
    label(ax, x(end) + 33, 16, "Peak", GRAY, 16)
    ticks = list(range(0, int(end) + 1, 3))
    if ticks[-1] != end:
        ticks.append(end)
    for t in range(1, int(end) + 1):
        if t not in ticks:
            ax.plot([x(t)] * 2, [bottom - 4, bottom], color=GRAY, lw=0.85)
    for t in ticks:
        ax.plot([x(t)] * 2, [40, bottom], color=RULE, lw=0.8, zorder=0)
        label(ax, x(t), bottom + 12, f"{t:g}", GRAY, 15)
    label(ax, (left + x(end)) / 2, bottom + 35, "Time", GRAY, 17)

    for rank, gpu in enumerate(GPUS):
        center = 40 + pitch * (rank + 0.5)
        label(ax, 2 + inset, center, f"GPU {gpu}", align="left", size=17)
        depth = peak = 0
        busy = 0
        for s, op, m, t, stop in events:
            if s % P != rank:
                continue
            busy += stop - t
            depth += int(op == "F") - int(op in ("B", "W"))
            peak = max(peak, depth)
            edge, fill, _ = OPS[op]
            box(ax, x(t), y(s), x(stop) - x(t), 27 if loop else 32, edge, fill)
            label(ax, (x(t) + x(stop)) / 2, y(s), m, edge, 13.5 if loop else 18)
        assert depth == 0 and busy == 24
        label(ax, x(end) + 33, center, peak)
        if loop:
            for s in (rank, rank + P):
                label(ax, left - 31, y(s), f"{s*4+1}–{s*4+4}", GRAY, 15)
            if rank:
                ax.plot(
                    [inset, 768 - inset], [center - pitch / 2] * 2, color=RULE, lw=0.8
                )
    if name == "eager-1f1b":
        # Mark the available transfer window, not a measured transfer duration.
        spans = {s: (t, stop) for s, op, m, t, stop in events if op == "F" and m == 3}
        for s in (2, 3):
            t, stop = spans[s]
            box(ax, x(t), y(s), x(stop) - x(t), 32, OPS["F"][0], "none", lw=2)
        ax.annotate(
            "",
            xy=(x(spans[3][0]), y(3) - 17),
            xytext=(x(spans[2][1]), y(2) + 17),
            arrowprops=dict(
                arrowstyle="-|>",
                color=INK,
                lw=1.6,
                shrinkA=0,
                shrinkB=0,
                mutation_scale=12,
            ),
        )
    save(ax, name)


def dualpipe():
    """Show the two forward paths and GPU a's local order for P=4, M=8."""
    ax = canvas(267)
    label(ax, 72, 15, "Microbatches", GRAY)
    for rank, gpu in enumerate(GPUS):
        label(ax, 218 + rank * 160, 15, f"GPU {gpu}", GRAY)
    for direction, y, batches in [(1, 54, "1–4"), (-1, 104, "5–8")]:
        label(ax, 72, y, batches)
        for stage in range(P):
            rank = stage if direction == 1 else P - 1 - stage
            x = 218 + rank * 160
            box(ax, x - 60, y, 120, 35, GRAY, "#f6f8fa")
            label(ax, x, y, f"Layers {8 * stage + 1}–{8 * stage + 8}")
            if stage < P - 1:
                ax.annotate(
                    "",
                    xy=(x + 97 * direction, y),
                    xytext=(x + 63 * direction, y),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=INK,
                        lw=1.5,
                        shrinkA=0,
                        shrinkB=0,
                        mutation_scale=13,
                    ),
                )

    # DeepSeek DualPipe.step, steps 1–8 for rank 0.
    # Each tuple is one scheduling decision. Paired passes share a column.
    steps = [
        ("F1",),
        ("F2",),
        ("F3",),
        ("F5",),
        ("I5",),
        ("W5",),
        ("F6",),
        ("F4", "B6"),
        ("F7", "B1"),
        ("B7",),
        ("F8", "B2"),
        ("B8",),
        ("I3",),
        ("W3",),
        ("I4",),
        ("W4",),
    ]
    ax.plot([10, 758], [140, 140], color=RULE, lw=1)
    label(ax, 10, 166, "Execution order on GPU a", align="left")
    ax.annotate(
        "",
        xy=(758, 166),
        xytext=(220, 166),
        arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.2, mutation_scale=13),
    )
    pitch = 750 / len(steps)
    for i, passes in enumerate(steps):
        x = 9 + i * pitch
        h = 70 / len(passes)
        for j, (op, batch) in enumerate(passes):
            edge, fill, _ = OPS[op]
            y = 187 + (j + 0.5) * h
            box(ax, x + 1, y, pitch - 2, h - 2, edge, fill)
            label(ax, x + pitch / 2, y, op + "₀₁₂₃₄₅₆₇₈"[int(batch)], edge, 21)
    save(ax, "dualpipe")


def placement():
    ax = canvas(183)
    for start, reverse in [(0, False), (396, True)]:
        label(ax, start + 186, 14, "V-shaped" if reverse else "Loop", size=19)
        for i, gpu in enumerate(GPUS):
            label(ax, start + 51 + 90 * i, 46, f"GPU {gpu}", GRAY, 16)
        for n in range(8):
            i = 7 - n if reverse and n >= 4 else n % 4
            cx, cy = start + 51 + 90 * i, 79 if n < 4 else 155
            box(ax, cx - 31, cy, 62, 36, GRAY, "#f6f8fa", 1.2)
            label(ax, cx, cy, f"{4*n+1}–{4*n+4}", size=16)
            if n == 7:
                continue
            if n == 3:
                dest = cx if reverse else start + 51
                if not reverse:
                    ax.plot([cx, cx, dest], [cy + 19, 117, 117], lw=1.5, color=INK)
                tail = (dest, cy + 19 if reverse else 117)
                head = (dest, 136)
            else:
                direction = -1 if reverse and n > 3 else 1
                tail = (cx + 32 * direction, cy)
                head = (cx + 58 * direction, cy)
            ax.annotate(
                "",
                xy=head,
                xytext=tail,
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=INK,
                    lw=1.5,
                    shrinkA=0,
                    shrinkB=0,
                    mutation_scale=13,
                ),
            )
    save(ax, "placement")


if __name__ == "__main__":
    for schedule in ("gpipe", "1f1b", "eager-1f1b", "interleaved", "zb-h1"):
        draw_schedule(schedule)
    placement()
    dualpipe()
