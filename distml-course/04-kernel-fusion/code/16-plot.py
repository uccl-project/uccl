"""Draw the schematic SGLang TBO schedules for Chapter 16."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parents[1] / "images"
INK, GRAY, RULE = "#24272b", "#526372", "#cbd3da"
COLORS = {
    "A": ("#e6f0f8", "#165987"),
    "B": ("#fff0e4", "#a64419"),
    "-": ("white", GRAY),
}
WIDTH = 768


def canvas(height):
    fig = plt.figure(figsize=(WIDTH / 60, height / 60))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
    ax.axis("off")
    return ax


def save(ax, name):
    OUT.mkdir(exist_ok=True)
    ax.figure.savefig(OUT / f"16-{name}.png", dpi=300, facecolor="white")
    plt.close(ax.figure)


def label(ax, x, y, text, color=INK, size=18, align="center"):
    ax.text(x, y, text, ha=align, va="center", fontsize=size, color=color)


def task(ax, x, y, w, text, batch, h=46, dashed=False):
    face, edge = COLORS[batch]
    style = (0, (4, 3)) if dashed else "-"
    ax.add_patch(
        Rectangle(
            (x + 2, y - h / 2), w - 4, h, fc=face, ec=edge, lw=1.3, linestyle=style
        )
    )
    label(ax, x + w / 2, y, text, edge, size=17)


def arrow(ax, tail, head, color=GRAY):
    ax.annotate(
        "",
        xy=head,
        xytext=tail,
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=1.35,
            mutation_scale=13,
            shrinkA=0,
            shrinkB=0,
        ),
    )


def time_axis(ax, x, y):
    arrow(ax, (x, y), (710, y))
    label(ax, 738, y, "Time", GRAY, 17)


def prefill():
    ax = canvas(188)
    label(ax, 99, 34, "Compute\nstream", align="right")
    label(ax, 99, 124, "Comm.\nstream", align="right")
    left, step = 111, 130
    for i, (batch, op) in enumerate(
        [
            ("A", "Attention\n+ routing"),
            ("B", "Attention\n+ routing"),
            ("A", "Experts"),
            ("B", "Experts"),
            ("A", "Next layer's\nattention"),
        ]
    ):
        task(ax, left + i * step, 34, step, f"{batch}: {op}", batch, h=54)
    for i, batch in enumerate("ABAB"):
        op = "dispatch" if i < 2 else "combine"
        task(ax, left + (i + 1) * step, 124, step, f"{batch}: {op}", batch)
    # Only mark the two event dependencies for the first dispatch.
    x = left + step
    arrow(ax, (x - 5, 63), (x + 5, 99), COLORS["A"][1])
    arrow(ax, (x + step - 5, 99), (x + step + 5, 63), COLORS["A"][1])
    label(ax, x - 12, 81, "A ready", GRAY, 16, "right")
    label(ax, x + step + 12, 81, "A received", GRAY, 16, "left")
    time_axis(ax, left, 172)
    save(ax, "prefill")


def launch():
    ax = canvas(338)
    # Both cases use the same durations. The CPU can submit B before or
    # after the wait for A's receive counts. Omit host submission overhead.
    for top, early in [(0, False), (176, True)]:
        title = "Queue B's attention first" if early else "Call A's dispatch first"
        label(ax, 111, top + 12, title, align="left")
        cpu, compute, comm = top + 42, top + 80, top + 118
        for y, name in [(cpu, "CPU"), (compute, "Compute"), (comm, "Comm.")]:
            label(ax, 97, y, name, align="right")
        task(ax, 268, cpu, 140, "Wait for counts", "-", h=30)
        task(ax, 112, compute, 156, "A: Attn + router", "A", h=30)
        if not early:
            task(ax, 268, compute, 140, "Idle", "-", dashed=True, h=30)
        b_start = 268 if early else 408
        task(ax, b_start, compute, 194, "B: Attn + router", "B", h=30)
        task(ax, max(b_start + 194, 524), compute, 158, "A: Experts", "A", h=30)
        task(ax, 268, comm, 140, "A: Counts", "A", h=30)
        task(ax, 408, comm, 116, "A: Tokens", "A", h=30)
        if early:
            task(ax, 462, compute, 62, "Wait", "-", h=30, dashed=True)
        time_axis(ax, 112, top + 148)
    ax.plot([8, 760], [166, 166], color=RULE, lw=1)
    save(ax, "launch")


def dispatch_events():
    ax = canvas(216)
    compute, comm = 62, 154
    label(ax, 95, compute, "Compute\nstream", align="right")
    label(ax, 95, comm, "Comm.\nstream", align="right")
    left, e1, e2, right = 110, 304, 554, 758
    for y in (compute, comm):
        ax.plot([left, right], [y, y], color=RULE, lw=1.5, zorder=0)

    gap = 18
    task(ax, left, compute, e1 - left - gap, "A: Routing + prep", "A")
    task(ax, e1 + gap, compute, e2 - e1 - 2 * gap, "B: Attention + routing", "B")
    task(ax, e2 + gap, compute, right - e2 - gap, "A: Expert GEMMs", "A")
    task(ax, e1 + gap, comm, e2 - e1 - 2 * gap, "A: Dispatch", "A")

    blue = COLORS["A"][1]
    # Label the record and wait that A's two calls queue on the compute stream.
    for x, action in [
        (e1, "dispatch_a records E1"),
        (e2, "dispatch_b queues a wait for E2"),
    ]:
        label(ax, x, 16, action, blue)
        ax.plot([x, x], [30, compute - 6], color=blue, lw=1)

    # Each dot records an event. The arrow points to the other stream's wait.
    for x, source, target in [(e1, compute, comm), (e2, comm, compute)]:
        ax.plot(x, source, "o", color=blue, ms=8)
        arrow(ax, (x, source), (x, target), blue)
    middle = (compute + comm) / 2
    label(ax, e1 - 12, middle, "E1: Inputs ready", blue, 17, "right")
    label(ax, e2 + 12, middle, "E2: Dispatch done", blue, 17, "left")
    time_axis(ax, left, 200)
    save(ax, "dispatch-events")


def decode():
    ax = canvas(189)
    label(ax, 72, 19, "Stage", GRAY, align="right")
    label(ax, 72, 68, "GPU", align="right")
    label(ax, 72, 131, "NIC", align="right")
    # A2, B0, A3, B1 and A4 are consecutive calls to the stage executors.
    stages = [
        ("A₂", [("Send", 68), ("Shared\nexpert", 89)]),
        ("B₀", [("Prepare\nattention", 94)]),
        ("A₃", [("Receive", 82), ("Routed\nexperts", 88), ("Send", 66)]),
        ("B₁", [("Attention\n+ routing", 102)]),
        ("A₄", [("Receive", 82)]),
    ]
    x = 89
    for stage, tasks in stages:
        start = x
        for op, width in tasks:
            task(ax, x, 68, width, op, stage[0], h=51)
            x += width
        color = COLORS[stage[0]][1]
        label(ax, (start + x) / 2, 16, stage, color, 20)
        ax.plot([start + 2, x - 2], [32, 32], color=color, lw=1.2)
    task(ax, 157, 131, 183, "A: Dispatch", "A", h=38)
    task(ax, 576, 131, 102, "A: Combine", "A", h=38)
    time_axis(ax, 89, 172)
    save(ax, "decode")


if __name__ == "__main__":
    prefill()
    launch()
    dispatch_events()
    decode()
