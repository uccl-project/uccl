"""Render the chapter's diagrams and measured curves as high-resolution PNGs.

The host libibverbs bandwidth baseline reuses 02-bandwidth.csv at the same
message sizes. Those perftest averages have one outstanding write; the three
GPU-initiated curves show medians and ranges from 03-network.csv.
"""

from pathlib import Path
import csv
import statistics
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

root = Path(__file__).resolve().parent
images = root.parent / "images"
images.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 15,
        "axes.labelsize": 16,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.dpi": 320,
    }
)
blue = "#2862a9"
fig, ax = plt.subplots(figsize=(11, 4.3))
ax.set(xlim=(0, 11), ylim=(0, 4.3))
ax.axis("off")


def box(x, y, w, h, text):
    ax.add_patch(
        Rectangle((x, y), w, h, facecolor="#f8f9fa", edgecolor="#647080", lw=1)
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=17)


def arrow(a, b, color="#596579", style="-"):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="->",
            mutation_scale=13,
            color=color,
            lw=1.5,
            linestyle=style,
        )
    )


ax.text(0.2, 4.03, "Control path", fontsize=18)
box(0.2, 2.48, 1.65, 1.04, "GPU\nwarps")
box(6.0, 2.48, 1.65, 1.04, "CPU\nproxies")
box(8.65, 2.48, 1.65, 1.04, "RDMA\nNIC")
for y in (2.65, 3.12):
    for j in range(5):
        ax.add_patch(
            Rectangle(
                (2.55 + j * 0.48, y),
                0.43,
                0.28,
                facecolor="#e8eef6" if j < 3 else "white",
                edgecolor="#7f8b9d",
                lw=0.9,
            )
        )
    arrow((1.9, y + 0.14), (2.49, y + 0.14))
    arrow((5.03, y + 0.14), (5.95, y + 0.14))
ax.text(3.7, 3.62, "16-byte commands", ha="center", fontsize=16)
ax.text(3.7, 2.2, "FIFO channels", ha="center", fontsize=16)
arrow((7.7, 3.0), (8.6, 3.0))
ax.text(8.16, 3.25, "Post", ha="center", fontsize=15)
ax.plot([6.3, 6.3, 0.95], [2.44, 1.94, 1.94], color="#596579", lw=1.5, linestyle="--")
arrow((0.95, 1.94), (0.95, 2.44), style="--")
ax.text(3.7, 1.65, "Credits · cached on GPU", ha="center", fontsize=15, color="#596579")
ax.text(0.2, 1.27, "Data path", fontsize=18, color=blue)
box(0.2, 0.2, 1.65, 0.65, "GPU buffer")
box(4.3, 0.2, 1.65, 0.65, "Local NIC")
box(6.6, 0.2, 1.65, 0.65, "Peer NIC")
box(8.9, 0.2, 1.85, 0.65, "Peer GPU")
arrow((1.9, 0.52), (4.25, 0.52), blue)
arrow((6.0, 0.52), (6.55, 0.52), blue)
arrow((8.3, 0.52), (8.85, 0.52), blue)
ax.text(3.05, 0.75, "GPUDirect RDMA", ha="center", fontsize=15, color=blue)
fig.subplots_adjust(left=0.015, right=0.99, top=0.99, bottom=0.015)
fig.savefig(images / "03-proxy.png", facecolor="white")
plt.close(fig)

with (root / "03-fifo.csv").open() as source:
    fifo_rows = list(csv.DictReader(source))
fifo_styles = {
    "nccl": ("NCCL GIN proxy", "#626970"),
    "kiwi": ("KIWI proxy", "#b18a65"),
    "msccl": ("UCCL-EP proxy", blue),
}
fig, ax = plt.subplots(figsize=(10, 4.6))
threads = [1, 2, 4]
bar_width = 0.22
for index, (kind, (label, color)) in enumerate(fifo_styles.items()):
    group = {}
    for row in fifo_rows:
        if row["queue"] == kind:
            group.setdefault(int(row["cpu_threads"]), []).append(float(row["mops"]))
    xs = [position + (index - 1) * bar_width for position in range(3)]
    ys = [statistics.median(group[n]) for n in threads]
    errors = [
        [median - min(group[n]) for n, median in zip(threads, ys)],
        [max(group[n]) - median for n, median in zip(threads, ys)],
    ]
    ax.bar(
        xs,
        ys,
        width=bar_width * 0.85,
        label=label,
        color=color,
        yerr=errors,
        error_kw={"ecolor": "#30363c", "elinewidth": 1, "capsize": 3},
    )
ax.set_xticks(range(3), [str(n) for n in threads])
ax.set_xlabel("CPU proxy threads")
ax.set_ylabel("FIFO throughput (Mops/s)")
ax.set_ylim(bottom=0)
ax.set_axisbelow(True)
ax.grid(axis="y", color="#e6e9ee", lw=0.7)
ax.legend(loc="upper left", fontsize=15)
fig.tight_layout(pad=1)
fig.savefig(images / "03-fifo.png", facecolor="white")
plt.close(fig)

path = root / "03-network.csv"
if not path.exists():
    raise SystemExit(
        "03-proxy.png generated; 03-network.csv is required for measured plots"
    )
rows = list(csv.DictReader(path.open()))
with (root / "02-bandwidth.csv").open() as source:
    host_rows = list(csv.DictReader(source))
bandwidth_sizes = {int(row["bytes"]) for row in rows if row["one_outstanding"] == "1"}
host_bandwidth = {
    int(row["bytes_per_write"]): [float(row["average_gbit_s"])]
    for row in host_rows
    if row["outstanding_writes"] == "1"
    and int(row["inflight_bytes"]) == int(row["bytes_per_write"])
    and int(row["bytes_per_write"]) in bandwidth_sizes
}
if host_bandwidth.keys() != bandwidth_sizes:
    raise ValueError(
        "Host bandwidth measurements must cover every plotted message size"
    )
styles = {
    "host": ("Host libibverbs", "#3b7b68", "D"),
    "direct": ("GPUNetIO IBGDA · GPU", "#343a40", "o"),
    "direct_cta": ("GPUNetIO IBGDA · CTA", "#343a40", "D"),
    "direct_warp": ("GPUNetIO IBGDA · warp", "#343a40", "v"),
    "kiwi": ("KIWI proxy IBGDA", "#9a6636", "^"),
    "msccl": ("UCCL-EP proxy IBGDA", blue, "s"),
}
for one, filename in [("1", "03-bandwidth.png"), ("0", "03-message-rate.png")]:
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for kind, (label, color, marker) in styles.items():
        if one == "1" and kind == "direct":
            label = "GPUNetIO IBGDA"
        if kind == "host":
            if one != "1":
                continue
            group = host_bandwidth
        else:
            group = {}
            for r in rows:
                if r["backend"] == kind and r["one_outstanding"] == one:
                    x = int(r["bytes"] if one == "1" else r["gpu_warps"])
                    group.setdefault(x, []).append(
                        float(r["gbps"] if one == "1" else r["mops"])
                    )
        xs = sorted(group)
        if not xs:
            continue
        ys = [statistics.median(group[x]) for x in xs]
        lo = [min(group[x]) for x in xs]
        hi = [max(group[x]) for x in xs]
        ax.plot(
            xs,
            ys,
            label=label,
            color=color,
            marker=marker,
            ms=7,
            lw=1.7,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.3,
        )
        ax.fill_between(xs, lo, hi, color=color, alpha=0.08, lw=0)
    ax.set_xscale("log", base=2)
    ax.grid(axis="y", color="#e6e9ee", lw=0.7)
    if one == "1":
        ticks = [8, 64, 1024, 16384, 262144, 4194304, 16777216]
        ax.set_xticks(
            ticks, ["8 B", "64 B", "1 KiB", "16 KiB", "256 KiB", "4 MiB", "16 MiB"]
        )
        ax.set_xlabel("Message size · one outstanding write")
        ax.set_ylabel("Bandwidth (Gb/s)")
        ax.axhline(400, color="#aab0ba", linestyle="--", lw=1)
        ax.set_ylim(bottom=0)
    else:
        ticks = [1, 2, 4, 8, 16, 32, 64, 128, 256]
        ax.set_xticks(ticks, [str(x) for x in ticks])
        ax.set_xlabel("GPU warps · one posting lane per warp")
        ax.set_ylabel("8-byte writes (million/s)")
        ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", fontsize=15)
    fig.tight_layout(pad=1)
    fig.savefig(images / filename, facecolor="white")
    plt.close(fig)
