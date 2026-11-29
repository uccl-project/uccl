"""Regenerate the Chapter 1 bandwidth PNG with Matplotlib.

01-bandwidth.csv stores the published medians recovered from the original vector
figure, not the individual timing samples. 01-sync.csv stores the chapter's
published RTT medians; that comparison is presented as a table.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
IMAGES = ROOT.parent / "images"


def main():
    with (ROOT / "01-bandwidth.csv").open() as source:
        rows = list(csv.DictReader(source))
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 15,
            "axes.labelsize": 16,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for method, label, color, marker in [
        ("register", "Register copy", "#204e77", "o"),
        ("TMA", "TMA copy", "#ac4636", "s"),
    ]:
        points = sorted(
            (int(row["sms"]), float(row["median_gb_per_s"]))
            for row in rows
            if row["method"] == method
        )
        xs, ys = zip(*points)
        ax.plot(
            xs,
            ys,
            label=label,
            color=color,
            marker=marker,
            markersize=8,
            linewidth=1.7,
            markerfacecolor="white",
            markeredgewidth=1.3,
        )
    dma = next(float(row["median_gb_per_s"]) for row in rows if row["method"] == "DMA")
    ax.axhline(dma, color="#996013", linestyle="--", lw=1.6)
    ax.axhline(900, color="#697580", linestyle=":", lw=1.3)
    for value, label, color in [
        (dma, f"Copy engine · {dma:.0f} GB/s · 0 SMs", "#996013"),
        (900, "NVLink 5 limit · 900 GB/s one way", "#697580"),
    ]:
        ax.annotate(
            label,
            xy=(0.02, value),
            xycoords=("axes fraction", "data"),
            xytext=(0, 5),
            textcoords="offset points",
            va="bottom",
            fontsize=14,
            color=color,
        )
    ax.set_xscale("log", base=2)
    ticks = [1, 2, 4, 8, 16, 32, 64, 152]
    ax.set_xticks(ticks, [str(x) for x in ticks])
    ax.set_xlabel("Copy-kernel SMs")
    ax.set_ylabel("Bandwidth (GB/s)")
    ax.set_ylim(0, 1000)
    ax.grid(axis="y", color="#e6e9ee", lw=0.7)
    ax.legend(loc="lower right", fontsize=14)
    fig.tight_layout(pad=1)
    IMAGES.mkdir(exist_ok=True)
    fig.savefig(IMAGES / "01-gb300-bandwidth.png", dpi=320, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
