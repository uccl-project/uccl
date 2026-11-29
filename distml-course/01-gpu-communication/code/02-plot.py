"""Regenerate the Chapter 2 bandwidth PNG with Matplotlib.

02-bandwidth.csv supplies the plotted points. Write latency and posting rates
are presented as tables in the chapter, using 02-latency.csv and 02-posting.csv.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
IMAGES = ROOT.parent / "images"


def main():
    with (ROOT / "02-bandwidth.csv").open() as source:
        rows = list(csv.DictReader(source))
    rows.sort(key=lambda row: int(row["inflight_bytes"]))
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
    ax.plot(
        [int(row["inflight_bytes"]) for row in rows],
        [float(row["average_gbit_s"]) for row in rows],
        color="#235e84",
        marker="o",
        markersize=8,
        linewidth=1.7,
        markerfacecolor="white",
        markeredgewidth=1.3,
    )
    ax.axhline(400, color="#aab0ba", linestyle="--", lw=1, label="400 Gb/s link")
    ax.set_xscale("log", base=2)
    ax.set_xticks(
        [8, 1024, 65536, 4 << 20, 1 << 30],
        ["8 B", "1 KiB", "64 KiB", "4 MiB", "1 GiB"],
    )
    ax.set_xlabel("Inflight bytes · one outstanding write")
    ax.set_ylabel("Bandwidth (Gb/s)")
    ax.set_ylim(0, 450)
    ax.grid(axis="y", color="#e6e9ee", lw=0.7)
    ax.text(
        0.02,
        410,
        "400 Gb/s link",
        transform=ax.get_yaxis_transform(),
        va="bottom",
        fontsize=14,
        color="#697580",
    )
    fig.tight_layout(pad=1)
    IMAGES.mkdir(exist_ok=True)
    fig.savefig(IMAGES / "02-bandwidth.png", dpi=320, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
