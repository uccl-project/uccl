#!/usr/bin/env python3
"""Render chapter 4's topology diagrams as high-resolution PNGs.

Run with Python and matplotlib installed:
    python 04-plot.py

To also download OpenAI's original figure, install PyMuPDF and run:
    python 04-plot.py --fetch-originals

Sources for the simplified schematics:
https://arxiv.org/pdf/2505.09343 (Figure 2, Hopper node layout)
https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory/latest/components.html
https://docs.nvidia.com/enterprise-reference-architectures/rtx-pro-ai-factory/latest/components.html
https://docs.nvidia.com/enterprise-reference-architectures/nvl72-ai-factory/latest/components.html
https://docs.nvidia.com/enterprise-reference-architectures/nvl72-ai-factory/latest/networking-physical-topologies.html
https://developer.nvidia.com/blog/doubling-all2all-performance-with-nvidia-collective-communication-library-2-12/

These diagrams show communication paths, not board placement or every cable.
Storage and management connections are omitted from server diagrams.
"""

import argparse
from pathlib import Path
from urllib.request import urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parent.parent / "images"
INK = "#292d32"
GRAY = "#e8e9eb"
GREEN = "#91bd51"
PALE_GREEN = "#e9f1dd"
ORANGE = "#e8b26a"
PCIE5 = "#aa7137"
PCIE6 = "#3478ae"
C2C = "#8968a6"
LINK = "#84909a"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 18})


def canvas(height):
    fig, ax = plt.subplots(figsize=(12.8, height * 0.8))
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.025, top=0.975)
    ax.set(xlim=(0, 16), ylim=(0, height))
    ax.set_axis_off()
    return fig, ax


def text(ax, x, y, label, size=18, color=INK, **kwargs):
    kwargs.setdefault("ha", "center")
    return ax.text(
        x, y, label, va="center", fontsize=size, color=color, zorder=5, **kwargs
    )


def box(ax, x, y, width, height, label, fill=GRAY, size=18):
    ax.add_patch(
        Rectangle(
            (x - width / 2, y - height / 2),
            width,
            height,
            facecolor=fill,
            edgecolor=INK,
            linewidth=1,
            zorder=3,
        )
    )
    text(ax, x, y, label, size=size)


def line(ax, points, color=LINK, width=1.7, style="-", zorder=1):
    x, y = zip(*points)
    ax.plot(x, y, color=color, lw=width, ls=style, zorder=zorder)


def save(fig, name):
    path = OUT / f"04-{name}.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    print(path.name)


def hopper():
    """Simplify the layered CPU/PCIe/GPU/NVSwitch layout in DeepSeek Fig. 2."""
    fig, ax = canvas(8.3)
    xs = [1.2, 3.1, 5.0, 6.9, 9.1, 11.0, 12.9, 14.8]
    for cpu, cx in enumerate([4.05, 11.95]):
        box(ax, cx, 7.6, 2.8, 0.75, f"CPU {cpu}", fill="#d7e8ec")
        for i, x in enumerate(xs[cpu * 4 : cpu * 4 + 4]):
            root = cx + (i - 1.5) * 0.6
            level = 6.85 + 0.16 * (i % 2)
            line(ax, [(root, 7.225), (root, level), (x, level), (x, 6.3)], PCIE5)
    line(ax, [(5.45, 7.6), (10.55, 7.6)], LINK, style="--")
    for i, x in enumerate(xs):
        box(ax, x, 5.9, 1.6, 0.8, "PCIe\nswitch", fill="#e0ebdc", size=17)
        line(ax, [(x - 0.5, 5.5), (x - 0.5, 3.5)], PCIE5)
        line(ax, [(x + 0.35, 5.5), (x + 0.35, 4.95)], PCIE5)
        box(ax, x + 0.35, 4.5, 1.0, 0.9, "CX7\nNIC", fill="#edc49c", size=16)
        box(ax, x, 3.05, 1.6, 0.9, f"Hopper\nGPU {i}", fill="#dcd3e8", size=17)
    # Each line represents a bundle of NVLinks, not a single physical link.
    switches = [2.0, 6.0, 10.0, 14.0]
    for i, x in enumerate(xs):
        for j, sx in enumerate(switches):
            line(
                ax,
                [(x + (j - 1.5) * 0.15, 2.6), (sx + (i - 3.5) * 0.15, 1.2)],
                "#a5aeb4",
                width=0.85,
            )
    for i, x in enumerate(switches):
        box(ax, x, 0.85, 3.0, 0.7, f"NVSwitch {i}", fill="#dbe8c5", size=18)
    text(
        ax,
        8,
        6.6,
        "PCIe 5 ×16",
        size=16,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
    )
    text(
        ax,
        8,
        1.9,
        "NVLink",
        size=17,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 3},
    )
    save(fig, "h100-server")


def b300():
    fig, ax = canvas(7.0)
    xs = [1.2, 3.1, 5.0, 6.9, 9.1, 11.0, 12.9, 14.8]
    for cpu, cx in enumerate([4.05, 11.95]):
        box(ax, cx, 6.25, 6.5, 0.65, f"CPU {cpu}")
        for x in xs[cpu * 4 : cpu * 4 + 4]:
            line(ax, [(x, 5.925), (x, 4.65)], PCIE5)
        text(
            ax,
            cx,
            5.3,
            "PCIe 5 ×16 / NIC",
            size=17,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 3},
        )
    for i, x in enumerate(xs):
        box(ax, x, 4.25, 1.45, 0.8, "CX8", ORANGE, size=17)
        line(ax, [(x, 3.85), (x, 2.9)], PCIE6, width=2.2)
        box(ax, x, 2.5, 1.45, 0.8, f"GPU {i}", GREEN, size=17)
        for dx, sy in [(-0.18, 1.45), (0.18, 0.65)]:
            line(ax, [(x + dx, 2.1), (x + dx, sy + 0.25)], GREEN)
    text(
        ax,
        8,
        3.4,
        "PCIe 6 ×16",
        size=17,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
    )
    box(ax, 8, 1.45, 15, 0.5, "NVSwitch 0  ·  9 NVLinks / GPU", PALE_GREEN, 17)
    box(ax, 8, 0.65, 15, 0.5, "NVSwitch 1  ·  9 NVLinks / GPU", PALE_GREEN, 17)
    save(fig, "b300-server")


def rtx():
    fig, ax = canvas(6.4)
    centers = [2.0, 6.0, 10.0, 14.0]
    for cpu, cx in enumerate([4, 12]):
        box(ax, cx, 5.7, 4.5, 0.65, f"CPU {cpu}")
        for x in centers[cpu * 2 : cpu * 2 + 2]:
            line(ax, [(x, 5.375), (x, 4.55)], PCIE5)
    for group, x in enumerate(centers):
        box(ax, x, 4.15, 3.2, 0.8, "PCIe switch", size=17)
        for i, dx in enumerate([-0.9, 0.9]):
            gx = x + dx
            line(ax, [(gx, 3.75), (gx, 2.75)], PCIE5, width=2.2)
            box(ax, gx, 2.35, 1.45, 0.8, f"GPU {2 * group + i}", GREEN, 17)
        line(ax, [(x, 3.75), (x, 1.2)], PCIE5, width=2.2)
        box(ax, x, 0.85, 2.65, 0.7, f"NIC {group} · 400G", ORANGE, 16)
    text(ax, 8, 6.3, "8 × RTX PRO 6000 Blackwell Server Edition", size=19)
    text(
        ax,
        8,
        1.55,
        "PCIe 5 ×16 paths",
        size=17,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
    )
    save(fig, "rtx-server")


def gb300():
    fig, ax = canvas(6.6)
    for cpu, cx in enumerate([4.0, 12.0]):
        box(ax, cx, 4.95, 1.9, 0.9, f"Grace {cpu}")
        for i, dx in enumerate([-2.7, 2.7]):
            x = cx + dx
            box(ax, x, 4.95, 1.9, 0.9, f"GPU {2 * cpu + i}", GREEN)
            inner = x + (0.95 if dx < 0 else -0.95)
            edge = cx + (-0.95 if dx < 0 else 0.95)
            line(ax, [(inner, 4.95), (edge, 4.95)], C2C, width=2.8)
            text(ax, (inner + edge) / 2, 5.45, "C2C", size=16, color=C2C)
            line(ax, [(x, 4.5), (x, 2.4)], PCIE6, width=2.3)
            line(
                ax,
                [
                    (cx + dx / 8, 4.5),
                    (cx + dx / 8, 3.05),
                    (x + (0.9 if dx < 0 else -0.9), 3.05),
                    (x + (0.9 if dx < 0 else -0.9), 2.4),
                ],
                PCIE5,
            )
            box(ax, x, 2.0, 2.1, 0.8, "CX8", ORANGE)
            line(ax, [(x, 1.6), (x, 1.0)], LINK)
            text(ax, x, 0.65, "800 Gb/s", size=17)
    line(ax, [(4, 5.4), (4, 6.0), (12, 6.0), (12, 5.4)], LINK)
    text(
        ax,
        8,
        6.0,
        "CLinks",
        size=18,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 5},
    )
    text(ax, 4, 3.65, "PCIe 5 ×16", size=16, color=PCIE5)
    text(ax, 12, 3.65, "PCIe 5 ×16", size=16, color=PCIE5)
    text(ax, 8, 3.65, "PCIe 6\n×16", size=16, color=PCIE6)
    save(fig, "gb300-tray")


def nvl72():
    fig, ax = canvas(7.5)
    text(ax, 2.25, 7.05, "Compute / switch trays", size=18)
    for y, count, height, fill in [
        (5.6, 10, 1.8, PALE_GREEN),
        (3.6, 9, 1.45, GRAY),
        (1.65, 8, 1.5, PALE_GREEN),
    ]:
        label = f"{count} compute trays" if count != 9 else "9 switch trays"
        box(ax, 2.25, y, 3.9, height, label, fill, size=17)
        for row in range(1, count):
            yy = y - height / 2 + row * height / count
            line(ax, [(0.3, yy), (0.45, yy)], INK, width=0.8, zorder=4)
    text(ax, 2.25, 0.35, "18 × 4 = 72 GPUs", size=18)
    text(ax, 10.6, 7.05, "One NVSwitch hop between any GPU pair", size=18)
    gx = [6.1, 9.6, 14.5]
    sx = [6.1, 9.6, 14.5]
    for x in gx:
        for s in sx:
            line(ax, [(x, 2.35), (s, 5.3)], GREEN, width=1.6)
    for x, label in zip(gx, ["GPU 1", "GPU 2", "GPU 72"]):
        box(ax, x, 1.95, 2.1, 0.8, label, GREEN)
    for x, label in zip(sx, ["Switch 1", "Switch 2", "Switch 18"]):
        box(ax, x, 5.7, 2.5, 0.8, label, GRAY, size=17)
    text(ax, 12.1, 5.7, "…", size=25)
    text(ax, 12.1, 1.95, "…", size=25)
    text(
        ax,
        10.5,
        4.0,
        "18 NVLinks / GPU",
        size=19,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 6},
    )
    text(ax, 10.5, 0.65, "9 switch trays × 2 chips = 18 NVSwitches", size=18)
    save(fig, "nvl72-fabric")


def fat_tree():
    """A 1:1 fabric: two 400 Gb/s downlinks and uplinks per leaf."""
    fig, ax = canvas(6.4)
    spine = [4.2, 11.8]
    leaf = [1.8, 5.9, 10.1, 14.2]
    for i, x in enumerate(leaf):
        for j, s in enumerate(spine):
            line(
                ax,
                [(x + (j - 0.5) * 0.7, 3.15), (s + (i - 1.5) * 0.35, 4.75)],
                LINK,
                width=1.5,
            )
    # Four 400 Gb/s links cross this cut, separating four NICs on each side.
    line(ax, [(8, 0.65), (8, 5.6)], INK, width=1.2, style="--", zorder=2)
    for i, x in enumerate(spine):
        box(ax, x, 5.15, 2.4, 0.8, f"Spine {i}", size=18)
    for i, x in enumerate(leaf):
        box(ax, x, 2.75, 2.7, 0.8, f"Leaf {i}", size=18)
        for dx in [-0.65, 0.65]:
            line(ax, [(x + dx, 2.35), (x + dx, 1.4)], LINK)
            box(ax, x + dx, 1.1, 1.05, 0.6, "NIC", ORANGE, size=16)
    text(ax, 8, 6.05, "All links: 400 Gb/s per direction", size=17)
    text(ax, 8, 0.25, "Bisection: 1.6 Tb/s per direction", size=17)
    save(fig, "fat-tree")


def rails():
    fig, ax = canvas(7.4)
    rail_x = [2, 6, 10, 14]
    for s in [6, 10]:
        box(ax, s, 6.8, 2.7, 0.65, "Spine", size=18)
        for x in rail_x:
            line(ax, [(s, 6.475), (x, 5.65)], LINK)
    for i, x in enumerate(rail_x):
        box(ax, x, 5.3, 2.6, 0.7, f"Rail {i} leaf", size=17)
    for row, y in enumerate([3.55, 1.35]):
        ax.add_patch(
            Rectangle(
                (0.35, y - 0.8), 15.3, 1.6, fc="#fafafa", ec="#c9ced2", lw=1, zorder=0
            )
        )
        text(ax, 0.5, y - 0.55, f"Server {'AB'[row]}", size=16, ha="left")
        for i, x in enumerate(rail_x):
            # Parallel drops from each rail reach the same NIC index in both servers.
            if row == 0:
                path = [(x, 4.95), (x, y + 0.4)]
            else:
                path = [
                    (x + 1, 4.95),
                    (x + 1, 4.7),
                    (x + 1.65, 4.7),
                    (x + 1.65, y + 0.65),
                    (x, y + 0.65),
                    (x, y + 0.4),
                ]
            line(ax, path, LINK, style="-" if row == 0 else "--")
            box(ax, x, y + 0.05, 2.6, 0.7, f"GPU {i} / NIC {i}", GREEN, size=16)
        line(ax, [(2, y - 0.55), (14, y - 0.55)], GREEN, width=2.6)
        for x in rail_x:
            line(ax, [(x, y - 0.3), (x, y - 0.55)], GREEN, width=2)
        text(
            ax,
            8,
            y - 0.55,
            "NVLink",
            size=16,
            color="#537b27",
            bbox={"facecolor": "#fafafa", "edgecolor": "none", "pad": 3},
        )
    save(fig, "rail-optimized")


def fetch_originals():
    mrc = (
        "https://images.ctfassets.net/kftzwdyauwt9/hMXzAlcJ2ZoyVk4XhCqZc/"
        "f0f074764da3f50d60f8a9e030bf0c29/Diagram_1_-_desktop_-_light.svg?w=3840&q=90"
    )
    import fitz

    with urlopen(mrc, timeout=60) as response:
        svg = response.read()
    with fitz.open(stream=svg, filetype="svg") as document:
        page = document[0]
        scale = 3840 / page.rect.width
        # Move the heading into the chapter caption; keep the diagram intact.
        diagram = fitz.Rect(0, 50, page.rect.width, page.rect.height)
        page.get_pixmap(
            matrix=fitz.Matrix(scale, scale), clip=diagram, alpha=False
        ).save(
            OUT / "04-mrc-multiplane.png"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-originals", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in [hopper, b300, rtx, gb300, nvl72, fat_tree, rails]:
        draw()
    if args.fetch_originals:
        fetch_originals()


if __name__ == "__main__":
    main()
