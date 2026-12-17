"""Draw the NCCL architecture, ring routes, Simple FIFO, and NET/IB transfer."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parents[1] / "images"
INK = "#24272b"
BLUE = "#245e90"
GRAY = "#687683"
PALE = "#e6f0f8"
WIDTH = 768


def canvas(height):
    fig = plt.figure(figsize=(WIDTH / 60, height / 60))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
    ax.axis("off")
    return ax


def save(ax, name):
    OUT.mkdir(exist_ok=True)
    ax.figure.savefig(OUT / f"08-{name}.png", dpi=300, facecolor="white")
    plt.close(ax.figure)


def label(ax, x, y, text, color=INK, size=18, align="center", weight="normal"):
    ax.text(
        x, y, text, ha=align, va="center", fontsize=size, color=color, fontweight=weight
    )


def arrow(ax, start, end, color=INK):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=1.7,
            mutation_scale=15,
            shrinkA=1,
            shrinkB=1,
        ),
    )


def architecture():
    ax = canvas(385)

    def box(x, y, w, h, face="white", edge=INK):
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=face, ec=edge, lw=1.4))

    def control(start, end, both=False):
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(
                arrowstyle="<->" if both else "->",
                color=GRAY,
                lw=1.5,
                linestyle=(0, (4, 3)),
                mutation_scale=14,
            ),
        )

    # Show the kernel and proxy in detail on the two ends of the RDMA hop.
    for rank, gpu, nic, server in (("a", 174, 331, "A"), ("b", 594, 437, "B")):
        sign = 1 if rank == "a" else -1
        center = (gpu + nic) / 2
        mid = WIDTH / 2 - sign * WIDTH / 4
        ax.hlines(
            [20, 20], [mid - 182, mid + 47], [mid - 47, mid + 182], color=GRAY, lw=1
        )
        label(ax, mid, 20, f"Server {server}")
        box(center, 69, 244, 48)
        label(ax, center, 59, "ncclAllReduce")
        label(ax, center, 80, f"ncclComm_t  ·  rank {rank}", GRAY, size=16)
        control((gpu, 93), (gpu, 148))
        label(ax, gpu + sign * 34, 119, "Launch", GRAY, size=16)
        control((nic, 93), (nic, 188))
        label(ax, nic - sign * 47, 119, "Proxy work", GRAY, size=16)

        box(gpu, 239, 120, 182)
        label(ax, gpu, 167, f"GPU {rank}", weight="bold")
        label(ax, gpu, 204, "NCCL kernel")
        label(ax, gpu, 226, "a₂ + d₂" if rank == "a" else "b₂ + (a₂ + d₂)", BLUE)
        box(gpu, 298, 106, 42, PALE, BLUE)
        label(ax, gpu, 298, "Send buffer" if rank == "a" else "Recv buffer", BLUE)
        start, end = (241, 277) if rank == "a" else (277, 241)
        arrow(ax, (gpu, start), (gpu, end), BLUE)

        box(nic, 208, 88, 40)
        label(ax, nic, 208, "CPU proxy")
        left, right = sorted((gpu + sign * 60, nic - sign * 44))
        control((right, 201), (left, 201))
        control((left, 215), (right, 215))
        label(ax, (left + right) / 2, 187, "head", GRAY, size=16)
        label(ax, (left + right) / 2, 229, "tail", GRAY, size=16)
        control((nic, 228), (nic, 277), both=True)
        label(ax, nic - sign * 49, 252, "Post, poll", GRAY, size=16)
        box(nic, 298, 54, 42)
        label(ax, nic, 298, "NIC")
        label(ax, center + sign * 13, 282, "PCIe", BLUE, size=16)

    # ReduceScatter for shard 2 runs from d to a to b to c.
    for x, rank, value in ((33, "d", "d₂"), (735, "c", "s₂")):
        box(x, 208, 56, 58)
        label(ax, x, 197, f"GPU {rank}", size=16, weight="bold")
        label(ax, x, 219, value, BLUE)
    for start, end in ((61, 114), (654, 707)):
        arrow(ax, (start, 208), (end, 208), BLUE)
        label(ax, (start + end) / 2, 191, "NVLink", BLUE, size=15)
    arrow(ax, (227, 298), (304, 298), BLUE)
    arrow(ax, (358, 298), (410, 298), BLUE)
    label(ax, 384, 282, "RDMA", BLUE, size=16)
    arrow(ax, (464, 298), (541, 298), BLUE)

    arrow(ax, (260, 362), (305, 362), BLUE)
    label(ax, 313, 362, "Data", align="left")
    control((394, 362), (439, 362))
    label(ax, 447, 362, "Control", align="left")
    save(ax, "architecture")


def channels():
    ax = canvas(346)
    for channel in range(2):
        y = 41 + channel * 152
        label(ax, 66, y + 37, f"Channel {channel}")
        for column in range(8):
            rank = (column + channel) % 8
            x = 166 + column * 79
            for server, row in (("A", y), ("B", y + 74)):
                face = PALE if column in (0, 7) else "white"
                ax.add_patch(
                    Rectangle((x - 22, row - 16), 44, 32, fc=face, ec=INK, lw=1.4)
                )
                label(ax, x, row, f"{server}{rank}")
            if column < 7:
                arrow(ax, (x + 22, y), (x + 57, y))
                arrow(ax, (x + 57, y + 74), (x + 22, y + 74))
            else:
                arrow(ax, (x, y + 16), (x, y + 58), BLUE)
        arrow(ax, (166, y + 58), (166, y + 16), BLUE)
    arrow(ax, (256, 317), (296, 317))
    label(ax, 304, 317, "NVLink", align="left")
    arrow(ax, (414, 317), (454, 317), BLUE)
    label(ax, 462, 317, "RDMA", BLUE, align="left")
    save(ax, "channels")


def fifo():
    ax = canvas(323)
    left, step = 187, 70
    label(ax, 91, 18, "Slot (512 KiB)", GRAY)
    for i in range(8):
        label(ax, left + (i + 0.5) * step, 18, str(i), GRAY)
    states = ((0, 8, "Buffer full"), (2, 8, "Slice 0 sent"), (2, 10, "Slice 4 written"))
    for row, (head, tail, state) in enumerate(states):
        y = 91 + row * 96
        label(ax, 91, y - 11, state)
        label(ax, 91, y + 11, f"head {head}    tail {tail}", GRAY, size=16)

        # Bracket only the slices of each chunk still resident in the FIFO.
        for chunk in range(head // 4, (tail + 3) // 4):
            first = max(head, 4 * chunk)
            slots = min(tail, 4 * (chunk + 1)) - first
            x0 = left + (first % 8) * step + 3
            x1 = x0 + slots * step - 6
            color = BLUE if first >= 8 else INK
            ax.plot(
                [x0, x0, x1, x1], [y - 25, y - 32, y - 32, y - 25], color=color, lw=1.2
            )
            suffix = " (½)" if slots == 2 else " (2 MiB)" if row == 0 else ""
            label(ax, (x0 + x1) / 2, y - 47, f"Chunk {chunk}{suffix}", color)

        for slot in range(0, 8, 2):
            start = head + (slot - head) % 8
            busy = start < tail
            x = left + slot * step
            shade = PALE if start >= 8 else "white"
            ax.add_patch(Rectangle((x, y - 20), 2 * step, 40, fc=shade, ec=INK, lw=1.3))
            for edge in (-1, 1):
                ax.vlines(x + step, y + edge * 14, y + edge * 20, color=GRAY, lw=1)
            text = f"Slice {start // 2}" if busy else "Free"
            if row == 0:
                text += " (1 MiB)"
            label(ax, x + step, y, text, BLUE if slot == 0 and row else INK)
    save(ax, "fifo")


def transfer():
    ax = canvas(402)
    gpu_a, net_a, net_b, gpu_b = 53, 251, 517, 715
    for x, name in (
        (gpu_a, "GPU a"),
        (net_a, "Proxy a + NIC"),
        (net_b, "Proxy b + NIC"),
        (gpu_b, "GPU b"),
    ):
        label(ax, x, 20, name)
        ax.plot([x, x], [38, 391], color="#bac3cc", lw=1.3, zorder=0)

    def event(src, dst, y, text, color=INK):
        arrow(ax, (src, y), (dst, y), color)
        label(ax, (src + dst) / 2, y - 14, text, color)

    event(gpu_a, net_a, 80, "Send tail = 2")
    event(net_b, net_a, 80, "Clear to send")
    event(gpu_a, net_a, 134, "Read from HBM", BLUE)
    event(net_a, net_b, 172, "RDMA write", BLUE)
    event(net_b, gpu_b, 210, "PCIe write", BLUE)
    event(net_a, net_b, 249, "Write with immediate")
    event(net_a, gpu_a, 291, "Send head = 2")
    label(ax, net_b + 12, 283, "Flush if needed", GRAY, size=17, align="left")
    event(net_b, gpu_b, 331, "Receive tail = 2")
    event(gpu_b, net_b, 377, "Receive head = 2")
    save(ax, "transfer")


if __name__ == "__main__":
    architecture()
    channels()
    fifo()
    transfer()
