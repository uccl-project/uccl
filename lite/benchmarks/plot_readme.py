"""Render the README's performance charts from recorded results."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SERIES = {
    "so": ("UCCL Lite", "#0068b5", "none"),
    "tuned": ("NCCL (tuned)", "#9366b4", "8 3 2 3"),
    "default": ("NCCL (default)", "#cb7840", "7 5"),
}


def line(series, points):
    _, color, dash = SERIES[series]
    coords = " ".join(f"{x},{y:.2f}" for x, y in points)
    width = 4 if series == "so" else 3
    yield (f'<polyline points="{coords}" stroke="{color}" fill="none" '
           f'stroke-width="{width}" stroke-dasharray="{dash}"/>')
    for x, y in points:
        yield f'<g transform="translate({x} {y:.2f})" fill="{color}" stroke="white">'
        yield {
            "so": '<circle r="4.8"/>',
            "tuned": '<path d="M0 -6L6 4H-6Z"/>',
            "default": '<rect x="-4" y="-4" width="8" height="8"/>',
        }[series]
        yield '</g>'


def chart(rows):
    yield '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 720" width="1200" height="720">'
    yield '<rect width="1200" height="720" fill="white"/>'
    yield '<g font-family="Arial, sans-serif" font-size="17" fill="#253b53" text-anchor="middle">'
    for i, (key, (label, _, _)) in enumerate(SERIES.items()):
        x = 250 + 255 * i
        yield from line(key, [(x, 30), (x + 36, 30)])
        yield f'<text x="{x+48}" y="36" text-anchor="start" font-weight="bold">{label}</text>'
    for col, name in enumerate(("AllReduce", "AllGather", "ReduceScatter")):
        left = 55 + 400 * col
        data = {int(r["bytes"]): r for r in rows if r["operation"] == name.lower()}
        yield f'<text x="{left+160}" y="87" font-size="24" font-weight="bold">{name}</text>'
        for band, (title, unit, end, step) in enumerate((
            ("Latency (µs) ↓", "KiB", "1 MiB", 45),
            ("Bus bandwidth (GB/s) ↑", "MiB", "1 GiB", 15),
        )):
            top = 150 + 295 * band
            yield f'<text x="{left+160}" y="{top-22}" font-weight="bold">{title}</text>'
            for tick in range(5):
                y = top + 50 * tick
                yield f'<path d="M{left} {y}h320" stroke="#d8e2ec" />'
                yield f'<text x="{left-10}" y="{y+6}" text-anchor="end">{(4-tick)*step}</text>'
            for i in (0, 3, 6, 10):
                label = f"{2**i} {unit}" if i < 10 else end
                yield f'<text x="{left+32*i}" y="{top+228}">{label}</text>'
            for key in reversed(SERIES):
                field = key + ("_bus_gbps" if band else "_us")
                points = []
                for i in range(11):
                    value = float(data[2 ** (10 + 10 * band + i)][field])
                    if not 0 <= value <= step * 4:
                        raise ValueError(f"{name} {field} outside axis range")
                    points.append((left + 32 * i, top + 200 - value * 50 / step))
                yield from line(key, points)
    yield '<text x="600" y="709">Complete message size per rank</text></g></svg>'


def bf16_chart():
    report = (ROOT / "simplified-results-details.md").read_text()
    table = report.split("## BF16 workload latency", 1)[1].split("\n## ", 1)[0]
    rows = {}
    for row in table.splitlines():
        if row.startswith(("| Decode,", "| Prefill,", "| ZeRO-3")):
            name, native, lite, speedup = map(str.strip, row.strip("|").split("|"))
            rows[name] = float(native), float(lite), speedup

    yield '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 420" width="1200" height="420">'
    yield '<rect width="1200" height="420" fill="white"/>'
    yield '<g font-family="Arial, sans-serif" font-size="18" fill="#253b53" text-anchor="middle">'
    native, lite = SERIES["default"][1], SERIES["so"][1]
    for x, label, color in ((318, "Native NCCL", native), (515, "UCCL Lite", lite)):
        yield f'<rect x="{x}" y="19" width="22" height="15" fill="{color}"/>'
        yield f'<text x="{x+32}" y="33" text-anchor="start" font-weight="bold">{label}</text>'
    yield '<text x="795" y="33">Latency (ms) ↓</text>'
    panels = [
        ("Decode", 60, 520, 2.5, [(f"Decode, batch {n}", f"Batch {n}") for n in (1, 8, 32, 64)]),
        ("Prefill", 660, 280, 30, [(f"Prefill, {n} tokens", f"{n} tokens") for n in ("512", "2,048")]),
        ("Training", 1010, 170, 20, [("ZeRO-3 training step", "ZeRO-3 step")]),
    ]
    for title, left, width, step, cases in panels:
        yield f'<text x="{left+width/2}" y="88" font-size="24" font-weight="bold">{title}</text>'
        for tick in range(5):
            y = 364 - tick * 56
            yield f'<path d="M{left} {y}h{width}" stroke="#d8e2ec"/>'
            yield f'<text x="{left-10}" y="{y+6}" text-anchor="end">{tick*step:g}</text>'
        for i, (name, label) in enumerate(cases):
            x = left + (i + 0.5) * width / len(cases)
            baseline, measured, ratio = rows[name]
            yield f'<text x="{x}" y="395">{label}</text>'
            for offset, value, color in ((-39, baseline, native), (3, measured, lite)):
                height = value * 56 / step
                yield f'<rect x="{x+offset}" y="{364-height:.2f}" width="36" height="{height:.2f}" fill="{color}"/>'
            y = 350 - max(baseline, measured) * 56 / step
            yield f'<rect x="{x-34}" y="{y-18:.2f}" width="68" height="22" fill="white"/>'
            yield f'<text x="{x}" y="{y:.2f}" fill="{lite}" font-weight="bold" font-size="21">{ratio}</text>'
    yield '</g></svg>'


def serving_chart():
    report = (ROOT / "results.md").read_text()
    rows = []
    for row in report.splitlines():
        if row.startswith("| `bs="):
            fields = row.strip("|").replace("*", "").split("|")
            batch = fields[0].split("`")[1].split("=")[1]
            values = [v.strip().split()[0] for v in fields]
            rows.append((batch, values[7:9], values[4:6]))
    if [r[0] for r in rows] != ["1", "4", "16", "32", "64", "4"]:
        raise ValueError("Expected the six recorded GLM workloads")

    yield '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 570" width="1200" height="570">'
    yield '<rect width="1200" height="570" fill="white"/>'
    yield '<g font-family="Arial, sans-serif" font-size="18" fill="#253b53" text-anchor="middle">'
    colors = (SERIES["default"][1], SERIES["so"][1])
    for x, label, color in zip((437, 634), ("Native NCCL", "UCCL Lite"), colors):
        yield f'<rect x="{x}" y="19" width="22" height="15" fill="{color}"/>'
        yield f'<text x="{x+32}" y="33" text-anchor="start" font-weight="bold">{label}</text>'
    for col, title in enumerate(("Output throughput (tokens/s) ↑", "Time per output token (ms) ↓")):
        left = 145 + col * 550
        yield f'<text x="{left+210}" y="85" font-size="24" font-weight="bold">{title}</text>'
        for tick in range(5):
            x = left + tick * 100
            yield f'<path d="M{x} 108v413" stroke="#d8e2ec"/>'
            yield f'<text x="{x}" y="548">{tick*50}</text>'
        for i, row in enumerate(rows):
            y = 139 + 67 * i + (14 if i == 5 else 0)
            if col == 0:
                yield f'<text x="125" y="{y+6 if i < 5 else y-5}" text-anchor="end">Batch {row[0]}</text>'
                if i == 5:
                    yield '<text x="125" y="506" text-anchor="end">long context</text>'
                    yield '<path d="M20 448h1160" stroke="#d8e2ec" stroke-dasharray="6 5"/>'
            for offset, value, color in zip((-22, 3), row[col+1], colors):
                width = float(value) * 2
                yield f'<rect x="{left}" y="{y+offset}" width="{width}" height="19" fill="{color}"/>'
                yield f'<text x="{left+width+8}" y="{y+offset+16}" text-anchor="start">{value}</text>'
    yield '</g></svg>'


if __name__ == "__main__":
    with (ROOT / "data/pro6000_prepared_abi_20261130.csv").open() as source:
        svg = "\n".join(chart(list(csv.DictReader(source))))
    (ROOT.parent / "docs/assets/pro6000-collectives.svg").write_text(svg + "\n")
    (ROOT.parent / "docs/assets/pro6000-bf16.svg").write_text("\n".join(bf16_chart()) + "\n")
    (ROOT.parent / "docs/assets/pro6000-serving.svg").write_text("\n".join(serving_chart()) + "\n")
