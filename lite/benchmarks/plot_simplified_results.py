#!/usr/bin/env python3
"""Render a concise, offline report from William's pinned PR #6 measurements.

No GPU work is performed. Inputs, tables, figures, and provenance go under build/.
Requires matplotlib and numpy; the source revisions must exist in local Git.
"""

import argparse
import base64
import csv
import hashlib
import html
import io
import json
import math
from pathlib import Path
import re
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REVISION = "855a00973ce8deec8525207c5182c1d749bc81ad"
PROTOCOL_REVISION = "de2f036b84cb8a2f98681154656eb24977dd875d"
GITHUB = "https://github.com/zhongjiechen/uccl-zhongjie-dev"
REPORT_URL = f"{GITHUB}/blob/{REVISION}/lite/benchmarks/results.md"
TEAL, GRAY, PURPLE = "#007F75", "#84909F", "#7C64AC"
INK, MUTED, GRID = "#182C39", "#5D6D79", "#E7ECEF"
OPS = ("allreduce", "allgather", "reducescatter")
TITLES = ("AllReduce", "AllGather", "ReduceScatter")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def geomean(values):
    return math.exp(sum(math.log(x) for x in values) / len(values))


def snapshot(output, revision, path, manifest):
    raw = subprocess.check_output(["git", "show", f"{revision}:lite/{path}"], cwd=ROOT)
    target = output / "inputs" / revision[:8] / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    manifest.append({"path": str(target.relative_to(output)), "revision": revision,
                     "sha256": hashlib.sha256(raw).hexdigest(),
                     "url": f"{GITHUB}/blob/{revision}/lite/{path}"})
    return raw.decode()


def table_rows(markdown, heading):
    section = markdown.split(heading, 1)[1].split("\n## ", 1)[0]
    rows = []
    for line in section.splitlines():
        if line.startswith("|"):
            cells = [re.sub(r"[*`]", "", c).strip() for c in line.strip("|").split("|")]
            if not all(re.fullmatch(r"[-: ]+", c) for c in cells):
                rows.append(cells)
    return rows[1:]


def number(text):
    return float(re.search(r"[0-9]+(?:\.[0-9]+)?", text).group())


def load_data(output):
    sources = []
    report = snapshot(output, REVISION, "benchmarks/results.md", sources)
    raw_csv = snapshot(output, REVISION,
                       "benchmarks/data/pro6000_prepared_abi_20261130.csv", sources)
    snapshot(output, PROTOCOL_REVISION,
             "benchmarks/data/pro6000_prepared_abi_20261130/README.md", sources)
    provenance = json.loads(snapshot(output, PROTOCOL_REVISION,
        "benchmarks/data/pro6000_prepared_abi_20261130/provenance.json", sources))
    # Git may normalize the CSV's CRLF. Verify either exact representation.
    expected = provenance["files"]["comparison.csv"]
    lf = raw_csv.replace("\r\n", "\n")
    require(any(hashlib.sha256(s.encode()).hexdigest() == expected
                for s in (raw_csv, lf, lf.replace("\n", "\r\n"))),
            "The PR #6 CSV does not match the five-round measurement provenance")
    collective = []
    for row in csv.DictReader(io.StringIO(raw_csv)):
        point = {k: v if k == "operation" else float(v) for k, v in row.items()}
        point["bytes"] = int(point["bytes"])
        for series in ("so", "default", "tuned"):
            lo, med, hi = (point[f"{series}{s}_us"] for s in ("_min", "", "_max"))
            require(0 < lo <= med <= hi, "Invalid round range")
            factor = 1.75 if point["operation"] == "allreduce" else .875
            require(math.isclose(point[f"{series}_bus_gbps"],
                    point["bytes"] * factor / med / 1000, rel_tol=1e-10),
                    "Bus bandwidth does not match recorded latency")
        for baseline in ("default", "tuned"):
            require(math.isclose(point[f"speedup_vs_{baseline}"],
                    point[f"{baseline}_us"] / point["so_us"], rel_tol=1e-10),
                    "CSV speedup does not match recorded latency")
        collective.append(point)
    for op in OPS:
        require(sorted(r["bytes"] for r in collective if r["operation"] == op)
                == [2 ** p for p in range(10, 31)], "Incomplete or duplicate size grid")

    serving = []
    for cells in table_rows(report, "## Real vLLM 0.34.0 Serving:"):
        if "geomean" in cells[0]:
            continue
        batch = int(re.search(r"bs=(\d+)", cells[0]).group(1))
        tokens_in, tokens_out = map(int, re.search(r"(\d+)\s*->\s*(\d+)", cells[0]).groups())
        row = dict(batch=batch, tokens_in=tokens_in, tokens_out=tokens_out)
        for metric, col in (("ttft_ms", 1), ("tpot_ms", 4), ("output_tokens_s", 7)):
            row["nccl_" + metric] = number(cells[col])
            row["uccl_" + metric] = number(cells[col + 1])
        serving.append(row)
    require(len(serving) == 6, "Expected all six GLM serving workloads")

    proxies = []
    labels = ["Decode · batch 1", "Decode · batch 8", "Decode · batch 32",
              "Decode · batch 64", "Prefill · 512 tokens", "Prefill · 2,048 tokens",
              "ZeRO-3 training step"]
    proxy_rows = table_rows(report, "## End-to-End PyTorch / vLLM Drop-In Replacement")
    require(len(proxy_rows) == len(labels), "Expected all seven model-workload cases")
    for label, cells in zip(labels, proxy_rows):
        for dtype, col in (("FP32", 1), ("BF16", 5)):
            proxies.append(dict(workload=label, source_workload=cells[0], dtype=dtype,
                nccl_ms=number(cells[col]), uccl_ms=number(cells[col + 2]),
                speedup=number(cells[col]) / number(cells[col + 2])))
    topology = [r for r in table_rows(report, "## Cross-Machine Summary")
                if "L4" in r[0] and "Drop-in" in r[3] and "FP32" in r[2]]
    require(len(topology) == 3, "Expected three FP32 L4 topology summaries")
    return dict(collective=collective, serving=serving, proxies=proxies,
                topology=topology, sources=sources)



def configure():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 14,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": INK,
        "axes.edgecolor": GRID, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.linewidth": .8,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "svg.fonttype": "none",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.hashsalt": "uccl-lite-readable-pr6-report",
    })


def bar_axis(height, left=.24, top=.80):
    # 8.5-inch charts keep 14-pt labels readable at GitHub's ~830-pixel width.
    fig = plt.figure(figsize=(8.5, height))
    ax = fig.add_axes([left, .16, .95 - left, top - .16])
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(pad=10)
    return fig, ax


def bar_labels(ax, bars, labels, color=INK):
    ax.bar_label(bars, labels=labels, padding=8, fontsize=14,
                 color=color, weight="bold")


def collective_summary(data):
    fig, ax = bar_axis(4.5, top=.80)
    y = np.arange(3)
    summary = []
    for baseline, color, offset, label in (
            ("default", TEAL, -.19, "vs default NCCL"),
            ("tuned", PURPLE, .19, "vs live tuned NCCL")):
        gains = [geomean([r[f"speedup_vs_{baseline}"] for r in data["collective"]
                          if r["operation"] == op]) for op in OPS]
        bars = ax.barh(y + offset, gains, height=.30, color=color, label=label)
        bar_labels(ax, bars, [f"{v:.2f}×" for v in gains])
        summary.extend(dict(operation=op, baseline=baseline, speedup=value,
                            aggregation="geometric mean of all 21 per-size ratios")
                       for op, value in zip(OPS, gains))
    ax.axvline(1, color=MUTED, lw=1.2, ls="--", zorder=1)
    ax.set_yticks(y, TITLES)
    ax.set_ylim(2.65, -.65)
    ax.set_xlim(0, 4)
    ax.set_xticks([0, 1, 2, 3, 4], ["0", "1×", "2×", "3×", "4×"])
    ax.set_xlabel("UCCL Lite speedup · higher is better", labelpad=13)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.55, .99), ncol=1, frameon=False, fontsize=13)
    return fig, summary


def serving_chart(data, metric="output_tokens_s"):
    rows = data["serving"]
    scale, label, xmax, ticks = {
        "output_tokens_s": (1, "Output tokens / second · higher is better", 245, [0, 50, 100, 150, 200]),
        "tpot_ms": (1, "Time per output token (ms) · lower is better", 265, [0, 50, 100, 150, 200]),
        "ttft_ms": (1000, "Time to first token (s) · lower is better", 27, [0, 5, 10, 15, 20]),
    }[metric]
    fig, ax = bar_axis(6.6, left=.23, top=.88)
    y = np.array([0, 1, 2, 3, 4, 5.35])
    for series, color, offset, name in (("nccl", GRAY, -.18, "Native NCCL"),
                                       ("uccl", TEAL, .18, "UCCL Lite")):
        values = [r[series + "_" + metric] / scale for r in rows]
        bars = ax.barh(y + offset, values, height=.29, color=color, label=name)
        labels = [f"{v:.2f}" if metric == "ttft_ms" else f"{v:.1f}" for v in values]
        bar_labels(ax, bars, labels, color=MUTED if series == "nccl" else TEAL)
    ax.set_yticks(y, [f"Batch {r['batch']}" if r["tokens_in"] == 1509
                     else "Batch 4\nlong context" for r in rows])
    ax.set_ylim(5.95, -.65)
    ax.set_xlim(0, xmax)
    ax.set_xticks(ticks)
    ax.set_xlabel(label, labelpad=13)
    ax.axhline(4.65, color=GRID, lw=1, ls="--")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.56, .99), ncol=2, frameon=False, fontsize=13)
    return fig


def workload_chart(data):
    rows = [r for r in data["proxies"] if r["dtype"] == "BF16"]
    fig, ax = bar_axis(5.7, left=.35, top=.91)
    y = np.array([0, 1, 2, 3, 4.5, 5.5, 7])
    bars = ax.barh(y, [r["speedup"] for r in rows], height=.48, color=TEAL)
    bar_labels(ax, bars, [f"{r['speedup']:.2f}×" for r in rows])
    ax.axvline(1, color=MUTED, ls="--", lw=1.2)
    ax.text(1, 1.035, "NCCL = 1×", transform=ax.get_xaxis_transform(),
            ha="center", color=MUTED, fontsize=13)
    ax.set_yticks(y, [r["workload"] for r in rows])
    ax.set_ylim(7.7, -.7)
    ax.set_xlim(0, 2)
    ax.set_xticks([0, .5, 1, 1.5, 2], ["0", "0.5×", "1×", "1.5×", "2×"])
    ax.set_xlabel("UCCL Lite speedup · higher is better", labelpad=13)
    for line in (3.75, 6.25):
        ax.axhline(line, color=GRID, lw=.8)
    return fig


def collective_detail(data, op):
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 9.5))
    fig.subplots_adjust(left=.15, right=.95, top=.84, bottom=.10, hspace=.65)
    fig.suptitle(TITLES[OPS.index(op)], fontsize=22, weight="bold", y=.985)
    rows = [r for r in data["collective"] if r["operation"] == op]
    for band, ax in enumerate(axes):
        selected = [r for r in rows if r["bytes"] <= 2**20] if band == 0 else [r for r in rows if r["bytes"] >= 2**20]
        x = np.array([r["bytes"] for r in selected])
        factor = 1.75 if op == "allreduce" else .875
        for series, color, style, name in (
                ("default", GRAY, "--", "NCCL default"),
                ("tuned", PURPLE, "-.", "NCCL live tuned"),
                ("so", TEAL, "-", "UCCL Lite")):
            med = np.array([r[series + "_us"] for r in selected])
            lo = np.array([r[series + "_min_us"] for r in selected])
            hi = np.array([r[series + "_max_us"] for r in selected])
            if band:
                med, lo, hi = x * factor / med / 1000, x * factor / hi / 1000, x * factor / lo / 1000
            ax.fill_between(x, lo, hi, color=color, alpha=.10, lw=0)
            ax.plot(x, med, color=color, ls=style, lw=2.5, label=name,
                    marker="o" if series == "so" else None, ms=4)
        ax.set_xscale("log", base=2)
        ax.set_xlim(x[0], x[-1])
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(pad=9, labelsize=13)
        if band == 0:
            ax.set_title("Latency · lower is better", loc="left", pad=15, fontsize=16)
            ax.set_ylabel("Microseconds", labelpad=10)
            ax.set_yscale("log", base=2)
            ax.set_ylim(5, 280)
            ax.yaxis.set_major_locator(FixedLocator([8, 16, 32, 64, 128, 256]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xticks([2**10, 2**14, 2**18, 2**20], ["1 KiB", "16 KiB", "256 KiB", "1 MiB"])
        else:
            ax.set_title("Bus bandwidth · higher is better", loc="left", pad=15, fontsize=16)
            ax.set_ylabel("GB/s", labelpad=10)
            ax.set_ylim(0, 60)
            ax.set_yticks([0, 20, 40, 60])
            ax.set_xticks([2**20, 2**24, 2**28, 2**30], ["1 MiB", "16 MiB", "256 MiB", "1 GiB"])
        ax.set_xlabel("Message size", labelpad=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend([handles[i] for i in [2, 0, 1]], [labels[i] for i in [2, 0, 1]],
               loc="upper center", bbox_to_anchor=(.53, .945), ncol=3,
               frameon=False, fontsize=12, columnspacing=1.1)
    return fig


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def export_document(output, filename, charts, text):
    sections = []
    for (name, _), (title, caption) in zip(charts, text):
        # Isolated SVG images avoid collisions between Matplotlib's internal IDs.
        encoded = base64.b64encode((output / f"{name}.svg").read_bytes()).decode()
        sections.append(f'<section><h2>{html.escape(title)}</h2><p>{html.escape(caption)}</p>'
            f'<img alt="{html.escape(title)}" src="data:image/svg+xml;base64,{encoded}">'
            f'<p class="downloads"><a href="{name}.png">PNG</a> · '
            f'<a href="{name}.svg">SVG</a> · <a href="{name}.pdf">PDF</a></p></section>')
    document = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>UCCL Lite performance</title><style>
*{{box-sizing:border-box}}body{{margin:0;color:{INK};background:white;font:16px/1.65 system-ui,sans-serif}}
main{{max-width:880px;margin:auto;padding:32px 24px}}h1{{font-size:32px;line-height:1.2}}
h2{{font-size:23px;margin-top:40px}}p{{max-width:75ch}}a{{color:{TEAL};text-underline-offset:3px}}
img{{display:block;width:100%;height:auto}}.downloads,footer{{font-size:14px;color:{MUTED}}}
section{{margin-bottom:40px}}nav{{display:flex;gap:20px;flex-wrap:wrap}}footer{{border-top:1px solid {GRID};padding-top:20px}}
@media(max-width:600px){{main{{padding:20px 12px}}h1{{font-size:28px}}}}
</style><main><h1>UCCL Lite performance</h1><p>Recorded PR #6 measurements on 8 × RTX PRO 6000. These experiments do not validate later source changes.</p>
<nav><a href="report.html">Overview</a><a href="details.html">Full curves</a><a href="report.md">Report and methods</a><a href="william-performance-report.pdf">Summary PDF</a></nav>
{''.join(sections)}<footer><a href="{REPORT_URL}">Pinned source report</a> · <a href="manifest.json">Provenance</a> ·
<a href="collective-data.csv">Collective data</a> · <a href="serving-data.csv">Serving data</a> · <a href="model-workload-data.csv">Workload data</a><br>
Rebuild with: make simplified-results. Methods and topology limits: <a href="simplified-results-details.md">measurement details</a>.</footer></main></html>'''
    (output / filename).write_text(document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/simplified-results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_data(args.output)
    configure()
    summary, summary_rows = collective_summary(data)
    main_charts = [("01-collectives", summary),
                   ("02-real-serving", serving_chart(data)),
                   ("03-bf16-workloads", workload_chart(data))]
    details = [(f"detail-{op}", collective_detail(data, op)) for op in OPS]
    details.extend([(f"detail-serving-{metric}", serving_chart(data, metric))
                    for metric in ("tpot_ms", "ttft_ms")])
    for name, charts in (("william-performance-report", main_charts),
                         ("measurement-details", details)):
        with PdfPages(args.output / f"{name}.pdf", metadata={
                "Title": "UCCL Lite performance", "Author": "UCCL Lite",
                "Subject": "PR #6, source 855a0097. Protocol: simplified-results-details.md"}) as pdf:
            for stem, fig in charts:
                for ext in ("svg", "pdf", "png"):
                    fig.savefig(args.output / f"{stem}.{ext}", dpi=180)
                pdf.savefig(fig)
                plt.close(fig)
    for name, key in (("collective", "collective"), ("serving", "serving"), ("model-workload", "proxies")):
        write_csv(args.output / f"{name}-data.csv", data[key])
    write_csv(args.output / "collective-summary.csv", summary_rows)
    stats = dict(
        collectives_vs_default=geomean([r["speedup_vs_default"] for r in data["collective"]]),
        collectives_vs_live_tuned=geomean([r["speedup_vs_tuned"] for r in data["collective"]]),
        serving_tpot_speedup=geomean([r["nccl_tpot_ms"] / r["uccl_tpot_ms"] for r in data["serving"]]),
        serving_ttft_speedup=geomean([r["nccl_ttft_ms"] / r["uccl_ttft_ms"] for r in data["serving"]]),
        serving_output_speedup=geomean([r["uccl_output_tokens_s"] / r["nccl_output_tokens_s"] for r in data["serving"]]))
    export_document(args.output, "report.html", main_charts, [
        ("Collectives: 3.03× vs default NCCL", "1.38× versus live tuned NCCL. Each bar includes all 21 message sizes for that operation, FP32. The detailed curves retain the 8 MiB AllReduce loss and 32 MiB ReduceScatter fallback."),
        ("Real serving: 1.21× output throughput", "GLM-5.3-NVFP4 on vLLM 0.34.0, tensor parallelism 8. All six workloads are shown. Latency speedups: 1.24× per output token and 1.16× to first token."),
        ("BF16 workloads: 1.24–1.65× speedup", "All seven Llama-70B-style serving and ZeRO-3 training workloads. These are model-shaped benchmarks, separate from the real GLM checkpoint evaluation.")])
    export_document(args.output, "details.html", details, [
        (title, "FP32, 8 × RTX PRO 6000, native NCCL 2.28.9. Lines are medians across five rounds; bands are min–max. Full protocol in the accompanying measurement details.")
        for title in TITLES] + [
        ("Time per output token", "All six GLM serving cases; BF16 collectives, native NCCL 2.30.7. Within-run repetitions are not specified in the source."),
        ("Time to first token", "The long-context case uses 6,009 input tokens and 64 output tokens; the other cases use 1,509 and 128.")])
    # Keep exported Markdown identical to the published prose, with local assets.
    mapping = dict(zip(["collectives", "real-serving", "bf16-workloads"],
                       [name for name, _ in main_charts]))
    mapping.update({op: f"detail-{op}" for op in OPS})
    mapping.update({"serving-tpot": "detail-serving-tpot_ms", "serving-ttft": "detail-serving-ttft_ms"})
    for source, target in (("simplified-results.md", "report.md"),
                           ("simplified-results-details.md", "simplified-results-details.md")):
        content = (ROOT / "benchmarks" / source).read_text()
        for suffix, stem in mapping.items():
            content = content.replace(f"../docs/assets/simplified-{suffix}.png", f"{stem}.png")
        content = content.replace("(simplified-results.md)", "(report.md)")
        content = content.replace("(data/pro6000_prepared_abi_20261130.csv)", "(collective-data.csv)")
        content = content.replace("(results.md)", f"({REPORT_URL})")
        (args.output / target).write_text(content)
    manifest = dict(source_revision=REVISION, protocol_revision=PROTOCOL_REVISION,
        sources=data["sources"], counts={"collectives": 63, "serving": 6, "model_workload_dtype_pairs": 14},
        metrics=stats, generated_from="Pinned Git objects; no GPU measurements",
        selection="Per-operation geometric means of all 21 sizes; all six serving cases; all seven BF16 model workloads. Full curves exported separately. No best-variant envelope.",
        validation="Source hash, complete unique size grid, positive ordered round ranges, speedup and bus-bandwidth identities",
        renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        matplotlib_version=matplotlib.__version__, numpy_version=np.__version__)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"report": str(args.output / "report.html"), **stats}, indent=2))


if __name__ == "__main__":
    main()
