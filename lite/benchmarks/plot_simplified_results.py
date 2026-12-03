#!/usr/bin/env python3
"""Render a concise, offline report from William's pinned PR #6 measurements.

No GPU work is performed. Inputs, tables, figures, and provenance go under build/.
Requires matplotlib and numpy; the source revisions must exist in local Git.
"""

import argparse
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
from matplotlib.lines import Line2D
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
        "font.family": "DejaVu Sans", "font.size": 10,
        "text.color": INK, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": GRID, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.linewidth": .7,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "svg.fonttype": "none",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.hashsalt": "uccl-lite-william-pr6-report",
    })


def sheet(number_, title, subtitle):
    fig = plt.figure(figsize=(14, 9))
    fig.text(.055, .958, "UCCL LITE  /  PERFORMANCE", fontsize=10, weight="bold", color=TEAL)
    fig.text(.945, .958, f"WILLIAM'S PR #6   ·   {number_:02d}", ha="right", fontsize=9, color=MUTED)
    fig.text(.055, .900, title, fontsize=25, weight="bold")
    fig.text(.055, .861, subtitle, fontsize=11, color=MUTED)
    return fig


def footer(fig, lines, page):
    fig.add_artist(Line2D([.055, .945], [.133, .133], transform=fig.transFigure, color=GRID))
    fig.text(.055, .111, "\n".join(lines), va="top", fontsize=8.5, color=MUTED, linespacing=1.5)
    fig.text(.055, .025, "Recorded PR measurements · no new GPU runs · source 855a0097",
             fontsize=8, color=MUTED, url=REPORT_URL)
    fig.text(.945, .025, f"{page} / 3", fontsize=8, color=MUTED, ha="right")


def legend(fig, tuned=False, y=.785):
    handles = [Line2D([], [], color=TEAL, lw=2.8, label="UCCL Lite"),
               Line2D([], [], color=GRAY, lw=2, ls="--", label="NCCL (default)")]
    if tuned:
        handles.append(Line2D([], [], color=PURPLE, lw=2, ls="-.", label="NCCL (live tuned)"))
    else:
        handles[1].set_label("Native NCCL")
        for handle in handles:
            handle.set_linestyle("none")
            handle.set_marker("o")
            handle.set_markersize(6)
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.05, y),
               ncol=len(handles), frameon=False, handlelength=2.8, columnspacing=2.8)


def collective_figure(data):
    points = data["collective"]
    default_gain = geomean([r["speedup_vs_default"] for r in points])
    tuned_gain = geomean([r["speedup_vs_tuned"] for r in points])
    fig = sheet(1, "Collective performance across message sizes",
                "8 × RTX PRO 6000 · PCIe Gen5 · full peer access · FP32 · drop-in library")
    legend(fig, tuned=True, y=.802)
    fig.text(.945, .802, f"{default_gain:.2f}× vs default   /   {tuned_gain:.2f}× vs live tuned",
             ha="right", fontsize=12, weight="bold", color=TEAL)
    fig.text(.945, .776, "Geometric mean over all 63 operation / size pairs", ha="right",
             fontsize=8.5, color=MUTED)
    grid = fig.add_gridspec(2, 3, left=.08, right=.95, top=.710, bottom=.222,
                           hspace=.55, wspace=.23)
    for col, (op, title) in enumerate(zip(OPS, TITLES)):
        rows = [r for r in points if r["operation"] == op]
        for band in range(2):
            ax = fig.add_subplot(grid[band, col])
            selected = [r for r in rows if r["bytes"] <= 2**20] if band == 0 else [r for r in rows if r["bytes"] >= 2**20]
            x = np.array([r["bytes"] for r in selected])
            factor = 1.75 if op == "allreduce" else .875
            for series, color, style in (("default", GRAY, "--"), ("tuned", PURPLE, "-."), ("so", TEAL, "-")):
                med = np.array([r[series + "_us"] for r in selected])
                lo = np.array([r[series + "_min_us"] for r in selected])
                hi = np.array([r[series + "_max_us"] for r in selected])
                if band:
                    med, lo, hi = x * factor / med / 1000, x * factor / hi / 1000, x * factor / lo / 1000
                ax.fill_between(x, lo, hi, color=color, alpha=.10, lw=0)
                ax.plot(x, med, color=color, ls=style, lw=2.1 if series == "so" else 1.6,
                        marker="o" if series == "so" else None, ms=3, zorder=5 if series == "so" else 3)
            ax.set_xscale("log", base=2)
            ax.set_xlim(x[0], x[-1])
            ax.grid(axis="y", color=GRID, lw=.7)
            ax.set_axisbelow(True)
            if band == 0:
                ax.set_title(title, fontsize=13, loc="left", pad=15)
                ax.set_yscale("log", base=2)
                ax.set_ylim(5, 270)
                ax.yaxis.set_major_locator(FixedLocator([8, 16, 32, 64, 128, 256]))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
                ax.yaxis.set_minor_locator(NullLocator())
                ax.set_xticks([2**10, 2**14, 2**18, 2**20], ["1 KiB", "16 KiB", "256 KiB", "1 MiB"])
                if col == 0:
                    ax.set_ylabel("Latency (µs) · lower is better", labelpad=10, fontsize=9)
            else:
                ax.set_ylim(0, 60)
                ax.set_yticks([0, 20, 40, 60])
                ax.set_xticks([2**20, 2**24, 2**28, 2**30], ["1 MiB", "16 MiB", "256 MiB", "1 GiB"])
                if col == 0:
                    ax.set_ylabel("Bus GB/s · higher is better", labelpad=10, fontsize=9)
            ax.tick_params(labelsize=9, pad=7)
    fig.text(.08, .167, "63/63 wins vs default; 62/63 vs live tuned. The 8 MiB AllReduce loss and 32 MiB ReduceScatter fallback remain in the plots.",
             fontsize=9, color=MUTED)
    footer(fig, [
        "NCCL 2.28.9 · 5 rounds · 10 warmups + 20 queued calls per point · maximum-rank host batch time / 20 · 4 CPU cores/rank.",
        "Lines: medians across rounds. Bands: min–max, not confidence intervals. Preparation excluded; dispatch and observed fallback included.",
        "Size = full AR tensor / AG output / RS input per rank. Tuned variants were frozen before validation; no best-of-validation curve."], 1)
    return fig


def serving_figure(data):
    rows = data["serving"]
    fig = sheet(2, "Real serving: faster token generation",
        "GLM-5.3-NVFP4 · 743B MoE · vLLM 0.34.0 · tensor parallelism 8 · 8 × RTX PRO 6000")
    legend(fig, y=.807)
    labels = [f"Batch {r['batch']}" if r["tokens_in"] == 1509 else "Batch 4\nlong context" for r in rows]
    panels = [("tpot_ms", "Time per output token", "Milliseconds · lower is better", 1, 260),
              ("ttft_ms", "Time to first token", "Seconds · lower is better", 1000, 26),
              ("output_tokens_s", "Output throughput", "Tokens/s · higher is better", 1, 240)]
    grid = fig.add_gridspec(1, 3, left=.12, right=.95, top=.630, bottom=.255, wspace=.27)
    for col, (key, title, xlabel, scale, limit) in enumerate(panels):
        ax = fig.add_subplot(grid[0, col])
        native = np.array([r["nccl_" + key] / scale for r in rows])
        ours = np.array([r["uccl_" + key] / scale for r in rows])
        gains = ours / native if col == 2 else native / ours
        x0 = ax.get_position().x0
        fig.text(x0, .731, f"{geomean(gains):.2f}×", fontsize=29, weight="bold", color=TEAL)
        fig.text(x0, .690, title, fontsize=12, weight="bold")
        fig.text(x0, .663, "Geometric mean across six workloads", fontsize=8.3, color=MUTED)
        y = np.arange(len(rows))
        ax.hlines(y, np.minimum(native, ours), np.maximum(native, ours), color="#CCD5DB", lw=3, zorder=2)
        ax.scatter(native, y, s=48, c=GRAY, zorder=3)
        ax.scatter(ours, y, s=56, c=TEAL, zorder=4)
        for i, gain in enumerate(gains):
            ax.annotate(f"{gain:.2f}×", (max(native[i], ours[i]), i), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=8.5, color=INK)
        ax.set_xlim(0, limit)
        ax.set_ylim(5.65, -.55)
        ax.set_yticks(y, labels if col == 0 else [""] * len(y))
        ax.set_xlabel(xlabel, labelpad=11, fontsize=9)
        ax.set_xticks([0, 100, 200] if col != 1 else [0, 10, 20])
        ax.grid(axis="x", color=GRID, lw=.7)
        ax.axhline(4.5, color=GRID, ls="--", lw=1)
        ax.tick_params(pad=9)
        ax.set_axisbelow(True)
    fig.text(.12, .166, "All six workloads shown. Labels beside the pairs are speedups; dots retain the absolute measurements.", fontsize=9, color=MUTED)
    footer(fig, [
        "First five workloads: 1,509 input → 128 output tokens. Long context: 6,009 → 64. Native NCCL 2.30.7; BF16 TP collectives.",
        "Published end-to-end TTFT, TPOT and output throughput. One reported pair plus a separate confirmation pair; within-run repeats unspecified.",
        "All cases retained; no best-case selection or invented error bars. Ratios recomputed from the report's rounded values."], 2)
    return fig


def proxy_figure(data):
    rows = [r for r in data["proxies"] if r["dtype"] == "BF16"]
    fig = sheet(3, "BF16 model workloads: serving and training",
        "Llama-70B-style TP workload + ZeRO-3 training workload · 8 × RTX PRO 6000 · native NCCL 2.28.9")
    fig.text(.055, .805, "Workload benchmarks", color=TEAL, weight="bold", fontsize=11)
    fig.text(.245, .805, "Model-shaped workloads; separate from the real checkpoint serving experiment on page 2.",
             fontsize=10, color=MUTED)
    ax = fig.add_axes([.245, .255, .39, .475])
    y = np.arange(len(rows))
    norm = np.array([r["uccl_ms"] / r["nccl_ms"] for r in rows])
    ax.barh(y, norm, color=TEAL, height=.42, zorder=3)
    ax.axvline(1, color=GRAY, ls="--", lw=1.3, zorder=2)
    ax.text(1, 1.025, "NCCL = 1.0", transform=ax.get_xaxis_transform(), ha="center", color=MUTED, fontsize=9)
    ax.set_yticks(y, [r["workload"] for r in rows])
    ax.set_ylim(6.6, -.65)
    ax.set_xlim(0, 1.08)
    ax.set_xticks([0, .25, .5, .75, 1], ["0", "0.25", "0.50", "0.75", "1.00"])
    ax.set_xlabel("Latency relative to NCCL · lower is better", labelpad=12, fontsize=10)
    ax.grid(axis="x", color=GRID, lw=.7)
    ax.tick_params(pad=10)
    ax.set_axisbelow(True)
    for line in (3.5, 5.5):
        ax.axhline(line, color=GRID, lw=.9)
    fig.text(.685, .755, "NCCL → UCCL Lite", weight="bold", fontsize=10)
    fig.text(.925, .755, "Speedup", ha="right", weight="bold", fontsize=10)
    for i, row in enumerate(rows):
        fy = fig.transFigure.inverted().transform(ax.transData.transform((0, i)))[1]
        fig.text(.685, fy, f"{row['nccl_ms']:.2f} → {row['uccl_ms']:.2f} ms", va="center", fontsize=11)
        fig.text(.925, fy, f"{row['speedup']:.2f}×", va="center", ha="right", fontsize=12, weight="bold", color=TEAL)
    fig.text(.245, .166, "Every BF16 workload from the source table is shown; FP32 values remain available in the accompanying data.",
             fontsize=9, color=MUTED)
    footer(fig, [
        "PyTorch 2.11 + vLLM 0.26 · BF16 calls through the NCCL C ABI · 16-layer TP serving workload; 8-layer ZeRO-3 training workload.",
        "Published forward / training-step latency; repetitions and within-step timing boundaries are not specified in the source report.",
        "Fixed refactored-library results vs native NCCL. No best-of-variant selection, pooled speedup, or uncertainty estimates."], 3)
    return fig


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_reports(output, data, files):
    default_gain = geomean([r["speedup_vs_default"] for r in data["collective"]])
    tuned_gain = geomean([r["speedup_vs_tuned"] for r in data["collective"]])
    serving_gain = geomean([r["nccl_tpot_ms"] / r["uccl_tpot_ms"] for r in data["serving"]])
    throughput_gain = geomean([r["uccl_output_tokens_s"] / r["nccl_output_tokens_s"] for r in data["serving"]])
    stats = dict(collectives_vs_default=default_gain, collectives_vs_live_tuned=tuned_gain,
                 serving_tpot_speedup=serving_gain, serving_output_speedup=throughput_gain)
    notes = [
        ("Collective baseline", "The curves use the matched five-round CSV carried into PR #6 from PR #5. "
         "They are not the separate single-round refactor results (3.14×). The plotted live-tuned result is 1.38×; "
         "the source also reports 1.35× against the frozen historical tuned reference. Two elevated live-tuned "
         "AllReduce measurements remain in the data. The live-tuned baseline wins at 8 MiB AllReduce by about 0.7%."),
        ("Timing and variation", "Collectives: 10 warmups and 20 queued operations, maximum-rank host batch time / 20, "
         "five rounds, four physical CPU cores per rank. Preparation excluded; dispatch and native fallback included. "
         "Bands show round minima and maxima, not confidence intervals. At 32 MiB ReduceScatter, one round fell back "
         "to NCCL; its range is visible. One initialization failure was retried before any points in that job ran."),
        ("Sizes and selection", "Each operation includes all 21 powers of two from 1 KiB to 1 GiB, with 1 GiB communicator "
         "capacity. Size is the complete AR tensor, AG output or RS input per rank. AR is in-place; AG/RS are out-of-place. "
         "Bus GB/s = bytes / microseconds / 1000 × 1.75 for AR or × 0.875 for AG/RS. Tuned NCCL configurations "
         "were frozen per size before validation. No new best-variant envelope is selected."),
        ("Serving scope", "The real serving figure uses GLM-5.3-NVFP4 on vLLM 0.34.0, PyTorch 2.14.0+cu130, "
         "BF16 TP collectives and FP8 KV cache. The PR body identifies the serving baseline as NCCL 2.30.7; the "
         "collective and model-workload experiments use 2.28.9. Full and piecewise CUDA Graphs are enabled. "
         "One main pair and a separate confirmation pair are reported; within-run repetition counts and raw samples "
         "are not supplied here. The confirmation pair is not pooled into the main plot. "
         "TTFT is time to first token; TPOT is time per output token. All six serving workloads are retained."),
        ("Model workloads", "The third figure selects BF16, a single dtype, across every one of the seven source workloads. "
         "These are Llama-70B-style and ZeRO-3 workload benchmarks, not the real GLM checkpoint evaluation. "
         "The source gives forward / full-step latencies but does not state repetitions or precise timer boundaries. "
         "Both FP32 and BF16 input values are exported. No missing uncertainty is inferred."),
        ("Topology limits", "The four-L4 results depend on placement. The dual-socket drop-in summary is 1.212× with "
         "48/57 wins; the single-socket PHB case is 1.169× with 41/57 wins and native fallback from 1 MiB. "
         "The standalone core measured 0.506× on PHB; the drop-in path falls back for larger sizes. "
         "The eight-L4 non-P2P result (1.016×) admits zero accelerated plans and is fallback parity, not an acceleration claim. "
         "These FP32 summaries use native NCCL 2.28.9 and the unified harness: 10 warmups, 20 queued calls, "
         "maximum-rank host completion time. Round counts are not given for each row. Runtime admission is retained; "
         "no best-variant curve is constructed. These runs are not mixed into the PRO 6000 curves."),
        ("Provenance", "This is an editorial redraw of William's recorded results at commit 855a0097, with the original "
         "five-round protocol at de2f036b. It is not a new experiment or validation of later source changes. "
         "Ratios are recomputed from the published CSV or rounded application tables. Source snapshots, SHA-256 "
         "hashes and all plotted values accompany this report."),
    ]
    headlines = [
        (f"{default_gain:.2f}×", "Collectives vs default NCCL", "63 operation / size pairs · FP32"),
        (f"{tuned_gain:.2f}×", "Collectives vs live tuned NCCL", "Same five-round sweep"),
        (f"{serving_gain:.2f}×", "Faster output-token generation", "Six real GLM serving workloads"),
    ]
    titles = ["Collective performance", "Real GLM serving", "BF16 model workloads"]
    captions = [
        "Three collectives, every measured size, and both NCCL baselines. UCCL Lite reaches about 52 GB/s at 1 GiB. "
        "Tuned NCCL closes much of the gap at large sizes; the measured loss and fallback remain visible.",
        f"Across all six serving workloads, token generation is {serving_gain:.2f}× faster and output throughput is "
        f"{throughput_gain:.2f}× higher. Each panel keeps the absolute values and marks the per-workload speedup.",
        "BF16 workload latencies improve by 1.24–1.65× across the reported cases. Real-checkpoint serving and "
        "model-shaped workload measurements are kept in separate figures.",
    ]
    sections = []
    for i, (name, title, caption) in enumerate(zip(files, titles, captions), 1):
        svg = (output / (name + ".svg")).read_text()
        svg = svg[svg.index("<svg"):]
        # Matplotlib repeats internal IDs across figures; namespace every fragment.
        svg = re.sub(r'(?<=id=")([^\"]+)', lambda m: f"fig{i}-" + m.group(1), svg)
        svg = re.sub(r'url\(#([^)]+)\)', lambda m: f"url(#fig{i}-{m.group(1)})", svg)
        svg = re.sub(r'((?:xlink:)?href=")#([^\"]+)',
                     lambda m: m.group(1) + f"#fig{i}-" + m.group(2), svg)
        sections.append(f'<section id="figure-{i}"><div class="section-top"><span>0{i} / {title}</span>'
            f'<span><a href="{name}.svg">SVG</a><a href="{name}.png">PNG</a><a href="{name}.pdf">PDF</a></span></div>'
            f'<div class="chart" role="img" aria-label="{html.escape(title)}">{svg}</div><p class="caption">{caption}</p></section>')
    topology_rows = "".join("<tr>" + "".join(f"<td>{html.escape(r[c])}</td>" for c in (0, 1, 2, 4, 5)) + "</tr>"
                            for r in data["topology"])
    cards = "".join(f'<div class="stat"><strong>{value}</strong><b>{label}</b><small>{detail}</small></div>'
                    for value, label, detail in headlines)
    note_html = "".join(f"<dt>{label}</dt><dd>{html.escape(text)}</dd>" for label, text in notes)
    document = f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>UCCL Lite — William's performance report</title>
<style>
:root{{--ink:{INK};--muted:{MUTED};--teal:{TEAL};--line:{GRID}}}*{{box-sizing:border-box}}
body{{margin:0;background:#f4f6f7;color:var(--ink);font:16px/1.65 system-ui,-apple-system,Segoe UI,sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:52px 30px 70px}}a{{color:var(--teal);text-underline-offset:4px}}
.eyebrow{{font-size:12px;letter-spacing:.13em;font-weight:700;color:var(--teal)}}h1{{font-size:clamp(34px,5vw,56px);line-height:1.12;letter-spacing:-.04em;margin:19px 0}}
.intro{{font-size:19px;max-width:800px;color:var(--muted)}}.links{{display:flex;gap:24px;flex-wrap:wrap;font-size:14px;margin:24px 0 34px}}
.stats{{display:grid;grid-template-columns:repeat(3,1fr);gap:30px;margin:35px 0 46px}}.stat{{border-top:2px solid var(--teal);padding-top:17px}}
.stat strong{{display:block;font-size:44px;line-height:1.3;letter-spacing:-.035em;color:var(--teal)}}.stat b{{display:block;font-size:14px}}
.stat small{{display:block;color:var(--muted);font-size:12px;margin-top:3px}}section{{background:white;border:1px solid var(--line);border-radius:8px;margin:30px 0;overflow:hidden}}
.section-top{{padding:17px 25px;display:flex;justify-content:space-between;border-bottom:1px solid var(--line);font-size:13px;font-weight:600}}
.section-top a{{margin-left:18px;font-size:12px;font-weight:400}}.chart svg{{display:block;width:100%;height:auto}}.caption{{padding:0 28px 22px;margin:0;color:var(--muted);font-size:14px}}
h2{{font-size:24px;margin-top:45px;letter-spacing:-.02em}}.note{{color:var(--muted);font-size:14px}}.table-wrap{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{padding:13px 15px;text-align:left;border-bottom:1px solid #dfe5e8;vertical-align:top}}th{{font-size:11px;text-transform:uppercase;letter-spacing:.05em}}
details{{margin-top:35px;border-top:1px solid #dfe5e8;padding-top:20px}}summary{{font-size:18px;font-weight:650;cursor:pointer}}
dt{{font-weight:650;margin-top:20px;font-size:14px}}dd{{margin:5px 0 0;color:var(--muted);font-size:14px}}footer{{border-top:1px solid #dfe5e8;margin-top:35px;padding-top:20px;font-size:12px;color:var(--muted)}}
@media(max-width:650px){{main{{padding:30px 16px}}.stats{{gap:14px}}.stat strong{{font-size:32px}}.stat b{{font-size:12px}}.section-top{{padding:12px;gap:8px}}.section-top a{{margin-left:8px}}}}
@media print{{body{{background:white}}main{{max-width:none;padding:0}}.links,.section-top span:last-child{{display:none}}section{{break-inside:avoid;border:0}}details{{display:block}}}}
</style><main><div class="eyebrow">UCCL LITE / WILLIAM'S PR #6</div>
<h1>Communication performance,<br>from collectives to serving.</h1>
<p class="intro">Three figures from the recorded PRO 6000 experiments: collective latency and bandwidth, real GLM serving, and BF16 model workloads.</p>
<div class="links"><a href="william-performance-report.pdf">Download the three-page PDF</a><a href="{REPORT_URL}">Original report</a><a href="manifest.json">Data & provenance</a></div>
<div class="stats">{cards}</div>
<p class="note">Geometric means over the stated cases. The collective and serving figures are separate experiments. Redrawn from the PR's recorded measurements; no new GPU runs.</p>
{''.join(sections)}
<h2>Topology still matters</h2><p class="note">L4 results from the source summary. These use different topologies and runs; they are not pooled with the PRO 6000 sweep. The non-P2P case is native fallback.</p>
<div class="table-wrap"><table><thead><tr><th>Hardware</th><th>Topology</th><th>Scope</th><th>Vs native NCCL</th><th>Wins / routing</th></tr></thead><tbody>{topology_rows}</tbody></table></div>
<details open><summary>Measurement notes and provenance</summary><dl>{note_html}</dl></details>
<footer>Source: <a href="{REPORT_URL}">William's PR #6 report at 855a0097</a> · <a href="{GITHUB}/pull/6">PR discussion</a><br>
Data: <a href="collective-data.csv">63 collective points</a> · <a href="serving-data.csv">6 serving workloads</a> · <a href="model-workload-data.csv">14 FP32 / BF16 workload rows</a><br>
Reproduce from lite/: <code>make simplified-results</code>. Figures are available as PNG, SVG and PDF.</footer></main></html>'''
    (output / "report.html").write_text(document)
    md = ["# UCCL Lite: William's performance report", "",
          "[HTML report](report.html) · [Three-page PDF](william-performance-report.pdf)", "",
          f"{default_gain:.2f}× vs default NCCL and {tuned_gain:.2f}× vs live tuned NCCL across 63 collective points; "
          f"{serving_gain:.2f}× faster output-token generation across six real GLM serving workloads.", "",
          "These are separate experiments redrawn from William's recorded PR measurements, not new GPU runs."]
    for name, title, caption in zip(files, titles, captions):
        md.extend(["", f"## {title}", "", f"![{title}]({name}.png)", "", caption])
    md.extend(["", "## Measurement notes", ""])
    for label, text in notes:
        md.extend([f"**{label}.** {text}", ""])
    md.extend([f"[Original report]({REPORT_URL}) · [Provenance](manifest.json)", "",
               "Regenerate with `make simplified-results` from `lite/`.", ""])
    (output / "report.md").write_text("\n".join(md))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/simplified-results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_data(args.output)
    configure()
    figures = [collective_figure(data), serving_figure(data), proxy_figure(data)]
    names = ["01-collectives", "02-real-serving", "03-bf16-workloads"]
    with PdfPages(args.output / "william-performance-report.pdf", metadata={
            "Title": "UCCL Lite: William's performance report", "Author": "UCCL Lite",
            "Subject": "Selected PR #6 measurements; source 855a0097"}) as pdf:
        for fig, name in zip(figures, names):
            for ext in ("svg", "pdf", "png"):
                fig.savefig(args.output / f"{name}.{ext}", dpi=180)
            pdf.savefig(fig)
            plt.close(fig)
    for name, key in (("collective", "collective"), ("serving", "serving"), ("model-workload", "proxies")):
        write_csv(args.output / f"{name}-data.csv", data[key])
    stats = write_reports(args.output, data, names)
    manifest = dict(source_revision=REVISION, protocol_revision=PROTOCOL_REVISION,
        sources=data["sources"], counts={"collectives": 63, "serving": 6, "model_workload_dtype_pairs": 14},
        metrics=stats, generated_from="Pinned Git objects; no GPU measurements",
        selection="All collective sizes and all serving cases; BF16 selected for model-workload figure; no best-variant envelope",
        validation="Source CSV hash, complete unique size grid, positive ordered round ranges, speedup and bus-bandwidth identities",
        renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        matplotlib_version=matplotlib.__version__, numpy_version=np.__version__)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"report": str(args.output / "report.html"), **stats}, indent=2))


if __name__ == "__main__":
    main()
