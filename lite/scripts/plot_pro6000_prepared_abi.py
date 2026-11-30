#!/usr/bin/env python3
"""Render the PR-style Testbed 5 figures for the prepared NCCL ABI (.so) sweep.

Reuses scripts/plot_pro6000_nccl_baselines.py and scripts/figure_style.py
without changing colors, scales, markers, ranges, or legend order.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
DEFAULT_DATA = ROOT / "benchmarks/data/pro6000_prepared_abi_20261130"
DEFAULT_OUTPUT = ROOT / "docs/assets"
OPERATIONS = ("allreduce", "allgather", "reducescatter")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_plot_inputs(comparison_csv: Path, work_dir: Path) -> None:
    rows_by_op = {op: [] for op in OPERATIONS}
    with comparison_csv.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows_by_op[row["operation"]].append(row)

    expected_sizes = [1 << exponent for exponent in range(10, 31)]
    for op in OPERATIONS:
        points = sorted(rows_by_op[op], key=lambda item: int(item["bytes"]))
        if [int(item["bytes"]) for item in points] != expected_sizes:
            raise ValueError(f"Unexpected size grid for {op}")
        converted = []
        for point in points:
            converted.append(
                {
                    "bytes": int(point["bytes"]),
                    "ours_median_us": float(point["so_us"]),
                    "ours_min_us": float(point["so_min_us"]),
                    "ours_max_us": float(point["so_max_us"]),
                    "default_median_us": float(point["default_us"]),
                    "default_min_us": float(point["default_min_us"]),
                    "default_max_us": float(point["default_max_us"]),
                    "nccl_median_us": float(point["tuned_us"]),
                    "nccl_min_us": float(point["tuned_min_us"]),
                    "nccl_max_us": float(point["tuned_max_us"]),
                }
            )
        with (work_dir / f"{op}.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(converted[0].keys()))
            writer.writeheader()
            writer.writerows(converted)

    (work_dir / "summary.json").write_text(
        json.dumps(
            {
                "policy_sha256": "5cf40a76dd8b8d65f3155c37431896653d1cf3eff73bae2152c3bf4ae1b712d7",
                "comparison_sha256": sha256_file(comparison_csv),
                "evidence": {"valid_measurement_jobs": 155},
                "series_mapping": {
                    "ours": "Prepared NCCL ABI shared object (libuccl_lite_nccl_prepared_abi.so)",
                    "nccl": "Fresh frozen tuned SM/CE NCCL 2.28.9",
                    "default": "Fresh default NCCL 2.28.9",
                },
            },
            indent=2,
        )
        + "\n"
    )


def render(data_dir: Path, output_dir: Path, preview: bool) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")

    sys.path.insert(0, str(SCRIPTS))
    import figure_style

    comparison_csv = data_dir / "comparison.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp)
        build_plot_inputs(comparison_csv, work_dir)

        plot_path = SCRIPTS / "plot_pro6000_nccl_baselines.py"
        module = types.ModuleType("pr_collective_plot")
        module.__file__ = str(plot_path)
        exec(compile(plot_path.read_text(), str(plot_path), "exec"), module.__dict__)

        def save_local(fig, name, save_preview):
            op = next(op for op in OPERATIONS if f"-{op}-" in name)
            stem = output_dir / f"collectives-pro6000x8-{op}-prepared-abi"
            svg_path = stem.with_suffix(".svg")
            fig.savefig(svg_path, format="svg", metadata={"Date": None}, facecolor="white")
            generated.append(svg_path)
            if save_preview:
                png_path = stem.with_suffix(".png")
                fig.savefig(png_path, dpi=160, facecolor="white")
                generated.append(png_path)
            figure_style.plt.close(fig)

        module.save = save_local
        old_argv = sys.argv
        try:
            sys.argv = [str(plot_path), "--summary", str(work_dir)] + (
                ["--preview"] if preview else []
            )
            module.main()
        finally:
            sys.argv = old_argv

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    paths = render(args.data, args.output, args.preview)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
