"""Run the Chapter 2 perftest benchmarks over two CUDA-capable InfiniBand hosts.

Prerequisites on both hosts: perftest built with CUDA support, working GPUDirect
RDMA, and SSH aliases. Run on a controller with the receiver's reachable IP:
    python3 02-bench.py --receiver-address PEER_IP --output /tmp/rdma-results

Only the final CSV measurements are saved. Both processes are pinned to CPU 4;
the benchmark uses GPU 0, mlx5_0 port 1, and one RC QP. Setup uses TCP while the
payload uses InfiniBand. --suite selects bandwidth, latency, posting, or all.
"""

import argparse
import csv
from pathlib import Path
import re
import shlex
import subprocess
import threading

BANDWIDTH_SIZES = [
    8,
    64,
    256,
    1024,
    4096,
    16384,
    65536,
    262144,
    1048576,
    4194304,
    16777216,
    67108864,
    268435456,
    1000000000,
    1073741824,
]


def parse_result(output, size, iterations, latency=False):
    """Select the single perftest summary row, preserving decimal precision."""
    rows = [
        line.split()
        for line in output.splitlines()
        if re.match(r"^\s*\d+\s+\d+\s+", line)
    ]
    if len(rows) != 1:
        raise RuntimeError(f"Expected one perftest result row:\n{output}")
    row = rows[0]
    if len(row) != (9 if latency else 5):
        raise RuntimeError(f"Unexpected perftest columns: {row}")
    if (int(row[0]), int(row[1])) != (size, iterations):
        raise RuntimeError(f"Unexpected size or iteration count: {row}")
    return row


def ssh(host, command):
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        host,
        shlex.join(command),
    ]


def measure(args, tool, options, size, iterations, latency=False):
    command = [
        "timeout",
        "120s",
        "taskset",
        "-c",
        str(args.cpu),
        tool,
        "-d",
        args.device,
        "-i",
        "1",
        "-p",
        str(args.port),
        "-F",
        "--use_cuda=0",
        "-I",
        "0",
        "-s",
        str(size),
        "-n",
        str(iterations),
        *options,
    ]
    server = subprocess.Popen(
        ssh(args.receiver, command),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    ready = threading.Event()
    lines = []

    def collect():
        for line in server.stdout:
            lines.append(line)
            if "Waiting for client" in line:
                ready.set()

    reader = threading.Thread(target=collect, daemon=True)
    reader.start()
    try:
        if not ready.wait(15):
            raise RuntimeError("Receiver did not become ready:\n" + "".join(lines))
        client = subprocess.run(
            ssh(args.sender, [*command, args.receiver_address]),
            capture_output=True,
            text=True,
            timeout=135,
        )
        server.wait(timeout=15)
        reader.join(timeout=5)
        if client.returncode or server.returncode:
            raise RuntimeError(client.stdout + client.stderr + "".join(lines))
        return parse_result(client.stdout, size, iterations, latency)
    finally:
        if server.poll() is None:
            server.terminate()
            server.wait(timeout=10)
        reader.join(timeout=5)


def save(output, filename, columns, rows):
    with (output / filename).open("w", newline="") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sender", default="gh200_0")
    parser.add_argument("--receiver", default="gh200_1")
    parser.add_argument("--receiver-address", required=True)
    parser.add_argument("--device", default="mlx5_0")
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--port", type=int, default=18515)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--suite", choices=["all", "bandwidth", "latency", "posting"], default="all"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    bandwidth = ["-q", "1", "-N", "--report_gbits", "--perform_warm_up"]

    if args.suite in ("all", "bandwidth"):
        rows = []
        for size in BANDWIDTH_SIZES:
            iterations = (
                min(200000, max(512, (512 << 20) // size))
                if size <= 4 << 20
                else min(512, max(64, (16 << 30) // size))
            )
            result = measure(
                args,
                "ib_write_bw",
                [*bandwidth, "-t", "1", "-l", "1", "-Q", "1"],
                size,
                iterations,
            )
            rows.append([size, 1, size, iterations, result[3]])
        save(
            args.output,
            "02-bandwidth.csv",
            [
                "bytes_per_write",
                "outstanding_writes",
                "inflight_bytes",
                "iterations",
                "average_gbit_s",
            ],
            rows,
        )

    if args.suite in ("all", "latency"):
        rows = []
        for size in (8, 64, 4096):
            result = measure(
                args, "ib_write_lat", ["--write_with_imm"], size, 10000, latency=True
            )
            rows.append([size, 10000, result[4], result[7]])
        save(
            args.output,
            "02-latency.csv",
            ["bytes_per_write", "iterations", "median_half_rtt_us", "p99_half_rtt_us"],
            rows,
        )

    if args.suite in ("all", "posting"):
        rows = []
        for repetition in range(1, 4):
            for batch, moderation in ((1, 1), (1, 32), (32, 32)):
                result = measure(
                    args,
                    "ib_write_bw",
                    [
                        *bandwidth,
                        "-t",
                        "128",
                        "-l",
                        str(batch),
                        "-Q",
                        str(moderation),
                        "--use_old_post_send",
                    ],
                    8,
                    1000000,
                )
                rows.append([batch, moderation, 8, 128, 1000000, repetition, result[4]])
        save(
            args.output,
            "02-posting.csv",
            [
                "writes_per_post",
                "writes_per_cqe",
                "bytes_per_write",
                "tx_depth",
                "iterations",
                "repetition",
                "million_writes_per_s",
            ],
            rows,
        )


if __name__ == "__main__":
    main()
