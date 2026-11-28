r"""Run the Chapter 3 FIFO and network benchmarks; keep raw logs outside the course.

Build in /tmp/distml-ibgda on the GH200 hosts with CUDA 13.2 and native IB.
Pinned dependencies:
  GPUNetIO: d30aa937093e702c0942b1733a867d5b8d47b697
  MSCCL++:  215f073f755b454047a6cd550c8a13e013447895
  NCCL:    7b83616df3ae082a1f32bb74c27458bfe8153a13 (v2.31.2-1)

Place the course benchmark files in that scratch directory, then:
  git clone https://github.com/NVIDIA-DOCA/gpunetio.git
  git -C gpunetio checkout d30aa937093e702c0942b1733a867d5b8d47b697
  git clone https://github.com/microsoft/mscclpp.git
  git -C mscclpp checkout 215f073f755b454047a6cd550c8a13e013447895
  git clone --branch v2.31.2-1 --depth 1 https://github.com/NVIDIA/nccl.git
  make -C nccl/src /tmp/distml-ibgda/nccl/build/include/nccl.h CUDA_HOME=/usr/local/cuda
  /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_90 \
    -I mscclpp/include -I nccl/build/include -I nccl/src/include \
    -Xcompiler -pthread 03-fifo-bench.cu -o fifo-bench

For the network benchmark, build on both hosts:
  make -C gpunetio lib -j8 CUDA_HOME=/usr/local/cuda CUDA_ARCH=90
  python3 03-prepare-network.py
  make -C gpunetio/examples/gpunetio_verbs_put_bw -j4 \
    TOP_DIR=/tmp/distml-ibgda/gpunetio CUDA_HOME=/usr/local/cuda CUDA_ARCH=90
  cp gpunetio/examples/gpunetio_verbs_put_bw/gpunetio_verbs_put_bw net-bench

Run from a controller with SSH aliases for both servers:
  python3 03-run-experiments.py --suite fifo --sender gh200_1 \
    --output /tmp/distml-fifo-results
  python3 03-run-experiments.py --suite network \
    --sender gh200_0 --receiver gh200_1 --receiver-address PEER_IP \
    --output /tmp/distml-network-results

The chapter's FIFO figure uses 32 SMs x 32 warps, 65,536 commands per warp,
one warmup and three timed launches. Every command is sequence-checked and
every CTA's SM placement is verified. NCCL/MSCCL++ use their upstream posting
code in a common consumer harness; KIWI is a CUDA adaptation of its SPSC design.
The measured KIWI design follows AMDResearch/kiwi at
2b54dea2827612d758180fe63ce97e207bd07a99. These are design microbenchmarks.

Network tests use HBM at both ends, GPU doorbells for the direct paths, and
byte validation after draining writes. The two proxy paths share host verbs
code. Rates include completion, not just issue time. CPU proxies use cores
1-4 and the main thread uses core 0. The measured NIC MTU was 4096.

Copy only the resulting 03-fifo.csv and 03-network.csv into the course.
Run 03-plot.py with Matplotlib to regenerate the chapter's four PNG figures.
"""

import argparse
import csv
from itertools import product
from pathlib import Path
import re
import shlex
import subprocess
import threading

parser = argparse.ArgumentParser()
parser.add_argument(
    "--suite", choices=["smoke", "fifo", "network", "all"], default="all"
)
parser.add_argument("--output", type=Path, default=Path("/tmp/distml03-results"))
parser.add_argument("--sender", default="gh200_0")
parser.add_argument("--receiver", default="gh200_1")
parser.add_argument("--receiver-address")
parser.add_argument("--repetitions", default="1,2,3")
parser.add_argument(
    "--sizes", default="8,64,256,1024,4096,16384,65536,262144,1048576,4194304,16777216"
)
parser.add_argument("--warps", default="1,2,4,8,16,32,64,128,256")
parser.add_argument(
    "--rate-backends", default="direct,direct_cta,direct_warp,msccl,kiwi"
)
parser.add_argument("--warps-per-cta", type=int, default=8)
parser.add_argument("--binary", default="net-bench")
parser.add_argument("--fifo-binary", default="fifo-bench")
parser.add_argument(
    "--fifo-queues",
    nargs="+",
    choices=["nccl", "msccl", "kiwi"],
    default=["nccl", "msccl", "kiwi"],
    help="FIFO implementations to measure with one, two, and four CPU proxies",
)
parser.add_argument("--fifo-warps", type=int, default=1024)
parser.add_argument("--fifo-warps-per-cta", type=int, default=32)
parser.add_argument("--fifo-iterations", type=int, default=65536)
args = parser.parse_args()
if args.suite != "fifo" and not args.receiver_address:
    parser.error("--receiver-address is required for network tests")
args.output.mkdir(parents=True, exist_ok=True)
remote = "/tmp/distml-ibgda"


def ssh(host, cmd):
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, cmd]


def network(kind, size, warps, proxies, single, iterations, repetition, writer, out):
    label = f"{kind}-{size}-{warps}-{proxies}-{single}-{repetition}"
    env = [
        "env",
        f"DISTML_KIND={kind}",
        f"DISTML_BYTES={size}",
        f"DISTML_WARPS={warps}",
        f"DISTML_PROXIES={proxies}",
        f"DISTML_SINGLE={single}",
        "DOCA_GPUNETIO_LOG=6",
        f"DISTML_WARPS_PER_CTA={args.warps_per_cta}",
        f"LD_LIBRARY_PATH={remote}/gpunetio/lib:/usr/local/cuda/lib64",
    ]
    base = env + [
        "timeout",
        "120s",
        "taskset",
        "-c",
        "0",
        f"{remote}/{args.binary}",
        "-g",
        "0009:01:00.0",
        "-d",
        "mlx5_0",
        "-p",
        "2",
        "-i",
        str(iterations),
    ]
    server = subprocess.Popen(
        ssh(args.receiver, shlex.join(base)),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    ready = threading.Event()
    lines = []

    def read_server():
        for line in server.stdout:
            lines.append(line)
            if "Listening for incoming connections" in line:
                ready.set()

    reader = threading.Thread(target=read_server)
    reader.start()
    if not ready.wait(20):
        server.terminate()
        reader.join(timeout=125)
        raise RuntimeError("Receiver did not start: " + "".join(lines)[-3000:])
    client = subprocess.run(
        ssh(args.sender, shlex.join(base + ["-c", args.receiver_address])),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=130,
    )
    server.wait(timeout=130)
    reader.join()
    server_text = "".join(lines)
    (args.output / f"{label}.log").write_text(
        "SENDER\n" + client.stdout + "\nRECEIVER\n" + server_text
    )
    row = re.search(
        r"^\s*(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", client.stdout, re.M
    )
    if (
        client.returncode
        or server.returncode
        or "Validation successful!" not in server_text
        or not row
    ):
        raise RuntimeError(
            f"Failed {label}:\n" + client.stdout[-3000:] + server_text[-1500:]
        )
    wpc = min(warps, args.warps_per_cta)
    qps = (
        1
        if kind == "direct"
        else (
            (warps + wpc - 1) // wpc
            if kind == "direct_cta"
            else warps if kind == "direct_warp" else proxies
        )
    )
    if (
        kind.startswith("direct")
        and f"qps={qps} warps_per_cta={wpc}" not in client.stdout
    ):
        raise RuntimeError(
            "Direct QP count or launch shape did not match the requested configuration"
        )
    writer.writerow(
        [
            kind,
            size,
            warps,
            proxies,
            single,
            iterations,
            repetition,
            *row.groups()[2:],
            "verified",
            wpc,
            qps,
        ]
    )
    out.flush()
    print(label, "Gb/s=" + row[3], "Mops/s=" + row[4], flush=True)


if args.suite in ("fifo", "all"):
    with (args.output / "03-fifo.csv").open("w") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            [
                "host",
                "queue",
                "cpu_threads",
                "gpu_warps",
                "iterations_per_warp",
                "milliseconds",
                "mops",
                "validation",
                "repetition",
                "gpu_ctas",
                "warps_per_cta",
                "unique_sms",
            ]
        )
        for host in (args.sender,):
            for kind, proxies in product(args.fifo_queues, (1, 2, 4)):
                # One in-process warmup and three timed runs with the same queues.
                command = [
                    "timeout",
                    "200s",
                    f"{remote}/{args.fifo_binary}",
                    kind,
                    str(proxies),
                    str(args.fifo_warps),
                    str(args.fifo_iterations),
                    "3",
                    str(args.fifo_warps_per_cta),
                ]
                r = subprocess.run(
                    ssh(host, shlex.join(command)),
                    capture_output=True,
                    text=True,
                    timeout=210,
                )
                (args.output / f"fifo-{host}-{kind}-{proxies}.log").write_text(
                    r.stdout + r.stderr
                )
                lines = r.stdout.strip().splitlines()
                if (
                    r.returncode
                    or len(lines) != 3
                    or any("verified" not in line for line in lines)
                ):
                    raise RuntimeError(r.stdout + r.stderr)
                ctas = args.fifo_warps // args.fifo_warps_per_cta
                if (
                    f"blocks={ctas} warps_per_cta={args.fifo_warps_per_cta} unique_sms={ctas}"
                    not in r.stderr
                ):
                    raise RuntimeError(
                        "FIFO SM placement did not match the requested configuration"
                    )
                for rep, line in enumerate(lines, 1):
                    w.writerow(
                        [
                            host,
                            *next(csv.reader([line])),
                            rep,
                            ctas,
                            args.fifo_warps_per_cta,
                            ctas,
                        ]
                    )
                    out.flush()
                    print(host, line, flush=True)

if args.suite in ("network", "smoke", "all"):
    with (args.output / "03-network.csv").open("w") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            [
                "backend",
                "bytes",
                "gpu_warps",
                "cpu_threads",
                "one_outstanding",
                "iterations",
                "repetition",
                "gbps",
                "mops",
                "milliseconds",
                "validation",
                "warps_per_cta",
                "qps",
            ]
        )
        if args.suite == "smoke":
            for kind in args.rate_backends.split(","):
                network(
                    kind,
                    4096,
                    1,
                    0 if kind.startswith("direct") else 1,
                    1,
                    8192,
                    0,
                    w,
                    out,
                )
                network(
                    kind,
                    8,
                    32,
                    0 if kind.startswith("direct") else 4,
                    0,
                    65536,
                    0,
                    w,
                    out,
                )
        else:
            for repetition in map(int, args.repetitions.split(",")):
                for size in (int(x) for x in args.sizes.split(",") if x):
                    iterations = max(512, min(8192, (268435456 // size // 512) * 512))
                    for kind in ("direct", "msccl", "kiwi"):
                        network(
                            kind,
                            size,
                            1,
                            0 if kind == "direct" else 1,
                            1,
                            iterations,
                            repetition,
                            w,
                            out,
                        )
                for warps in (int(x) for x in args.warps.split(",") if x):
                    for kind in args.rate_backends.split(","):
                        network(
                            kind,
                            8,
                            warps,
                            0 if kind.startswith("direct") else 4,
                            0,
                            1048576,
                            repetition,
                            w,
                            out,
                        )
