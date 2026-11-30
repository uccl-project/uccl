#!/usr/bin/env python3
"""Run the Testbed 5 C++ NCCL harnesses through a prepared NCCL interposer.

The original timed loops, 1-GiB capacity, CPU placement, correctness checks,
frozen tuned NCCL configurations and five-round scheduling are retained.
Only optional post-timing route reports are added to the reference clients.
Each .so job sweeps all 21 sizes with one communicator. A terminal fallback
therefore remains observable instead of being hidden by per-size restarts.
"""
import argparse
import csv
import ctypes
import fcntl
import json
import os
from pathlib import Path
import re
import signal
from statistics import median
import subprocess
import time

from run_pro6000_nccl_baselines import (
    OPS, SIZES, ROOT, check_log, check_transport, command_for,
    jobs_for_policy, require, sha,
)


def write(path, value):
    with path.open("x") as output:
        json.dump(value, output, indent=2)
        output.write("\n")


def load_policy(directory):
    policy_path = directory / "policy.json"
    provenance = json.loads((directory / "provenance.json").read_text())
    require(sha(policy_path) == provenance["policy_sha256"], "Historical policy hash mismatch")
    configs_path = directory / "configurations.json"
    require(sha(configs_path) == provenance["files"]["configurations.json"], "Historical catalog hash mismatch")
    policy = json.loads(policy_path.read_text())
    configs = json.loads(configs_path.read_text())
    for op in OPS:
        ident = op + "-prepared-abi"
        configs[ident] = dict(op=op, backend="nccl", args={}, env={})
        policy["selected"][op]["ours"] = {str(size): ident for size in SIZES}
    return policy, configs


def auto_manifest(op):
    lines = ["uccl-lite-auto-prepare-v1", "dtype float32", "capacity 1073741824",
             "flags 31", "requests 21"]
    for size in SIZES:
        count = size // (4 if op == "allreduce" else 32)
        lines.append(f'{op} {count} {"in" if op == "allreduce" else "out"} 256')
    return "\n".join(lines) + "\n"


def route_evidence(folder, job, sizes):
    result = {}
    operation = job["candidate"].removesuffix("-prepared-abi")
    operation_id = {"allgather": 1, "reducescatter": 2, "allreduce": 3}[operation]
    for rank in range(8):
        prefix = folder / job["name"]
        initial = json.loads(Path(str(prefix) + f".rank{rank}.size0.json").read_text())
        require(initial.get("automatic_init"), "ABI auto initialization did not run")
        require(initial["accelerated_calls"] == initial["native_calls"] ==
                initial["prepared_native_calls"] == 0,
                "Unexpected application calls during preparation")
        plans = {(p["operation"], p["count"]): p for p in initial["plans"]}
        require(len(plans) == len(initial["plans"]), "Duplicate prepared signatures")
        any_admitted = any(p["admitted"] for p in plans.values())
        require(initial["native_owned"] == (not any_admitted),
                "Initial ownership differs from admitted pool")
        for plan in plans.values():
            if plan["admitted"] and plan["core_backend"] == 1:
                require(plan["qualified_executor_configuration"] and
                        plan["qualified_executor_configuration"] == plan["executor_configuration"],
                        "ABI executor lost the qualified peer configuration")
        previous = initial
        points = {}
        for size in sizes:
            path = Path(str(prefix) + f".rank{rank}.size{size}.json")
            current = json.loads(path.read_text())
            require(current["rank"] == rank and current["bytes"] == size, "Route report identity mismatch")
            a = current["accelerated_calls"] - previous["accelerated_calls"]
            n = current["native_calls"] - previous["native_calls"]
            managed = current["prepared_native_calls"] - previous["prepared_native_calls"]
            guards = current["guard_calls"] - previous["guard_calls"]
            require(a in (0, 39) and n in (0, 39) and a + n == 39,
                    "Expected one fixed route for nine checks, ten warmups and twenty timed calls")
            count = size // (4 if operation == "allreduce" else 32)
            require((operation_id, count) in plans, "Missing exact declared request")
            admitted = plans[operation_id, count]["admitted"]
            require(a == (39 if admitted else 0), "Execution differs from ABI admission")
            require(managed == (n if any_admitted else 0),
                    "Declared native request did not retain prepared ownership")
            require(guards == (39 if any_admitted else 0),
                    "Prepared/native agreement did not cover every declared call")
            require(current["native_owned"] == (not any_admitted) and
                    current["accelerated_resources"] == any_admitted,
                    "Declared sweep unexpectedly retired its prepared pool")
            points[str(size)] = dict(accelerated_calls=a, native_calls=n,
                                     prepared_native_calls=managed,
                                     guard_calls=guards,
                                     native_owned=current["native_owned"])
            previous = current
        result[str(rank)] = dict(initial=initial, points=points)
    reference = result["0"]["points"]
    require(all(v["points"] == reference for v in result.values()), "Rank route disagreement")
    def configurations(value):
        return [(p["operation"], p["count"], p["core_backend"], p["admitted"],
                 p["executor_key"], p["qualified_executor_configuration"],
                 p["executor_configuration"]) for p in value["initial"]["plans"]]
    require(all(configurations(v) == configurations(result["0"]) for v in result.values()),
            "Rank executor configuration disagreement")
    return result


def summarize(output):
    manifest = json.loads((output / "manifest.json").read_text())
    policy = manifest["policy"]
    records = json.loads((output / "validation/results.json").read_text())
    require([r["job"] for r in records] == manifest["validation_jobs"], "Incomplete validation jobs")
    samples = {}
    for record in records:
        require(record["returncode"] == 0, "Failed validation job")
        job = record["job"]
        ident = job["candidate"]
        op = manifest["configs"][ident]["op"]
        kind = "so" if ident.endswith("-prepared-abi") else "default" if ident.endswith("-nccl-default") else "tuned"
        selected = policy["selected"][op][{"so": "ours", "tuned": "nccl", "default": "default"}[kind]]
        for size, us in record["rows"].items():
            if selected[size] != ident:
                continue
            key = op, int(size), kind
            samples.setdefault(key, []).append((job["round"], us))
    rows = []
    for op in OPS:
        for size in SIZES:
            row = dict(operation=op, bytes=size)
            for kind in ("so", "default", "tuned"):
                values = samples[op, size, kind]
                require(sorted(r for r, _ in values) == list(range(5)), "Expected five independent rounds")
                times = [t for _, t in values]
                row[kind + "_us"] = median(times)
                row[kind + "_min_us"] = min(times)
                row[kind + "_max_us"] = max(times)
                row[kind + "_bus_gbps"] = size * (1.75 if op == "allreduce" else .875) / (median(times) * 1000)
            row["speedup_vs_default"] = row["default_us"] / row["so_us"]
            row["speedup_vs_tuned"] = row["tuned_us"] / row["so_us"]
            routes = [r["routes"]["0"]["points"][str(size)] for r in records
                      if r["job"]["candidate"] == op + "-prepared-abi"]
            row["accelerated_calls_5_rounds"] = sum(v["accelerated_calls"] for v in routes)
            row["native_calls_5_rounds"] = sum(v["native_calls"] for v in routes)
            row["prepared_native_calls_5_rounds"] = sum(v["prepared_native_calls"] for v in routes)
            rows.append(row)
    with (output / "comparison.csv").open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    write(output / "comparison.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--native-library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--source-revision", help="Recorded base revision for a source snapshot without .git")
    parser.add_argument("--lock", type=Path, default=Path.home() / "uccl-eval.lock")
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    policy, configs = load_policy(args.historical)
    diagnostics = jobs_for_policy(policy, "diagnostic")
    validation = jobs_for_policy(policy, "validation")
    manifests = {}
    for op in OPS:
        path = args.output / (op + ".manifest")
        path.write_text(auto_manifest(op))
        manifests[op] = str(path)
    metadata = dict(protocol="Testbed-5: FP32; AR in-place; AG/RS out-of-place; 1KiB-1GiB; capacity=1GiB; "
                             "10 warmups; 20 continuously queued calls; max-rank host batch mean; "
                             "5 independent rounds; 4 physical cores per rank; full output and guard checks",
                    harness_revision=args.source_revision or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    library_provenance="supplied shared object; its hash, loaded dependencies and per-rank ABI identities are recorded",
                    library=str(args.library.resolve()), native_library=str(args.native_library.resolve()),
                    policy=policy, configs=configs, diagnostic_jobs=diagnostics, validation_jobs=validation,
                    auto_manifests=manifests,
                    historical_hashes={p.name: sha(p) for p in args.historical.glob("*") if p.is_file()},
                    comparison_scope="original harness timed loops; prepared ABI automatic initialization is excluded; "
                                     "one communicator sweeps all sizes; runtime admission/fallback is observed, "
                                     "not externally retuned or selected using validation timings")
    if args.plan_only:
        write(args.output / "plan.json", metadata)
        print(f"Prepared {len(diagnostics)} diagnostic and {len(validation)} validation jobs; no GPU measurements")
        return
    lock = args.lock.open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(not subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip(), "GPUs are occupied")
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,uuid,pci.bus_id,driver_version", "--format=csv,noheader"], text=True)
    require(len(gpu.splitlines()) == 8 and all("RTX PRO 6000 Blackwell Server Edition" in s for s in gpu.splitlines()), "Expected eight PRO 6000 GPUs")
    for path in (Path("/etc/nccl.conf"), Path.home() / ".nccl.conf"):
        require(not path.exists(), "Native default configuration file exists: " + str(path))
    version = ctypes.c_int()
    native = ctypes.CDLL(str(args.native_library.resolve()))
    require(native.ncclGetVersion(ctypes.byref(version)) == 0 and version.value == 22809, "Testbed 5 requires native NCCL 2.28.9")
    sources = [ROOT / p for p in ("Makefile", "benchmarks/collectives/pcie_hierarchical_allreduce.cu",
               "benchmarks/collectives/pcie_ring_ag_rs.cu", "include/uccl_lite/allreduce_validation.cuh",
               "benchmarks/collectives/nccl_abi_report.hpp", "scripts/run_pro6000_nccl_abi.py",
               "scripts/run_pro6000_nccl_baselines.py", "scripts/run_pro6000_allreduce.py",
               "scripts/run_pro6000_ag_rs.py")]
    binaries = [ROOT / "build/uccl_lite_pro6000_ar_nccl", ROOT / "build/uccl_lite_pro6000_ag_rs_nccl"]
    frozen_manifests = [Path(p) for p in manifests.values()]
    identities = {str(p.resolve()): sha(p) for p in sources + binaries + frozen_manifests + [args.library, args.native_library]}
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NCCL_", "UCCL_", "CUDA_", "MSCCLPP_")) and k != "LD_PRELOAD"}
    native_dir = str(args.native_library.resolve().parent)
    env.update(CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7", UCCL_LITE_PLACEMENT="local-four",
               LD_LIBRARY_PATH=native_dir + ":" + env.get("LD_LIBRARY_PATH", ""))
    links = {}
    for path in binaries + [args.library]:
        text = subprocess.check_output(["ldd", str(path)], env=env, text=True)
        require("not found" not in text, "Unresolved dependency: " + str(path))
        links[str(path)] = text
        for dependency in re.findall(r"=> (/\S+)", text):
            if any(name in dependency for name in ("nccl", "mscclpp", "cudart", "uccl_lite")):
                identities[dependency] = sha(dependency)
    metadata.update(identities=identities, links=links, gpu=gpu, nccl_version=version.value,
                    topology=subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True),
                    cpu=subprocess.check_output(["lscpu"], text=True), started=time.time())
    write(args.output / "manifest.json", metadata)
    for stage, jobs in (("diagnostic", diagnostics), ("validation", validation)):
        folder = args.output / stage
        folder.mkdir()
        records = []
        for job in jobs:
            require(all(sha(Path(p)) == digest for p, digest in identities.items()), "Source/library changed during run")
            config = configs[job["candidate"]]
            command, sizes = command_for(config, job, ROOT)
            job_env = {**env, **config["env"]}
            job_env.update(NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,ENV,GRAPH" + (",TUNING" if stage == "diagnostic" else ""),
                           NCCL_DEBUG_FILE=str(folder / (job["name"] + ".nccl.%h.%p.log")))
            is_so = job["candidate"].endswith("-prepared-abi")
            if is_so:
                job_env.update(LD_PRELOAD=str(args.library.resolve()), UCCL_LITE_REAL_NCCL=str(args.native_library.resolve()),
                               UCCL_LITE_AUTO_INIT="1", UCCL_LITE_AUTO_MANIFEST=manifests[config["op"]],
                               UCCL_LITE_BENCH_ABI_REPORT=str(folder / job["name"]))
            log_path = folder / (job["name"] + ".log")
            record = dict(job=job, command=command, started=time.time(),
                          env={k: v for k, v in job_env.items() if k.startswith(("NCCL_", "UCCL_", "CUDA_", "MSCCLPP_", "LD_LIBRARY", "LD_PRELOAD"))})
            print("START", job["name"], flush=True)
            with log_path.open("x") as log:
                child = subprocess.Popen(command, env=job_env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    status = child.wait(timeout=args.timeout)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
                    status = 124
                except BaseException:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
                    raise
            if status:
                # The harness forks GPU ranks. Its leader can fail before its
                # children exit, so retain the lock while retiring that group.
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
            record.update(returncode=status, elapsed=time.time() - record["started"], log_sha256=sha(log_path))
            try:
                require(status == 0, "Benchmark process failed: " + str(status))
                record["rows"] = check_log(log_path.read_text(), config, sizes)
                if is_so:
                    record["routes"] = route_evidence(folder, job, sizes)
                else:
                    record["transport"] = check_transport(folder, job, config, sizes)
            except Exception as error:
                record["failure"] = str(error)
            write(folder / (job["name"] + ".json"), record)
            require("failure" not in record, record.get("failure", ""))
            records.append(record)
            print("PASS", job["name"], f'{record["elapsed"]:.1f}s', flush=True)
        write(folder / "results.json", records)
    require(all(sha(Path(p)) == digest for p, digest in identities.items()), "Artifact changed before completion")
    summarize(args.output)
    write(args.output / "completed.json", dict(finished=time.time(), identities=identities))


if __name__ == "__main__":
    main()
