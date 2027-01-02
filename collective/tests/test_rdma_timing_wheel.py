#!/usr/bin/env python3
"""Compile the RDMA timing wheel setup and its users against host doubles."""

import os
import pathlib
import shlex
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
RDMA = ROOT / "collective/rdma"
TEST = ROOT / "collective/tests/rdma_timing_wheel_test.cc"

# Sections compiled verbatim, as (source, where it starts, where it ends).
SECTIONS = {
    "post_chunk.inc": (
        "transport.cc",
        "bool RDMAContext::post_chunk(",
        "bool RDMAContext::senderCC_tx_write(",
    ),
    "wheel_member.inc": (
        "transport.h",
        "  // Global timing wheel",
        "  // RDMA device context",
    ),
    "wheel_setup.inc": ("transport.cc", "  // Timing wheel.\n", "\n}\n"),
    "queue_data.inc": (
        "transport.h",
        "  bool EventOnQueueData(SubUcclFlow* subflow, struct wr_ex* wr_ex,\n"
        "                        uint32_t full_chunk_size, uint64_t now) override {\n"
        "    return wheel_",
        "  void EventOnRxData(",
    ),
    "burst_timing_wheel.inc": (
        "transport.cc",
        "void RDMAContext::burst_timing_wheel(",
        "void RDMAContext::try_update_csn(",
    ),
    "handle_timing_wheel.inc": (
        "transport.cc",
        "void UcclRDMAEngine::handle_timing_wheel(",
        "void UcclRDMAEngine::run(",
    ),
}


def main():
    with tempfile.TemporaryDirectory(prefix="uccl-rdma-wheel-") as directory:
        tmp = pathlib.Path(directory)
        for name, (source, start, end) in SECTIONS.items():
            # index() fails the test if a boundary no longer exists.
            text = (RDMA / source).read_text()
            begin = text.index(start)
            (tmp / name).write_text(text[begin : text.index(end, begin)])
        executable = tmp / "rdma_timing_wheel_test"
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        subprocess.run(
            compiler
            + ["-std=c++17", "-g", "-O1", "-I", str(tmp), str(TEST), "-o"]
            + [str(executable)],
            check=True,
        )
        subprocess.run([str(executable)], check=True, timeout=120)


if __name__ == "__main__":
    main()
