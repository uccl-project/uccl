#!/usr/bin/env python3
"""Compile the RDMA code that sends a chunk against host doubles."""

import os
import pathlib
import shlex
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
TEST = ROOT / "collective/tests/rdma_chunk_test.cc"
RDMA = "collective/rdma/"

# Sections compiled verbatim, as (source, where it starts, where it ends).
SECTIONS = {
    "csn.inc": (
        "include/util/util.h",
        "#define UINT_CSN_BIT",
        "struct alignas(64) PollCtx",
    ),
    "imm_data.inc": (
        RDMA + "transport.h",
        "class IMMData {",
        "/**\n * @brief RDMA context for a remote peer",
    ),
    "send.inc": (
        RDMA + "transport.cc",
        "bool RDMAContext::receiverCC_tx_message(",
        "bool RDMAContext::senderCC_tx_write(",
    ),
    "eqds_chunk.inc": (
        RDMA + "transport.h",
        "  uint32_t EventOnChunkSize(SubUcclFlow* subflow,",
        "  bool EventOnQueueData(SubUcclFlow* subflow,",
    ),
    "eqds_target.inc": (
        RDMA + "eqds.cc",
        "PullQuanta EQDSCC::compute_pull_target(",
        "// Make progress on the pacer.",
    ),
}


def main():
    with tempfile.TemporaryDirectory(prefix="uccl-rdma-chunk-") as directory:
        tmp = pathlib.Path(directory)
        for name, (source, start, end) in SECTIONS.items():
            # index() fails the test if a boundary no longer exists.
            text = (ROOT / source).read_text()
            begin = text.index(start)
            (tmp / name).write_text(text[begin : text.index(end, begin)])
        executable = tmp / "rdma_chunk_test"
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        subprocess.run(
            compiler
            + [
                "-std=c++17",
                "-g",
                "-O1",
                "-I",
                str(ROOT / "include"),
                "-I",
                str(tmp),
                str(TEST),
                "-o",
                str(executable),
            ],
            check=True,
        )
        subprocess.run([str(executable)], check=True, timeout=120)


if __name__ == "__main__":
    main()
