#!/usr/bin/env python3
"""Compile the RDMA retransmission paths against host doubles and a lossy link."""

import os
import pathlib
import shlex
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
TEST = ROOT / "collective/tests/rdma_retransmit_test.cc"
RDMA = "collective/rdma/"

# Sections compiled verbatim, as (source, where it starts, where it ends).
SECTIONS = {
    "csn.inc": (
        "include/util/util.h",
        "#define UINT_CSN_BIT",
        "struct alignas(64) PollCtx",
    ),
    "pcb.inc": (
        RDMA + "pcb.h",
        "  // Next sequence number to be sent.",
        "\n};\n\n}  // namespace uccl",
    ),
    "recv_size.inc": (
        RDMA + "transport_config.h",
        "static uint32_t kRetrChunkSize =",
        "\n\n",
    ),
    "retr_hdr.inc": (
        RDMA + "rdma_io.h",
        "struct __attribute__((packed)) retr_chunk_hdr {",
        "/**\n * @brief Buffer pool for retransmission chunks",
    ),
    "remote_ctx.inc": (
        RDMA + "rdma_io.h",
        "struct RemoteRDMAContext {",
        "enum ReqType",
    ),
    "rx_tracking.inc": (RDMA + "rdma_io.h", "class RXTracking {", "class TXTracking {"),
    "imm_data.inc": (
        RDMA + "transport.h",
        "class IMMData {",
        "/**\n * @brief RDMA context for a remote peer",
    ),
    "mtu.inc": (
        RDMA + "transport.h",
        "  // MTU of this device in bytes.",
        "  // GID Index of the device",
    ),
    "send_peer.inc": (
        RDMA + "transport.cc",
        "    // Send ctrl qpn and our peer id to remote peer.",
        "    // Wait until our turn to use bootstrap fd.",
    ),
    "recv_peer.inc": (
        RDMA + "transport.cc",
        "    if (!rdma_ctx->rc_mode()) {\n      auto ctrl_qpn =",
        "\n    }\n",
    ),
    "send.inc": (
        RDMA + "transport.cc",
        "bool RDMAContext::senderCC_tx_message(",
        "bool RDMAContext::senderCC_tx_write(",
    ),
    "retransmit.inc": (
        RDMA + "transport.cc",
        "RDMAContext::RetransmitResult RDMAContext::try_retransmit_chunk(",
        "void RDMAContext::rx_credit(",
    ),
    "sack_hdr.inc": (
        RDMA + "rdma_io.h",
        "struct __attribute__((packed)) UcclSackHdr {",
        "/**\n * @brief UCCL Pull Packet Header",
    ),
    "craft_ack.inc": (
        RDMA + "transport.cc",
        "void RDMAContext::craft_ack(",
        "void RDMAContext::__retransmit_for_flow(",
    ),
    "receive_ack.inc": (
        RDMA + "transport.cc",
        "template <typename T>\nvoid RDMAContext::uc_rx_ack(",
        "\n}\n",
    ),
    "receive_original.inc": (
        RDMA + "transport.cc",
        "template <typename T>\nvoid RDMAContext::uc_rx_chunk(",
        "void RDMAContext::try_post_acks(",
    ),
    "receive.inc": (
        RDMA + "transport.cc",
        "void RDMAContext::try_update_csn(",
        "template <typename T>\nvoid RDMAContext::rc_rx_chunk(",
    ),
}


def main():
    with tempfile.TemporaryDirectory(prefix="uccl-rdma-retransmit-") as directory:
        tmp = pathlib.Path(directory)
        for name, (source, start, end) in SECTIONS.items():
            # index() fails the test if a boundary no longer exists.
            text = (ROOT / source).read_text()
            begin = text.index(start)
            (tmp / name).write_text(text[begin : text.index(end, begin)])
        executable = tmp / "rdma_retransmit_test"
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        subprocess.run(
            compiler
            + ["-std=c++17", "-g", "-O1", "-DCPU_MEMORY", "-I", str(tmp)]
            + ["-I", str(ROOT / "include"), str(TEST), "-o", str(executable)],
            check=True,
        )
        subprocess.run([str(executable)], check=True, timeout=120)


if __name__ == "__main__":
    main()
