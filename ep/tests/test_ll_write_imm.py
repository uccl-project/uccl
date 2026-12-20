"""Low-latency RC writes must signal the sender without notifying the receiver.

Compile the RC posting path with a CPU stub for ibv_post_send. A FIFO
sequence number sent as immediate data can look like a barrier or an atomic.
"""

import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

EP = Path(__file__).resolve().parents[1]

PROGRAM = r"""
#include <arpa/inet.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>
#if __has_include("ll_put_limits.hpp")
#include "ll_put_limits.hpp"  // limits the copied block may assert on
#endif

#define __host__
#define __device__
using cudaError_t = int;
constexpr int cudaSuccess = 0;
int cudaDeviceSynchronize() { return 0; }
char const* cudaGetErrorString(int) { return ""; }

enum { IBV_WR_RDMA_WRITE, IBV_WR_RDMA_WRITE_WITH_IMM, IBV_SEND_SIGNALED = 2 };
struct ibv_qp {};
struct ibv_mr {
  void* addr;
  uint32_t lkey;
};
struct ibv_sge {
  uint64_t addr;
  uint32_t length, lkey;
};
struct ibv_send_wr {
  uint64_t wr_id;
  ibv_send_wr* next;
  ibv_sge* sg_list;
  int num_sge, opcode, send_flags;
  uint32_t imm_data;
  struct {
    struct {
      uint64_t remote_addr;
      uint32_t rkey;
    } rdma;
  } wr;
};

@TRANSFER_CMD@

struct ProxyCtx {
  ibv_qp* qp;
  ibv_mr* mr;
  uint64_t remote_addr, remote_len;
  uint32_t remote_rkey;
};

std::vector<uint64_t> posted;
int ibv_post_send(ibv_qp*, ibv_send_wr* wr, ibv_send_wr**) {
  for (; wr; wr = wr->next) {
    if (wr->opcode != IBV_WR_RDMA_WRITE || !(wr->send_flags & IBV_SEND_SIGNALED)) {
      std::fprintf(stderr, "Expected a signaled RDMA write, got opcode=%d flags=%d\n",
                   wr->opcode, wr->send_flags);
      std::exit(1);
    }
    posted.push_back(wr->wr_id);
  }
  return 0;
}

@POST@

int main(int argc, char** argv) {
  uint64_t const first = std::strtoull(argv[1], nullptr, 0);
  ibv_qp qp{};
  ibv_mr mr{};
  std::vector<std::unique_ptr<ProxyCtx>> peers;
  for (int rank = 0; rank < 3; ++rank)
    peers.push_back(
        std::make_unique<ProxyCtx>(ProxyCtx{&qp, &mr, 0x100000, 1 << 20, 7}));

  // Four writes of ring 5 to two peers, as post_gpu_command() numbers them.
  std::vector<uint64_t> ids;
  std::vector<TransferCmd> cmds(4);
  for (int i = 0; i < 4; ++i) {
    ids.push_back((5ull << 32) | ((first + i) & 0xffffffffull));
    cmds[i].cmd_type = CmdType::WRITE;
    cmds[i].dst_rank = 1 + i / 2;
    cmds[i].bytes = 4096;
    cmds[i].req_rptr = i * (4096 >> kWriteAddrShiftLowLatency);
  }
  post_rdma_async_batched_fast_mode(*peers[0], nullptr, 4, ids, cmds, peers, 0,
                                    0);
  // Destination groups can be posted in either order.
  if (!std::is_permutation(ids.begin(), ids.end(), posted.begin(), posted.end())) {
    std::fprintf(stderr, "Expected exactly one signaled write per command ID\n");
    return 1;
  }
  return 0;
}
"""


def block(path, start, end):
    text = (EP / path).read_text()
    begin = text.index(start)
    return text[begin : text.index(end, begin)]


class LowLatencyWriteImmTest(unittest.TestCase):
    def test_one_signaled_plain_write_per_command(self):
        compiler = shlex.split(os.environ.get("CXX", "g++"))
        if shutil.which(compiler[0]) is None:
            self.skipTest("no C++ compiler")
        program = PROGRAM.replace(
            "@TRANSFER_CMD@",
            block("include/ring_buffer.cuh", "enum class CmdType", "struct CopyTask"),
        ).replace(
            "@POST@",
            block(
                "src/rdma.cpp",
                "static void post_rdma_async_batched_fast_mode(",
                "// Wrapper that selects implementation",
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            source, binary = Path(tmp, "test.cpp"), Path(tmp, "test")
            source.write_text(program)
            flags = ["-std=c++17", f"-I{EP / 'include'}"]
            subprocess.run(
                [*compiler, *flags, str(source), "-o", str(binary)], check=True
            )
            # Put the barrier and atomic type bits on a batch tail, then wrap.
            for first in (5, 2**30 - 1, 2**31 - 1, 2**31 + 8191, 2**32 - 2):
                with self.subTest(first=hex(first)):
                    subprocess.run([str(binary), str(first)], check=True)


if __name__ == "__main__":
    unittest.main()
