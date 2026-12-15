"""The Grace Hopper atomic buffer falls back to pinned host memory.

Compiles the allocation and free blocks of UcclProxy from uccl_proxy.cpp with
USE_GRACE_HOPPER against CPU doubles. The registration itself needs a GH200.
"""

import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src" / "uccl_proxy.cpp"

PROGRAM = r"""
#include <cstddef>
#include <cstdio>
#include <string>

#define cudaHostAllocMapped 2
#define kAtomicBufferSize 81960

std::string calls;
char storage;
bool registrable;

bool can_register_managed_memory_for_atomics(int) { return registrable; }
void cudaMallocManaged(void** p, size_t) { calls += "managed "; *p = &storage; }
void cudaHostAlloc(void** p, size_t, int) { calls += "host "; *p = &storage; }
void cudaFree(void*) { calls += "free"; }
void cudaFreeHost(void*) { calls += "free_host"; }

std::string run(bool can_register) {
  registrable = can_register;
  calls.clear();
  void* atomic_buffer_ptr_ = nullptr;
  bool atomic_buffer_is_host_allocated_ = false;
  int const thread_idx_ = 0, device_index_ = 0;
@ALLOCATE@
@FREE@
    atomic_buffer_ptr_ = nullptr;
  }
  return calls;
}

int main() {
  int failures = 0;
  auto check = [&](bool can_register, std::string const& expected) {
    std::string const got = run(can_register);
    if (got == expected) return;
    std::fprintf(stderr, "registrable=%d: expected '%s', got '%s'\n",
                 can_register, expected.c_str(), got.c_str());
    ++failures;
  };
  check(true, "managed free");
  check(false, "host free_host");
  return failures;
}
"""


def block(text, start, end):
    begin = text.index(start)
    return text[begin : text.index(end, begin)]


class Gh200AtomicBufferTest(unittest.TestCase):
    def test_unregistrable_managed_memory_uses_pinned_host_memory(self):
        compiler = shlex.split(os.environ.get("CXX", "g++"))
        if shutil.which(compiler[0]) is None:
            self.skipTest("no C++ compiler")
        text = SOURCE.read_text()
        program = PROGRAM.replace(
            "@ALLOCATE@",
            block(
                text,
                "#ifdef USE_LIBFABRIC_CXI\n    cudaMalloc(&atomic_buffer_ptr_",
                "    cudaMemset(atomic_buffer_ptr_",
            ),
        ).replace(
            "@FREE@",
            block(
                text,
                "if (thread_idx_ == 0 && atomic_buffer_ptr_) {",
                "    atomic_buffer_ptr_ = nullptr;",
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "atomic_buffer.cpp"
            binary = Path(tmp) / "atomic_buffer"
            source.write_text(program)
            subprocess.run(
                compiler
                + ["-std=c++17", "-DUSE_GRACE_HOPPER", str(source), "-o", str(binary)],
                check=True,
            )
            result = subprocess.run([str(binary)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
