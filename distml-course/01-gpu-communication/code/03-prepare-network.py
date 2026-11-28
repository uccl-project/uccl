"""Adapt the pinned GPUNetIO sample to the matched DistML experiment.

Run in a directory containing gpunetio/ and the course benchmark source files.
Upstream files retain their BSD-3-Clause notices. No installed library is edited.
"""

from pathlib import Path
import shutil

root = Path("gpunetio")
sample = root / "examples/gpunetio_verbs_put_bw"
p = sample / "gpunetio_verbs_put_bw_sample.cpp"
s = p.read_text()
s = s.replace(
    '#include "verbs_common.h"',
    '#include "verbs_common.h"\nextern "C" void distml_prepare(verbs_resources*);\nextern "C" void distml_cleanup();',
)
start = s.index("int message_size[")
end = s.index(";", start) + 1
s = s[:start] + 'int message_size[1] = {atoi(getenv("DISTML_BYTES"))};' + s[end:]
s = s.replace("NUM_MSG_SIZE", "1")
# Both sender and receiver must use HBM. The unmodified sample defaults to a
# CPU receive buffer, which would not be a GPU-to-GPU measurement.
s = s.replace(
    "const bool gpu_buffers = !resources->cfg->is_server || resources->cfg->enable_data_direct;",
    "const bool gpu_buffers = true;",
)
s = s.replace(
    "const bool gpu_buffers = !resources->cfg->is_server || data_direct;",
    "const bool gpu_buffers = true;",
)
s = s.replace("if (resources->cfg->enable_data_direct) {", "if (true) {")
s = s.replace(
    "IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_RELAXED_ORDERING",
    "IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE",
)
# QP connection is immediately followed by each side's distinct next phase.
s = s.replace(
    "    /* Gracefully terminate app if ctrlc */",
    "    distml_prepare(&resources);\n\n    /* Gracefully terminate app if ctrlc */",
)
s = s.replace(
    "    cuda_ret = cudaStreamCreateWithFlags",
    "    distml_prepare(&resources);\n\n    cuda_ret = cudaStreamCreateWithFlags",
)
s = s.replace("server_cleanup:\n", "server_cleanup:\n    distml_cleanup();\n")
s = s.replace("client_cleanup:\n", "client_cleanup:\n    distml_cleanup();\n")
# Resource allocation and validation use the actual number of producers.
s = s.replace(
    "resources.cuda_threads = cfg->cuda_threads;",
    'resources.cuda_threads = atoi(getenv("DISTML_WARPS"));',
)
p.write_text(s)
shutil.copyfile("03-network-kernel.cu", sample / "gpunetio_verbs_put_bw_kernel.cu")
shutil.copyfile("03-queues.cuh", sample / "03-queues.cuh")
make = sample / "Makefile"
s = make.read_text()
s = s.replace(
    "INCLUDE_DIR =",
    "INCLUDE_DIR = -I$(TOP_DIR)/../mscclpp/include -I$(TOP_DIR)/../nccl/build/include -I$(TOP_DIR)/../nccl/src/include",
)
s = s.replace("-std=c++17 -fPIC", "-O3 -pthread -std=c++17 -fPIC")
s = s.replace("-std=c++17 -arch=", "-O3 -Xcompiler -pthread -std=c++17 -arch=")
s = s.replace("$(INCLUDE_DIR) -o $@", "$(INCLUDE_DIR) -Xcompiler -pthread -o $@")
make.write_text(s)
