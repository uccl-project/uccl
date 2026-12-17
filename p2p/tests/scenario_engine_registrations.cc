// Run with UCCL_P2P_TRANSPORT=nccl and one visible CUDA device.
#include "uccl_engine.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <cuda_runtime_api.h>

static constexpr size_t kBytes = 8192;

static void cuda_ok(cudaError_t result) {
  if (result != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(result));
}

static uccl_mr_t register_buffer(uccl_engine_t* engine, void* data) {
  uccl_mr_t mr;
  if (uccl_engine_reg(engine, reinterpret_cast<uintptr_t>(data), kBytes, mr))
    throw std::runtime_error("registration failed");
  return mr;
}

static bool exported(uccl_engine_t* engine, void* data) {
  char bytes[IPC_INFO_SIZE];
  bool has_ipc = false;
  int rc = uccl_engine_get_ipc_info(engine, reinterpret_cast<uintptr_t>(data),
                                    bytes, &has_ipc);
  if (rc == 0 && !has_ipc) throw std::runtime_error("expected CUDA IPC export");
  return rc == 0;
}

int main() {
  try {
    void *src = nullptr, *dst = nullptr;
    cuda_ok(cudaMalloc(&src, kBytes));
    cuda_ok(cudaMalloc(&dst, kBytes));
    auto* a = uccl_engine_create(1, false);
    auto* b = uccl_engine_create(1, false);
    auto from = register_buffer(a, src);
    auto to = register_buffer(b, dst);
    if (exported(a, dst) || exported(b, src))
      throw std::runtime_error("foreign registration exported");

    // A same-process scalar transfer resolves its peer by address.
    char* metadata = nullptr;
    if (uccl_engine_get_metadata(b, &metadata))
      throw std::runtime_error("metadata failed");
    std::string peer = metadata;
    delete[] metadata;
    auto colon = peer.rfind(':', peer.rfind('?'));
    auto ip = peer.substr(0, colon);
    if (ip.front() == '[') ip = ip.substr(1, ip.size() - 2);
    auto* conn = uccl_engine_connect(a, ip.c_str(), "0",
                                     std::stoi(peer.substr(colon + 1)), true);
    if (!uccl_engine_conn_is_local(conn))
      throw std::runtime_error("local connection failed");
    cuda_ok(cudaMemset(src, 0x75, kBytes));
    cuda_ok(cudaMemset(dst, 0, kBytes));
    cuda_ok(cudaDeviceSynchronize());
    FifoItem slot{};
    slot.addr = reinterpret_cast<uintptr_t>(dst);
    uint64_t transfer = 1;
    slot.size = kBytes + 1;
    if (uccl_engine_read(conn, from, src, kBytes, slot, &transfer) == 0 ||
        transfer != 0)
      throw std::runtime_error("invalid read extent accepted or ID retained");
    slot.size = kBytes;
    if (uccl_engine_write(conn, from, src, kBytes, slot, &transfer))
      throw std::runtime_error("same-process write failed");
    uccl_engine_mr_destroy(a, from);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!uccl_engine_xfer_status(conn, transfer)) {
      if (std::chrono::steady_clock::now() > deadline)
        throw std::runtime_error("write timed out");
    }
    std::array<unsigned char, kBytes> result{};
    cuda_ok(cudaMemcpy(result.data(), dst, kBytes, cudaMemcpyDeviceToHost));
    if (!std::all_of(result.begin(), result.end(),
                     [](auto byte) { return byte == 0x75; }))
      throw std::runtime_error("wrong write payload");
    if (exported(a, src) || !exported(b, dst))
      throw std::runtime_error("released the wrong registration");

    auto first = register_buffer(a, dst);
    auto second = register_buffer(a, dst);
    uccl_engine_mr_destroy(a, second);
    if (!exported(a, dst) || !exported(b, dst))
      throw std::runtime_error("live alias disappeared");
    uccl_engine_mr_destroy(a, first);
    char fifo[FIFO_SIZE];
    if (uccl_engine_prepare_fifo(a, first, dst, kBytes, fifo) == 0 ||
        exported(a, dst))
      throw std::runtime_error("retired registration still advertised");
    from = register_buffer(a, src);
    if (uccl_engine_prepare_fifo(b, to, dst, kBytes, fifo))
      throw std::runtime_error("peer FIFO disappeared");
    uccl_engine_destroy(b);
    transfer = 1;
    if (uccl_engine_write(conn, from, src, kBytes, slot, &transfer) == 0 ||
        transfer != 0)
      throw std::runtime_error("expired write target accepted or ID retained");
    uccl_engine_conn_destroy(conn);
    uccl_engine_destroy(a);
    cuda_ok(cudaFree(dst));
    cuda_ok(cudaFree(src));
    return 0;
  } catch (std::exception const& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
