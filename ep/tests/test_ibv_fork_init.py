"""UCCL-EP initializes libibverbs fork tracking and page-isolates host MRs (#895)."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest

EP = Path(__file__).resolve().parents[1]

HARNESS_CPP = r"""#include <infiniband/verbs.h>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <unistd.h>
enum ibv_atomic_cap { IBV_ATOMIC_NONE = 0, IBV_ATOMIC_HCA = 1 };
enum { IBV_ACCESS_LOCAL_WRITE = 1, IBV_ACCESS_REMOTE_WRITE = 2, IBV_ACCESS_REMOTE_READ = 4,
       IBV_ACCESS_REMOTE_ATOMIC = 8, IBV_ACCESS_RELAXED_ORDERING = 1 << 20 };
struct ibv_device { char name[16]; };
struct ibv_context { ibv_device* device; }; struct ibv_pd { ibv_context* context; };
struct ibv_qp { uint32_t qp_num; }; struct ibv_mr { void* addr; size_t length; uint32_t lkey, rkey; };
struct ibv_sge { uint64_t addr; uint32_t length, lkey; };
struct ibv_recv_wr { uint64_t wr_id; ibv_recv_wr* next; ibv_sge* sg_list; int num_sge; };
struct ibv_device_attr { ibv_atomic_cap atomic_cap; };
@INC@
using cudaError_t = int;
constexpr int cudaSuccess = 0, RECEIVER_BATCH_SIZE = 16, kSenderAckQueueDepth = 128;
constexpr size_t kAtomicBufferSize = 4096;
static inline uint64_t make_wr_id(uint32_t t, uint32_t s) { return (uint64_t(t) << 32) | s; }
struct ProxyCtx {
  static constexpr size_t kMaxAtomicOps = 1024;
  ibv_context* context = nullptr; ibv_pd* pd = nullptr; ibv_qp *ack_qp = nullptr, *recv_ack_qp = nullptr;
  uint64_t* atomic_old_values_buf = nullptr; ibv_mr* atomic_old_values_mr = nullptr; uint32_t tag = 1;
  @ACK_FIELDS@
};
static int cudaSetDevice(int) { return 0; }
static int cudaMalloc(void** p, size_t n) { return (*p = std::malloc(n)) ? 0 : 1; }
static int cudaMallocManaged(void** p, size_t n) { return cudaMalloc(p, n); }
static int cudaMemset(void* p, int v, size_t n) { std::memset(p, v, n); return 0; }
static int cudaFree(void* p) { std::free(p); return 0; }
static ibv_device g_dev = {"mlx5_0"}, *g_devs[2] = {&g_dev, nullptr};
static std::atomic<int> g_fork_calls{0}, g_early_verbs{0}, g_dev_calls{0};
static std::atomic<bool> g_fork_done{false};
static int g_fork_rc = 0, g_sleep_ms = 0;
static std::mutex g_mu;
static std::vector<std::pair<uintptr_t, size_t>> g_mrs;
extern "C" int ibv_fork_init(void) {
  g_fork_calls.fetch_add(1);
  if (g_sleep_ms) std::this_thread::sleep_for(std::chrono::milliseconds(g_sleep_ms));
  g_fork_done.store(true, std::memory_order_release); return g_fork_rc;
}
static void touch() { if (!g_fork_done.load(std::memory_order_acquire)) g_early_verbs.fetch_add(1); }
static ibv_device** ibv_get_device_list(int* n) { touch(); ++g_dev_calls; if (n) *n = 1; return g_devs; }
static void ibv_free_device_list(ibv_device**) {}
static char const* ibv_get_device_name(ibv_device* d) { return d->name; }
static ibv_context* ibv_open_device(ibv_device* d) { touch(); return new ibv_context{d}; }
static int ibv_close_device(ibv_context* c) { delete c; return 0; }
static int ibv_query_device(ibv_context*, ibv_device_attr* a) { touch(); a->atomic_cap = IBV_ATOMIC_HCA; return 0; }
static ibv_pd* ibv_alloc_pd(ibv_context* c) { touch(); return new ibv_pd{c}; }
static int ibv_dealloc_pd(ibv_pd* p) { delete p; return 0; }
static ibv_mr* ibv_reg_mr(ibv_pd*, void* a, size_t n, int) {
  touch(); std::lock_guard<std::mutex> lk(g_mu); g_mrs.emplace_back(reinterpret_cast<uintptr_t>(a), n);
  return new ibv_mr{a, n, 0x1234u, 0x5678u};
}
static ibv_mr* ibv_reg_mr_iova2(ibv_pd* p, void* a, size_t n, uint64_t, unsigned int f) { return ibv_reg_mr(p, a, n, int(f)); }
static int ibv_dereg_mr(ibv_mr* m) { delete m; return 0; }
static int ibv_post_recv(ibv_qp*, ibv_recv_wr*, ibv_recv_wr**) { touch(); return 0; }
static std::vector<int> selected_rdma_device_indices(ibv_device**, int n, bool) {
  std::vector<int> v(n); for (int i = 0; i < n; ++i) v[i] = i; return v;
}
@GPU_RO@
@PROBES@
@INIT_PROLOGUE@
  ibv_free_device_list(dev_list);
  (void)gpu_buf; (void)bytes; (void)rank; (void)thread_idx; (void)device_index; (void)nic_affinity_rank;
}
@REG_ACK@
@POST_ACK@
static void post_receive_buffer_for_imm(ProxyCtx&) {}
struct PeerMeta { std::string ip; };
struct FakeRing { ibv_qp* ack_qp = nullptr; ibv_mr* ack_mr = nullptr; uint64_t ack_buf[RECEIVER_BATCH_SIZE] = {}; };
struct Proxy {
  struct Config { int rank = 1, num_nodes = 0, num_ranks = 0; bool use_normal_mode = false; } cfg_;
  FakeRing ring; ProxyCtx ctx_; std::vector<PeerMeta> peers_;
  std::vector<std::unique_ptr<ProxyCtx>> ctxs_for_all_ranks_;
  @PROXY_FIELDS@
  bool use_cxi_transport() const { return false; }
  void init_common() { @ATOMIC_BUF@ } void init_remote(); void run_dual();
};
static bool is_normal_mode_remote_peer(Proxy::Config const&, int, int) { return true; }
@INIT_REMOTE@
@RUN_DUAL@
}
static int check_mr_isolation(bool dual) {
  size_t const ps = ::sysconf(_SC_PAGESIZE) > 0 ? size_t(::sysconf(_SC_PAGESIZE)) : 4096u;
  ProxyCtx probe{}; per_thread_rdma_init(probe, nullptr, 4096, 0, 0, 0, 0);
  ibv_context* ctx = ibv_open_device(&g_dev); ibv_pd* pd = ibv_alloc_pd(ctx);
  ibv_qp ack_qp{1}, recv_qp{2}; std::vector<void*> neighbors;
  auto spray = [&] { for (int i = 0; i < 32; ++i) if (void* m = std::malloc(64)) neighbors.push_back(m); };
  { std::lock_guard<std::mutex> lk(g_mu); g_mrs.clear(); } spray();
  auto proxy = std::make_unique<Proxy>(); void* const raw_proxy = proxy.get(); neighbors.push_back(raw_proxy);
  proxy->ctx_.pd = pd; proxy->peers_ = {{"10.0.0.1"}, {"10.0.0.2"}, {"10.0.0.2"}, {"10.0.0.3"}};
  size_t const n_ranks = dual ? proxy->peers_.size() : 1u;
  for (size_t i = 0; i < n_ranks; ++i) {
    proxy->ctxs_for_all_ranks_.push_back(std::make_unique<ProxyCtx>());
    auto& r = *proxy->ctxs_for_all_ranks_[i]; r.pd = pd; r.ack_qp = &ack_qp; r.recv_ack_qp = &recv_qp;
  }
  spray(); if (dual) proxy->run_dual(); else proxy->init_remote(); spray();
  int rc = g_mrs.size() == (dual ? 4u : 3u) ? 0 : 30;
  for (auto [base, len] : g_mrs) {
    if (base % ps != 0) rc = 31;
    uintptr_t const hi = (base + len + ps - 1) & ~(ps - 1);
    for (void* nb : neighbors) if ((reinterpret_cast<uintptr_t>(nb) & ~(ps - 1)) >= base && (reinterpret_cast<uintptr_t>(nb) & ~(ps - 1)) < hi) rc = 32;
  }
  for (auto& c : proxy->ctxs_for_all_ranks_) if (c && c->ack_recv_mr) { ibv_dereg_mr(c->ack_recv_mr); @FREE_RECV@ }
  ibv_dereg_mr(proxy->ring.ack_mr);
  ibv_dereg_mr(proxy->ctx_.atomic_old_values_mr); std::free(proxy->ctx_.atomic_old_values_buf); @CLEANUP@
  proxy.reset(); for (void* nb : neighbors) if (nb != raw_proxy) std::free(nb);
  ibv_dealloc_pd(pd); ibv_close_device(ctx); return rc;
}
int main(int argc, char** argv) {
  std::string const m = argc > 1 ? argv[1] : "has_any_nic";
  if (m == "has_any_nic" && !has_any_nic()) return 10;
  else if (m == "rdma" && !can_register_gpu_memory_for_rdma(0, 4096)) return 11;
  else if (m == "atomics" && !can_register_gpu_memory_for_atomics(0)) return 12;
  else if (m == "managed" && !can_register_managed_memory_for_atomics(0)) return 13;
  else if (m == "per_thread") { ProxyCtx c{}; per_thread_rdma_init(c, nullptr, 4096, 0, 0, 0, 0); }
  else if (m == "race") {
    g_sleep_ms = 15; std::vector<std::thread> ts;
    for (int i = 0; i < 6; ++i) ts.emplace_back([i] { if (i % 2) { ProxyCtx c{}; per_thread_rdma_init(c, nullptr, 4096, i, i, 0, 0); } else can_register_gpu_memory_for_rdma(i, 4096); });
    for (auto& t : ts) t.join();
  } else if (m == "einval") { g_fork_rc = EINVAL; if (!has_any_nic()) return 14; }
  else if (m == "mr_isolation") {
    if (int rc = check_mr_isolation(false)) return rc;
    if (int rc = check_mr_isolation(true)) return rc;
  }
  return (g_fork_calls == 1 && g_early_verbs == 0 && g_dev_calls > 0) ? 0 : 20;
}"""

REAL_FORK_CPP = r"""#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>
static int (*g_real_fork_init)(void);
extern "C" int ibv_fork_init(void) { return g_real_fork_init(); }
#include "rdma_fork_init.hpp"
int main() {
  void* h = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!h) return 77;
  g_real_fork_init = reinterpret_cast<int (*)(void)>(dlsym(h, "ibv_fork_init"));
  auto dontfork = reinterpret_cast<int (*)(void*, size_t)>(dlsym(h, "ibv_dontfork_range"));
  auto dofork = reinterpret_cast<int (*)(void*, size_t)>(dlsym(h, "ibv_dofork_range"));
  if (!g_real_fork_init) return 1;
  int const rc = ensure_ibv_fork_init();
  if (rc != 0 && rc != ENOSYS) return 2;
  constexpr size_t kSizes[3] = {8192, 1024, 128};
  uint64_t *mrs[3] = {}, *heap[4] = {};
  for (int i = 0; i < 4; ++i) {
    if (!(heap[i] = static_cast<uint64_t*>(std::malloc(64)))) return 3;
    heap[i][0] = 0x9e3779b97f4a7c15ULL ^ uint64_t(i);
    if (i < 3) {
      if (!(mrs[i] = static_cast<uint64_t*>(alloc_ibv_fork_safe_host_buf(kSizes[i])))) return 3;
      mrs[i][0] = 0xd1b54a32d192ed03ULL ^ uint64_t(i);
      if (rc == 0 && dontfork && dontfork(mrs[i], kSizes[i]) != 0) return 3;
    }
  }
  pid_t const pid = fork(); if (pid < 0) return 4;
  if (pid == 0) {
    for (int i = 0; i < 4; ++i) { if (heap[i][0] != (0x9e3779b97f4a7c15ULL ^ uint64_t(i))) _exit(11); heap[i][0] ^= 0x55aaULL; std::free(heap[i]); }
    _exit(0);
  }
  int st = 0; if (waitpid(pid, &st, 0) != pid || !WIFEXITED(st) || WEXITSTATUS(st) != 0) return 5;
  for (int i = 0; i < 3; ++i) {
    if (mrs[i][0] != (0xd1b54a32d192ed03ULL ^ uint64_t(i))) return 6;
    if (rc == 0 && dofork && dofork(mrs[i], kSizes[i]) != 0) return 7;
    std::free(mrs[i]);
  }
  for (void* p : heap) std::free(p);
  return 0;
}"""

RULES = """@ACK_FIELDS@\tinclude/proxy_ctx.hpp\t  // ACK receive ring\t  // GPU copy helpers
@GPU_RO@\tsrc/rdma.cpp\tstatic int ep_gpu_mr_ro_flag()\t#ifdef USE_DMABUF
@PROBES@\tsrc/rdma.cpp\tnamespace {\\n\\ntemplate <typename ProbeFn>\tibv_cq* create_per_thread_cq(
@INIT_PROLOGUE@\tsrc/rdma.cpp\tvoid per_thread_rdma_init(\t  cudaSetDevice(device_index);
@REG_ACK@\tsrc/rdma.cpp\tvoid remote_reg_ack_buf(\tvoid remote_send_ack(
@POST_ACK@\tsrc/rdma.cpp\tvoid local_post_ack_buf(ProxyCtx& S, int depth) {\t// Normal mode implementation
@ATOMIC_BUF@\tsrc/proxy.cpp\t  if (!ctx_.atomic_old_values_buf || !ctx_.atomic_old_values_mr) {\t  int num_ranks = ctxs_for_all_ranks_.size();
@RUN_DUAL@\tsrc/proxy.cpp\tvoid Proxy::run_dual() {\t  uint64_t my_tail = 0;"""
MODES = "has_any_nic rdma atomics managed per_thread race einval mr_isolation".split()


class IbvForkInitTest(unittest.TestCase):
    def _build(self, tmp: Path, src: str, extra: list[str]) -> Path:
        cxx = shlex.split(os.environ.get("CXX", "g++"))
        if not shutil.which(cxx[0]):
            self.skipTest("no C++ compiler")
        (tmp / "infiniband").mkdir(exist_ok=True)
        (tmp / "infiniband/verbs.h").write_text('extern "C" int ibv_fork_init(void);\n')
        if (EP / "include/rdma_fork_init.hpp").is_file():
            shutil.copy2(EP / "include/rdma_fork_init.hpp", tmp / "rdma_fork_init.hpp")
        (tmp / "t.cpp").write_text(src)
        w = ["-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread", f"-I{tmp}"]
        cmd = [*cxx, *w, *extra, str(tmp / "t.cpp"), "-o", str(tmp / "t")]
        subprocess.run(cmd, check=True)
        return tmp / "t"

    def test_ep_entry_points_and_host_mr_page_isolation(self):
        rdma = (EP / "src/rdma.cpp").read_text()
        pctx = (EP / "include/proxy_ctx.hpp").read_text()
        phpp = (EP / "include/proxy.hpp").read_text()
        pcpp = (EP / "src/proxy.cpp").read_text()
        inc = '#include "rdma_fork_init.hpp"' if "rdma_fork_init.hpp" in rdma else ""
        has_send = "ack_send_buf_" in phpp
        has_reg_helper = "reg_ack_send_buf" in phpp
        pf = ("uint64_t* ack_send_buf_ = nullptr;" if has_send else "") + (
            " void reg_ack_send_buf(ibv_pd* pd);" if has_reg_helper else ""
        )
        free_recv = (
            "std::free(c->ack_recv_buf);" if "uint64_t* ack_recv_buf" in pctx else ""
        )
        cl = "std::free(proxy->ack_send_buf_);" if has_send else ""
        init_start = (
            "void Proxy::reg_ack_send_buf("
            if "void Proxy::reg_ack_send_buf(" in pcpp
            else "void Proxy::init_remote() {"
        )
        init_remote = pcpp[
            pcpp.index(init_start) : pcpp.index(
                "void Proxy::run_sender() {", pcpp.index(init_start)
            )
        ]
        src = HARNESS_CPP.replace("@INC@", inc).replace("@PROXY_FIELDS@", pf)
        src = (
            src.replace("@FREE_RECV@", free_recv)
            .replace("@CLEANUP@", cl)
            .replace("@INIT_REMOTE@", init_remote)
        )
        for row in RULES.splitlines():
            tag, rel, a, b = row.replace("\\n", "\n").split("\t")
            t = (EP / rel).read_text()
            src = src.replace(tag, t[t.index(a) : t.index(b, t.index(a))])
        drop = {"UCCL_ATOMICS_USE_HOST_MEMORY", "UCCL_IB_HCA", "NCCL_IB_HCA"}
        env = {k: v for k, v in os.environ.items() if k not in drop}
        with tempfile.TemporaryDirectory() as tmp:
            exe = self._build(Path(tmp), src, ["-DUSE_GRACE_HOPPER"])
            for m in MODES:
                with self.subTest(mode=m):
                    r = subprocess.run(
                        [str(exe), m], capture_output=True, text=True, env=env
                    )
                    self.assertEqual(r.returncode, 0, r.stderr)
                    if m == "einval":
                        self.assertIn("ibv_fork_init() failed", r.stderr)

    def test_real_libibverbs_fork_page_isolation(self):
        self.assertTrue((EP / "include/rdma_fork_init.hpp").is_file())
        with tempfile.TemporaryDirectory() as tmp:
            exe = self._build(Path(tmp), REAL_FORK_CPP, ["-ldl"])
            r = subprocess.run([str(exe)], capture_output=True, text=True)
            if r.returncode == 77:
                self.skipTest("libibverbs.so.1 not available")
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
