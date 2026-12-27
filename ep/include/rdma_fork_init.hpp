#ifndef RDMA_FORK_INIT_HPP
#define RDMA_FORK_INIT_HPP

#include <infiniband/verbs.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unistd.h>

// Initialize libibverbs fork tracking once before any other verbs call in
// UCCL-EP so registered host pages are marked MADV_DONTFORK across fork(),
// protecting parent RDMA DMA mappings from copy-on-write remapping (#895).
inline int ensure_ibv_fork_init() {
  static std::once_flag once;
  static int init_rc = 0;
  std::call_once(once, []() {
    init_rc = ibv_fork_init();
    if (init_rc != 0) {
      std::fprintf(stderr,
                   "[RDMA] WARNING: ibv_fork_init() failed: %s (%d); "
                   "registered pages may not survive fork()\n",
                   std::strerror(init_rc), init_rc);
    }
  });
  return init_rc;
}

inline size_t ibv_fork_safe_page_size() {
  long const ps = ::sysconf(_SC_PAGESIZE);
  if (ps > 0) {
    size_t const page = static_cast<size_t>(ps);
    if (page >= sizeof(void*) && (page & (page - 1)) == 0) return page;
  }
  return 4096u;
}

// Allocate zeroed host memory on dedicated OS page boundaries with a
// page-multiple size so ibv_reg_mr()'s page-granularity MADV_DONTFORK tracking
// never unmaps adjacent glibc heap metadata or objects in forked child
// processes (#895). Release with std::free() only after ibv_dereg_mr().
inline void* alloc_ibv_fork_safe_host_buf(size_t bytes) {
  size_t const ps = ibv_fork_safe_page_size();
  size_t const non_zero = bytes > 0 ? bytes : ps;
  if (non_zero > SIZE_MAX - (ps - 1)) return nullptr;
  size_t const aligned_bytes = (non_zero + ps - 1) & ~(ps - 1);
  void* p = nullptr;
  if (::posix_memalign(&p, ps, aligned_bytes) != 0 || !p) return nullptr;
  std::memset(p, 0, aligned_bytes);
  return p;
}

#endif  // RDMA_FORK_INIT_HPP
