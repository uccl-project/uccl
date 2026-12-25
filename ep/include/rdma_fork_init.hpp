#ifndef RDMA_FORK_INIT_HPP
#define RDMA_FORK_INIT_HPP

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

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
