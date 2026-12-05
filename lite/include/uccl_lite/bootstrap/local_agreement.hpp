#pragma once

// Fixed-size CPU control messages for ranks proven to share a host. Creation,
// mapping agreement and unlinking belong to the caller's existing bootstrap.
// Double-buffered banks keep slot reuse safe under arbitrary rank skew while
// requiring only one cross-rank synchronization round-trip per call.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <unistd.h>

namespace uccl_lite::bootstrap {
class LocalAgreement {
 public:
  static constexpr int maxRanks = 32;
  static constexpr size_t maxBytes = 256;
  struct Identity {
    uint64_t device = 0, inode = 0;
  };

 private:
  static_assert(std::atomic<uint64_t>::is_always_lock_free);
  struct alignas(64) Slot {
    std::atomic<uint64_t> published{0}, consumed{0};
    unsigned char payload[maxBytes]{};
  };
  struct Shared {
    uint64_t magic = 0x5543434c41475232ULL;
    int ranks = 0;
    size_t bytes = 0;
    Slot slots[2][maxRanks];
  };
  int rank_, ranks_;
  size_t bytes_;
  int timeoutMs_;
  uint64_t sequence_ = 0;
  Shared* shared_ = nullptr;
  Identity identity_;
  std::string name_;
  bool owner_ = false;

  LocalAgreement(int rank, int ranks, size_t bytes, int timeoutMs)
      : rank_(rank), ranks_(ranks), bytes_(bytes), timeoutMs_(timeoutMs) {
    if (rank < 0 || rank >= ranks || ranks > maxRanks || !bytes ||
        bytes > maxBytes || timeoutMs <= 0)
      throw std::invalid_argument("invalid local agreement configuration");
  }
  void map(bool create) {
    int fd =
        shm_open(name_.c_str(),
                 O_RDWR | O_CLOEXEC | (create ? O_CREAT | O_EXCL : 0), 0600);
    if (fd < 0) throw std::runtime_error("local agreement shm_open failed");
    owner_ = create;
    bool ok = !create || !ftruncate(fd, sizeof(Shared));
    struct stat info {};
    ok = ok && !fstat(fd, &info) && info.st_size == sizeof(Shared);
    void* ptr = ok ? mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE,
                          MAP_SHARED, fd, 0)
                   : MAP_FAILED;
    close(fd);
    if (ptr == MAP_FAILED)
      throw std::runtime_error("local agreement mapping failed");
    shared_ = static_cast<Shared*>(ptr);
    identity_ = {uint64_t(info.st_dev), uint64_t(info.st_ino)};
    if (create) {
      new (shared_) Shared;
      shared_->ranks = ranks_;
      shared_->bytes = bytes_;
    } else if (shared_->magic != 0x5543434c41475232ULL ||
               shared_->ranks != ranks_ || shared_->bytes != bytes_) {
      throw std::runtime_error("local agreement mapping identity mismatch");
    }
  }
  void wait(std::atomic<uint64_t> const& word, uint64_t expected,
            std::chrono::steady_clock::time_point deadline) const {
    unsigned spins = 0;
    while (word.load(std::memory_order_acquire) < expected) {
#if defined(__x86_64__)
      __builtin_ia32_pause();
#endif
      if (++spins % 131072 == 0) {
        if (std::chrono::steady_clock::now() >= deadline)
          throw std::runtime_error("local agreement timed out");
        std::this_thread::yield();
      }
    }
  }

 public:
  static std::unique_ptr<LocalAgreement> create(int ranks, size_t bytes,
                                                int timeoutMs = 30000) {
    auto p = std::unique_ptr<LocalAgreement>(
        new LocalAgreement(0, ranks, bytes, timeoutMs));
    uint64_t nonce;
    if (getrandom(&nonce, sizeof(nonce), 0) != sizeof(nonce))
      throw std::runtime_error("local agreement random identity failed");
    p->name_ = "/uccl-lite-agreement-" + std::to_string(getpid()) + "-" +
               std::to_string(nonce);
    p->map(true);
    return p;
  }
  static std::unique_ptr<LocalAgreement> attach(char const* name, int rank,
                                                int ranks, size_t bytes,
                                                int timeoutMs = 30000) {
    auto p = std::unique_ptr<LocalAgreement>(
        new LocalAgreement(rank, ranks, bytes, timeoutMs));
    p->name_ = name;
    p->map(false);
    return p;
  }
  LocalAgreement(LocalAgreement const&) = delete;
  LocalAgreement& operator=(LocalAgreement const&) = delete;
  ~LocalAgreement() {
    unlink();
    if (shared_) munmap(shared_, sizeof(Shared));
  }
  void unlink() {
    if (owner_) {
      shm_unlink(name_.c_str());
      owner_ = false;
    }
  }
  std::string const& name() const { return name_; }
  Identity identity() const { return identity_; }
  void allGather(void const* local, void* output) {
    if (sequence_ == UINT64_MAX)
      throw std::runtime_error("local agreement sequence exhausted");
    auto deadline = std::chrono::steady_clock::now() +
                    std::chrono::milliseconds(timeoutMs_);
    uint64_t sequence = ++sequence_;
    size_t bank = size_t(sequence & 1);
    // Ensure every reader retired this bank from two generations ago before
    // reuse.
    if (sequence > 2) {
      uint64_t prev = sequence - 2;
      for (int rank = 0; rank < ranks_; ++rank)
        wait(shared_->slots[bank][rank].consumed, prev, deadline);
    }
    auto& mine = shared_->slots[bank][rank_];
    std::memcpy(mine.payload, local, bytes_);
    mine.published.store(sequence, std::memory_order_release);
    for (int rank = 0; rank < ranks_; ++rank) {
      auto& slot = shared_->slots[bank][rank];
      wait(slot.published, sequence, deadline);
      std::memcpy(static_cast<unsigned char*>(output) + rank * bytes_,
                  slot.payload, bytes_);
    }
    mine.consumed.store(sequence, std::memory_order_release);
  }
  void barrier() {
    if (sequence_ == UINT64_MAX)
      throw std::runtime_error("local agreement sequence exhausted");
    auto deadline = std::chrono::steady_clock::now() +
                    std::chrono::milliseconds(timeoutMs_);
    uint64_t sequence = ++sequence_;
    size_t bank = size_t(sequence & 1);
    if (sequence > 2) {
      uint64_t prev = sequence - 2;
      for (int rank = 0; rank < ranks_; ++rank)
        wait(shared_->slots[bank][rank].consumed, prev, deadline);
    }
    auto& mine = shared_->slots[bank][rank_];
    mine.published.store(sequence, std::memory_order_release);
    for (int rank = 0; rank < ranks_; ++rank)
      wait(shared_->slots[bank][rank].published, sequence, deadline);
    mine.consumed.store(sequence, std::memory_order_release);
  }
};
}  // namespace uccl_lite::bootstrap
