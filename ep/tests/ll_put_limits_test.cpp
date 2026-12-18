// Host-only replay of the per-expert split in the low-latency dispatch kernel:
// every put must fit the 24-bit length and the token count field of the
// transport. No GPU needed.
#include "ll_put_limits.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

int failures = 0;

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      ++failures;                                                           \
    }                                                                       \
  } while (0)

// The loop of dispatch() in internode_ll.cu: returns the number of puts and
// checks every one of them. `max_tokens` is the largest token count the
// transport can announce in one put.
int replay(uint32_t total_tokens, uint64_t bytes_per_token,
           bool receiver_barrier, uint32_t max_tokens) {
  uint32_t const per_put =
      uccl::ll_max_tokens_per_put(bytes_per_token, receiver_barrier);
  CHECK(per_put > 0);
  if (per_put == 0) return 0;
  int puts = 0;
  uint32_t sent = 0;
  for (uint32_t first = 0; first < total_tokens; first += per_put) {
    uint32_t const left = total_tokens - first;
    uint32_t const in_put = left < per_put ? left : per_put;
    CHECK(in_put >= 1);
    CHECK(in_put <= max_tokens);
    CHECK(static_cast<uint64_t>(in_put) * bytes_per_token <=
          uccl::kLLPutBytesMax);
    sent += in_put;
    ++puts;
  }
  CHECK(sent == total_tokens);
  return puts;
}

// NVFP4, hidden 2048: 16 (header) + (2048 / 2 + 2048 / 16 + 15) / 16 * 16.
constexpr uint64_t kNvfp4Hidden2048 = 16 + 1152;
// FP8, hidden 2048, 16 float scales: 16 + 2048 + 16 * 4.
constexpr uint64_t kFp8Hidden2048 = 16 + 2048 + 64;
// BF16, hidden 7168.
constexpr uint64_t kBf16Hidden7168 = 16 + 7168 * 2;

void test_token_field_caps_the_split() {
  // The byte budget alone would allow 14364 tokens in the first put, more than
  // the 13-bit count that put_nbi_warp checks (8191).
  CHECK(uccl::kLLPutBytesMax / kNvfp4Hidden2048 == 14364);
  CHECK(uccl::ll_max_tokens_per_put(kNvfp4Hidden2048, false) == 8191);
  CHECK(replay(16384, kNvfp4Hidden2048, false, 8191) == 3);

  // With the receiver barrier the count also has to fit the 12-bit field of
  // the write immediate: 4096 FP8 tokens fit the bytes but not the field.
  CHECK(uccl::kLLPutBytesMax / kFp8Hidden2048 > 4096);
  CHECK(uccl::ll_max_tokens_per_put(kFp8Hidden2048, false) == 7884);
  CHECK(replay(4096, kFp8Hidden2048, false, 8191) == 1);
  CHECK(uccl::ll_max_tokens_per_put(kFp8Hidden2048, true) == 4095);
  CHECK(replay(4096, kFp8Hidden2048, true, 4095) == 2);
}

void test_byte_budget_still_applies() {
  CHECK(uccl::ll_max_tokens_per_put(kBf16Hidden7168, false) == 1168);
  CHECK(uccl::ll_max_tokens_per_put(kBf16Hidden7168, true) == 1168);
  CHECK(replay(5000, kBf16Hidden7168, false, 8191) == 5);
  CHECK(replay(5000, kBf16Hidden7168, true, 4095) == 5);
}

void test_degenerate_sizes() {
  CHECK(uccl::ll_max_tokens_per_put(0, false) == 0);
  CHECK(uccl::ll_max_tokens_per_put(uccl::kLLPutBytesMax, false) == 1);
  CHECK(uccl::ll_max_tokens_per_put(uccl::kLLPutBytesMax + 1, false) == 0);
  CHECK(uccl::ll_max_tokens_per_put(1, false) == 8191);
  CHECK(uccl::ll_max_tokens_per_put(1, true) == 4095);
}

void test_sweep() {
  uint32_t const totals[] = {1, 4095, 4096, 8191, 8192, 16384, 20000};
  for (uint64_t bytes = 16; bytes <= 65536; bytes += 16) {
    for (uint32_t total : totals) {
      replay(total, bytes, false, uccl::kLLPutTokensMax);
      replay(total, bytes, true, uccl::kLLPutTokensMaxReceiverBarrier);
    }
  }
}

}  // namespace

int main() {
  test_token_field_caps_the_split();
  test_byte_budget_still_applies();
  test_degenerate_sizes();
  test_sweep();
  if (failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return EXIT_FAILURE;
  }
  std::puts("ll_put_limits_test: all checks passed");
  return EXIT_SUCCESS;
}
