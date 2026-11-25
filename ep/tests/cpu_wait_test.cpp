#include "cpu_wait.hpp"
#include <cassert>
#include <chrono>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

char const kTimeout[] = "DeepEP error: timeout (dispatch CPU)";

// What the wait threw, and how long it took to throw it.
std::pair<std::string, double> wait_error(std::string const& stream_error,
                                          int timeout_secs) {
  auto const start = std::chrono::steady_clock::now();
  std::string what;
  try {
    wait_for_gpu_counts([] { return false; }, [&] { return stream_error; },
                        timeout_secs, kTimeout);
  } catch (std::runtime_error const& e) {
    what = e.what();
  }
  return {what, std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              start)
                    .count()};
}

void test_counts_that_arrive_end_the_wait() {
  int polls = 0;
  wait_for_gpu_counts([&] { return ++polls == 3; },
                      [] { return std::string("unexpected stream query"); },
                      600, kTimeout);
  assert(polls == 3);
}

void test_local_stream_fault_ends_the_wait_at_once() {
  auto const [what, seconds] =
      wait_error("an illegal memory access was encountered", 2);
  assert(what ==
         "DeepEP error: local CUDA stream failed: an illegal memory access "
         "was encountered");
  assert(seconds < 1.0);
}

void test_healthy_stream_still_times_out() {
  auto const [what, seconds] = wait_error("", 1);
  assert(what == kTimeout);
  assert(seconds > 1.0);
}

}  // namespace

int main() {
  test_counts_that_arrive_end_the_wait();
  test_local_stream_fault_ends_the_wait_at_once();
  test_healthy_stream_still_times_out();
  return 0;
}
