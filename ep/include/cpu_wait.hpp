#ifndef CPU_WAIT_HPP
#define CPU_WAIT_HPP

#include <chrono>
#include <stdexcept>
#include <string>

// Spins until `ready()` holds: a CPU waiting for counts that a kernel on the
// local stream publishes in mapped host memory. `stream_error()` is empty while
// that stream can still run the kernel; a CUDA error there (sticky after a
// device fault) means it never will, so the wait throws it at once instead of
// `timeout_message` after `timeout_secs`.
template <typename Ready, typename StreamError>
void wait_for_gpu_counts(Ready ready, StreamError stream_error,
                         int timeout_secs, char const* timeout_message) {
  auto const start = std::chrono::high_resolution_clock::now();
  unsigned polls = 0;
  while (!ready()) {
    // Short waits need only mapped-memory reads, without entering the driver.
    if (++polls % 256 == 0) {
      std::string const error = stream_error();
      if (!error.empty())
        throw std::runtime_error("DeepEP error: local CUDA stream failed: " +
                                 error);
    }
    if (std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::high_resolution_clock::now() - start)
            .count() > timeout_secs) {
      throw std::runtime_error(timeout_message);
    }
  }
}

#endif  // CPU_WAIT_HPP
