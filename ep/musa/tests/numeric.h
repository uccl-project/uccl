#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace uccl::musa_ep::test {
// magnitude = sum of |term| over the accumulated terms; terms = number of accumulated terms.
// float32 sequential accumulation is bounded by terms * eps * magnitude (Higham, gamma_{terms}),
// so the tolerance follows that bound instead of the magnitude of the (possibly cancelled) sum.
inline bool matches(float actual, double expected, bool exact = false,
                    double magnitude = -1.0, size_t terms = 1) {
  if (!std::isfinite(actual) || !std::isfinite(expected)) return false;
  if (magnitude < 0) magnitude = std::abs(expected);
  double const error = std::abs(double(actual) - expected);
  double const scale = std::max(1e-4 * std::abs(expected),
                                 double(terms) * std::numeric_limits<float>::epsilon() *
                                     magnitude);
  return std::isfinite(error) && (exact ? error == 0 : error <= 1e-5 + scale);
}
}  // namespace uccl::musa_ep::test
