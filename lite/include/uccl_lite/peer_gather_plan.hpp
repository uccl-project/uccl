#pragma once
#include <algorithm>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace uccl_lite {
struct Topology;
enum class PeerGatherAlgorithm { Recursive, Ring };
// Immutable direct-peer AllGather route. Slots describe private staging order;
// public output and source identities always remain in logical rank order.
struct PeerGatherPlan {
  std::vector<int> rankOrder;             // staging slot -> logical rank
  std::vector<std::vector<int>> sources;  // [level][destination logical rank]
  PeerGatherAlgorithm algorithm = PeerGatherAlgorithm::Recursive;
  std::string identity() const {
    std::string value = algorithm == PeerGatherAlgorithm::Ring
                            ? "uccl-lite-ce-gather-ring-v1;order="
                            : "uccl-lite-ce-gather-route-v1;order=";
    for (int rank : rankOrder) value += std::to_string(rank) + ',';
    for (auto const& level : sources) {
      value += ";sources=";
      for (int source : level) value += std::to_string(source) + ',';
    }
    return value;
  }
};
inline int peerGatherLevels(int ranks) {
  int levels = 0;
  for (int width = 1; width < ranks; width *= 2) ++levels;
  return levels;
}
inline void validatePeerGatherPlan(PeerGatherPlan const& plan, int ranks) {
  if (ranks < 2 || ranks > 32 || plan.rankOrder.size() != size_t(ranks) ||
      (plan.algorithm != PeerGatherAlgorithm::Recursive &&
       plan.algorithm != PeerGatherAlgorithm::Ring) ||
      plan.sources.size() != size_t(plan.algorithm == PeerGatherAlgorithm::Ring
                                        ? 1
                                        : peerGatherLevels(ranks)))
    throw std::invalid_argument("invalid peer gather route extent");
  auto ordered = plan.rankOrder;
  std::sort(ordered.begin(), ordered.end());
  for (int rank = 0; rank < ranks; ++rank)
    if (ordered[rank] != rank)
      throw std::invalid_argument("peer gather route is not a permutation");
  if (plan.algorithm == PeerGatherAlgorithm::Ring) {
    if (plan.sources[0].size() != size_t(ranks))
      throw std::invalid_argument("invalid peer gather ring source extent");
    for (int slot = 0; slot < ranks; ++slot)
      if (plan.sources[0][plan.rankOrder[slot]] !=
          plan.rankOrder[(slot + ranks - 1) % ranks])
        throw std::invalid_argument("peer gather ring predecessor mismatch");
    return;
  }
  for (int level = 0, width = 1; width < ranks; width *= 2, ++level) {
    if (plan.sources[level].size() != size_t(ranks))
      throw std::invalid_argument("invalid peer gather source extent");
    for (int slot = 0; slot < ranks; ++slot) {
      int first = slot / (2 * width) * (2 * width);
      int middle = std::min(first + width, ranks);
      int last = std::min(first + 2 * width, ranks);
      int begin = slot < middle ? middle : first;
      int end = slot < middle ? last : middle;
      int source = plan.sources[level][plan.rankOrder[slot]];
      if (begin == end ? source != -1
                       : std::find(plan.rankOrder.begin() + begin,
                                   plan.rankOrder.begin() + end,
                                   source) == plan.rankOrder.begin() + end)
        throw std::invalid_argument("peer gather source outside sibling group");
    }
  }
}
// Correctness-only default for standalone callers without a discovered route.
inline PeerGatherPlan identityPeerGatherPlan(int ranks) {
  if (ranks < 2 || ranks > 32)
    throw std::invalid_argument("invalid peer gather rank count");
  PeerGatherPlan plan;
  plan.rankOrder.resize(ranks);
  std::iota(plan.rankOrder.begin(), plan.rankOrder.end(), 0);
  for (int width = 1; width < ranks; width *= 2) {
    std::vector<int> sources(ranks, -1);
    for (int rank = 0; rank < ranks; ++rank) {
      int first = rank / (2 * width) * (2 * width);
      int middle = std::min(first + width, ranks);
      int last = std::min(first + 2 * width, ranks);
      int begin = rank < middle ? middle : first;
      int end = rank < middle ? last : middle;
      int local = rank < middle ? first : middle;
      if (begin != end) sources[rank] = begin + (rank - local) % (end - begin);
    }
    plan.sources.push_back(std::move(sources));
  }
  return plan;
}
// Topology and measured paths propose an order; exact collective timing still
// decides admission. Unknown measurements are never converted to rates.
PeerGatherPlan selectPeerGatherPlan(Topology const& topology,
                                    size_t basisBytes);
}  // namespace uccl_lite
