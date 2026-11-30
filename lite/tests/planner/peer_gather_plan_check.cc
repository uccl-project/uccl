#include "uccl_lite/local_plan.hpp"
#include "uccl_lite/peer_gather_plan.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>

using namespace uccl_lite;
namespace {
void require(bool value, char const* message) {
  if (!value) throw std::runtime_error(message);
}
template <class F>
void rejected(F action, char const* message) {
  bool failed = false;
  try {
    action();
  } catch (std::invalid_argument const&) {
    failed = true;
  }
  require(failed, message);
}
struct Cut {
  std::set<int> devices;
  std::vector<std::string> outgoing, incoming;
};
struct Fixture {
  Topology topology;
  std::vector<Cut> cuts;
};
// Membership sets are retained while constructing the fixture. Contiguity and
// traffic oracles use these sets, not the planner's ancestry walk or sort key.
Fixture fixture(std::vector<int> const& enumeration, int layout) {
  Fixture f;
  auto& t = f.topology;
  int n = int(enumeration.size()), domains = std::min(3, n);
  std::vector<int> domain(n, -1);
  std::map<int, std::vector<int>> members;
  for (int physical = 0; physical < n; ++physical) {
    int d = layout == 0   ? physical * domains / n
            : layout == 1 ? (physical == 0 ? 0 : 1)
            : layout == 2 ? physical % domains
                          : -1;
    domain[physical] = d;
    if (d >= 0) members[d].push_back(physical);
  }
  t.identity = "synthetic-peer-gather-physical-tree";
  t.peerAccess.assign(n * n, true);
  for (int physical : enumeration) {
    int device = 7 + physical * 3;  // CUDA ordinals need not equal ranks.
    int numa = domain[physical] < 0 ? -1 : 3 + 7 * domain[physical];
    t.devices.push_back(device);
    t.numaNodes.push_back(numa);
    t.gpuNodes.push_back(t.hardware.size());
    t.hardware.push_back({"gpu:" + std::to_string(device),
                          HardwareKind::Gpu,
                          device,
                          numa,
                          {1000, 0, Evidence::Measured}});
  }
  std::map<std::string, size_t> nodes;
  std::map<size_t, std::set<int>> descendants;
  std::map<size_t, size_t> parent;
  auto node = [&](std::string const& id, HardwareKind kind, int numa) {
    auto [it, inserted] = nodes.emplace(id, t.hardware.size());
    if (inserted) t.hardware.push_back({id, kind, -1, numa, {}});
    return it->second;
  };
  auto connect = [&](size_t child, size_t ancestor) {
    auto [it, inserted] = parent.emplace(child, ancestor);
    require(it->second == ancestor, "invalid synthetic tree");
    if (!inserted) return;
    auto id = t.hardware[child].id + "->" + t.hardware[ancestor].id;
    t.links.push_back({child, ancestor, id, {64, 0, Evidence::Advertised}});
    t.links.push_back(
        {ancestor, child, id + ":reverse", {64, 0, Evidence::Advertised}});
  };
  std::vector<size_t> cpus;
  for (auto const& [d, group] : members) {
    int numa = 3 + 7 * d;
    auto cpu = node("numa:" + std::to_string(numa), HardwareKind::Numa, numa);
    cpus.push_back(cpu);
    auto root = node("pci:" + std::to_string(numa) + ":root",
                     HardwareKind::PciBridge, numa);
    connect(root, cpu);
    for (size_t index = 0; index < group.size(); ++index) {
      auto upper = node(
          "pci:" + std::to_string(numa) + ":upper:" + std::to_string(index / 4),
          HardwareKind::PciBridge, numa);
      auto leaf = node(
          "pci:" + std::to_string(numa) + ":leaf:" + std::to_string(index / 2),
          HardwareKind::PciBridge, numa);
      connect(upper, root);
      connect(leaf, upper);
      int physical = group[index], device = 7 + physical * 3;
      auto rank = std::find(enumeration.begin(), enumeration.end(), physical) -
                  enumeration.begin();
      connect(size_t(rank), leaf);
      for (auto ancestor : {cpu, root, upper, leaf})
        descendants[ancestor].insert(device);
      descendants[size_t(rank)].insert(device);
    }
  }
  for (auto [child, ancestor] : parent) {
    auto id = t.hardware[child].id + "->" + t.hardware[ancestor].id;
    f.cuts.push_back({descendants[child], {id}, {id + ":reverse"}});
  }
  for (size_t cpu : cpus) {
    Cut cut{descendants[cpu], {}, {}};
    for (size_t other : cpus)
      if (other != cpu) {
        auto out = t.hardware[cpu].id + "->" + t.hardware[other].id;
        auto in = t.hardware[other].id + "->" + t.hardware[cpu].id;
        t.links.push_back({cpu, other, out, {}});  // Shared rate is unknown.
        cut.outgoing.push_back(out);
        cut.incoming.push_back(in);
      }
    f.cuts.push_back(std::move(cut));
  }
  for (int source = 0; source < n; ++source)
    for (int destination = 0; destination < n; ++destination)
      if (source != destination) {
        // Deliberately tempting isolated SYS rates must not break grouping.
        double rate =
            t.numaNodes[source] == t.numaNodes[destination] ? 20 : 200;
        t.paths.push_back({size_t(source),
                           size_t(destination),
                           PathKind::PeerCopy,
                           "source-copy:" + std::to_string(t.devices[source]) +
                               ':' + std::to_string(t.devices[destination]),
                           {rate, 1, Evidence::Measured}});
      }
  return f;
}
void contiguous(Fixture const& f, PeerGatherPlan const& plan) {
  for (auto const& cut : f.cuts) {
    int entries = 0, exits = 0;
    for (size_t slot = 0; slot < plan.rankOrder.size(); ++slot) {
      int a = f.topology.devices[plan.rankOrder[slot]];
      int b = f.topology
                  .devices[plan.rankOrder[(slot + 1) % plan.rankOrder.size()]];
      entries += !cut.devices.count(a) && cut.devices.count(b);
      exits += cut.devices.count(a) && !cut.devices.count(b);
    }
    int expected =
        cut.devices.empty() || cut.devices.size() == plan.rankOrder.size() ? 0
                                                                           : 1;
    require(entries == expected && exits == expected,
            "ring fragmented a discovered PCIe/NUMA subtree");
  }
}
using Payload = std::array<uint32_t, 3>;
using Owned = std::map<int, Payload>;
struct Transfer {
  int source, destination;
  size_t shards;
};
using Rounds = std::vector<std::vector<Transfer>>;
Payload payload(int rank, int generation) {
  return {0x80000000u + unsigned(generation), unsigned(rank + 1) * 2654435761u,
          0x7f800001u ^ unsigned(rank * 17 + generation)};
}
// Independent forwarding oracle: advance the newly received packet along the
// predecessor graph. It does not use the executor's modulo owner-slot formula.
// Recursive mode merges adjacent sets rather than reproducing width arithmetic.
Rounds ownership(PeerGatherPlan const& plan, int generation) {
  int n = int(plan.rankOrder.size());
  std::vector<Owned> owned(n);
  for (int rank = 0; rank < n; ++rank)
    owned[rank][rank] = payload(rank, generation);
  Rounds rounds;
  auto move = [&](std::vector<Owned> const& before, int source, int destination,
                  Owned const& packet, std::vector<Transfer>& traffic) {
    for (auto const& [origin, value] : packet) {
      require(before[source].at(origin) == value,
              "forwarded unpublished payload");
      require(!owned[destination].count(origin),
              "forwarding overwrote an owned shard");
      owned[destination].emplace(origin, value);
    }
    traffic.push_back({source, destination, packet.size()});
  };
  if (plan.algorithm == PeerGatherAlgorithm::Ring) {
    auto newest = owned;
    for (int round = 0; round < n - 1; ++round) {
      auto before = owned, incoming = newest;
      std::vector<Transfer> traffic;
      for (int destination = 0; destination < n; ++destination) {
        int source = plan.sources[0][destination];
        move(before, source, destination, newest[source], traffic);
        incoming[destination] = newest[source];
      }
      newest = std::move(incoming);
      rounds.push_back(std::move(traffic));
    }
  } else {
    std::vector<std::vector<int>> groups;
    for (int rank : plan.rankOrder) groups.push_back({rank});
    for (size_t level = 0; groups.size() > 1; ++level) {
      auto before = owned;
      std::vector<std::vector<int>> next;
      std::vector<Transfer> traffic;
      for (size_t group = 0; group < groups.size(); group += 2) {
        auto combined = groups[group];
        if (group + 1 == groups.size()) {
          for (int rank : combined)
            require(plan.sources[level][rank] == -1,
                    "ragged group invented a sibling");
        } else {
          combined.insert(combined.end(), groups[group + 1].begin(),
                          groups[group + 1].end());
          for (int side = 0; side < 2; ++side)
            for (int rank : groups[group + side]) {
              auto const& sibling = groups[group + 1 - side];
              int source = plan.sources[level][rank];
              require(std::find(sibling.begin(), sibling.end(), source) !=
                          sibling.end(),
                      "recursive source does not own sibling data");
              move(before, source, rank, before[source], traffic);
            }
        }
        next.push_back(std::move(combined));
      }
      groups = std::move(next);
      rounds.push_back(std::move(traffic));
    }
  }
  for (auto const& result : owned) {
    require(result.size() == size_t(n), "collective omitted a source");
    for (int rank = 0; rank < n; ++rank)
      require(result.at(rank) == payload(rank, generation),
              "logical output payload changed");
  }
  return rounds;
}
void model(Fixture const& f, PeerGatherPlan const& route, Rounds const& rounds,
           ScalarType dtype) {
  size_t n = route.rankOrder.size(), scalar = scalarBytes(dtype);
  size_t elements = ((1UL << 20) / (scalar * n) + 1) | 1;  // Odd legal tail.
  size_t shard = elements * scalar, total = shard * n;
  Workload w{Collective::AllGather, dtype, total, false, unsigned(scalar)};
  auto candidate = stagedPeerCandidate(f.topology, w, route);
  auto const& plan = candidate.plan;
  require(plan.rankOrder == route.rankOrder &&
              plan.id.find(route.identity()) != std::string::npos,
          "model discarded the immutable route");
  std::map<std::string, size_t> actual, expectedWire;
  for (auto const& task : plan.tasks)
    for (auto const& d : task.demands) actual[d.resource] += d.bytes;
  size_t expectedMemory = 2 * n * shard + 2 * n * total;
  for (auto const& round : rounds)
    for (auto const& transfer : round) {
      size_t bytes = transfer.shards * shard;
      expectedMemory += 2 * bytes;
      expectedWire["unmeasured:ipc-ce-fetch:" +
                   std::to_string(transfer.source) + "->" +
                   std::to_string(transfer.destination)] += bytes;
    }
  size_t memory = 0;
  std::map<std::string, size_t> wire;
  for (auto [resource, bytes] : actual) {
    if (resource.rfind("memory:", 0) == 0) memory += bytes;
    if (resource.rfind("unmeasured:ipc-ce-fetch:", 0) == 0)
      wire[resource] = bytes;
  }
  require(memory == expectedMemory && wire == expectedWire,
          "model differs from payload movements");
  for (auto const& cut : f.cuts) {
    size_t out = 0, in = 0, expectedOut = 0, expectedIn = 0;
    for (auto const& resource : cut.outgoing) out += actual[resource];
    for (auto const& resource : cut.incoming) in += actual[resource];
    for (auto const& round : rounds)
      for (auto const& transfer : round) {
        bool source = cut.devices.count(f.topology.devices[transfer.source]);
        bool destination =
            cut.devices.count(f.topology.devices[transfer.destination]);
        expectedOut += source && !destination ? transfer.shards * shard : 0;
        expectedIn += !source && destination ? transfer.shards * shard : 0;
      }
    require(out == expectedOut && in == expectedIn,
            "physical cut traffic differs from forwarding oracle");
  }
  auto estimate = choosePlan(f.topology, w, false, {candidate}).candidates[0];
  require(estimate.eligible && !estimate.estimated,
          "isolated copy rates became IPC/fabric estimates");
}
void malformed(PeerGatherPlan const& ring) {
  int n = int(ring.rankOrder.size());
  auto bad = ring;
  bad.algorithm = PeerGatherAlgorithm(99);
  rejected([&] { validatePeerGatherPlan(bad, n); },
           "invalid strategy accepted");
  bad = ring;
  bad.rankOrder[0] = bad.rankOrder[1];
  rejected([&] { validatePeerGatherPlan(bad, n); },
           "duplicate permutation accepted");
  bad = ring;
  bad.rankOrder[0] = n;
  rejected([&] { validatePeerGatherPlan(bad, n); },
           "out-of-range rank accepted");
  for (int rank = 0; rank < n; ++rank) {
    bad = ring;
    bad.sources[0][rank] = rank;
    rejected([&] { validatePeerGatherPlan(bad, n); },
             "self predecessor accepted");
  }
  bad = ring;
  bad.sources[0].pop_back();
  rejected([&] { validatePeerGatherPlan(bad, n); },
           "truncated predecessor table accepted");
  auto recursive = identityPeerGatherPlan(n);
  for (size_t level = 0; level < recursive.sources.size(); ++level) {
    bad = recursive;
    bad.sources[level][0] = 0;
    rejected([&] { validatePeerGatherPlan(bad, n); },
             "non-sibling recursive source accepted");
  }
  bad = recursive;
  bad.sources[0][0] = -1;
  rejected([&] { validatePeerGatherPlan(bad, n); }, "missing sibling accepted");
  if (n % 2) {
    bad = recursive;
    bad.sources[0][n - 1] = 0;
    rejected([&] { validatePeerGatherPlan(bad, n); },
             "ragged absent sibling accepted");
  }
  if (n == 2)
    require(ring.identity() != recursive.identity(),
            "algorithm identity collision");
}
}  // namespace
int main() {
  try {
    size_t cases = 0;
    for (int n = 2; n <= 32; ++n)
      for (int layout = 0; layout < 4; ++layout) {
        std::vector<int> baseline;
        for (int permutation = 0; permutation < 3; ++permutation) {
          std::vector<int> enumeration(n);
          std::iota(enumeration.begin(), enumeration.end(), 0);
          if (permutation == 1)
            std::reverse(enumeration.begin(), enumeration.end());
          if (permutation == 2)
            std::rotate(enumeration.begin(), enumeration.begin() + n / 2,
                        enumeration.end());
          auto f = fixture(enumeration, layout);
          auto ring = selectPeerGatherPlan(f.topology, 1UL << 30);
          validatePeerGatherPlan(ring, n);
          require(ring.algorithm == PeerGatherAlgorithm::Ring,
                  "ring candidate unexpectedly replaced");
          contiguous(f, ring);
          // When every NUMA node has an even GPU count, ring rankOrder must
          // keep 2-aligned sibling pairs on the same NUMA node in both forward
          // and reversed orientations so Hypercube level-0 stays intra-socket.
          if (f.topology.numaNodes.size() == size_t(n) && (n & (n - 1)) == 0 &&
              n >= 4) {
            std::map<int, int> numaCounts;
            for (int numa : f.topology.numaNodes) ++numaCounts[numa];
            bool allEven = !numaCounts.empty();
            for (auto [numa, cnt] : numaCounts) allEven &= (cnt % 2 == 0);
            if (allEven) {
              for (int slot = 0; slot < n; slot += 2) {
                int r0 = ring.rankOrder[slot], r1 = ring.rankOrder[slot + 1];
                require(
                    f.topology.numaNodes[r0] == f.topology.numaNodes[r1],
                    "ring orientation broke power-of-2 intra-socket pairing");
              }
            }
          }
          std::vector<int> physical;
          for (int rank : ring.rankOrder)
            physical.push_back(f.topology.devices[rank]);
          if (!permutation)
            baseline = physical;
          else
            require(physical == baseline,
                    "CUDA enumeration changed physical ring");
          malformed(ring);
          for (auto const& route : {ring, identityPeerGatherPlan(n)}) {
            Rounds rounds;
            for (int generation = 0; generation < 3; ++generation)
              rounds = ownership(route, generation);
            model(f, route, rounds, ScalarType::Float32);
            if (n == 2 || n == 3 || n == 4 || n == 8 || n >= 31)
              model(f, route, rounds, ScalarType::BFloat16);
          }
          ++cases;
        }
      }
    rejected([] { identityPeerGatherPlan(1); }, "one-rank extent accepted");
    rejected([] { identityPeerGatherPlan(33); }, "oversized extent accepted");
    std::cout
        << "PASS: " << cases
        << " physical topology/enumeration fixtures; "
           "2..32 ranks, ragged groups, malformed routes, subtree contiguity, "
           "independent packet forwarding and exact wire/memory/cut "
           "accounting\n";
  } catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
