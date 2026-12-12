#include "peer_fixture.hpp"
#include "uccl_lite/local_plan.hpp"
#include <iostream>
#include <stdexcept>
using namespace uccl_lite;
void checkStagedTraffic() {
  for (size_t ranks : {2UL, 3UL, 8UL, 32UL}) {
    Topology topology;
    topology.identity = "staged-traffic";
    topology.peerAccess.resize(ranks * ranks, true);
    for (size_t rank = 0; rank < ranks; ++rank) {
      topology.devices.push_back(int(rank));
      topology.gpuNodes.push_back(rank);
      topology.hardware.push_back({"gpu" + std::to_string(rank),
                                   HardwareKind::Gpu,
                                   int(rank),
                                   int(rank % 2),
                                   {1000, 0, Evidence::Measured}});
    }
    for (size_t source = 0; source < ranks; ++source)
      for (size_t destination = 0; destination < ranks; ++destination)
        for (auto kind : {PathKind::PeerCopy, PathKind::PeerWrite})
          topology.paths.push_back(
              {source,
               destination,
               kind,
               "measured-vector:" + std::to_string(source) + ':' +
                   std::to_string(destination),
               {100, 0, Evidence::Measured}});
    auto demandBytes = [](ExecutionPlan const& plan,
                          std::string const& prefix) {
      size_t bytes = 0;
      for (auto const& task : plan.tasks)
        for (auto const& demand : task.demands)
          if (demand.resource.rfind(prefix, 0) == 0) bytes += demand.bytes;
      return bytes;
    };
    for (auto op : {Collective::AllReduce, Collective::AllGather,
                    Collective::ReduceScatter}) {
      for (size_t count : {1UL, 257UL}) {
        size_t complete = count * 4 * (op == Collective::AllReduce ? 1 : ranks);
        Workload workload{op, ScalarType::Float32, complete, false, 4};
        auto candidate = stagedPeerCandidate(topology, workload);
        auto const& plan = candidate.plan;
        size_t row = 16 * ((count + 1) / 2);
        if (plan.protocol != Protocol::Packet || !plan.stages.empty() ||
            plan.tasks.size() != ranks ||
            demandBytes(plan, "unmeasured:ll16-peer-write:") !=
                ranks * (ranks - 1) * row)
          throw std::runtime_error("LL packet ownership/tail traffic mismatch");
        size_t output = op == Collective::ReduceScatter ? count * 4 : complete;
        size_t memory = ranks * ranks * count * 4 + 2 * ranks * ranks * row +
                        ranks * output;
        if (demandBytes(plan, "memory:") != memory)
          throw std::runtime_error("LL self-row memory accounting mismatch");
        for (auto const& task : plan.tasks)
          if (!task.dependencies.empty())
            throw std::runtime_error("LL invented inter-kernel dependencies");
        auto estimate = choosePlan(topology, workload, false, {candidate});
        if (!estimate.candidates[0].eligible ||
            estimate.candidates[0].estimated)
          throw std::runtime_error("Vector rates misidentified as LL evidence");
      }
      // The sum of balanced AR shards equals M even for nondivisible ranks.
      // RS/AG complete tensors contain exactly one equal shard per rank.
      size_t complete = op == Collective::AllReduce
                            ? (1UL << 20) + 4
                            : ((1UL << 20) / (4 * ranks) + 1) * 4 * ranks;
      Workload workload{op, ScalarType::Float32, complete, false, 4};
      auto candidate = stagedPeerCandidate(topology, workload);
      if (op == Collective::ReduceScatter) {
        if (candidate.plan.protocol != Protocol::LoadStore)
          throw std::runtime_error("Unqualified CE replaced staged RS model");
        continue;
      }
      size_t wire =
          (ranks - 1) * complete * (op == Collective::AllReduce ? 2 : 1);
      if (candidate.plan.protocol != Protocol::BulkCopy ||
          demandBytes(candidate.plan, "unmeasured:ipc-ce-fetch:") != wire)
        throw std::runtime_error("CE shard conservation mismatch");
      auto estimate = choosePlan(topology, workload, false, {candidate});
      if (!estimate.candidates[0].eligible || estimate.candidates[0].estimated)
        throw std::runtime_error(
            "Source CE rates misidentified as IPC evidence");
    }
    size_t packetLimit = ((64UL << 10) / (4 * ranks)) * 4;
    for (auto item :
         {std::pair<size_t, Protocol>{packetLimit, Protocol::Packet},
          {packetLimit + 4, Protocol::LoadStore},
          {1UL << 20, Protocol::BulkCopy}}) {
      Workload workload{Collective::AllReduce, ScalarType::Float32, item.first,
                        false, 4};
      if (stagedPeerCandidate(topology, workload).plan.protocol != item.second)
        throw std::runtime_error("Staged protocol boundary mismatch");
      if (item.first < (1UL << 20)) {
        workload.dtype = ScalarType::BFloat16;
        if (stagedPeerCandidate(topology, workload).plan.protocol !=
            Protocol::LoadStore)
          throw std::runtime_error("FP32-only LL model admitted BF16");
      }
    }
  }
}
int main() {
  try {
    checkStagedTraffic();
    Topology t;
    t.devices = {3, 0, 2, 1};
    t.identity = "test";
    t.peerAccess.resize(16, true);
    auto tuning = syntheticPeerModel(t);
    Workload small{Collective::AllReduce, ScalarType::BFloat16, 1024, false,
                   16};
    auto large = small;
    large.bytes = 64UL << 20;
    auto a = selectPeerPlan(t, small, tuning),
         b = selectPeerPlan(t, large, tuning);
    if (!a.modeled || !b.modeled || a.family != PeerFamily::Coordinator ||
        b.family != PeerFamily::Bulk)
      throw std::runtime_error(
          "measured resource model did not choose small/large families");
    Topology pair;
    pair.devices = {1, 0};
    pair.identity = "pair";
    pair.peerAccess.resize(4, true);
    auto pairTuning = syntheticPeerModel(pair);
    // On this symmetric two-rank fixture coordinator and RS+AG move the
    // same PCIe volume; staging adds phases without reducing the bottleneck.
    if (selectPeerPlan(pair, large, pairTuning).family !=
        PeerFamily::Coordinator)
      throw std::runtime_error(
          "two-rank model incorrectly inherited four-rank crossover");
    for (int ranks = 1; ranks <= kPeerRankCapacity; ++ranks) {
      Topology variable;
      variable.identity = "variable-ranks";
      for (int i = 0; i < ranks; ++i) variable.devices.push_back(i);
      variable.peerAccess.resize(ranks * ranks, true);
      auto model = syntheticPeerModel(variable);
      auto workload = small;
      workload.bytes = size_t(16 * ranks) * 64;
      auto choice = selectPeerPlan(variable, workload, model);
      if (!choice.modeled ||
          (ranks == 1 && choice.family != PeerFamily::Direct))
        throw std::runtime_error(
            "valid rank extent was not admitted by capabilities");
      if (ranks == 3) {
        model.validationFamily = PeerFamily::Bulk;
        workload.bytes = 1024;
        bool invalid = false;
        try {
          selectPeerPlan(variable, workload, model);
        } catch (std::invalid_argument const&) {
          invalid = true;
        }
        if (!invalid)
          throw std::runtime_error("non-divisible three-rank AR was staged");
      }
    }
    tuning.overheadUs = {{-1, -1, -1}};
    if (selectPeerPlan(t, large, tuning).family != PeerFamily::Direct)
      throw std::runtime_error("unknown overhead must retain direct baseline");
    tuning.validationFamily = PeerFamily::Bulk;
    auto odd = small;
    odd.bytes = 514;
    bool rejected = false;
    try {
      selectPeerPlan(t, odd, tuning);
    } catch (std::invalid_argument const&) {
      rejected = true;
    }
    if (!rejected)
      throw std::runtime_error("bulk AR accepted indivisible shards");
    tuning.validationFamily.reset();
    if (selectPeerPlan(t, odd, tuning).family != PeerFamily::Direct)
      throw std::runtime_error("direct baseline must support odd AR count");
    t.peerAccess[1] = false;
    rejected = false;
    try {
      selectPeerPlan(t, small, tuning);
    } catch (std::invalid_argument const&) {
      rejected = true;
    }
    if (!rejected)
      throw std::runtime_error("unavailable physical peers accepted");
    std::cout << "Peer planner: resource-driven family selection, unknown "
                 "overhead, odd extents and peer capability passed\n";
  } catch (std::exception const& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
