#pragma once

// Benchmark-only caller of the same core used by the prepared NCCL ABI.
// Preparation and report I/O stay outside the reference harness timed loops.
#include "native_fallback.hpp"
#include "uccl_lite/runtime/prepared.hpp"
#include <mscclpp/core.hpp>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <stdexcept>

namespace uccl_lite::bench {
inline char const* backendName(runtime::RuntimeBackend backend) {
  switch (backend) {
    case runtime::RuntimeBackend::Caller:
      return "native_nccl";
    case runtime::RuntimeBackend::Peer:
      return "peer_staged";
    case runtime::RuntimeBackend::Host:
      return "host_packet";
    case runtime::RuntimeBackend::PeerPacket:
      return "peer_packet";
    case runtime::RuntimeBackend::PeerTree:
      return "peer_tree";
    case runtime::RuntimeBackend::NetworkHierarchy:
      return "network_hierarchy";
    case runtime::RuntimeBackend::DirectExchange:
      return "direct_exchange";
  }
  throw std::logic_error("unknown runtime backend");
}
inline void jsonString(std::ostream& out, std::string const& value) {
  out << '"';
  for (unsigned char c : value) {
    if (c == '"' || c == '\\')
      out << '\\' << c;
    else if (c < 32)
      out << "\\u00" << std::hex << std::setw(2) << std::setfill('0')
          << unsigned(c) << std::dec;
    else
      out << c;
  }
  out << '"';
}
class CountedNative final : public runtime::CollectiveBackend {
  std::shared_ptr<runtime::CollectiveBackend> inner_;

 public:
  size_t calls = 0;
  explicit CountedNative(std::shared_ptr<runtime::CollectiveBackend> inner)
      : inner_(std::move(inner)) {}
  void prepare() override { inner_->prepare(); }
  void enqueue(NetworkOperation op, void const* input, void* output,
               size_t count, cudaStream_t stream) override {
    inner_->enqueue(op, input, output, count, stream);
    ++calls;
  }
  void synchronize() override { inner_->synchronize(); }
  bool initialized() const override { return inner_->initialized(); }
  bool idle() const override { return inner_->idle(); }
  std::string configurationIdentity() const override {
    return inner_->configurationIdentity();
  }
};
class PreparedCollective {
  int rank_, ranks_;
  NetworkOperation operation_;
  std::shared_ptr<CountedNative> native_;
  std::unique_ptr<runtime::PreparedRuntime> runtime_;
  std::map<size_t, size_t> plans_;
  size_t selected_ = 0, count_ = 0, calls_ = 0, nativeBefore_ = 0;
  std::string prefix_;

 public:
  PreparedCollective(std::shared_ptr<mscclpp::TcpBootstrap> const& bootstrap,
                     ncclComm_t native, int rank, int ranks, size_t capacity,
                     NetworkOperation operation, size_t begin, size_t end)
      : rank_(rank), ranks_(ranks), operation_(operation) {
    auto library = std::getenv("UCCL_LITE_BENCH_NATIVE_LIBRARY");
    auto prefix = std::getenv("UCCL_LITE_BENCH_CORE_REPORT");
    if (!library || !*library || !prefix || !*prefix)
      throw std::invalid_argument(
          "core benchmark needs native library and report prefix");
    prefix_ = prefix;
    runtime::RuntimeContext context;
    context.rank = rank;
    context.device = rank;
    context.ranks = ranks;
    context.capacity = capacity;
    if (!rank) context.id = runtime::PreparedRuntime::createUniqueId();
    bootstrap->broadcast(context.id.data(), context.id.size(), 0);
    runtime::PreparationOptions options;
    options.dtype = ScalarType::Float32;
    options.fallback = integration::makeNativeNcclFallback(
        context, native, library,
        "core-reference-benchmark;native-call-counter-v1", ScalarType::Float32);
    native_ = std::make_shared<CountedNative>(options.fallback.backend);
    options.fallback.backend = native_;
    runtime_ = std::make_unique<runtime::PreparedRuntime>(context, options);
    for (size_t bytes = begin; bytes <= end; bytes *= 2) {
      size_t count =
          bytes / (operation == NetworkOperation::AllReduce ? 4 : 4 * ranks);
      runtime::CollectiveRequest request{
          operation, count,
          std::vector<runtime::RankBufferLayout>(
              ranks, {operation == NetworkOperation::AllReduce, 256})};
      plans_[count] = runtime_->prepare(request);
      if (bytes > end / 2) break;
    }
    runtime_->synchronize();
    native_->calls = 0;
  }
  void select(size_t count) {
    selected_ = plans_.at(count);
    count_ = count;
    calls_ = 0;
    nativeBefore_ = native_->calls;
  }
  void enqueue(void const* input, void* output, cudaStream_t stream) {
    runtime_->enqueue(selected_, input, output, stream);
    ++calls_;
  }
  void report(size_t bytes) const {
    auto const& selection = runtime_->selection(selected_);
    std::ofstream out(prefix_ + ".rank" + std::to_string(rank_) + ".size" +
                      std::to_string(bytes) + ".json");
    out << std::setprecision(17) << "{\"rank\":" << rank_
        << ",\"ranks\":" << ranks_ << ",\"bytes\":" << bytes
        << ",\"count\":" << count_ << ",\"backend\":\""
        << backendName(selection.backend) << "\",\"calls\":" << calls_
        << ",\"native_calls\":" << native_->calls - nativeBefore_
        << ",\"accelerated_resources\":"
        << (runtime_->acceleratedResourcesInitialized() ? "true" : "false");
    for (auto field : {std::make_pair("reason", selection.reason),
                       {"topology_identity", selection.topologyIdentity},
                       {"executor_identity", selection.executorIdentity},
                       {"baseline_identity", selection.baselineIdentity}}) {
      out << ",\"" << field.first << "\":";
      jsonString(out, field.second);
    }
    out << ",\"candidates\":[";
    for (size_t i = 0; i < selection.candidates.size(); ++i) {
      auto const& c = selection.candidates[i];
      if (i) out << ',';
      out << "{\"backend\":\"" << backendName(c.backend)
          << "\",\"eligible\":" << (c.eligible ? "true" : "false")
          << ",\"correct\":" << (c.correct ? "true" : "false");
      out << ",\"execution_rank_order\":[";
      for (size_t j = 0; j < c.executionRankOrder.size(); ++j) {
        if (j) out << ',';
        out << c.executionRankOrder[j];
      }
      out << "],\"configuration_identities\":[";
      for (size_t j = 0; j < c.configurationIdentities.size(); ++j) {
        if (j) out << ',';
        jsonString(out, c.configurationIdentities[j]);
      }
      out << ']';
      for (auto field : {std::make_pair("native_us", &c.baselineSamples),
                         {"candidate_us", &c.samples}}) {
        out << ",\"" << field.first << "\":[";
        for (size_t j = 0; j < field.second->size(); ++j) {
          if (j) out << ',';
          out << (*field.second)[j];
        }
        out << ']';
      }
      out << '}';
    }
    out << "]}\n";
    out.close();
    if (!out) throw std::runtime_error("core report write failed");
  }
};
}  // namespace uccl_lite::bench
