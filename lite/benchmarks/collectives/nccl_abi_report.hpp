#pragma once

// Optional evidence collection for the existing NCCL reference harnesses.
// Call only during setup or after all timing and verification have completed.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#include <dlfcn.h>
#include <nccl.h>

namespace uccl_lite {
inline void writeNcclAbiReport(ncclComm_t comm, int rank, size_t bytes) {
  char const* prefix = std::getenv("UCCL_LITE_BENCH_ABI_REPORT");
  if (!prefix) return;
  using Report = ncclResult_t (*)(ncclComm_t, char*, size_t*);
  auto report =
      reinterpret_cast<Report>(dlsym(RTLD_DEFAULT, "ucclLiteNcclReport"));
  size_t count = 0;
  if (!report || report(comm, nullptr, &count) != ncclSuccess || !count) {
    std::fprintf(stderr, "ABI_REPORT_FAILURE rank=%d bytes=%zu\n", rank, bytes);
    std::exit(4);
  }
  std::vector<char> buffer(count);
  if (report(comm, buffer.data(), &count) != ncclSuccess) std::exit(4);
  std::string text(buffer.data());
  std::string path = std::string(prefix) + ".rank" + std::to_string(rank) +
                     ".size" + std::to_string(bytes) + ".json";
  std::ofstream output(path);
  if (!bytes) {
    output << text << '\n';
  } else {
    output << "{\"rank\":" << rank << ",\"bytes\":" << bytes;
    for (auto key :
         {"native_owned", "accelerated_resources", "accelerated_calls",
          "native_calls", "prepared_native_calls", "guard_calls"}) {
      std::string label = std::string("\"") + key + "\":";
      size_t start = text.find(label);
      if (start == std::string::npos) std::exit(4);
      start += label.size();
      size_t end = text.find_first_of(",}", start);
      if (end == std::string::npos) std::exit(4);
      output << ',' << label << text.substr(start, end - start);
    }
    output << "}\n";
  }
  output.close();
  if (!output) {
    std::fprintf(stderr, "ABI_REPORT_FAILURE cannot write %s\n", path.c_str());
    std::exit(4);
  }
}
}  // namespace uccl_lite
