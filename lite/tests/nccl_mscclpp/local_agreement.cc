#include "uccl_lite/bootstrap/local_agreement.hpp"
#include <array>
#include <iostream>
#include <vector>
#include <sys/wait.h>

using uccl_lite::bootstrap::LocalAgreement;
using Message = std::array<uint64_t, 8>;
void run(LocalAgreement& control, int rank, int ranks, int rounds) {
  std::vector<Message> all(ranks);
  for (int round = 0; round < rounds; ++round) {
    // Skew entry and reuse the output as input, exercising slot publication
    // and acknowledgement across consecutive generations.
    if (round % 71 == rank) usleep(30);
    for (size_t j = 0; j < all[rank].size(); ++j)
      all[rank][j] = uint64_t(round) * 10000 + rank * 100 + j;
    control.allGather(&all[rank], all.data());
    if (!round && !rank) control.unlink();
    for (int r = 0; r < ranks; ++r)
      for (size_t j = 0; j < all[r].size(); ++j)
        if (all[r][j] != uint64_t(round) * 10000 + r * 100 + j)
          throw std::runtime_error("local agreement payload corruption");
  }
}
void checkRanks(int ranks, int rounds) {
  auto root = LocalAgreement::create(ranks, sizeof(Message));
  std::vector<pid_t> children;
  for (int rank = 1; rank < ranks; ++rank) {
    auto pid = fork();
    if (pid < 0) throw std::runtime_error("fork failed");
    if (!pid) {
      try {
        auto control = LocalAgreement::attach(root->name().c_str(), rank, ranks,
                                              sizeof(Message));
        auto a = root->identity(), b = control->identity();
        if (a.device != b.device || a.inode != b.inode)
          throw std::runtime_error("mapped a different object");
        run(*control, rank, ranks, rounds);
        control.reset();
        _exit(0);
      } catch (std::exception const& e) {
        std::cerr << "child: " << e.what() << '\n';
        _exit(1);
      }
    }
    children.push_back(pid);
  }
  run(*root, 0, ranks, rounds);
  for (auto child : children) {
    int status;
    if (waitpid(child, &status, 0) != child || !WIFEXITED(status) ||
        WEXITSTATUS(status))
      throw std::runtime_error("local agreement child failed");
  }
  bool rejected = false;
  try {
    LocalAgreement::attach(root->name().c_str(), 0, ranks, sizeof(Message));
  } catch (std::exception const&) {
    rejected = true;
  }
  if (!rejected) throw std::runtime_error("shared name remained linked");
}
int main() {
  try {
    for (int ranks : {1, 2, 4, 8, 32})
      checkRanks(ranks, ranks == 8 ? 10000 : 300);
    auto missing = LocalAgreement::create(2, sizeof(Message), 5);
    Message message{};
    std::array<Message, 2> all;
    bool timedOut = false;
    try {
      missing->allGather(&message, all.data());
    } catch (std::runtime_error const&) {
      timedOut = true;
    }
    if (!timedOut) throw std::runtime_error("missing rank did not time out");
    std::cout << "PASS local agreement: 1/2/4/8/32 processes, rank skew, "
                 "aliasing, slot reuse, unlink and missing-rank timeout\n";
  } catch (std::exception const& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
