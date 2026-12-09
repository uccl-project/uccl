#pragma once

#include <algorithm>
#include <condition_variable>
#include "mpi.h"
#include "musa_runtime.h"
using mcclComm_t = int;
constexpr int mcclSuccess = 0, mcclFloat = 1;
namespace fake {
struct Message {
  void* data;
  size_t count;
  int peer;
  bool send;
};
inline thread_local std::vector<Message> messages;
// Messages of each rank that its peer has not posted the counterpart of yet.
inline std::vector<std::vector<Message>> pending_sends, pending_recvs;
inline std::vector<unsigned> outstanding;
inline std::atomic<int> transfers{0};
// Operations this rank posted (send or recv); only this thread changes it.
inline thread_local unsigned posted_ops = 0;
}  // namespace fake
inline int mcclGroupStart() {
  fake::messages.clear();
  return mcclSuccess;
}
inline int mcclSend(void const* data, size_t count, int, int peer, mcclComm_t,
                    musaStream_t) {
  assert(count && peer != fake::rank);
  ++fake::posted_ops;
  fake::messages.push_back({const_cast<void*>(data), count, peer, true});
  return mcclSuccess;
}
inline int mcclRecv(void* data, size_t count, int, int peer, mcclComm_t,
                    musaStream_t) {
  assert(count && peer != fake::rank);
  ++fake::posted_ops;
  fake::messages.push_back({data, count, peer, false});
  return mcclSuccess;
}
inline int mcclGroupEnd() {
  // A send is matched with the peer's recv wherever the peer posted it: the
  // production code places the operations of one peer in their own group and
  // skips peers with nothing to exchange, so the number of groups and their
  // order need not agree between ranks.
  std::unique_lock<std::mutex> lock(fake::mutex);
  if (fake::pending_sends.size() != size_t(fake::ranks)) {
    fake::pending_sends.resize(fake::ranks);
    fake::pending_recvs.resize(fake::ranks);
    fake::outstanding.resize(fake::ranks);
  }
  for (auto const& m : fake::messages) {
    auto& mine = (m.send ? fake::pending_sends : fake::pending_recvs)[fake::rank];
    auto& theirs = (m.send ? fake::pending_recvs : fake::pending_sends)[m.peer];
    auto const other =
        std::find_if(theirs.begin(), theirs.end(), [&](fake::Message const& o) {
          return o.peer == fake::rank;
        });
    if (other == theirs.end()) {
      mine.push_back(m);
      ++fake::outstanding[fake::rank];
      continue;
    }
    assert(other->count == m.count);
    std::memcpy(m.send ? other->data : m.data, m.send ? m.data : other->data,
                m.count * sizeof(float));
    theirs.erase(other);
    ++fake::transfers;
    // The matched message belongs to the peer: let that rank continue.
    --fake::outstanding[m.peer];
    fake::cv.notify_all();
  }
  fake::messages.clear();
  // Return only when every operation this rank has posted has been paired, as a
  // stream orders the copy before the consumer.
  fake::cv.wait(lock, [] { return fake::outstanding[fake::rank] == 0; });
  return mcclSuccess;
}
