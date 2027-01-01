#pragma once
#include <cerrno>

// ibv_post_send() and ibv_wr_complete() return these codes while the send
// queue is full or the call was interrupted. The work requests that were not
// accepted are still owned by the caller, which posts them again later.
inline bool is_retryable_post_error(int ret) {
  return ret == ENOMEM || ret == EAGAIN || ret == EINTR;
}
