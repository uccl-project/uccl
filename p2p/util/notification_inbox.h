#pragma once

#include "common.h"
#include <algorithm>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

// Both C API getters drain one FIFO. An endpoint retires only its own unread
// entries after stopping the threads that receive notifications.
class NotificationInbox {
 public:
  NotificationInbox() = default;
  NotificationInbox(NotificationInbox const&) = delete;
  NotificationInbox& operator=(NotificationInbox const&) = delete;

  // A connection keeps only the identity of its receiver. It must neither
  // extend the transport lifetime nor follow the port to a new endpoint.
  using Receiver = std::weak_ptr<void>;

  void publish(int port) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (port_ == port) return;
    port_ = port;
    local_.emplace(port, identity_);
  }

  static Receiver lookup(int port) {
    std::lock_guard<std::mutex> lock(mutex_);
    // SO_REUSEPORT can give two live engines the same address.
    if (local_.count(port) != 1) return {};
    return local_.find(port)->second;
  }

  ~NotificationInbox() {
    std::lock_guard<std::mutex> lock(mutex_);
    identity_.reset();
    auto range = local_.equal_range(port_);
    for (auto it = range.first; it != range.second; ++it) {
      if (it->second.expired()) {
        local_.erase(it);
        break;
      }
    }
    pending_.erase(
        std::remove_if(pending_.begin(), pending_.end(),
                       [](auto const& entry) { return entry.owner.expired(); }),
        pending_.end());
  }

  static bool deliver(Receiver const& receiver, NotifyMsg message) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (receiver.expired()) return false;
    pending_.push_back({receiver, std::move(message)});
    return true;
  }

  void push(NotifyMsg message) { deliver(identity_, std::move(message)); }

  template <typename T, typename Convert>
  static std::vector<T> drain(Convert convert) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<T> result;
    result.reserve(pending_.size());
    for (auto& entry : pending_) result.push_back(convert(entry.message));
    pending_.clear();
    return result;
  }

 private:
  struct Entry {
    Receiver owner;
    NotifyMsg message;
  };
  struct Identity {};
  std::shared_ptr<Identity> identity_ = std::make_shared<Identity>();
  int port_ = -1;
  inline static std::unordered_multimap<int, Receiver> local_;
  inline static std::mutex mutex_;
  inline static std::vector<Entry> pending_;
};
