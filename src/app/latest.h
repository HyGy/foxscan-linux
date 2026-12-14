// Thread-safe "latest value" handoff from a worker thread to the GUI thread: the producer replaces the value, the
// consumer takes a shared snapshot (never blocks on the other side for longer than a pointer copy).
#pragma once
#include <cstdint>
#include <memory>
#include <mutex>

namespace fox::app {

template <class T>
class Latest {
 public:
  void set(std::shared_ptr<const T> v) {
    std::lock_guard<std::mutex> lk(mu_);
    v_ = std::move(v);
    ++version_;
  }
  std::shared_ptr<const T> get() const {
    std::lock_guard<std::mutex> lk(mu_);
    return v_;
  }
  // Returns the value only if it is newer than `seen` (and updates `seen`).
  std::shared_ptr<const T> getIfNewer(uint64_t& seen) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (version_ == seen) return nullptr;
    seen = version_;
    return v_;
  }
  void clear() {
    std::lock_guard<std::mutex> lk(mu_);
    v_.reset();
    ++version_;
  }

 private:
  mutable std::mutex mu_;
  std::shared_ptr<const T> v_;
  uint64_t version_ = 0;
};

}  // namespace fox::app
