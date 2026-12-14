// Hardware-independent pieces of fox-live: the bounded drop queue between capture and decoder, and run statistics.
#pragma once
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <vector>

namespace fox::live {

// Bounded FIFO between the capture thread (producer) and the decoder thread (consumer). When full, push() drops the
// OLDEST item (the live view should show the newest data) and counts it. close() wakes the consumer; pop() then
// drains the remaining items and returns nullopt.
template <class T>
class DropQueue {
 public:
  explicit DropQueue(size_t capacity) : cap_(std::max<size_t>(1, capacity)) {}

  // Returns true if an old item had to be dropped to make room.
  bool push(T item) {
    bool dropped = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (closed_) return false;
      if (q_.size() >= cap_) {
        q_.pop_front();
        ++drops_;
        dropped = true;
      }
      q_.push_back(std::move(item));
      ++pushed_;
    }
    cv_.notify_one();
    return dropped;
  }

  // Blocks until an item is available or the queue is closed and empty.
  std::optional<T> pop() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return !q_.empty() || closed_; });
    if (q_.empty()) return std::nullopt;
    T v = std::move(q_.front());
    q_.pop_front();
    return v;
  }

  void close() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      closed_ = true;
    }
    cv_.notify_all();
  }

  uint64_t drops() const { std::lock_guard<std::mutex> lk(mu_); return drops_; }
  uint64_t pushed() const { std::lock_guard<std::mutex> lk(mu_); return pushed_; }
  size_t size() const { std::lock_guard<std::mutex> lk(mu_); return q_.size(); }

 private:
  const size_t cap_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<T> q_;
  bool closed_ = false;
  uint64_t drops_ = 0, pushed_ = 0;
};

// Linear-interpolated percentile (p in 0..100) of an unsorted sample; 0 for an empty sample.
inline double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  const double pos = std::clamp(p, 0.0, 100.0) / 100.0 * double(v.size() - 1);
  const size_t lo = size_t(std::floor(pos)), hi = size_t(std::ceil(pos));
  return v[lo] + (v[hi] - v[lo]) * (pos - double(lo));
}

struct SeriesSummary {
  size_t n = 0;
  double min = 0, p50 = 0, p95 = 0, max = 0, mean = 0;
};

inline SeriesSummary summarize(const std::vector<double>& v) {
  SeriesSummary s;
  s.n = v.size();
  if (v.empty()) return s;
  double sum = 0;
  for (double x : v) sum += x;
  s.min = *std::min_element(v.begin(), v.end());
  s.max = *std::max_element(v.begin(), v.end());
  s.mean = sum / double(v.size());
  s.p50 = percentile(v, 50);
  s.p95 = percentile(v, 95);
  return s;
}

// Per-run decode statistics (decoder thread only; read after the thread is joined).
struct DecodeStats {
  std::vector<double> decodeMs;
  std::vector<double> points;
  uint64_t ok = 0, failed = 0;  // decoder status 0 vs. anything else (no frame is skipped silently)
  void add(int status, double ms, size_t nPoints) {
    decodeMs.push_back(ms);
    points.push_back(double(nPoints));
    (status == 0 ? ok : failed)++;
  }
};

// Capture rate over a run: (count - 1) intervals between the first and last stamp.
inline double rateHz(uint64_t count, double spanSeconds) {
  return (count >= 2 && spanSeconds > 0) ? double(count - 1) / spanSeconds : 0.0;
}

}  // namespace fox::live
