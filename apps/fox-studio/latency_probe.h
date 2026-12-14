// Event-loop latency probe for the headless responsiveness test (--latency-test): a 10 ms timer measures how late it
// fires. A blocked GUI thread shows up as a late tick, so max / p99 are the longest freezes the user would see.
#pragma once
#include <QObject>
#include <QTimer>
#include <algorithm>
#include <chrono>
#include <functional>
#include <string>
#include <vector>

namespace fox::studio {

class LatencyProbe : public QObject {
 public:
  explicit LatencyProbe(QObject* parent = nullptr, int periodMs = 10) : QObject(parent), period_(periodMs) {
    timer_.setTimerType(Qt::PreciseTimer);
    connect(&timer_, &QTimer::timeout, this, [this] { tick(); });
  }
  void start() {
    last_ = begin_ = Clock::now();
    timer_.start(period_);
  }
  void stop() { timer_.stop(); }
  // Describes what the application is doing; called for every tick later than 80 ms (diagnosis of the slow ones).
  void setContext(std::function<std::string()> f) { context_ = std::move(f); }
  struct Slow {
    double atSec, lateMs;
    std::string what;
  };
  const std::vector<Slow>& slowTicks() const { return slow_; }
  struct Stats {
    size_t n = 0;
    double maxMs = 0, p50Ms = 0, p99Ms = 0;
    double maxAtSec = 0;  // seconds since start() of the worst tick
  };
  Stats stats() const {
    Stats s;
    s.n = late_.size();
    if (late_.empty()) return s;
    std::vector<double> v = late_;
    std::sort(v.begin(), v.end());
    s.p50Ms = v[v.size() / 2];
    s.p99Ms = v[std::min(v.size() - 1, static_cast<size_t>(v.size() * 0.99))];
    s.maxMs = v.back();
    s.maxAtSec = maxAt_;
    return s;
  }
  // Worst lateness since the last call (for per-stage reports).
  double takeWindowMax() {
    const double m = windowMax_;
    windowMax_ = 0;
    return m;
  }

 private:
  using Clock = std::chrono::steady_clock;
  void tick() {
    const auto now = Clock::now();
    const double dt = std::chrono::duration<double, std::milli>(now - last_).count();
    last_ = now;
    const double late = std::max(0.0, dt - period_);
    late_.push_back(late);
    windowMax_ = std::max(windowMax_, late);
    if (late > 80) slow_.push_back({std::chrono::duration<double>(now - begin_).count(), late, context_ ? context_() : std::string()});
    if (late > max_) {
      max_ = late;
      maxAt_ = std::chrono::duration<double>(now - begin_).count();
    }
  }
  QTimer timer_;
  int period_;
  Clock::time_point last_, begin_;
  std::vector<double> late_;
  std::vector<Slow> slow_;
  std::function<std::string()> context_;
  double windowMax_ = 0, maxAt_ = 0, max_ = 0;
};

}  // namespace fox::studio
