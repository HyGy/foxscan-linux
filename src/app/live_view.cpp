#include "app/live_view.h"

namespace fox::app {

const char* slamStateKey(SlamState s) {
  switch (s) {
    case SlamState::Excellent: return "app.slam.excellent";
    case SlamState::OutOfSight: return "app.slam.outOfSight";
    case SlamState::LostTracking: return "app.slam.lost";
    case SlamState::TooFar: return "app.slam.tooFar";
    case SlamState::TooClose: return "app.slam.tooClose";
  }
  return "app.slam.excellent";
}

Rgb8 slamStateColor(SlamState s) { return s == SlamState::Excellent ? Rgb8{106, 136, 255} : Rgb8{255, 26, 168}; }

SlamState depthState(double meanZ, double zMin, double zMax, double fraction) {
  const double range = zMax - zMin;
  if (meanZ <= 0 || range <= 0) return SlamState::Excellent;
  if (meanZ > zMax - fraction * range) return SlamState::TooFar;
  if (meanZ < zMin + fraction * range) return SlamState::TooClose;
  return SlamState::Excellent;
}

double meanDepth(const std::vector<Eigen::Vector3f>& points) {
  if (points.empty()) return 0;
  double s = 0;
  for (const auto& p : points) s += p.z();
  return s / static_cast<double>(points.size());
}

void LiveFrameRing::push(LiveFramePtr f) {
  if (!f) return;
  points_ += f->points.size();
  frames_.push_back(std::move(f));
}

std::vector<LiveFramePtr> LiveFrameRing::retire(size_t keepFrames, size_t keepPoints) {
  std::vector<LiveFramePtr> out;
  while (frames_.size() > 1 && (frames_.size() > keepFrames || points_ > keepPoints)) {
    points_ -= frames_.front()->points.size();
    out.push_back(std::move(frames_.front()));
    frames_.pop_front();
  }
  return out;
}

void LiveFrameRing::clear() {
  frames_.clear();
  points_ = 0;
}

}  // namespace fox::app
