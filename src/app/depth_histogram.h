// Depth distribution of the current frame's valid points (the factory vertical "distance" histogram, 400..250 mm).
// No GUI dependency.
#pragma once
#include <vector>

#include <Eigen/Core>

namespace fox::app {

struct DepthHistogram {
  double zMin = 250.0, zMax = 400.0;
  std::vector<int> bins;  // bins[0] = nearest slice [zMin, zMin+w), bins.back() = farthest; points outside the range are ignored
  int maxCount = 0;
  int counted = 0;        // points inside the range
};

// `binCount` < 1 or zMax <= zMin gives an empty histogram. A point with z == zMax falls into the last bin.
DepthHistogram depthHistogram(const std::vector<Eigen::Vector3f>& points, double zMin, double zMax, int binCount);

}  // namespace fox::app
