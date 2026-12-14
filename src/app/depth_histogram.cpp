#include "app/depth_histogram.h"

#include <algorithm>
#include <cmath>

namespace fox::app {

DepthHistogram depthHistogram(const std::vector<Eigen::Vector3f>& points, double zMin, double zMax, int binCount) {
  DepthHistogram h;
  h.zMin = zMin;
  h.zMax = zMax;
  if (binCount < 1 || !(zMax > zMin)) return h;
  h.bins.assign(static_cast<size_t>(binCount), 0);
  const double scale = binCount / (zMax - zMin);
  for (const auto& p : points) {
    const double z = p.z();
    if (!(z >= zMin && z <= zMax)) continue;  // also rejects NaN
    const int b = std::min(binCount - 1, static_cast<int>(std::floor((z - zMin) * scale)));
    ++h.bins[static_cast<size_t>(b)];
    ++h.counted;
  }
  h.maxCount = *std::max_element(h.bins.begin(), h.bins.end());
  return h;
}

}  // namespace fox::app
