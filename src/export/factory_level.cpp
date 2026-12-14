#include "export/factory_level.h"

#include <algorithm>

namespace fox::exp {

int factoryMeshLevel(double maxLenMm, bool handScan, bool fine) {
  if (!handScan) {
    if (maxLenMm < 100.1) return 5;
    return maxLenMm < 300.1 ? 4 : 2;
  }
  if (!fine) {
    if (maxLenMm > 999.9) return 1;
    return maxLenMm <= 299.9 ? 3 : 2;
  }
  if (maxLenMm > 999.9) return 3;
  return maxLenMm <= 299.9 ? 5 : 4;
}

MeshLevelParams factoryMeshLevelParams(int level) {
  static const MeshLevelParams kTable[] = {{1, 1.7, 1.7}, {2, 0.7, 0.7}, {3, 0.5, 0.5}, {4, 0.4, 0.5},
                                           {5, 0.3, 0.2}, {6, 0.2, 0.2}, {7, 0.1, 0.1}};
  return kTable[std::clamp(level, 1, 7) - 1];
}

double boundingBoxMaxLength(const std::vector<Eigen::Vector3f>& points) {
  if (points.empty()) return 0;
  Eigen::Vector3f lo = points.front(), hi = points.front();
  for (const auto& p : points) {
    lo = lo.cwiseMin(p);
    hi = hi.cwiseMax(p);
  }
  return (hi - lo).maxCoeff();
}

}  // namespace fox::exp
