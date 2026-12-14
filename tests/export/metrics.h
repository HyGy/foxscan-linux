// Mesh-vs-analytic-surface metrics for the measurements (RMS and maximum vertex distance, surface->mesh Hausdorff).
#pragma once
#include <algorithm>

#include <open3d/geometry/KDTreeFlann.h>
#include <open3d/geometry/PointCloud.h>

#include "shapes.h"

namespace fox::exp::testing {

struct Fit {
  double rmsMeshToTruth = 0, maxMeshToTruth = 0;  // mesh vertices -> true surface
  double maxTruthToMesh = 0, rmsTruthToMesh = 0;  // true surface samples -> nearest mesh vertex
};

inline Fit measureFit(const TriMesh& m, const Shape& s) {
  Fit f;
  double sq = 0;
  for (const auto& v : m.vertices) {
    const double d = s.distance(v.cast<double>());
    sq += d * d;
    f.maxMeshToTruth = std::max(f.maxMeshToTruth, d);
  }
  f.rmsMeshToTruth = std::sqrt(sq / static_cast<double>(std::max<size_t>(1, m.vertices.size())));
  open3d::geometry::PointCloud pc;
  for (const auto& v : m.vertices) pc.points_.push_back(v.cast<double>());
  open3d::geometry::KDTreeFlann tree(pc);
  double sq2 = 0;
  std::vector<int> idx(1);
  std::vector<double> d2(1);
  for (const auto& p : s.surfaceSamples) {
    tree.SearchKNN(p, 1, idx, d2);
    const double d = std::sqrt(d2[0]);
    sq2 += d2[0];
    f.maxTruthToMesh = std::max(f.maxTruthToMesh, d);
  }
  f.rmsTruthToMesh = std::sqrt(sq2 / static_cast<double>(s.surfaceSamples.size()));
  return f;
}

}  // namespace fox::exp::testing
