// Factory "Scan Quality" (Normal / Fine) as far as the reverse engineering shows (re/notes/scan_settings.md section 2):
// it only selects the Poisson fusion level of the mesh export; tracking and decoding are the same in both.
#pragma once
#include <vector>

#include "export/mesh.h"

namespace fox::exp {

struct MeshLevelParams {
  int level = 0;
  double resolutionMm = 0;
  double samplesPerNode = 0;
};

// ActorHelper::GetFusionLevel for the Fox (JMRender @0x180007a50). `maxLenMm` = longest bounding-box edge of the scan.
// Hand scan: Normal 3 / 2 / 1 (<= 299.9, <= 999.9, larger), Fine 5 / 4 / 3. Table scan: < 100.1 -> 5, < 300.1 -> 4, else 2
// (the quality switch is not consulted).
int factoryMeshLevel(double maxLenMm, bool handScan, bool fine);

// meshReconPlugin GetParameter(level) for the Fox (re/notes/fusion.md section 7.3), levels 1..7; others are clamped.
MeshLevelParams factoryMeshLevelParams(int level);

// Longest bounding-box edge of the points (mm), 0 for an empty set.
double boundingBoxMaxLength(const std::vector<Eigen::Vector3f>& points);

}  // namespace fox::exp
