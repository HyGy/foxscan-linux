// Screened-Poisson meshing of a merged, oriented point cloud (Open3D, CPU), as the factory does it: octree depth from
// the bounding-box extent and the resolution, density trim, island removal; plus the "watertight for printing" mode.
#pragma once
#include "export/mesh.h"

namespace fox::exp {

struct MeshParams {
  double resolution = 1.7;         // target cell size in mm (factory Fox setting [PoissonRecon] resolution)
  double samplesPerNode = 1.5;     // factory default for the Fox settings file
  double pointWeight = 2.0;        // Open3D default
  int minDepth = 5, maxDepth = 11; // clamp of ceil(log2(extent / resolution))
  int depthOverride = 0;           // > 0: use this depth instead of the computed one
  // Density trim: vertices are removed when their Open3D Poisson density is below the largest of these thresholds
  // (0 = criterion off). Open3D densities are on a log2-like scale (about 7-8 on well-sampled surface, e.g. median
  // 7.6, and low where the surface is extrapolated into unsampled space). The factory "trim 2.0" is PoissonRecon's
  // own value; that it equals this scale is an ASSUMPTION, so the measured criteria are:
  double trimDensity = 0.0;      // absolute threshold
  double trimBelowMedian = 0.5;  // threshold = median density - this
  double trimQuantile = 0.0;     // threshold = this quantile of the densities
  double islandAreaRatio = 5e-5;   // components smaller than this fraction of the total area are removed
  int keepComponents = 0;          // > 0: keep only this many largest (by area) components, drop all others (0 = off)
  // Small-hole fill (0 = off = factory behaviour): after the gap filter and the island removal, boundary loops with a
  // perimeter of at most this many mm are closed with a centroid fan. Ignored in the watertight mode.
  double fillHolesMm = 0.0;
  // Maximum gap (0 = off = factory behaviour): after Poisson, vertices farther than this many mm from the nearest INPUT
  // sample are removed together with their triangles (Poisson bridges unsampled gaps, e.g. between a bear's feet, with
  // surface that no measured point supports); islands are removed afterwards. Ignored in the watertight mode, which
  // fills holes on purpose.
  double maxGapMm = 0.0;
  // Complementary criterion (0 = off): triangles whose longest edge exceeds this factor x `resolution` are removed.
  double maxEdgeFactor = 0.0;
  // "Watertight for printing": no (or a light, `watertightTrimQuantile`) trim, non-manifold cleanup and filling of
  // the remaining holes up to `maxHoleEdges` boundary edges. The result is verified with analyseMesh().
  bool watertight = false;
  double watertightTrimQuantile = 0.0;
  size_t maxHoleEdges = 1000;
  int threads = -1;                // -1: all cores
};

// Octree depth the factory rule gives: ceil(log2(extent / resolution)), clamped to [minDepth, maxDepth].
int poissonDepth(double extentMm, const MeshParams& p);

// Marks which of `queries` have no point of `points` within `radius` (parallel voxel hash; exposed for tests).
std::vector<bool> farFromPoints(const std::vector<Eigen::Vector3d>& points, const std::vector<Eigen::Vector3d>& queries,
                                double radius, int threads = -1);

struct MeshReport {
  int depth = 0;
  double extentMm = 0;
  size_t inputPoints = 0;
  size_t trimmedVertices = 0, islandTriangles = 0, holesFilled = 0, keptComponents = 0;
  size_t gapVertices = 0, gapTriangles = 0, longEdgeTriangles = 0;
  double gapSeconds = 0;  // time spent in the maxGapMm / maxEdgeFactor filters  // removed by maxGapMm / maxEdgeFactor
  double seconds = 0;
  MeshStats stats;
};

// Needs points with normals (>= 100 points). The Poisson call itself cannot be interrupted: it runs on a worker
// thread, and a cancel returns immediately (the worker's result is discarded when it finishes; it still holds its
// memory until then). Errors and cancellation are returned in the Status; `out` is only valid on success.
Status poissonMesh(const PointSet& cloud, const MeshParams& params, TriMesh& out, MeshReport* report = nullptr,
                   const Progress& progress = {});

}  // namespace fox::exp
