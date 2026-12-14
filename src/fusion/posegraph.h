// Post-scan pose-graph solvers of the factory (rgbd_optimize.cpp, re/notes/fusion.md §5) and the factory
// PointCloud::voxel_filter.
#pragma once

#include <opencv2/core.hpp>

#include <functional>
#include <vector>

#include "fusion/frame.h"

namespace fox::fusion {

// A relative-pose constraint: P_src = P_dst * T (T maps src coordinates to dst coordinates, the Open3D
// PoseGraphEdge convention), with its 6x6 information matrix (Open3D order: rotation, translation).
struct PoseEdge {
  int src = -1, dst = -1;
  Mat4 T = Mat4::Identity();
  Mat6 information = Mat6::Identity();
  // The factory solver puts the line process on every edge (FUN_180091ba0 has no exception); the Open3D-style
  // approximation of optimize_offline marks only non-consecutive pairs uncertain.
  bool uncertain = true;
};

struct PoseGraphOptions {
  int maxIterations = 1000;                // FUN_180098f30 argument (literal 1000)
  double maxCorrespondenceDistance = 1.0;  // line-process distance (P+0xc8 = 1.0 frames, P+0xd0 = 3.0 keyframes)
  double preference = 1.0;                 // preference_loop_closure (literal 1.0)
  double pruneThreshold = 0.25;            // edges whose line-process weight is <= 0.25 are dropped (literal)
};

struct PoseGraphReport {
  bool ran = false;
  int nodes = 0, edges = 0, keptEdges = 0;
  double ms = 0;
};

// FUN_180098f30: Levenberg-Marquardt with the line process (FUN_180097630, the algorithm of Open3D
// GlobalOptimizationLevenbergMarquardt; Open3D's implementation is used), then the edges whose line-process weight
// is <= pruneThreshold are dropped and LM runs again with 1000 x the distance (line process practically off).
// Node 0 keeps its pose (the factory solves for nodes 1..n-1 only). `poses` are updated in place.
PoseGraphReport optimizePoseGraph(std::vector<Mat4>& poses, const std::vector<PoseEdge>& edges,
                                  const PoseGraphOptions& opt);

// FUN_180093bc0: the same solver over groups of nodes that move rigidly together. group[i] is the group id of node
// i (< 0: node ignored); the representative of a group is its first member. Edges inside a group are dropped, the
// others are re-expressed between the representatives (T' = inv(P_rd) P_d T inv(P_s) P_rs), the graph of the
// representatives is solved with optimizePoseGraph and every member gets its representative's correction
// (P <- P_rep_new * inv(P_rep_old) * P). The group of node 0's representative stays fixed.
PoseGraphReport optimizeGroupedPoseGraph(std::vector<Mat4>& poses, const std::vector<int>& group,
                                         const std::vector<PoseEdge>& edges, const PoseGraphOptions& opt);

// A coloured point cloud with normals (rgbdfusion::PointCloud: colours, points, normals).
struct Cloud {
  std::vector<cv::Vec3b> colors;  // BGR
  std::vector<Eigen::Vector3f> points, normals;
  size_t size() const { return points.size(); }
  void append(const Cloud& o);
};

// RGBDFrame::to_cloud @0x180042db0: the pixels of the low-resolution maps whose normal is not NaN (vertex, normal,
// colour), transformed by `pose`.
Cloud frameToCloud(const Frame& f, const Mat4& pose = Mat4::Identity());

// PointCloud::voxel_filter @0x180035530: voxel index k = floor((p - min) / size) per axis; one *existing* point per
// voxel is kept (no averaging): the one closest to (k + 0.5) * size. The factory compares against (k + 0.5) * size
// without adding the bounding-box minimum back (VERIFIED in the decompile; reproduced as is). Ties keep the first
// point in input order. Output order: by voxel key ((kz * ny + ky) * nx + kx).
// factoryCentre = false compares against the true voxel centre min + (k + 0.5) * size instead (our deviation: the
// factory reference point lies far outside the voxel, towards the coordinate origin, i.e. the camera of frame 0, so
// it keeps the point nearest the camera in each voxel and biases a noisy surface towards it; task 06 notes).
Cloud voxelFilter(const Cloud& in, double size, bool factoryCentre = true);

// rgbdfusion::OptimizeClouds -> FUN_180095440 (optimize_offline, between groups): joint multi-view point-to-plane
// ICP of rigid clouds. For every pair (a < b) whose bounding boxes (grown by maxDistance) overlap, each point of a is
// mapped by T_ab = inv(P_b) P_a and associated with its nearest neighbour in b (Open3D KD-tree) if closer than
// maxDistance and the normals agree (cos > minNormalCos); point-to-plane systems as accumulateIcp type 1, solved
// jointly with solveJointStep (first pose fixed). Up to `iterations` steps, stops when the largest update component
// is below `convergence`. The factory passes ICP type P+0x70 = 2; how a photometric term would be formed on clouds
// is not known, so only the geometric term is used (ASSUMPTION / deviation).
struct CloudRefineResult {
  int iterations = 0;
  bool converged = false;
  int pairs = 0;  // overlapping pairs
};
// `onIteration(i, iterations)` is called before every step; returning false stops the refinement. `fastNearest` finds the
// nearest neighbour within maxDistance with a uniform grid instead of the Open3D KD-tree (same correspondences up to exact
// distance ties, several times faster).
CloudRefineResult refineClouds(const std::vector<Cloud>& clouds, std::vector<Mat4>& poses, double maxDistance,
                               double minNormalCos, int iterations, double convergence,
                               const std::function<bool(int, int)>& onIteration = {}, bool fastNearest = false);

}  // namespace fox::fusion
