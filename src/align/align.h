// Alignment of several scans of one object (task 14). Point sets are in millimetres with normals; a transform maps
// scan coordinates into the reference scan's frame (T * p). Errors are returned as Status (never thrown); long calls
// report progress and can be cancelled through the Progress callback (return false).
//
// Factory mapping (re/notes/workflow.md §4: Super4PCS delta 5 mm, voxel 10 mm, overlap 0.9, 1e7 samples, then ICP):
//  - voxel 10 mm           -> AlignParams::voxel (down-sampling for FPFH/RANSAC), same value.
//  - delta 5 mm            -> AlignParams::delta: the final ICP inlier distance (the Super4PCS "delta" is the
//                             point-matching tolerance of the fine registration, the same role).
//  - overlap 0.9           -> NO direct counterpart: Super4PCS uses it as the *expected* overlap of its search; the
//                             Open3D feature-based RANSAC needs no such estimate. We only *accept* a result whose
//                             ICP overlap (inlier fraction of the smaller cloud) is >= AlignParams::minOverlap.
//  - 1e7 samples           -> ransacIterations x ransacChunks (RANSAC hypotheses, not Super4PCS base samples).
// Open3D has no Super4PCS; this is FPFH feature RANSAC + ICP, so results are not identical to the factory's.
#pragma once
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "export/mesh.h"

namespace fox::align {

using fox::exp::PointSet;
using fox::exp::Progress;
using fox::exp::Status;
using Mat4 = Eigen::Matrix4d;

struct AlignParams {
  double voxel = 10.0;           // mm, down-sampling for global registration (factory 10)
  double delta = 5.0;            // mm, final ICP inlier distance (factory delta 5)
  double ransacDistance = 15.0;  // mm, RANSAC inlier distance (1.5 voxel)
  int ransacIterations = 100000; // hypotheses per chunk
  int ransacChunks = 4;          // chunks (cancel / progress between chunks); the best hypothesis is kept
  double minOverlap = 0.3;       // accept a pair if the overlap (inlier fraction of the smaller scan) >= this
  int minPoints = 100;           // a scan with fewer points is refused
  int icpIterations = 50;        // per ICP stage
  bool poseGraph = false;        // alignScans: global pose-graph optimisation over all successful pair edges
  double mergeVoxel = 0.0;       // mm, voxel-average the merged cloud (0 = plain concatenation)
  int seed = 0;                  // RANSAC random seed; 0 = fixed default (deterministic)
};

// Result of registering `src` onto `dst`.
struct PairReport {
  bool ok = false;
  Mat4 T = Mat4::Identity();   // src -> dst
  double fitnessSrc = 0;       // fraction of src points with a dst neighbour within delta/2 (acceptance distance)
  double fitnessDst = 0;       // same, dst in src
  double overlap = 0;          // inlier fraction of the smaller scan = max(fitnessSrc, fitnessDst) by construction
  double rmse = 0;             // mm, RMS point-to-point distance of the inliers
  double ransacFitness = 0;    // fitness of the global stage (before ICP)
  double ms = 0;
};

// Two-scan alignment: global registration + ICP. `src`/`dst` need normals.
Status alignPair(const PointSet& src, const PointSet& dst, const AlignParams& p, PairReport* out,
                 const Progress& progress = {});

struct ScanReport {
  Status status;        // per-scan outcome; a failed scan is left out of the merge
  int parent = -1;      // scan it was registered against (-1: the reference itself or failed)
  PairReport pair;      // registration to `parent`
};

struct AlignResult {
  std::vector<Mat4> transforms;   // per scan, scan -> reference frame (identity for the reference and failed scans)
  std::vector<ScanReport> scans;
  PointSet merged;                // aligned scans (ok ones) in the reference frame
  bool poseGraphApplied = false;
  double rmsAllEdges = 0;         // mm, RMS inlier distance over all successful pairs after the final transforms
  double ms = 0;
};

// N scans against scans[reference]. Greedy growth: the not yet aligned scan with the best overlap to any aligned scan
// is attached next, so scans that do not overlap the reference directly can still be chained. A failing scan is
// reported in AlignResult::scans and does not stop the others. Returns an error for failed preconditions (fewer than
// two scans, bad reference, empty/normal-less scan), when no scan could be aligned, or on cancellation.
Status alignScans(const std::vector<PointSet>& scans, int reference, const AlignParams& p, AlignResult* out,
                  const Progress& progress = {});

// Manual alignment from marker pairs (src_i <-> dst_i).
struct MarkerPair {
  Eigen::Vector3d src, dst;
};
struct ManualResult {
  Mat4 T = Mat4::Identity();     // src -> dst
  double pairRms = 0;            // mm, RMS distance of the marker pairs after the landmark transform
  double pairRmsAfterIcp = 0;    // mm, same for the final T (equals pairRms without refinement)
  PairReport icp;                // refinement report (ok only when refinement ran)
};
// Rigid (no scale) Kabsch landmark transform. Errors: fewer than 3 pairs, collinear or coincident markers.
// refine: ICP point-to-plane from the landmark transform (needs normals on both sets); a failed refinement keeps
// the landmark transform (success status, ManualResult::icp.ok = false).
Status alignManual(const PointSet& src, const PointSet& dst, const std::vector<MarkerPair>& pairs, bool refine,
                   const AlignParams& p, ManualResult* out, const Progress& progress = {});

// Pure landmark transform without any cloud (used by alignManual and tests).
Status landmarkTransform(const std::vector<MarkerPair>& pairs, Mat4* T, double* rms);

PointSet transformPointSet(const PointSet& in, const Mat4& T);

}  // namespace fox::align
