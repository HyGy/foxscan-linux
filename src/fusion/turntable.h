// Manual turntable mode / base-plane exclusion (task 16), following the factory TurnTableConstraint
// (rgbdfusion::TrunTableConstraint::judge @0x18003e8f0, re/notes/workflow.md section 5, re/notes/fusion.md section 3.3).
//
// Factory behaviour (decompile, see docs/tasks/16-turntable.md): a plane (origin, normal) plus a slab (TolDown, TolUp)
// and a radius round the axis (origin, normal). A point is KEPT iff (h >= TolUp || h <= TolDown) && radial <= radius,
// with h = (p - origin) . normal. It is applied per frame in RGBDFusion::preprocess to the low-res and the high-res
// vertex maps (camera-B frame): rejected pixels get a NaN normal and depth 0 before SIFT / FPFH / gradients / to_cloud,
// so the same filter feeds tracking and the fused cloud. The plane is fitted in the camera-A frame and moved to the
// camera-B frame with the A->B rigid transform.
#pragma once

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include <cstdint>
#include <vector>

#include "fusion/frame.h"
#include "fusion/posegraph.h"

namespace fox::fusion {

// Settings (config key `turntable.*`). Defaults = the factory Fox values (Config/scaner_settings_Lizard.ini of the JMStudio
// install: TolUp -5, TolDown -200, TolRadius 100, BaseTol 5). The Fox uses the Lizard file (re/notes/fusion.md).
struct TurntableParams {
  bool enabled = false;       // off in hand mode, on for table mode
  double tolUpMm = -5.0;      // top of the removed slab relative to the plane (factory Fox ini TolUp -5: the table top and 5 mm below stay)
  double tolDownMm = -200.0;  // bottom of the removed slab (factory Fox ini TolDown -200)
  double radiusMm = 100.0;    // everything farther from the axis (plane origin, plane normal) is removed (factory Fox ini TolRadius 100)
  double baseTolMm = 1.5;     // plane-fit inlier distance (factory BaseTol is the PlaneFitting tolerance; ASSUMPTION)
};

struct BasePlane {
  Eigen::Vector3d origin = Eigen::Vector3d::Zero();
  Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
};

class TurntableConstraint {
 public:
  Eigen::Vector3d origin = Eigen::Vector3d::Zero();
  Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
  double tolUp = 0, tolDown = 0, radius = 10000;  // the factory "no constraint" values (keeps everything)

  static TurntableConstraint fromPlane(const BasePlane& plane, const TurntableParams& p);

  // Factory judge: true = the point is REJECTED (inside the slab or outside the radius). Non-finite points are rejected.
  bool reject(const Eigen::Vector3f& p) const;
  // Signed height above the plane and distance from the axis.
  void heightRadial(const Eigen::Vector3d& p, double& h, double& radial) const;
  // Rigid transform of the plane (TurnTableConstraint::Transform); T maps the current frame to the new frame.
  TurntableConstraint transformed(const Mat4& T) const;
};

// Applies the constraint to one vertex/normal/depth map set (preprocess step): every pixel with depth > 0 whose vertex
// is rejected gets a NaN normal and depth 0. vmap/nmap CV_32FC3, depth CV_32F. Returns the number of removed pixels.
int applyConstraintToMaps(const TurntableConstraint& c, const cv::Mat& vmap, cv::Mat& nmap, cv::Mat& depth);

// "Delete excess data": keep mask (1 = keep) and compaction helpers, pure functions usable by export.
std::vector<uint8_t> keepMask(const TurntableConstraint& c, const std::vector<Eigen::Vector3f>& points);
template <class T>
void compactByMask(std::vector<T>& v, const std::vector<uint8_t>& keep) {
  if (v.size() != keep.size()) return;
  size_t o = 0;
  for (size_t i = 0; i < v.size(); ++i)
    if (keep[i]) {
      if (o != i) v[o] = std::move(v[i]);
      ++o;
    }
  v.resize(o);
}
// Removes everything the constraint rejects (points, normals, colours kept parallel). Returns the removed count.
size_t deleteExcess(const TurntableConstraint& c, Cloud& cloud);
size_t deleteExcess(const TurntableConstraint& c, std::vector<Eigen::Vector3f>& points);
// The constraint of the first tracked frame expressed in the model (world) frame, for a clean-up of the merged cloud.
// `constraintB` is in the camera-B frame of that frame; `poseB` maps that frame to the world (identity for frame 0).
// Valid because the table plane and axis are invariant under the table rotation (the world is object-fixed).
TurntableConstraint constraintInWorld(const TurntableConstraint& constraintB, const Mat4& poseB);

// ---- base-plane detection (replaces the factory manual selection + FitPlanePCA) ----
struct BasePlaneParams {
  double inlierTolMm = 1.5;       // RANSAC / refit inlier distance
  int maxPoints = 20000;          // the input is subsampled to about this many points
  int iterations = 600;
  double minInlierFraction = 0.2;  // of the (subsampled, finite) points
  int minInliers = 300;
  double minLineRatio = 0.05;      // middle / largest covariance eigenvalue of the inliers (factory: LineDegenerate)
  double minViewCos = 0.17;        // |n.z| of the camera-A frame: the plane must not be (nearly) edge-on to the camera
  double minAboveFraction = 0.5;   // of the non-plane points, the share on the camera side of the plane
  uint32_t seed = 1;
};

enum class BasePlaneStatus { Ok, TooFewPoints, NoPlane, TooFewInliers, LineDegenerate, EdgeOn, ObjectBelow };
const char* basePlaneStatusName(BasePlaneStatus s);

struct BasePlaneResult {
  BasePlaneStatus status = BasePlaneStatus::TooFewPoints;
  bool ok() const { return status == BasePlaneStatus::Ok; }
  BasePlane plane;          // origin = centroid of the inliers, normal oriented like the factory (n.z <= 0, camera side)
  int inliers = 0, total = 0;
  double rmsMm = 0;         // RMS distance of the inliers to the refitted plane
  double lineRatio = 0;
  double aboveFraction = 0;
};

// Fits the dominant plane to points in the camera-A frame (mm; z forward) taken from the first frames or from the
// accumulated model: RANSAC, then PCA refits of the inliers, then the plausibility checks. The camera does not move
// relative to the turntable, so clouds of several frames can simply be concatenated in the camera-A frame.
BasePlaneResult fitBasePlane(const std::vector<Eigen::Vector3f>& points, const BasePlaneParams& p = {});

// The factory's fit (re/JMRender.c Basementhelper::FittingPlane + FitPlanePCA): no RANSAC and no plausibility checks, one PCA
// over all (<= ~15000, strided) finite points; needs >= 10 points; rejected only when the points are (nearly) a line
// (middle / largest covariance eigenvalue < 0.01, or largest <= 1e-9). Normal flipped to n.z <= 0. `inlierTolMm` only fills the
// reported inlier count / rms. Few or noisy points give a poor plane: the factory accepts that too.
BasePlaneResult fitBasePlaneFactory(const std::vector<Eigen::Vector3f>& points, double inlierTolMm = 1.5);

}  // namespace fox::fusion
