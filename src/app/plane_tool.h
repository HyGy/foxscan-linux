// GUI-free helpers of the hand-scan base-plane tool (task 18, A3 part 3): several plane candidates by iterative RANSAC, the
// choice of the BACKGROUND plane with the help of the camera positions, a plane from three picked points, the removal
// preview and the "orient by plane" transform. Works on plain vectors in the scan frame (mm); ScanEngine feeds it.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "app/edit_ops.h"

namespace fox::app::edit {

struct PlaneCandidate {
  PlaneFit fit;                 // origin/normal (normal points to the KEPT side = camera / object side), rectangle of the inliers
  double extentU = 0, extentV = 0;  // in-plane size of the inliers (mm, 2 sqrt(3 lambda) of the in-plane covariance)
  double cameraDistMm = 0;      // mean distance of the camera centres from the plane, positive on the kept side (0 when no cameras)
  double aboveFraction = 0;     // of the points that are not on the plane, the share on the kept side
  double thicknessMm = 0;       // rms distance of the inliers
  double peakRatio = 0;         // point density inside the inlier slab / the larger density of the two flanking slabs (a sheet stands out, a slice of a smooth surface does not)
  bool eligible = false;        // could be the background: large enough, cameras in front of it, nearly everything else in front
};

struct PlaneSearchParams {
  double inlierTolMm = 2.0;        // RANSAC / refit inlier distance
  int maxCandidates = 6;
  int maxPoints = 60000;           // the input is subsampled to about this many points
  int iterations = 600;
  double minInlierFraction = 0.03; // of the sampled points: a candidate needs this many inliers ...
  double minExtentMm = 60.0;       // ... and both in-plane sizes at least this large
  double minAboveFraction = 0.85;  // background rule: this share of the other points must lie on the camera side
  double minPeakRatio = 3.0;       // background rule: the layer must stand out from its surroundings (see PlaneCandidate::peakRatio)
  double nearBestFraction = 0.4;   // background rule: only planes with at least this share of the best eligible plane's inliers compete
  uint32_t seed = 1;
};

struct PlaneSearchResult {
  std::vector<PlaneCandidate> candidates;  // in the order found (largest first)
  int chosen = -1;                         // index of the background plane; -1 when no candidate satisfies the background rule
  int bestGuess = -1;                      // the candidate that comes closest (most points in front of it), for the explanation
  bool rule() const { return chosen >= 0; }
  int sampled = 0;                         // points the search worked on
  double ms = 0;
};

// Iterative RANSAC (plane found, its inliers removed, again). `cameras` = camera centres in the same frame (may be empty: the
// kept side is then the side with most points). The background plane is the eligible candidate farthest from the cameras.
PlaneSearchResult findPlaneCandidates(const std::vector<Eigen::Vector3f>& points, const std::vector<Eigen::Vector3f>& cameras,
                                      const PlaneSearchParams& p = {});

// Plane through three picked points. The normal points to the side with the cameras (or most points); `flip` reverses it.
// Fails (ok = false) for collinear points. Inliers and the rectangle (for drawing) come from `points` within `tolMm`.
PlaneFit planeFromPoints(const Eigen::Vector3d& a, const Eigen::Vector3d& b, const Eigen::Vector3d& c, const std::vector<Eigen::Vector3f>& points,
                         const std::vector<Eigen::Vector3f>& cameras, double tolMm, bool flip = false);

// Same plane, other side kept (normal reversed; origin and rectangle unchanged).
PlaneFit flippedPlane(const PlaneFit& f);

// The rectangle of the inliers within `tolMm` of the plane (centre, axes, half sizes, inlier count, rms); points may be any frame.
void fillPlaneRect(PlaneFit& f, const std::vector<Eigen::Vector3f>& points, double tolMm);

// The removal preview: how many points the rule deletes and a thinned copy of them (for the highlight).
struct PlanePreview {
  size_t total = 0, removed = 0, kept = 0;
  std::vector<Eigen::Vector3f> removedPoints;  // session (world) frame, at most the requested number
  double ms = 0;
};

// Rigid transform (session frame -> new frame) that makes the plane (origin, normal; session frame) the XY plane with the
// normal along +Z and `xyOrigin` (a point of the plane) the origin; the X axis is the projection of the session X axis.
Eigen::Matrix4d orientToPlane(const Eigen::Vector3d& origin, const Eigen::Vector3d& normal, const Eigen::Vector3d& xyOrigin);

}  // namespace fox::app::edit
