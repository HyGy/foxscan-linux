// Projective ICP of the factory tracker (FUN_18005b4d0 / FUN_18005d570 / FUN_18005d4e0, re/notes/fusion.md §3.5).
#pragma once

#include "fusion/frame.h"

#include <vector>

namespace fox::fusion {

enum class IcpType { PointToPoint = 0, PointToPlane = 1, PointToPlanePhotometric = 2 };

struct IcpParams {
  IcpType type = IcpType::PointToPlanePhotometric;  // P+0x70
  int iterations = 3;            // P+0x48
  double minInlierRatio = 0.3;   // P+0x50 (odometry) / P+0x60 = 0.5 (loop pairs)
  double maxDistance = 3.0;      // P+0x58, mm
  double minNormalCos = 0.9659258262890683;  // P+0x68 = cos 15 deg
  double lambda = 0.3;           // photometric weight (literal 0.3 of FUN_18004c620)
  // Stop when the update norm |x| falls below this (0 = off, the tracker runs a fixed count). Used by the
  // optimize_offline approximation with P+0x88 = 0.001 (ASSUMPTION: the factory threshold applies to the update).
  double convergence = 0;
};

// One accumulation pass (FUN_18005b4d0). Every src pixel with a valid normal is transformed by T, projected with
// `cam` (rounded) into dst and rejected if outside, if the dst normal is NaN, if |q - Tp| >= maxDistance or if
// (R n_src) . n_dst <= minNormalCos. Residuals (linearised at Tp, update x = [omega, t], T <- exp(x) T):
//   geometric r = (q - Tp) . n_dst, J = [n_dst x Tp, -n_dst];
//   photometric r = I_src(u) - I_dst(pi(Tp)) on the gradient-magnitude images, J from the dst dx/dy and K;
//   type 2: H = (1 - lambda) H_geo + lambda (max r_geo^2 / max r_photo^2) H_photo (same for b).
// Type 0 builds the point-to-point information matrix (Open3D GetInformationMatrixFromPointClouds form).
struct IcpSystem {
  Mat6 H = Mat6::Zero();
  Vec6 b = Vec6::Zero();
  int inliers = 0;
  int valid = 0;     // src pixels with a valid normal (ratio denominator; ASSUMPTION, re/notes/fusion.md §11 Q4)
  double ratio() const { return valid > 0 ? static_cast<double>(inliers) / valid : 0.0; }
};
IcpSystem accumulateIcp(const Frame& src, const Frame& dst, const Camera& cam, const Mat4& T, IcpType type,
                        double maxDistance, double minNormalCos, double lambda);

struct IcpResult {
  bool ok = false;
  int iterations = 0;    // updates applied
  double inlierRatio = 0;  // of the last accumulation
  bool singular = false;
  // Diagnostics: ratio of the first accumulation, the iteration that failed the ratio gate (-1: none), and
  // min / max eigenvalue of the translational block of the last normal matrix (small = ICP can slide).
  double firstRatio = -1;
  int failedAt = -1;
  double transCond = -1;
  Vec6 lastUpdate = Vec6::Zero();  // the last applied update x = [omega (rad), t (mm)]
};

// FUN_18005d570: `iterations` passes; a pass whose inlier ratio is below minInlierRatio fails the match; a singular
// system stops early (ASSUMPTION: with success, the decompiled return value is not fully resolved). T maps src to dst
// and is updated in place.
IcpResult runIcp(const Frame& src, const Frame& dst, const Camera& cam, Mat4& T, const IcpParams& p);

// FUN_180099480 (optimize_offline, intra-group): joint multi-view projective ICP. Every frame pair (a < b) is
// associated as in accumulateIcp (src a, dst b, T_ab = inv(P_b) P_a, type / distance / cosine of `p`); the pair
// systems are mapped onto world-frame pose updates (P <- exp(xi) P, x_ab = Ad(inv P_b) (xi_a - xi_b)) and summed
// into one dense 6(n-1) x 6(n-1) system with the first pose fixed. Up to p.iterations Gauss-Newton steps; stops when
// the largest update component is below p.convergence (ASSUMPTION for the factory threshold P+0x88).
// p.minInlierRatio is not used. A frame without any correspondence keeps its pose (tiny diagonal damping, ours).
struct MultiViewResult {
  int iterations = 0;
  bool converged = false;
  int pairsWithInliers = 0;  // in the last iteration
};
// One Gauss-Newton step of a joint multi-view system: pair q = (a, b) contributes sys[q] (H, b of the left update of
// T_ab = inv(P_b) P_a in the b frame, as accumulateIcp) through x_ab = Ad(inv P_b) (xi_a - xi_b); dense solve with
// node 0 fixed (tiny diagonal damping keeps frames without correspondences in place); poses updated as
// P <- exp(xi) P. Returns the largest |xi| component, or -1 if the solve failed (poses unchanged).
double solveJointStep(const std::vector<std::pair<int, int>>& pairs, const std::vector<IcpSystem>& sys,
                      std::vector<Mat4>& poses);

MultiViewResult refineMultiView(const std::vector<const Frame*>& frames, std::vector<Mat4>& poses, const Camera& cam,
                                const IcpParams& p);

// FUN_18005d4e0: point-to-point information matrix of the correspondences under T.
Mat6 informationMatrix(const Frame& src, const Frame& dst, const Camera& cam, const Mat4& T, double maxDistance,
                       double minNormalCos);

// Rotation of rgbdfusion::Rotation::from_euler_angles for the ICP update: R = Rz(c) Ry(b) Rx(a) (ASSUMPTION for the
// order; it matters only to second order for the small ICP steps).
Eigen::Matrix3d rotationFromEuler(double a, double b, double c);

}  // namespace fox::fusion
