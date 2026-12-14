// Feature matching and 3-point RANSAC of the factory tracker (re/notes/fusion.md §3.3 step 4, §3.5).
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "fusion/frame.h"

namespace fox::fusion {

struct SiftParams {
  // cv::SIFT::create arguments of the RGBDFusion ctor (FUN_1800467a0).
  int nFeatures = 300;
  int nOctaveLayers = 3;
  double contrastThreshold = 0.001;
  double edgeThreshold = 20;
  double sigma = 2.0;
};

// SIFT on the high-res gray (masked by `mask`, CV_8U, may be empty), then the 3-D lift of FUN_180011590: the depth
// at the keypoint is the bilinear interpolation of its four neighbour pixels (all must be > 0); the normal is the
// plane fitted (SVD null vector) to the four neighbour vertices relative to the keypoint, oriented so that
// n . p >= 0. Keypoints without a valid lift are dropped together with their descriptor row.
class SiftExtractor {
 public:
  explicit SiftExtractor(const SiftParams& p = {});
  FeatureSet extract(const cv::Mat& gray8, const cv::Mat& mask, const cv::Mat& depth, const Camera& cam) const;

 private:
  cv::Ptr<cv::SIFT> sift_;
};

// Mutual nearest neighbours in L2 (cv::BFMatcher(NORM_L2, crossCheck = true), knnMatch k = 1): (src, dst) indices.
std::vector<std::pair<int, int>> mutualMatches(const cv::Mat& srcDesc, const cv::Mat& dstDesc);
// The original cv::BFMatcher implementation (reference for tests and equivalence checks).
std::vector<std::pair<int, int>> mutualMatchesReference(const cv::Mat& srcDesc, const cv::Mat& dstDesc);

struct RansacParams {
  int maxIterations = 6000;    // P+0x18
  double edgeRatio = 0.9;      // P+0x20 (odometry) / P+0x28 = 0.999 (keyframe and loop matches)
  double maxDistance = 3.0;    // P+0x30, mm
  double minNormalCos = 0.8660254037844387;  // P+0x38 = cos 30 deg
};

struct RansacResult {
  bool ok = false;
  Mat4 T = Mat4::Identity();   // dst = T * src
  int matches = 0, inliers = 0, iterations = 0;
};

// FUN_1800125a0 after the descriptor match: random triples (partial Fisher-Yates over the match list), all three
// squared edge lengths must agree both ways (|e_dst|^2 * r < |e_src|^2 and |e_src|^2 * r < |e_dst|^2), rigid fit,
// inliers = distance < maxDistance and rotated src normal . dst normal > minNormalCos. Stops after maxIterations or
// once the best inlier count exceeds max(int(0.75 * matches), 6). Needs at least 4 matches; success needs more than 5
// inliers, then the pose is refitted on all inliers of the best hypothesis.
// The factory seeds rand() with time(); we use a caller-provided engine so runs are reproducible.
RansacResult ransacRigid(const FeatureSet& src, const FeatureSet& dst, const std::vector<std::pair<int, int>>& matches,
                         const RansacParams& p, std::mt19937& rng);

// Least-squares rigid transform (rgbdfusion AbsoluteOrientation equivalent, Umeyama without scale).
Mat4 absoluteOrientation(const std::vector<Eigen::Vector3f>& src, const std::vector<Eigen::Vector3f>& dst);

struct FpfhParams {
  double radius = 4.0;   // P+0x40, mm (role ASSUMPTION, re/notes/fusion.md §11 Q2)
  int maxNeighbours = 30;  // literal 30 of the compute_fpfh call (role ASSUMPTION)
  int maxKeypoints = 600;  // our choice: the factory keypoint rule is not reverse-engineered
};

// FPFH fallback features on the low-res vertex/normal maps (Open3D ComputeFPFHFeature). This is an approximation:
// the factory PointCloud::compute_fpfh keypoint selection is unknown (re/notes/fusion.md §11 Q2).
FeatureSet computeFpfh(const cv::Mat& vmap, const cv::Mat& nmap, const FpfhParams& p);

}  // namespace fox::fusion
