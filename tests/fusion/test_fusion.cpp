// fox_fusion tests: synthetic known-pose data (ray-cast textured height field) and, when the private fixtures are
// present, real Fox frames (a real static sequence and real frames warped with a known rigid motion).
#include <gtest/gtest.h>

#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>

#include "calib/calib.h"
#include "depth/oneshot.h"
#include "fusion/features.h"
#include "fusion/frame.h"
#include "fusion/fusion.h"
#include "fusion/icp.h"
#include "synthetic.h"

namespace fs = std::filesystem;
using namespace fox::fusion;
using namespace fox::fusion::test;

namespace {

const std::string kFixtures = JM_FIXTURES_DIR;

void record(const std::string& name, double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.4g", v);
  ::testing::Test::RecordProperty(name, buf);
  std::printf("  [measure] %s = %s\n", name.c_str(), buf);
}

FramePtr makeFrame(const Fusion& fu, const Scene& s, const Mat4& pose, double limit = 1e9) {
  return fu.preprocess(s.frame(pose, limit));
}

// Mean distance between T p and gt p over the valid vertices of `f` (insensitive to the near-degenerate
// rotation/translation pairs of a photometric-only solve).
double pointError(const Mat4& T, const Mat4& gt, const Frame& f) {
  double sum = 0;
  int n = 0;
  for (int y = 0; y < f.vmap.rows; ++y)
    for (int x = 0; x < f.vmap.cols; ++x) {
      if (std::isnan(f.nmap.at<cv::Vec3f>(y, x)[0])) continue;
      const cv::Vec3f v = f.vmap.at<cv::Vec3f>(y, x);
      const Eigen::Vector4d p(v[0], v[1], v[2], 1);
      sum += (T * p - gt * p).head<3>().norm();
      ++n;
    }
  return n ? sum / n : 0;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Step 1: vertex/normal maps and gradient images.

TEST(FusionMaps, PlaneVerticesAndNormals) {
  const Camera c = camLo();
  cv::Mat depth(c.height, c.width, CV_32F, cv::Scalar(300));
  depth(cv::Rect(40, 20, 3, 3)).setTo(0);  // a hole
  cv::Mat v, n;
  computeVertexNormalMaps(depth, c, v, n);
  const cv::Vec3f p = v.at<cv::Vec3f>(10, 100);
  EXPECT_NEAR(p[0], (100 - c.cx) * 300 / c.fx, 1e-3);
  EXPECT_NEAR(p[1], (10 - c.cy) * 300 / c.fy, 1e-3);
  EXPECT_FLOAT_EQ(p[2], 300);
  const cv::Vec3f nn = n.at<cv::Vec3f>(10, 100);
  EXPECT_NEAR(nn[2], -1.0, 1e-6);  // (down - p) x (right - p) points to the camera
  // The bottom-right corner belongs to no triangle; hole pixels and their up/left neighbours have no valid
  // triangle of their own but may still get contributions.
  EXPECT_TRUE(std::isnan(n.at<cv::Vec3f>(c.height - 1, c.width - 1)[0]));
  EXPECT_TRUE(std::isnan(n.at<cv::Vec3f>(21, 41)[0]));
  EXPECT_FALSE(std::isnan(n.at<cv::Vec3f>(c.height - 1, 0)[0]));
  EXPECT_EQ(v.at<cv::Vec3f>(21, 41)[2], 0.0f);
}

TEST(FusionMaps, TiltedPlaneNormal) {
  const Camera c = camLo();
  // Plane z = 300 + 0.5 x  ->  normal ~ (0.5, 0, -1) normalised (pointing to the camera).
  cv::Mat depth(c.height, c.width, CV_32F);
  for (int y = 0; y < c.height; ++y)
    for (int x = 0; x < c.width; ++x) {
      // Ray (u - cx)/fx * z = X, z = 300 + 0.5 X  ->  z = 300 / (1 - 0.5 (u - cx)/fx).
      depth.at<float>(y, x) = static_cast<float>(300.0 / (1 - 0.5 * (x - c.cx) / c.fx));
    }
  cv::Mat v, n;
  computeVertexNormalMaps(depth, c, v, n);
  const Eigen::Vector3f expect = Eigen::Vector3f(0.5f, 0, -1).normalized();
  const cv::Vec3f g = n.at<cv::Vec3f>(40, 70);
  EXPECT_NEAR(g[0], expect[0], 1e-3);
  EXPECT_NEAR(g[1], expect[1], 1e-3);
  EXPECT_NEAR(g[2], expect[2], 1e-3);
}

TEST(FusionMaps, GrayAndGradient) {
  cv::Mat bgr(90, 160, CV_8UC3, cv::Scalar(10, 20, 30));
  const cv::Mat g = convertToGray(bgr);
  EXPECT_EQ(g.at<uint8_t>(0, 0), static_cast<uint8_t>(static_cast<int>(20 * 0.587 + 30 * 0.299 + 10 * 0.114)));
  // Vertical step edge: the magnitude peaks at the edge and is zero far from it; dx of the magnitude changes sign.
  cv::Mat step(90, 160, CV_8U, cv::Scalar(50));
  step.colRange(80, 160).setTo(150);
  cv::Mat mag, dx, dy;
  computeGradientImages(step, 2.0, mag, dx, dy);
  EXPECT_EQ(mag.at<uint8_t>(45, 20), 0);
  EXPECT_GT(mag.at<uint8_t>(45, 79), 15);
  EXPECT_GT(mag.at<uint8_t>(45, 79), mag.at<uint8_t>(45, 74));
  EXPECT_GT(dx.at<float>(45, 75), 0);
  EXPECT_LT(dx.at<float>(45, 84), 0);
  EXPECT_NEAR(dy.at<float>(45, 75), 0, 1e-3);
}

// ---------------------------------------------------------------------------------------------------------------
// Step 2: projective ICP.

TEST(FusionIcp, ConvergesOnSyntheticMotion) {
  const Scene scene;
  Fusion fu(FusionParams::factory(), camLo(), camHi());
  const Mat4 gt = makePose(0.6, -0.4, 0.3, 1.2, -0.8, 0.7);  // camera motion; src = moved frame, dst = first
  FramePtr dst = makeFrame(fu, scene, Mat4::Identity()), src = makeFrame(fu, scene, gt);
  for (IcpType type : {IcpType::PointToPlane, IcpType::PointToPlanePhotometric}) {
    IcpParams p;
    p.type = type;
    p.iterations = 3;
    Mat4 T = Mat4::Identity();
    const double e0 = transError(T, gt);
    const IcpResult r = runIcp(*src, *dst, camLo(), T, p);
    ASSERT_TRUE(r.ok);
    EXPECT_GT(r.inlierRatio, 0.8);
    record(type == IcpType::PointToPlane ? "icp_p2plane_err_mm" : "icp_hybrid_err_mm", transError(T, gt));
    EXPECT_LT(transError(T, gt), 0.15 * e0);
    EXPECT_LT(rotErrorDeg(T, gt), 0.1);
  }
}

TEST(FusionIcp, PhotometricOnlyConverges) {
  // lambda = 1 leaves only the photometric term (its weight max r_geo^2 / max r_photo^2 cancels in the solve). It
  // must converge on its own, which checks the sign of the gradient Jacobian.
  const Scene scene;
  Fusion fu(FusionParams::factory(), camLo(), camHi());
  const Mat4 gt = makePose(0.3, -0.2, 0.4, 1.0, -0.7, 0.3);
  FramePtr dst = makeFrame(fu, scene, Mat4::Identity()), src = makeFrame(fu, scene, gt);
  IcpParams p;
  p.iterations = 5;
  p.lambda = 1.0;
  Mat4 T = Mat4::Identity();
  const IcpResult r = runIcp(*src, *dst, camLo(), T, p);
  ASSERT_TRUE(r.ok);
  const double e0 = pointError(Mat4::Identity(), gt, *src), e1 = pointError(T, gt, *src);
  record("icp_photometric_only_point_err_mm", e1);
  EXPECT_LT(e1, 0.5 * e0);
}

TEST(FusionIcp, FailsBelowInlierRatio) {
  const Scene scene;
  Fusion fu(FusionParams::factory(), camLo(), camHi());
  FramePtr dst = makeFrame(fu, scene, Mat4::Identity());
  FramePtr src = makeFrame(fu, scene, makePose(0, 0, 0, 0, 0, 8));  // 8 mm along the view axis > 3 mm gate
  IcpParams p;
  Mat4 T = Mat4::Identity();
  const IcpResult r = runIcp(*src, *dst, camLo(), T, p);
  EXPECT_FALSE(r.ok);
  EXPECT_LT(r.inlierRatio, 0.3);
}

TEST(FusionIcp, InformationMatrixMatchesOpen3dForm) {
  const Scene scene;
  Fusion fu(FusionParams::factory(), camLo(), camHi());
  FramePtr f = makeFrame(fu, scene, Mat4::Identity());
  const Mat6 I = informationMatrix(*f, *f, camLo(), Mat4::Identity(), 3.0, 0.9659258262890683);
  EXPECT_TRUE(I.isApprox(I.transpose()));
  EXPECT_DOUBLE_EQ(I(3, 3), I(4, 4));
  EXPECT_DOUBLE_EQ(I(3, 3), static_cast<double>(f->validPoints));
  // Translation-translation block = count * identity; rotation-translation block from the points.
  double sx = 0, sz = 0;
  for (int y = 0; y < f->vmap.rows; ++y)
    for (int x = 0; x < f->vmap.cols; ++x)
      if (!std::isnan(f->nmap.at<cv::Vec3f>(y, x)[0])) {
        sx += f->vmap.at<cv::Vec3f>(y, x)[0];
        sz += f->vmap.at<cv::Vec3f>(y, x)[2];
      }
  EXPECT_NEAR(I(0, 4), -sz, 1e-6 * std::abs(sz));
  EXPECT_NEAR(I(2, 4), sx, 1e-6 * std::abs(sx) + 1e-6);
}

// ---------------------------------------------------------------------------------------------------------------
// Step 3: RANSAC and feature matching.

TEST(FusionRansac, RecoversTransformWithOutliers) {
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> u(-40, 40), nz(-1, 1);
  FeatureSet a, b;
  const Mat4 T = makePose(5, -3, 8, 10, -4, 6);
  const Eigen::Matrix3f R = T.topLeftCorner<3, 3>().cast<float>();
  const Eigen::Vector3f t = T.topRightCorner<3, 1>().cast<float>();
  std::vector<std::pair<int, int>> m;
  for (int i = 0; i < 100; ++i) {
    const Eigen::Vector3f p(u(rng), u(rng), 300 + u(rng));
    const Eigen::Vector3f n = Eigen::Vector3f(nz(rng), nz(rng), -1).normalized();
    a.points.push_back(p);
    a.normals.push_back(n);
    if (i % 3 == 0) {  // outlier
      b.points.push_back(Eigen::Vector3f(u(rng), u(rng), 300 + u(rng)));
      b.normals.push_back(n);
    } else {
      b.points.push_back(R * p + t);
      b.normals.push_back(R * n);
    }
    m.emplace_back(i, i);
  }
  const RansacResult r = ransacRigid(a, b, m, RansacParams{}, rng);
  ASSERT_TRUE(r.ok);
  EXPECT_EQ(r.inliers, 66);
  EXPECT_LT(transError(r.T, T), 1e-3);
  EXPECT_LT(rotErrorDeg(r.T, T), 1e-3);
  // Scaled data never passes the edge-length pre-check.
  FeatureSet c = b;
  for (auto& p : c.points) p *= 1.2f;
  EXPECT_FALSE(ransacRigid(a, c, m, RansacParams{}, rng).ok);
  // Fewer than 4 matches: no attempt.
  EXPECT_FALSE(ransacRigid(a, b, {{1, 1}, {2, 2}, {4, 4}}, RansacParams{}, rng).ok);
}

TEST(FusionMatch, SiftRansacIcpBeyondIcpBasin) {
  const Scene scene;
  Fusion fu(FusionParams::factory(), camLo(), camHi());
  const Mat4 gt = makePose(4, -3, 8, 12, -9, 5);  // far outside the 3 mm ICP gate
  FramePtr dst = makeFrame(fu, scene, Mat4::Identity()), src = makeFrame(fu, scene, gt);
  record("sift_keypoints", static_cast<double>(dst->sift.size()));
  EXPECT_GT(dst->sift.size(), 50u);
  const MatchResult m = fu.match(*src, *dst, MatchKind::Odometry, false, false);
  ASSERT_TRUE(m.ok);
  EXPECT_FALSE(m.usedFpfh);
  record("match_ransac_inliers", m.ransac.inliers);
  record("match_err_mm", transError(m.T, gt));
  record("match_err_deg", rotErrorDeg(m.T, gt));
  EXPECT_LT(transError(m.T, gt), 0.3);
  EXPECT_LT(rotErrorDeg(m.T, gt), 0.1);
  EXPECT_GT(m.information(3, 3), 1000);
}

TEST(FusionMatch, FpfhFallbackWhenSiftFails) {
  const Scene scene;
  FusionParams p = FusionParams::factory();
  Fusion fu(p, camLo(), camHi());
  const Mat4 gt = makePose(2, -1, 3, 3, -2, 1);
  FramePtr dst = makeFrame(fu, scene, Mat4::Identity()), src = makeFrame(fu, scene, gt);
  src->sift = FeatureSet();  // force the SIFT stage to fail
  const MatchResult m = fu.match(*src, *dst, MatchKind::Odometry, false, false);
  record("fpfh_ok", m.ok ? 1 : 0);
  record("fpfh_ransac_inliers", m.ransac.inliers);
  // The fallback is an approximation of the factory FPFH; it must at least run and, if it succeeds, be accurate.
  ASSERT_TRUE(src->fpfh != nullptr);
  EXPECT_GT(src->fpfh->size(), 100u);
  if (m.ok) {
    EXPECT_TRUE(m.usedFpfh);
    EXPECT_LT(transError(m.T, gt), 0.5);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Step 4: tracking, keyframes, relocalisation.

TEST(FusionTracker, FirstFrameNeedsEnoughPoints) {
  const Scene scene;
  Fusion fu(FusionParams::factory(), camLo(), camHi());
  // Only a ~10x10 mm patch has depth -> far fewer than 501 points.
  FramePtr tiny = makeFrame(fu, scene, Mat4::Identity(), 5.0);
  EXPECT_LT(tiny->validPoints, 501);
  EXPECT_EQ(fu.track(tiny).status, FrameStatus::Lost);
  EXPECT_TRUE(fu.frames().empty());
  const TrackResult r = fu.track(makeFrame(fu, scene, Mat4::Identity()));
  EXPECT_EQ(r.status, FrameStatus::Anchor);
  EXPECT_EQ(r.index, 0);
  EXPECT_EQ(fu.keyframes().size(), 1u);
}

TEST(FusionTracker, TrajectoryKeyframesAndEdges) {
  const Scene scene;
  Fusion fu(FusionParams::factory(), camLo(), camHi());
  const int N = 30;
  std::vector<Mat4> gt;
  double ms = 0, pre = 0;
  for (int i = 0; i < N; ++i) {
    gt.push_back(makePose(0.4 * i, -0.25 * i, 0.5 * i, 1.5 * i, 0.6 * i, -0.3 * i));
    FrameInput in = scene.frame(gt.back());
    const auto t0 = std::chrono::steady_clock::now();
    FramePtr g = fu.preprocess(std::move(in));
    pre += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const TrackResult r = fu.track(g);
    ms += r.ms;
    ASSERT_NE(r.status, FrameStatus::Lost) << "frame " << i;
  }
  record("synthetic_preprocess_ms", pre / N);
  record("synthetic_track_ms", ms / N);
  ASSERT_EQ(fu.frames().size(), static_cast<size_t>(N));
  // Factory rule: the previous frame becomes a keyframe when the frame count reaches last keyframe index + 15.
  std::vector<int> kf;
  for (const auto& k : fu.keyframes()) kf.push_back(k->index);
  EXPECT_EQ(kf, (std::vector<int>{0, 13, 26}));
  EXPECT_EQ(fu.frames()[13]->status, FrameStatus::Keyframe);
  // One odometry edge per frame after the first, plus a keyframe edge whenever ref != last keyframe and it matched.
  EXPECT_GE(fu.edges().size(), static_cast<size_t>(N - 1));
  double worstT = 0, worstR = 0;
  for (int i = 0; i < N; ++i) {
    worstT = std::max(worstT, transError(fu.frames()[i]->pose, gt[i]));
    worstR = std::max(worstR, rotErrorDeg(fu.frames()[i]->pose, gt[i]));
  }
  record("synthetic_drift_mm", worstT);
  record("synthetic_drift_deg", worstR);
  EXPECT_LT(worstT, 1.0);
  EXPECT_LT(worstR, 0.3);
  // Odometry edges define the poses exactly; keyframe edges are independent measurements of the same motion.
  for (const MatchEdge& e : fu.edges()) {
    const Mat4 rel = fu.frames()[e.dst]->pose.inverse() * fu.frames()[e.src]->pose;
    EXPECT_LT(transError(rel, e.T), e.dst == e.src - 1 ? 1e-9 : 0.5);
  }
}

TEST(FusionTracker, LostThenRelocalised) {
  const Scene scene(7, 300, 420);
  FusionParams p = FusionParams::factory();
  Fusion fu(p, camLo(), camHi());
  // Move 9 mm per frame along x, so the last frame no longer overlaps the start.
  for (int i = 0; i < 20; ++i) ASSERT_NE(fu.track(makeFrame(fu, scene, makePose(0, 0, 0, 9.0 * i, 0, 0))).status, FrameStatus::Lost) << i;
  // A view with no overlap with anything: lost.
  const TrackResult lostR = fu.track(makeFrame(fu, scene, makePose(0, 0, 0, -300, 0, 0)));
  EXPECT_EQ(lostR.status, FrameStatus::Lost);
  record("lost_frame_track_ms", lostR.ms);
  // Back near the start: odometry against the last frame (171 mm away) fails, relocalisation finds keyframe 0.
  const Mat4 gt = makePose(1, 0, 0, 4, 1, 0);
  const TrackResult r = fu.track(makeFrame(fu, scene, gt));
  ASSERT_EQ(r.status, FrameStatus::Anchor);
  EXPECT_TRUE(r.relocalised);
  EXPECT_EQ(fu.keyframes().back()->index, r.index);
  record("reloc_err_mm", transError(r.pose, gt));
  record("reloc_frame_track_ms", r.ms);
  EXPECT_LT(transError(r.pose, gt), 1.0);
}

// Deviation tests (reanchorWhenLost, minFirstFrameSift): a first frame with valid depth but no texture (no SIFT
// keypoints) is a useless anchor; the factory then loses every later frame.
namespace {

FramePtr makePoorFrame(const Fusion& fu, const Scene& s, const Mat4& pose) {
  FrameInput in = s.frame(pose);
  in.colorLo.setTo(cv::Scalar(128, 128, 128));
  in.colorHi.setTo(cv::Scalar(128, 128, 128));
  return fu.preprocess(std::move(in));
}

FusionParams siftOnly() {
  FusionParams p = FusionParams::factory();
  p.matchMode = MatchMode::Sift;  // FPFH could match the geometry of the textureless anchor
  return p;
}

}  // namespace

TEST(FusionReanchor, FactoryStaysOnPoorAnchor) {
  const Scene scene;
  Fusion fu(siftOnly(), camLo(), camHi());
  FramePtr poor = makePoorFrame(fu, scene, Mat4::Identity());
  ASSERT_EQ(poor->sift.size(), 0u);
  EXPECT_EQ(fu.track(poor).status, FrameStatus::Anchor);
  int lost = 0;
  for (int i = 0; i < 12; ++i) lost += fu.track(makeFrame(fu, scene, makePose(0, 0, 0, 0.5 * i, 0, 0))).status == FrameStatus::Lost;
  EXPECT_EQ(lost, 12);
  EXPECT_EQ(fu.frames().size(), 1u);
}

TEST(FusionReanchor, RestartsOnBetterFrame) {
  const Scene scene;
  FusionParams p = siftOnly();
  p.reanchorWhenLost = true;
  p.reanchorLostFrames = 5;
  p.reanchorMinSift = 30;
  Fusion fu(p, camLo(), camHi());
  ASSERT_EQ(fu.track(makePoorFrame(fu, scene, Mat4::Identity())).status, FrameStatus::Anchor);
  int restarts = 0, lost = 0, tracked = 0;
  for (int i = 0; i < 20; ++i) {
    const TrackResult r = fu.track(makeFrame(fu, scene, makePose(0, 0, 0, 0.5 * i, 0, 0)));
    restarts += r.restarted;
    lost += r.status == FrameStatus::Lost;
    tracked += r.status != FrameStatus::Lost;
  }
  EXPECT_EQ(restarts, 1);
  EXPECT_EQ(lost, 5);  // exactly the lost streak; the restart frame itself becomes the new anchor
  EXPECT_EQ(tracked, 15);
  ASSERT_EQ(fu.frames().size(), 15u);
  EXPECT_EQ(fu.frames().front()->status, FrameStatus::Anchor);
  EXPECT_EQ(fu.frames().front()->index, 0);
  EXPECT_GE(fu.frames().front()->sift.size(), 30u);
}

TEST(FusionReanchor, KeepsRelocalisationWhenModelIsLarger) {
  const Scene scene(7, 300, 420);
  FusionParams p = siftOnly();
  p.reanchorWhenLost = true;
  p.reanchorLostFrames = 3;
  Fusion fu(p, camLo(), camHi());
  for (int i = 0; i < 10; ++i) ASSERT_NE(fu.track(makeFrame(fu, scene, makePose(0, 0, 0, 9.0 * i, 0, 0))).status, FrameStatus::Lost);
  for (int i = 0; i < 8; ++i) {
    const TrackResult r = fu.track(makeFrame(fu, scene, makePose(0, 0, 0, -300, 0, 0)));
    EXPECT_FALSE(r.restarted);
    EXPECT_EQ(r.status, FrameStatus::Lost);
  }
  EXPECT_EQ(fu.frames().size(), 10u);
}

TEST(FusionReanchor, FirstFrameSiftGate) {
  const Scene scene;
  FusionParams p = siftOnly();
  p.minFirstFrameSift = 30;
  Fusion fu(p, camLo(), camHi());
  EXPECT_EQ(fu.track(makePoorFrame(fu, scene, Mat4::Identity())).status, FrameStatus::Lost);
  EXPECT_TRUE(fu.frames().empty());
  EXPECT_EQ(fu.track(makeFrame(fu, scene, Mat4::Identity())).status, FrameStatus::Anchor);
}

TEST(FusionReanchor, SiftGatesDoNotApplyToGeometryMode) {
  // Geometry mode (FPFH-only) never computes SIFT keypoints: a SIFT gate would reject every first frame forever.
  const Scene scene;
  FusionParams p = FusionParams::factoryGeometry();
  p.minFirstFrameSift = 30;
  p.reanchorWhenLost = true;
  Fusion fu(p, camLo(), camHi());
  EXPECT_EQ(fu.track(makeFrame(fu, scene, Mat4::Identity())).status, FrameStatus::Anchor);
}

// Tracking robustness options (trackMotionPrior / trackRetryFrames / trackIcpSchedule; deviations, off = factory).
namespace {

// Geometry mode whose feature stage never finds a pose, as on the real face recordings (FPFH RANSAC fails for ~90 % of
// the frames there; the synthetic surface is FPFH-friendly, so the RANSAC is switched off to emulate it).
FusionParams geometryNoFeatures() {
  FusionParams p = FusionParams::factoryGeometry();
  p.ransacIterations = 0;
  return p;
}

FusionParams robustGeometry() {
  FusionParams p = geometryNoFeatures();
  p.trackMotionPrior = true;
  p.trackRetryFrames = 3;
  p.trackIcpSchedule = {10.0, 6.0};
  return p;
}

FramePtr makeFrameId(const Fusion& fu, const Scene& s, const Mat4& pose, int id) {
  FrameInput in = s.frame(pose);
  in.id = id;
  return fu.preprocess(std::move(in));
}

// Smooth height field, camera backing away from it: 4 mm per frame along the view axis, then a 3-frame jerk of 12 mm
// per frame, then 4 mm again (plus a slow sideways drift and rotation). Depth changes move the projective
// correspondences directly, so a 12 mm step from the identity leaves no ICP inliers within the 10 mm gate.
std::vector<Mat4> jerkTrajectory() {
  std::vector<Mat4> gt;
  double z = 0;
  for (int i = 0; i < 20; ++i) {
    z += (i >= 8 && i < 11) ? 12.0 : 4.0;
    gt.push_back(makePose(0.1 * i, -0.05 * i, 0.08 * i, 1.5 * i, 0.5 * i, -z));
  }
  return gt;
}

}  // namespace

TEST(FusionRobust, FactoryGeometryLosesShortJerk) {
  // Reference: the factory Geometry tracker without a feature pose (identity + 10 mm ICP) loses the 12 mm jump and,
  // with no relocalisation match, everything after it.
  const Scene scene;
  Fusion fu(geometryNoFeatures(), camLo(), camHi());
  const auto gt = jerkTrajectory();
  int lost = 0;
  for (size_t i = 0; i < gt.size(); ++i) lost += fu.track(makeFrameId(fu, scene, gt[i], int(i))).status == FrameStatus::Lost;
  record("robust_factory_lost", lost);
  EXPECT_GT(lost, 0);
}

TEST(FusionRobust, SmoothSurfaceJerkRecovers) {
  const Scene scene;
  Fusion fu(robustGeometry(), camLo(), camHi());
  const auto gt = jerkTrajectory();
  double worst = 0;
  for (size_t i = 0; i < gt.size(); ++i) {
    const TrackResult r = fu.track(makeFrameId(fu, scene, gt[i], int(i)));
    ASSERT_NE(r.status, FrameStatus::Lost) << "frame " << i;
    // Poses relative to the first frame (world = first camera).
    worst = std::max(worst, transError(gt[0].inverse() * gt[i], r.pose));
  }
  record("robust_jerk_worst_mm", worst);
  EXPECT_LT(worst, 1.0);
  EXPECT_GT(fu.trackStats().priorOk, 0);
}

TEST(FusionRobust, WrongPoseNotAccepted) {
  // After steady motion, frames that do not overlap the model (another part of the surface) or a jump far beyond
  // the coarse ICP range must be lost, never tracked with a wrong pose.
  const Scene scene(7, 300, 420);
  FusionParams p = robustGeometry();
  p.relocalisation = false;  // judge the new paths alone
  Fusion fu(p, camLo(), camHi());
  int id = 0;
  for (int i = 0; i < 8; ++i)
    ASSERT_NE(fu.track(makeFrameId(fu, scene, makePose(0, 0, 0, 4.0 * i, 0, 0), id++)).status, FrameStatus::Lost);
  const std::vector<Mat4> bad = {makePose(0, 0, 0, -250, 0, 0), makePose(0, 0, 0, 28 + 40, 0, 0),
                                 makePose(0, 0, 0, 28 + 4, 0, 25)};
  for (const Mat4& gt : bad) {
    const TrackResult r = fu.track(makeFrameId(fu, scene, gt, id++));
    if (r.status != FrameStatus::Lost) {
      EXPECT_LT(transError(r.pose, gt), 1.0) << "accepted a wrong pose";
    }
  }
  // The prediction-error check rejects an otherwise converging pose far from the prediction.
  FusionParams q = robustGeometry();
  q.relocalisation = false;
  q.trackMaxPredictionErrorMm = 3.0;
  Fusion fq(q, camLo(), camHi());
  id = 0;
  for (int i = 0; i < 8; ++i) ASSERT_NE(fq.track(makeFrameId(fq, scene, makePose(0, 0, 0, 4.0 * i, 0, 0), id++)).status, FrameStatus::Lost);
  const Mat4 gt = makePose(0, 0, 0, 28 + 4 + 8, 0, 0);  // 8 mm off the prediction
  const TrackResult r = fq.track(makeFrameId(fq, scene, gt, id++));
  EXPECT_GT(fq.trackStats().predictionRejected, 0);
  if (r.status != FrameStatus::Lost) {
    EXPECT_LT(transError(r.pose, gt), 1.0);  // only the factory path may take it
  }
}

TEST(FusionPose, BtoA) {
  const Mat4 E = makePose(1, 2, 3, 30, 0, 1);
  const Mat4 PB = makePose(10, 0, 5, 3, 4, 5);
  const Mat4 PA = poseBtoA(PB, E);
  // A point fixed in camera A of the moved frame, seen in camera A of frame 0, must match the B-frame route.
  const Eigen::Vector4d x(1, 2, 300, 1);
  EXPECT_TRUE((E * PA * x).isApprox(PB * E * x));
}

// ---------------------------------------------------------------------------------------------------------------
// Real Fox frames (private fixtures; SKIP when absent).

namespace {

struct RealSetup {
  std::unique_ptr<fox::OneShotDecoder> dec;
  std::string seqDir;
};

std::unique_ptr<fox::OneShotDecoder> loadDecoder() {
  const std::string calib = kFixtures + "/private/calib_JMM0000000.txt";
  if (!fs::exists(calib)) return nullptr;
  const fox::ParseResult pr = fox::loadCalibrationFile(calib);
  if (!pr.ok) return nullptr;
  return fox::OneShotDecoder::create(pr.calib);
}

bool decodePair(const fox::OneShotDecoder& dec, const std::string& a, const std::string& b, fox::OneShotResult& res) {
  const cv::Mat ga = cv::imread(a, cv::IMREAD_GRAYSCALE), cb = cv::imread(b, cv::IMREAD_COLOR);
  if (ga.empty() || cb.empty()) return false;
  return dec.process(ga, cb, res) == 0;
}

FrameInput toInput(const fox::OneShotResult& r) {
  FrameInput in;
  in.depthLo = r.depthLo.clone();
  in.colorLo = r.colorLo.clone();
  in.depthHi = r.depthHi.clone();
  in.colorHi = r.colorHi.clone();
  return in;
}

const std::string kSeq = kFixtures + "/private/seq_static_frog";

}  // namespace

TEST(FusionReal, StaticSequenceStaysPut) {
  auto dec = loadDecoder();
  if (!dec || !fs::exists(kSeq + "/A_0000.png")) GTEST_SKIP() << "private calibration or sequence missing";
  const Camera lo = Camera::fromK(dec->cameraLo(), dec->sizeLo()), hi = Camera::fromK(dec->cameraHi(), dec->sizeHi());
  // Our decoder gives ~350-450 low-res points per frame on this scene, below the factory first-frame minimum of 501
  // (see the task notes), so this test lowers it to exercise the tracker on real frames.
  FusionParams fp = FusionParams::factory();
  fp.minFirstFramePoints = 200;
  Fusion fu(fp, lo, hi);
  int n = 0, lost = 0;
  double pts = 0;
  double pre = 0, trk = 0;
  for (int i = 0;; ++i) {
    char a[64], b[64];
    std::snprintf(a, sizeof a, "/A_%04d.png", i);
    std::snprintf(b, sizeof b, "/B_%04d.png", i);
    if (!fs::exists(kSeq + a)) break;
    fox::OneShotResult res;
    if (!decodePair(*dec, kSeq + a, kSeq + b, res)) continue;
    const auto t0 = std::chrono::steady_clock::now();
    FramePtr f = fu.preprocess(toInput(res));
    pts += f->validPoints;
    pre += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const TrackResult r = fu.track(f);
    trk += r.ms;
    ++n;
    lost += r.status == FrameStatus::Lost;
  }
  ASSERT_GT(n, 10);
  record("real_static_frames", n);
  record("real_static_lost", lost);
  record("real_preprocess_ms", pre / n);
  record("real_track_ms", trk / n);
  record("real_mean_valid_points", pts / n);
  EXPECT_LE(lost, n / 10);
  // The scanner did not move: every pose should leave the scanned surface in place. The camera-origin error of the
  // pose is larger (the small object leaves rotation about it and translation nearly degenerate), so the test
  // measures the mean displacement of the first frame's surface points.
  double worstT = 0, worstR = 0, worstP = 0;
  for (const auto& f : fu.frames()) {
    worstT = std::max(worstT, transError(f->pose, Mat4::Identity()));
    worstR = std::max(worstR, rotErrorDeg(f->pose, Mat4::Identity()));
    worstP = std::max(worstP, pointError(f->pose, Mat4::Identity(), *fu.frames().front()));
  }
  record("real_static_drift_origin_mm", worstT);
  record("real_static_drift_deg", worstR);
  record("real_static_drift_surface_mm", worstP);
  EXPECT_LT(worstP, 0.5);
}

TEST(FusionReal, WarpedRealFrameKnownMotion) {
  auto dec = loadDecoder();
  if (!dec || !fs::exists(kSeq + "/A_0000.png")) GTEST_SKIP() << "private calibration or sequence missing";
  fox::OneShotResult res;
  ASSERT_TRUE(decodePair(*dec, kSeq + "/A_0000.png", kSeq + "/B_0000.png", res));
  const Camera lo = Camera::fromK(dec->cameraLo(), dec->sizeLo()), hi = Camera::fromK(dec->cameraHi(), dec->sizeHi());
  // Mesh in the camera-B frame.
  std::vector<Eigen::Vector3d> vb;
  for (const cv::Point3f& p : res.mesh.vertices) {
    const cv::Vec3d q = dec->rotationAB() * cv::Vec3d(p.x, p.y, p.z) + dec->translationAB();
    vb.emplace_back(q[0], q[1], q[2]);
  }
  auto view = [&](const Mat4& pose) {  // camera pose (new camera -> original camera)
    const Mat4 inv = pose.inverse();
    std::vector<Eigen::Vector3d> v;
    for (const auto& p : vb) v.push_back((inv * p.homogeneous()).head<3>());
    FrameInput in;
    in.depthLo = rasterise(v, res.mesh.triangles, lo);
    in.depthHi = rasterise(v, res.mesh.triangles, hi);
    in.colorLo = warpColor(res.colorLo, in.depthLo, pose, lo);
    in.colorHi = warpColor(res.colorHi, in.depthHi, pose, hi);
    return in;
  };
  Fusion fu(FusionParams::factory(), lo, hi);
  FramePtr f0 = fu.preprocess(view(Mat4::Identity()));
  record("real_valid_points", f0->validPoints);
  record("real_sift_keypoints", static_cast<double>(f0->sift.size()));
  for (const Mat4& gt : {makePose(1.0, -0.5, 0.8, 1.5, -1.0, 0.5), makePose(3, -2, 4, 6, -4, 3)}) {
    FramePtr f1 = fu.preprocess(view(gt));
    const MatchResult m = fu.match(*f1, *f0, MatchKind::Odometry, false, false);
    ASSERT_TRUE(m.ok);
    record("real_warp_ransac_inliers", m.ransac.inliers);
    record("real_warp_ransac_err_mm", transError(m.ransac.T, gt));
    record("real_warp_err_mm", transError(m.T, gt));
    record("real_warp_err_deg", rotErrorDeg(m.T, gt));
    EXPECT_LT(transError(m.T, gt), 1.0);
    EXPECT_LT(rotErrorDeg(m.T, gt), 0.3);
  }
}


