// fox_fusion post-scan optimisation tests (task 06 steps 5-7): pose graphs with known poses (drift, loop closure,
// outlier pruning, grouped graph), the factory voxel filter, the full synthetic pipeline on a loop trajectory, the
// offline refinement on perturbed poses and, when the private fixtures are present, the real static sequence.
#include <gtest/gtest.h>

#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <algorithm>
#include <random>
#include <set>
#include <tuple>

#include "calib/calib.h"
#include "depth/oneshot.h"
#include "fusion/features.h"
#include "fusion/fusion.h"
#include "fusion/posegraph.h"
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

// Open3D-form information matrix of a point set (the points as seen in the target frame).
Mat6 infoFromPoints(const std::vector<Eigen::Vector3d>& pts) {
  Mat6 H = Mat6::Zero();
  for (const auto& p : pts) {
    Eigen::Matrix<double, 3, 6> G;
    G << 0, p.z(), -p.y(), 1, 0, 0, -p.z(), 0, p.x(), 0, 1, 0, p.y(), -p.x(), 0, 0, 0, 1;
    H += G.transpose() * G;
  }
  return H;
}

std::vector<Eigen::Vector3d> patch() {  // 300 points of a 60 x 40 mm patch 300 mm in front of the camera
  std::vector<Eigen::Vector3d> v;
  for (int i = 0; i < 20; ++i)
    for (int j = 0; j < 15; ++j) v.emplace_back(-30 + 3.0 * i, -20 + 40.0 / 14 * j, 300 + 0.1 * i);
  return v;
}

// Largest displacement of the observed patch (its corners and centre, in each camera's frame) between two pose
// sets. The information matrices weight the observed points, not the camera origin, so this is the quantity the
// graph optimises (a rotation about the patch moves the camera origin 300 mm away a lot and the surface little).
double maxPosError(const std::vector<Mat4>& a, const std::vector<Mat4>& b) {
  double e = 0;
  for (size_t i = 0; i < a.size(); ++i)
    for (const Eigen::Vector3d& p : {Eigen::Vector3d(0, 0, 300), Eigen::Vector3d(-30, -20, 300),
                                     Eigen::Vector3d(30, -20, 300), Eigen::Vector3d(-30, 20, 300),
                                     Eigen::Vector3d(30, 20, 300)})
      e = std::max(e, (a[i] * p.homogeneous() - b[i] * p.homogeneous()).norm());
  return e;
}

// Ground truth for the graph tests: 30 cameras on a 40 mm circle around the patch, back at the start.
std::vector<Mat4> circleTrajectory(int n) {
  std::vector<Mat4> gt;
  for (int i = 0; i < n; ++i) {
    const double a = 2 * M_PI * i / n;
    gt.push_back(makePose(3 * std::sin(a), 3 * std::cos(a), 2 * std::sin(2 * a), 20 * std::cos(a) - 20,
                          20 * std::sin(a), 2 * std::sin(a)));
  }
  return gt;
}

// Odometry edges i -> i-1 with a constant bias (systematic drift), plus exact loop edges.
struct Graph {
  std::vector<Mat4> gt, init;
  std::vector<PoseEdge> edges;
};

Graph driftGraph(int n) {
  Graph g;
  g.gt = circleTrajectory(n);
  const Mat6 info = infoFromPoints(patch());
  const Mat4 bias = makePose(0.03, -0.02, 0.04, 0.04, -0.03, 0.02);
  g.init = {g.gt[0]};
  for (int i = 1; i < n; ++i) {
    const Mat4 T = g.gt[i - 1].inverse() * g.gt[i] * bias;
    g.edges.push_back({i, i - 1, T, info, true});
    g.init.push_back(g.init.back() * T);
  }
  for (int i : {n - 1, n - 2, n - 3}) g.edges.push_back({i, 0, g.gt[0].inverse() * g.gt[i], info, true});
  return g;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Pose graph (steps 5/6 solver).

TEST(PoseGraph, LoopClosureRemovesDrift) {
  Graph g = driftGraph(30);
  const double before = maxPosError(g.init, g.gt);
  std::vector<Mat4> P = g.init;
  PoseGraphOptions o;
  o.maxCorrespondenceDistance = 3.0;  // keyframe graph (P+0xd0)
  const PoseGraphReport r = optimizePoseGraph(P, g.edges, o);
  const double after = maxPosError(P, g.gt);
  record("graph_drift_before_mm", before);
  record("graph_drift_after_mm", after);
  record("graph_ms", r.ms);
  EXPECT_TRUE(r.ran);
  EXPECT_EQ(r.keptEdges, r.edges);
  EXPECT_GT(before, 1.0);
  EXPECT_LT(after, 0.3 * before);
  EXPECT_TRUE(P[0].isApprox(g.gt[0], 1e-9));  // node 0 anchored
}

TEST(PoseGraph, WrongLoopEdgeIsPruned) {
  Graph g = driftGraph(30);
  // A false loop closure 25 mm / 8 deg off.
  g.edges.push_back({15, 0, makePose(8, 0, 0, 25, 0, 0) * g.gt[0].inverse() * g.gt[15], infoFromPoints(patch()), true});
  std::vector<Mat4> P = g.init;
  PoseGraphOptions o;
  o.maxCorrespondenceDistance = 3.0;
  const PoseGraphReport r = optimizePoseGraph(P, g.edges, o);
  record("graph_outlier_kept_edges", r.keptEdges);
  EXPECT_EQ(r.keptEdges, r.edges - 1);
  EXPECT_LT(maxPosError(P, g.gt), 0.3 * maxPosError(g.init, g.gt));
}

TEST(PoseGraph, ConsistentGraphIsUnchanged) {
  const std::vector<Mat4> gt = circleTrajectory(12);
  std::vector<PoseEdge> e;
  const Mat6 info = infoFromPoints(patch());
  for (int i = 1; i < 12; ++i) e.push_back({i, i - 1, gt[i - 1].inverse() * gt[i], info, true});
  e.push_back({11, 0, gt[0].inverse() * gt[11], info, true});
  std::vector<Mat4> P = gt;
  optimizePoseGraph(P, e, PoseGraphOptions());
  EXPECT_LT(maxPosError(P, gt), 1e-6);
}

TEST(PoseGraph, GroupedGraphKeepsGroupRigid) {
  Graph g = driftGraph(30);
  // Nodes 0, 10, 20 form group 0 (fixed rigid body, at ground truth); the others start drifted.
  std::vector<Mat4> P = g.init;
  for (int k : {0, 10, 20}) P[k] = g.gt[k];
  std::vector<int> group(30);
  for (int i = 0, next = 1; i < 30; ++i) group[i] = (i % 10 == 0) ? 0 : next++;
  PoseGraphOptions o;
  const PoseGraphReport r = optimizeGroupedPoseGraph(P, group, g.edges, o);
  EXPECT_TRUE(r.ran);
  EXPECT_EQ(r.nodes, 28);  // 27 single frames + the keyframe group
  for (int k : {0, 10, 20}) EXPECT_LT(transError(P[k], g.gt[k]), 1e-9);
  const double after = maxPosError(P, g.gt);
  record("grouped_drift_after_mm", after);
  EXPECT_LT(after, 0.3 * maxPosError(g.init, g.gt));
}

// ---------------------------------------------------------------------------------------------------------------
// voxel_filter.

TEST(VoxelFilter, KeepsOneExistingPointPerVoxel) {
  Cloud c;
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> u(0.f, 10.f);
  for (int i = 0; i < 5000; ++i) {
    c.points.emplace_back(u(rng) + 5, u(rng) - 3, u(rng) + 300);
    c.normals.emplace_back(0, 0, -1);
    c.colors.emplace_back(static_cast<uint8_t>(i % 256), 0, 0);
  }
  const Cloud v = voxelFilter(c, 1.0);
  EXPECT_LE(v.size(), 1331u);  // at most 11^3 voxels
  EXPECT_GT(v.size(), 900u);
  std::set<std::tuple<int, int, int>> seen;
  Eigen::Vector3f mn = Eigen::Vector3f::Constant(1e30f);
  for (const auto& p : c.points) mn = mn.cwiseMin(p);
  for (const auto& p : v.points) {
    EXPECT_NE(std::find(c.points.begin(), c.points.end(), p), c.points.end());  // an input point, not a mean
    const Eigen::Vector3f k = (p - mn) / 1.0f;
    EXPECT_TRUE(seen.insert({int(k.x()), int(k.y()), int(k.z())}).second);  // one per voxel
  }
}

TEST(VoxelFilter, PicksPointClosestToFactoryCentre) {
  // One voxel [0,1)^3 (min = 0, so the factory centre (k + 0.5) * size is the true centre): the point nearest to
  // (0.5, 0.5, 0.5) survives.
  Cloud c;
  for (const Eigen::Vector3f& p : {Eigen::Vector3f(0, 0, 0), Eigen::Vector3f(0.45f, 0.55f, 0.5f),
                                   Eigen::Vector3f(0.9f, 0.9f, 0.9f)}) {
    c.points.push_back(p);
    c.normals.emplace_back(0, 0, 1);
    c.colors.emplace_back(0, 0, 0);
  }
  const Cloud v = voxelFilter(c, 1.0);
  ASSERT_EQ(v.size(), 1u);
  EXPECT_TRUE(v.points[0].isApprox(Eigen::Vector3f(0.45f, 0.55f, 0.5f)));
}

// ---------------------------------------------------------------------------------------------------------------
// Synthetic full pipeline: tracking, then optimize_poses / optimize_offline.

namespace {

// Synthetic frame with Gaussian depth noise (sigma mm) on every valid pixel, so the odometry drifts.
FramePtr noisyFrame(const Fusion& fu, const Scene& s, const Mat4& pose, double sigma, std::mt19937& rng) {
  FrameInput in = s.frame(pose);
  std::normal_distribution<float> nd(0.f, static_cast<float>(sigma));
  for (cv::Mat* d : {&in.depthLo, &in.depthHi})
    for (int y = 0; y < d->rows; ++y)
      for (int x = 0; x < d->cols; ++x) {
        float& z = d->at<float>(y, x);
        if (z > 0) z += nd(rng);
      }
  return fu.preprocess(std::move(in));
}

// A closed loop: the camera circles 12 mm around its start while yawing/pitching, and returns to it.
std::vector<Mat4> loopTrajectory(int n) {
  std::vector<Mat4> gt;
  for (int i = 0; i < n; ++i) {
    const double a = 2 * M_PI * i / n;
    gt.push_back(makePose(4 * std::sin(a), 4 * (1 - std::cos(a)), 3 * std::sin(a), 12 * (1 - std::cos(a)),
                          12 * std::sin(a), 3 * std::sin(2 * a)));
  }
  return gt;
}

struct Errors {
  double maxT = 0, meanT = 0, maxR = 0;
};
// Surface error: per frame, the mean displacement of its own valid low-res vertices between the estimated and the
// true pose (what a misregistration does to the model; the camera-origin error is dominated by the poorly
// constrained rotation about the scene); max / mean over frames, plus the largest rotation error.
Errors poseErrors(const Fusion& fu, const std::vector<Mat4>& gt) {
  Errors e;
  for (const auto& f : fu.frames()) {
    const Mat4& G = gt[f->in.id];
    double sum = 0;
    int n = 0;
    for (int y = 0; y < f->vmap.rows; ++y)
      for (int x = 0; x < f->vmap.cols; ++x) {
        if (std::isnan(f->nmap.at<cv::Vec3f>(y, x)[0])) continue;
        const cv::Vec3f v = f->vmap.at<cv::Vec3f>(y, x);
        const Eigen::Vector4d p(v[0], v[1], v[2], 1);
        sum += (f->pose * p - G * p).norm();
        ++n;
      }
    const double t = n ? sum / n : 0;
    e.maxT = std::max(e.maxT, t);
    e.meanT += t / fu.frames().size();
    e.maxR = std::max(e.maxR, rotErrorDeg(f->pose, G));
  }
  return e;
}

}  // namespace

TEST(PostScan, LoopTrajectoryErrorDrops) {
  const Scene scene;
  Fusion fu(FusionParams::factory(), camLo(), camHi());
  const int N = 48;
  const std::vector<Mat4> gt = loopTrajectory(N);
  std::mt19937 rng(11);
  for (int i = 0; i < N; ++i) {
    FramePtr f = noisyFrame(fu, scene, gt[i], 0.1, rng);
    f->in.id = i;
    ASSERT_NE(fu.track(f).status, FrameStatus::Lost) << i;
  }
  const Errors before = poseErrors(fu, gt);
  const PostScanReport r = fu.optimizePoses();
  const Errors afterPoses = poseErrors(fu, gt);
  const OfflineReport o = fu.optimizeOffline();
  const Errors after = poseErrors(fu, gt);
  record("loop_keyframes", static_cast<double>(fu.keyframes().size()));
  record("loop_pairs_tried", r.loopPairsTried);
  record("loop_pairs_matched", r.loopPairsMatched);
  record("loop_err_before_max_mm", before.maxT);
  record("loop_err_before_mean_mm", before.meanT);
  record("loop_err_before_max_deg", before.maxR);
  record("loop_err_optimize_poses_max_mm", afterPoses.maxT);
  record("loop_err_optimize_poses_mean_mm", afterPoses.meanT);
  record("loop_err_after_max_mm", after.maxT);
  record("loop_err_after_mean_mm", after.meanT);
  record("loop_err_after_max_deg", after.maxR);
  record("optimize_poses_ms", r.totalMs);
  record("loop_match_ms", r.loopMs);
  record("optimize_offline_ms", o.totalMs);
  record("offline_groups", o.groups);
  record("offline_intra_edges", o.intraEdges);
  record("offline_inter_edges", o.interEdges);
  EXPECT_GE(r.loopPairsMatched, 1);
  EXPECT_TRUE(r.frameGraph.ran);
  EXPECT_TRUE(r.keyframeGraph.ran);
  EXPECT_TRUE(r.groupedGraph.ran);
  EXPECT_LT(afterPoses.meanT, 0.6 * before.meanT);
  EXPECT_LT(after.meanT, before.meanT);
}

namespace {
// Tracks the synthetic loop trajectory (shared by the clone / cancel / loop-pair tests).
void trackLoop(Fusion& fu, int n, unsigned seed) {
  const Scene scene;
  const std::vector<Mat4> gt = loopTrajectory(n);
  std::mt19937 rng(seed);
  for (int i = 0; i < n; ++i) {
    FramePtr f = noisyFrame(fu, scene, gt[i], 0.1, rng);
    f->in.id = i;
    ASSERT_NE(fu.track(f).status, FrameStatus::Lost) << i;
  }
}
std::vector<Mat4> posesOf(const Fusion& fu) {
  std::vector<Mat4> p;
  for (const auto& f : fu.frames()) p.push_back(f->pose);
  return p;
}
}  // namespace

// The post-scan steps work on a private copy: the original keeps its poses until the result is adopted, and the adopted
// result equals what the same steps give in place.
TEST(PostScan, CloneOptimisesPrivatelyAndAdoptsTheResult) {
  Fusion a(FusionParams::factory(), camLo(), camHi()), b(FusionParams::factory(), camLo(), camHi());
  trackLoop(a, 30, 11);
  trackLoop(b, 30, 11);
  const std::vector<Mat4> tracked = posesOf(a);
  auto copy = a.cloneForPostScan();
  ASSERT_EQ(copy->frames().size(), a.frames().size());
  ASSERT_EQ(copy->keyframes().size(), a.keyframes().size());
  const PostScanReport rc = copy->optimizePoses();
  copy->optimizeOffline();
  EXPECT_TRUE(rc.frameGraph.ran);
  const std::vector<Mat4> untouched = posesOf(a);
  for (size_t i = 0; i < tracked.size(); ++i) ASSERT_EQ((untouched[i] - tracked[i]).norm(), 0.0) << i;
  ASSERT_TRUE(a.adoptPostScan(*copy));
  b.optimizePoses();
  b.optimizeOffline();
  const std::vector<Mat4> viaClone = posesOf(a), inPlace = posesOf(b);
  for (size_t i = 0; i < viaClone.size(); ++i) ASSERT_LT((viaClone[i] - inPlace[i]).norm(), 1e-9) << i;
  EXPECT_EQ(a.loopEdges().size(), b.loopEdges().size());
}

TEST(PostScan, CancelStopsAndReportsProgress) {
  Fusion fu(FusionParams::factory(), camLo(), camHi());
  trackLoop(fu, 30, 11);
  std::atomic<bool> cancel{false};
  std::vector<std::string> stages;
  PostScanControl ctl;
  ctl.cancel = &cancel;
  ctl.progress = [&](double f, const char* s) {
    EXPECT_GE(f, 0.0);
    EXPECT_LE(f, 1.0);
    if (stages.empty() || stages.back() != s) stages.push_back(s);
  };
  auto copy = fu.cloneForPostScan();
  const PostScanReport r = copy->optimizePoses(&ctl);
  EXPECT_FALSE(r.cancelled);
  EXPECT_GE(stages.size(), 2u);
  EXPECT_EQ(stages.front(), "app.stage.optimiseGraph");
  cancel = true;
  auto copy2 = fu.cloneForPostScan();
  EXPECT_TRUE(copy2->optimizePoses(&ctl).cancelled);
  EXPECT_TRUE(copy2->optimizeOffline(&ctl).cancelled);
}

// Loop pair selection: the factory exhaustive set is the default; the optional rules only remove pairs, never change the
// count of pairs tried, and a budget of N evaluates at most N.
TEST(PostScan, LoopPairSelectionRules) {
  auto run = [](const FusionParams& p) {
    Fusion fu(p, camLo(), camHi());
    trackLoop(fu, 30, 11);
    return fu.optimizePoses();
  };
  const PostScanReport base = run(FusionParams::factory());
  EXPECT_EQ(base.loopPairsSkipped, 0);
  FusionParams p = FusionParams::factory();
  p.loopMaxPairs = 3;
  const PostScanReport budget = run(p);
  EXPECT_EQ(budget.loopPairsTried, base.loopPairsTried);
  EXPECT_EQ(budget.loopPairsTried - budget.loopPairsSkipped, std::min(3, base.loopPairsTried));
  p = FusionParams::factory();
  p.loopMaxAngleDeg = 0.01;  // far below the trajectory's view change: everything but the identical views is skipped
  const PostScanReport angle = run(p);
  EXPECT_GT(angle.loopPairsSkipped, 0);
  p = FusionParams::factory();
  p.loopFastMatch = true;  // same matches, so the same accepted pairs
  EXPECT_EQ(run(p).loopPairsMatched, base.loopPairsMatched);
}

// The grid nearest neighbour of the inter-group refinement gives the same poses as the KD-tree.
TEST(PostScan, RefineCloudsGridEqualsKdTree) {
  std::mt19937 rng(3);
  std::normal_distribution<float> noise(0.f, 0.05f);
  auto surface = [&](double dx) {
    Cloud c;
    for (int i = 0; i < 80; ++i)
      for (int j = 0; j < 80; ++j) {
        const float x = static_cast<float>(i + dx), y = static_cast<float>(j);
        const float z = 6.f * std::sin(0.2f * x) * std::cos(0.15f * y) + noise(rng);
        c.points.emplace_back(x, y, z);
        Eigen::Vector3f n(-1.2f * std::cos(0.2f * x) * std::cos(0.15f * y), 0.9f * std::sin(0.2f * x) * std::sin(0.15f * y), 1.f);
        c.normals.push_back(n.normalized());
        c.colors.emplace_back(0, 0, 0);
      }
    return c;
  };
  const std::vector<Cloud> clouds = {surface(0.0), surface(0.4), surface(-0.3)};
  std::vector<Mat4> kd(3, Mat4::Identity()), grid(3, Mat4::Identity());
  const CloudRefineResult a = refineClouds(clouds, kd, 3.0, 0.9659, 50, 0.001);
  const CloudRefineResult b = refineClouds(clouds, grid, 3.0, 0.9659, 50, 0.001, {}, true);
  EXPECT_EQ(a.pairs, b.pairs);
  EXPECT_EQ(a.iterations, b.iterations);
  for (int i = 0; i < 3; ++i) EXPECT_LT((kd[i] - grid[i]).norm(), 1e-6) << i;
}

// The matrix-product matcher finds the same mutual nearest neighbours as cv::BFMatcher.
TEST(Features, FastMutualMatchesEqualBruteForce) {
  std::mt19937 rng(5);
  std::uniform_real_distribution<float> u(0.f, 1.f);
  for (int dims : {33, 128}) {
    cv::Mat a(300, dims, CV_32F), b(260, dims, CV_32F);
    for (cv::Mat* m : {&a, &b})
      for (int r = 0; r < m->rows; ++r)
        for (int c = 0; c < m->cols; ++c) m->at<float>(r, c) = u(rng);
    // make half of b a noisy copy of a so that mutual matches exist
    for (int r = 0; r < 130; ++r)
      for (int c = 0; c < dims; ++c) b.at<float>(r, c) = a.at<float>(2 * r, c) + 0.01f * u(rng);
    auto fast = mutualMatches(a, b), ref = mutualMatchesReference(a, b);
    std::sort(fast.begin(), fast.end());
    std::sort(ref.begin(), ref.end());
    EXPECT_GT(ref.size(), 100u);
    EXPECT_EQ(fast, ref) << dims;
  }
  // FPFH-like data: large histogram values, many exact duplicates and differences of 1e-3 - the product form |a|^2+|b|^2-2ab
  // alone cannot order these (its rounding error is larger than the distances).
  cv::Mat a(400, 33, CV_32F), b(380, 33, CV_32F);
  for (int r = 0; r < a.rows; ++r)
    for (int c = 0; c < 33; ++c) a.at<float>(r, c) = std::floor(30.f * u(rng)) + (r % 7 == 0 ? 0.f : 1e-3f * u(rng));
  for (int r = 0; r < b.rows; ++r)
    for (int c = 0; c < 33; ++c) b.at<float>(r, c) = a.at<float>((r * 3) % a.rows, c) + (r % 5 == 0 ? 0.f : 1e-3f * u(rng));
  auto fast = mutualMatches(a, b), ref = mutualMatchesReference(a, b);
  std::sort(fast.begin(), fast.end());
  std::sort(ref.begin(), ref.end());
  EXPECT_GT(ref.size(), 100u);
  EXPECT_EQ(fast, ref);
}

TEST(PostScan, OfflineRefinementFixesPerturbedPoses) {
  const Scene scene;
  Fusion fu(FusionParams::factory(), camLo(), camHi());
  const int N = 32;
  std::vector<Mat4> gt;
  for (int i = 0; i < N; ++i) {
    gt.push_back(makePose(0.3 * i, -0.2 * i, 0.4 * i, 1.0 * i, 0.5 * i, -0.2 * i));
    FramePtr f = fu.preprocess(scene.frame(gt.back()));
    f->in.id = i;
    ASSERT_NE(fu.track(f).status, FrameStatus::Lost) << i;
  }
  // Perturb every pose except the first (0.3-0.6 mm, 0.1-0.2 deg), as a drifting tracker would leave them.
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> s(-1, 1);
  for (int i = 1; i < N; ++i) {
    const Mat4 d = makePose(0.15 * s(rng), 0.15 * s(rng), 0.15 * s(rng), 0.4 * s(rng), 0.4 * s(rng), 0.4 * s(rng));
    fu.frames()[i]->pose = fu.frames()[i]->pose * d;
  }
  const Errors before = poseErrors(fu, gt);
  const OfflineReport o = fu.optimizeOffline();
  const Errors after = poseErrors(fu, gt);
  record("offline_perturbed_before_mean_mm", before.meanT);
  record("offline_perturbed_after_mean_mm", after.meanT);
  record("offline_perturbed_before_max_deg", before.maxR);
  record("offline_perturbed_after_max_deg", after.maxR);
  record("offline_perturbed_ms", o.totalMs);
  record("offline_perturbed_groups", o.groups);
  record("offline_cloud_points", static_cast<double>(o.cloudPoints));
  EXPECT_EQ(o.groups, 3);  // max(3 keyframes / 50, 15) = 15 frames per group: 15 + 15 + 2
  EXPECT_EQ(static_cast<int>(fu.groupClouds().size()), o.groups);
  EXPECT_LT(after.meanT, 0.5 * before.meanT);
}

// ---------------------------------------------------------------------------------------------------------------
// Real static sequence (private fixtures; SKIP when absent).

TEST(PostScanReal, StaticSequenceStaysPut) {
  const std::string calib = kFixtures + "/private/calib_JMM0000000.txt";
  const std::string seq = kFixtures + "/private/seq_static_frog";
  if (!fs::exists(calib) || !fs::exists(seq + "/A_0000.png")) GTEST_SKIP() << "private calibration or sequence missing";
  const fox::ParseResult pr = fox::loadCalibrationFile(calib);
  ASSERT_TRUE(pr.ok);
  auto dec = fox::OneShotDecoder::create(pr.calib);
  ASSERT_TRUE(dec);
  const Camera lo = Camera::fromK(dec->cameraLo(), dec->sizeLo()), hi = Camera::fromK(dec->cameraHi(), dec->sizeHi());
  // Our decoder gives ~350-410 low-res points per frame here, below the factory minimum of 501 (task notes).
  FusionParams fp = FusionParams::factory();
  fp.minFirstFramePoints = 200;
  Fusion fu(fp, lo, hi);
  for (int i = 0;; ++i) {
    char a[64], b[64];
    std::snprintf(a, sizeof a, "/A_%04d.png", i);
    std::snprintf(b, sizeof b, "/B_%04d.png", i);
    if (!fs::exists(seq + a)) break;
    fox::OneShotResult res;
    const cv::Mat ga = cv::imread(seq + a, cv::IMREAD_GRAYSCALE), cb = cv::imread(seq + b, cv::IMREAD_COLOR);
    if (dec->process(ga, cb, res) != 0) continue;
    FrameInput in;
    in.depthLo = res.depthLo;
    in.colorLo = res.colorLo;
    in.depthHi = res.depthHi;
    in.colorHi = res.colorHi;
    in.id = i;
    fu.track(fu.preprocess(std::move(in)));
  }
  ASSERT_GT(fu.frames().size(), 10u);
  // Surface displacement of the first frame's points under each pose (the scanner did not move).
  auto surface = [&] {
    const Frame& f0 = *fu.frames().front();
    double worst = 0;
    for (const auto& f : fu.frames()) {
      double sum = 0;
      int n = 0;
      for (int y = 0; y < f0.vmap.rows; ++y)
        for (int x = 0; x < f0.vmap.cols; ++x) {
          if (std::isnan(f0.nmap.at<cv::Vec3f>(y, x)[0])) continue;
          const cv::Vec3f v = f0.vmap.at<cv::Vec3f>(y, x);
          sum += (f->pose * Eigen::Vector4d(v[0], v[1], v[2], 1) - Eigen::Vector4d(v[0], v[1], v[2], 1)).norm();
          ++n;
        }
      worst = std::max(worst, n ? sum / n : 0.0);
    }
    return worst;
  };
  const double before = surface();
  const PostScanReport r = fu.optimizePoses();
  const double afterPoses = surface();
  const OfflineReport o = fu.optimizeOffline();
  const double after = surface();
  record("real_postscan_frames", static_cast<double>(fu.frames().size()));
  record("real_postscan_keyframes", static_cast<double>(fu.keyframes().size()));
  record("real_postscan_loop_pairs", r.loopPairsTried);
  record("real_postscan_loop_matched", r.loopPairsMatched);
  record("real_postscan_surface_before_mm", before);
  record("real_postscan_surface_optimize_poses_mm", afterPoses);
  record("real_postscan_surface_after_mm", after);
  record("real_postscan_optimize_poses_ms", r.totalMs);
  record("real_postscan_offline_ms", o.totalMs);
  record("real_postscan_offline_groups", o.groups);
  record("real_postscan_offline_intra_edges", o.intraEdges);
  record("real_postscan_offline_inter_edges", o.interEdges);
  EXPECT_LT(afterPoses, 0.5);
  EXPECT_LT(after, 0.5);
}

