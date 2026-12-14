#include <gtest/gtest.h>

#include <atomic>
#include <filesystem>

#include "align/align.h"
#include "export/io.h"
#include "settings/i18n.h"
#include "synth.h"

using namespace fox::align;
using namespace fox::align::testing;

namespace {

const Model& model() {
  static const Model m = makeModel(20000);
  return m;
}

std::vector<View> ring(int n, std::mt19937& rng, double noise = 0.3, double outliers = 0.01, double stepDeg = 0) {
  if (stepDeg == 0) stepDeg = 360.0 / n;
  std::vector<View> v;
  for (int i = 0; i < n; ++i) v.push_back(makeView(model(), {dirAt(i * stepDeg), 0.2}, rng, noise, outliers));
  return v;
}

std::vector<PointSet> scansOf(const std::vector<View>& v) {
  std::vector<PointSet> s;
  for (const auto& x : v) s.push_back(x.scan);
  return s;
}

}  // namespace

TEST(AlignPair, TwoViewsKnownTransform) {
  std::mt19937 rng(1);
  auto v = ring(2, rng, 0.3, 0.01, 50);
  PairReport r;
  ASSERT_TRUE(alignPair(v[1].scan, v[0].scan, AlignParams{}, &r)) << "failed";
  EXPECT_TRUE(r.ok);
  EXPECT_GT(r.overlap, 0.5);
  EXPECT_LT(r.rmse, 2.0);
  const Err e = poseError(r.T, v[0].pose, v[1].pose, model());
  EXPECT_LT(e.rotDeg, 1.0);
  EXPECT_LT(e.rmsMm, 2.0);
}

TEST(AlignPair, OppositeViewsFailWithClearError) {
  std::mt19937 rng(2);
  auto v = ring(2, rng, 0.3, 0.01, 180);
  PairReport r;
  const Status s = alignPair(v[1].scan, v[0].scan, AlignParams{}, &r);
  EXPECT_FALSE(s);
  EXPECT_FALSE(r.ok);
  EXPECT_TRUE(s.key == "align.error.lowOverlap" || s.key == "align.error.noMatch") << s.key;
}

TEST(AlignPair, Preconditions) {
  std::mt19937 rng(3);
  auto v = ring(2, rng, 0.3, 0, 50);
  PairReport r;
  PointSet empty, noNormals = v[0].scan;
  noNormals.normals.clear();
  EXPECT_EQ(alignPair(empty, v[0].scan, AlignParams{}, &r).key, "align.error.emptyScan");
  EXPECT_EQ(alignPair(v[1].scan, noNormals, AlignParams{}, &r).key, "align.error.noNormals");
  PointSet tiny;
  tiny.points.assign(10, Eigen::Vector3f::Zero());
  tiny.normals.assign(10, Eigen::Vector3f::UnitZ());
  EXPECT_EQ(alignPair(tiny, v[0].scan, AlignParams{}, &r).key, "align.error.tooFewPoints");
  AlignParams bad;
  bad.voxel = 0;
  EXPECT_EQ(alignPair(v[1].scan, v[0].scan, bad, &r).key, "align.error.badParams");
}

TEST(AlignPair, CancelAndProgress) {
  std::mt19937 rng(4);
  auto v = ring(2, rng, 0.3, 0.01, 50);
  PairReport r;
  const Status s = alignPair(v[1].scan, v[0].scan, AlignParams{}, &r, [](double, const char*) { return false; });
  EXPECT_TRUE(s.cancelled);
  std::vector<double> fr;
  std::vector<std::string> st;
  ASSERT_TRUE(alignPair(v[1].scan, v[0].scan, AlignParams{}, &r, [&](double f, const char* k) {
    fr.push_back(f);
    st.push_back(k);
    return true;
  }));
  EXPECT_FALSE(fr.empty());
  EXPECT_TRUE(std::is_sorted(fr.begin(), fr.end()));
  EXPECT_EQ(st.back(), "align.stage.done");
}

TEST(AlignScans, RingOfSixAlignsToReference) {
  std::mt19937 rng(5);
  auto v = ring(6, rng);
  for (bool graph : {false, true}) {
    AlignParams p;
    p.poseGraph = graph;
    AlignResult res;
    ASSERT_TRUE(alignScans(scansOf(v), 0, p, &res));
    ASSERT_EQ(res.transforms.size(), 6u);
    for (int i = 0; i < 6; ++i) {
      EXPECT_TRUE(res.scans[i].status) << i;
      const Err e = poseError(res.transforms[i], v[0].pose, v[i].pose, model());
      EXPECT_LT(e.rotDeg, 2.0) << "scan " << i << " graph " << graph;
      EXPECT_LT(e.rmsMm, 3.0) << "scan " << i << " graph " << graph;
    }
    EXPECT_EQ(res.poseGraphApplied, graph);
    EXPECT_TRUE(res.transforms[0].isApprox(Mat4::Identity(), 1e-9));
    EXPECT_GT(res.merged.points.size(), v[0].scan.points.size());
    EXPECT_EQ(res.merged.points.size(), res.merged.normals.size());
    EXPECT_LT(res.rmsAllEdges, 2.0);
  }
}

TEST(AlignScans, FailingScanDoesNotStopOthers) {
  std::mt19937 rng(6);
  auto v = ring(3, rng, 0.3, 0.01, 40);
  v.push_back(makeView(model(), {dirAt(200), 0.2}, rng, 0.3, 0.01));  // >= 120 deg from every other view
  AlignResult res;
  ASSERT_TRUE(alignScans(scansOf(v), 0, AlignParams{}, &res));
  EXPECT_TRUE(res.scans[1].status);
  EXPECT_TRUE(res.scans[2].status);
  EXPECT_FALSE(res.scans[3].status);
  EXPECT_FALSE(res.scans[3].status.key.empty());
  EXPECT_EQ(res.scans[3].parent, -1);
}

TEST(AlignScans, Preconditions) {
  std::mt19937 rng(7);
  auto v = ring(2, rng, 0.3, 0, 50);
  AlignResult res;
  EXPECT_EQ(alignScans({v[0].scan}, 0, AlignParams{}, &res).key, "align.error.tooFewScans");
  EXPECT_EQ(alignScans(scansOf(v), 2, AlignParams{}, &res).key, "align.error.reference");
  EXPECT_EQ(alignScans(scansOf(v), -1, AlignParams{}, &res).key, "align.error.reference");
  auto s = scansOf(v);
  s[1].normals.clear();
  EXPECT_EQ(alignScans(s, 0, AlignParams{}, &res).key, "align.error.noNormals");
  // two scans without overlap: the single pair failing is the overall error
  auto far = ring(2, rng, 0.3, 0, 180);
  const Status st = alignScans(scansOf(far), 0, AlignParams{}, &res);
  EXPECT_FALSE(st);
  EXPECT_FALSE(st.key.empty());
}

TEST(AlignScans, Cancel) {
  std::mt19937 rng(8);
  auto v = ring(3, rng, 0.3, 0.01, 40);
  std::atomic<int> calls{0};
  AlignResult res;
  const Status s = alignScans(scansOf(v), 0, AlignParams{}, &res, [&](double, const char*) { return ++calls < 6; });
  EXPECT_TRUE(s.cancelled);
}

TEST(Manual, LandmarkExactAndNoisy) {
  std::mt19937 rng(9);
  const Mat4 T = randomPose(rng);
  std::vector<MarkerPair> pairs;
  std::uniform_real_distribution<double> u(-80, 80);
  std::normal_distribution<double> g(0, 0.5);
  for (int i = 0; i < 5; ++i) {
    const Eigen::Vector3d a(u(rng), u(rng), u(rng));
    pairs.push_back({a, T.topLeftCorner<3, 3>() * a + T.topRightCorner<3, 1>()});
  }
  Mat4 R;
  double rms = 1;
  ASSERT_TRUE(landmarkTransform(pairs, &R, &rms));
  EXPECT_LT(rms, 1e-9);
  EXPECT_TRUE(R.isApprox(T, 1e-9));
  for (auto& p : pairs) p.dst += Eigen::Vector3d(g(rng), g(rng), g(rng));
  ASSERT_TRUE(landmarkTransform(pairs, &R, &rms));
  EXPECT_GT(rms, 0.1);
  EXPECT_LT(rms, 1.5);
  EXPECT_NEAR((R.topLeftCorner<3, 3>().determinant()), 1.0, 1e-9);
}

TEST(Manual, Errors) {
  std::vector<MarkerPair> two{{{0, 0, 0}, {0, 0, 0}}, {{1, 0, 0}, {1, 0, 0}}};
  EXPECT_EQ(landmarkTransform(two, nullptr, nullptr).key, "align.error.tooFewPairs");
  std::vector<MarkerPair> line{{{0, 0, 0}, {0, 0, 0}}, {{1, 0, 0}, {1, 0, 0}}, {{2, 0, 0}, {2, 0, 0}}, {{5, 0, 0}, {5, 0, 0}}};
  EXPECT_EQ(landmarkTransform(line, nullptr, nullptr).key, "align.error.collinear");
  std::vector<MarkerPair> same(3, MarkerPair{{1, 1, 1}, {2, 2, 2}});
  EXPECT_EQ(landmarkTransform(same, nullptr, nullptr).key, "align.error.collinear");
  // reflected markers must still give a proper rotation
  std::vector<MarkerPair> refl{{{0, 0, 0}, {0, 0, 0}}, {{10, 0, 0}, {10, 0, 0}}, {{0, 10, 0}, {0, 10, 0}}, {{0, 0, 10}, {0, 0, -10}}};
  Mat4 T;
  ASSERT_TRUE(landmarkTransform(refl, &T, nullptr));
  EXPECT_NEAR((T.topLeftCorner<3, 3>().determinant()), 1.0, 1e-9);
}

TEST(Manual, WithIcpRefinementImprovesNoisyMarkers) {
  std::mt19937 rng(10);
  auto v = ring(2, rng, 0.3, 0.01, 50);
  // markers: 4 model points seen by both views, with 3 mm marker noise
  const Mat4 gt = v[0].pose * v[1].pose.inverse();  // scan1 -> scan0
  std::vector<MarkerPair> pairs;
  std::normal_distribution<double> g(0, 3.0);
  int found = 0;
  for (size_t i = 0; i < model().pts.size() && found < 6; i += 331) {
    if (model().nrm[i].dot(dirAt(0)) < 0.4 || model().nrm[i].dot(dirAt(50)) < 0.4) continue;
    const Eigen::Vector3d p = model().pts[i];
    const Eigen::Vector3d a = v[1].pose.topLeftCorner<3, 3>() * p + v[1].pose.topRightCorner<3, 1>();
    const Eigen::Vector3d b = v[0].pose.topLeftCorner<3, 3>() * p + v[0].pose.topRightCorner<3, 1>();
    pairs.push_back({a + Eigen::Vector3d(g(rng), g(rng), g(rng)), b + Eigen::Vector3d(g(rng), g(rng), g(rng))});
    ++found;
  }
  ASSERT_GE(pairs.size(), 4u);
  ManualResult plain, refined;
  ASSERT_TRUE(alignManual(v[1].scan, v[0].scan, pairs, false, AlignParams{}, &plain));
  ASSERT_TRUE(alignManual(v[1].scan, v[0].scan, pairs, true, AlignParams{}, &refined));
  const Err e0 = poseError(plain.T, v[0].pose, v[1].pose, model());
  const Err e1 = poseError(refined.T, v[0].pose, v[1].pose, model());
  EXPECT_TRUE(refined.icp.ok);
  EXPECT_LT(e1.rmsMm, e0.rmsMm);
  EXPECT_LT(e1.rmsMm, 2.0);
  EXPECT_GT(refined.pairRmsAfterIcp, 0);
  (void)gt;
}

TEST(Real, SplitRealMergedCloud) {
  const std::string path = std::string(JM_ROOT_DIR) + "/build-06/replay-static/merged.ply";
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "no real merged cloud";
  PointSet cloud;
  ASSERT_TRUE(fox::exp::readPly(path, &cloud));
  if (cloud.normals.size() != cloud.points.size() || cloud.points.size() < 2000) GTEST_SKIP() << "unsuitable cloud";
  Eigen::Vector3f lo = cloud.points[0], hi = lo;
  for (const auto& p : cloud.points) {
    lo = lo.cwiseMin(p);
    hi = hi.cwiseMax(p);
  }
  int axis = 0;
  (Eigen::Vector3f(hi - lo)).maxCoeff(&axis);
  const float mid = 0.5f * (lo[axis] + hi[axis]), span = hi[axis] - lo[axis];
  PointSet a, b;
  for (size_t i = 0; i < cloud.points.size(); ++i) {
    const float x = cloud.points[i][axis];
    if (x < mid + 0.2f * span) { a.points.push_back(cloud.points[i]); a.normals.push_back(cloud.normals[i]); }
    if (x > mid - 0.2f * span) { b.points.push_back(cloud.points[i]); b.normals.push_back(cloud.normals[i]); }
  }
  std::mt19937 rng(11);
  const Mat4 T = randomPose(rng);  // b' = T b
  const PointSet bt = transformPointSet(b, T);
  AlignParams p;
  p.voxel = 4;  // the real cloud is small (~27 mm) and noisy (~0.4 mm)
  p.delta = 2.0;
  p.ransacDistance = 6;
  p.minPoints = 50;
  // The overlap is small and noisy, so the outcome depends on the RANSAC seed: require a high success rate.
  int good = 0, accepted = 0;
  for (int seed = 1; seed <= 10; ++seed) {
    p.seed = seed;
    PairReport r;
    if (!alignPair(bt, a, p, &r)) continue;
    ++accepted;
    const Mat4 d = r.T * T;  // b'->a should be T^-1 (b and a share the original frame)
    double ss = 0;
    for (const auto& q : b.points) {
      const Eigen::Vector3d x = q.cast<double>();
      ss += ((d.topLeftCorner<3, 3>() * x + d.topRightCorner<3, 1>()) - x).squaredNorm();
    }
    if (std::sqrt(ss / b.points.size()) < 1.0) ++good;
  }
  RecordProperty("good_of_10", good);
  EXPECT_GE(good, 8);
  EXPECT_LE(accepted - good, 1);  // wrongly accepted
}

TEST(I18n, AlignKeysPresentInBothLanguages) {
  jm::i18n::Translator en, hu;
  en.load(JM_I18N_DIR, "en");
  hu.load(JM_I18N_DIR, "hu");
  for (const char* k : {"align.stage.prepare", "align.stage.global", "align.stage.refine", "align.stage.graph",
                        "align.stage.merge", "align.stage.done", "align.error.tooFewScans", "align.error.reference",
                        "align.error.emptyScan", "align.error.tooFewPoints", "align.error.noNormals",
                        "align.error.badParams", "align.error.noMatch", "align.error.lowOverlap",
                        "align.error.tooFewPairs", "align.error.collinear", "align.error.internal"}) {
    EXPECT_NE(en.tr(k), k) << k;
    EXPECT_NE(hu.tr(k), k) << k;
  }
}
