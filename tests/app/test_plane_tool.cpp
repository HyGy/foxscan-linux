// Base-plane tool for hand scans (task 18, A3 part 3): plane candidates, the background choice, a plane from three points, the
// removal preview, tolerances, flipping and "orient by plane". Synthetic scenes only; the real scans are checked by the GUI smoke.
#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "app/edit_ops.h"
#include "app/engine.h"
#include "app/plane_tool.h"

using namespace fox::app;
using namespace fox::app::edit;

namespace {

struct Scene {
  std::vector<Eigen::Vector3f> pts;
  size_t sheet = 0, object = 0;
};

// The camera looks along +z from z = 0. The sheet is the plane z = sheetZ (noise 0.7 mm, optional tilt), the object sits on it
// towards the camera (smaller z). `flatFront`: the object is a box with a flat front face (the dominant plane), else a bumpy dome.
Scene makeScene(bool flatFront, double sheetZ, int sheetN, int objectN, unsigned seed, double tiltX = 0.0) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> noise(0.f, 0.7f);
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  Scene s;
  for (int i = 0; i < sheetN; ++i) {
    const float x = uni(rng) * 150, y = uni(rng) * 150;
    if (std::abs(x) < 30 && std::abs(y) < 30) continue;  // hidden below the object
    s.pts.emplace_back(x, y, float(sheetZ + tiltX * x) + noise(rng));
    ++s.sheet;
  }
  for (int i = 0; i < objectN; ++i) {
    const float x = uni(rng) * 40, y = uni(rng) * 40;
    float z;
    if (flatFront) {
      z = float(sheetZ - 25.0) + noise(rng);  // flat front face 25 mm in front of the sheet
    } else {
      const float r2 = (x * x + y * y) / (40.f * 40.f);
      if (r2 >= 1) continue;
      z = float(sheetZ) - 35.f * std::sqrt(1 - r2) - 2.f + 1.5f * std::sin(x * 0.7f) * std::cos(y * 0.9f) + noise(rng);  // 3 mm relief
    }
    s.pts.emplace_back(x, y, z);
    ++s.object;
  }
  return s;
}

ScanData asScan(int id, const Scene& sc, int frames = 4) {
  ScanData s;
  s.id = id;
  s.name = "scan";
  for (int f = 0; f < frames; ++f) {
    ScanFrame fr;
    fr.pairId = f;
    fr.pose = Eigen::Matrix4d::Identity();
    fr.pose(0, 3) = f * 2.0;  // the cameras move a little; the points are stored in the camera frame
    for (size_t i = size_t(f); i < sc.pts.size(); i += size_t(frames)) {
      fr.points.push_back(sc.pts[i] - Eigen::Vector3f(float(f) * 2.f, 0, 0));
      fr.normals.push_back({0, 0, -1});
      fr.colors.push_back(cv::Vec3b(100, 100, 100));
    }
    s.frames.push_back(std::move(fr));
  }
  return s;
}

std::vector<Eigen::Vector3f> cameras() {
  std::vector<Eigen::Vector3f> c;
  for (int f = 0; f < 4; ++f) c.emplace_back(float(f) * 2.f, 0.f, 0.f);
  return c;
}

size_t totalPoints(const ScanEngine& e) {
  size_t n = 0;
  for (const auto& s : e.snapshotScans())
    for (const auto& f : s.frames) n += f.points.size();
  return n;
}

}  // namespace

TEST(PlaneTool, BumpyObjectInFrontOfASheetChoosesTheSheet) {
  const Scene sc = makeScene(false, 400, 9000, 3000, 3, 0.05);
  const PlaneSearchResult r = findPlaneCandidates(sc.pts, cameras());
  ASSERT_GE(r.candidates.size(), 1u);
  ASSERT_GE(r.chosen, 0);
  EXPECT_TRUE(r.rule());
  const PlaneCandidate& c = r.candidates[size_t(r.chosen)];
  const Eigen::Vector3d trueN = Eigen::Vector3d(0.05, 0, -1).normalized();  // towards the camera
  EXPECT_GT(c.fit.normal.dot(trueN), 0.999);
  EXPECT_NEAR((c.fit.origin - Eigen::Vector3d(0, 0, 400)).dot(trueN), 0.0, 1.0);
  EXPECT_GT(c.cameraDistMm, 380);
  EXPECT_GT(c.aboveFraction, 0.97);
  EXPECT_GT(c.extentU, 150);
}

TEST(PlaneTool, FlatFrontedObjectDoesNotFoolTheBackgroundRule) {
  // The flat front face has MORE points than the sheet: RANSAC finds it first, but it has the sheet behind it.
  const Scene sc = makeScene(true, 400, 6000, 9000, 4);
  const PlaneSearchResult r = findPlaneCandidates(sc.pts, cameras());
  ASSERT_GE(r.candidates.size(), 2u);
  EXPECT_GT(r.candidates[0].fit.inliers, r.candidates[1].fit.inliers);          // the front face is the dominant plane ...
  EXPECT_LT(r.candidates[0].aboveFraction, 0.5);                                // ... with most other points BEHIND it
  EXPECT_FALSE(r.candidates[0].eligible);
  ASSERT_GE(r.chosen, 0);
  EXPECT_TRUE(r.rule());
  const PlaneCandidate& c = r.candidates[size_t(r.chosen)];
  EXPECT_NEAR(c.fit.origin.z(), 400.0, 1.5);  // the sheet
  EXPECT_GT(c.cameraDistMm, r.candidates[0].cameraDistMm);
}

TEST(PlaneTool, NoCamerasUsesTheSideWithMostPoints) {
  const Scene sc = makeScene(false, 400, 9000, 3000, 5);
  const PlaneSearchResult r = findPlaneCandidates(sc.pts, {});
  ASSERT_GE(r.chosen, 0);
  EXPECT_NEAR(r.candidates[size_t(r.chosen)].fit.origin.z(), 400.0, 1.5);
  EXPECT_LT(r.candidates[size_t(r.chosen)].fit.normal.z(), -0.99);  // towards the object
}

TEST(PlaneTool, SmoothSurfaceWithoutASheetHasNoBackground) {
  // Only the front of a plush (a bumpy dome, 40 mm deep, no sheet): RANSAC finds slices of the surface, none of them is a background.
  std::mt19937 rng(11);
  std::normal_distribution<float> noise(0.f, 0.5f);
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  std::vector<Eigen::Vector3f> v;
  while (v.size() < 20000) {
    const float x = uni(rng) * 45, y = uni(rng) * 60;
    const float r2 = (x * x) / (45.f * 45.f) + (y * y) / (60.f * 60.f);
    if (r2 >= 1) continue;
    v.emplace_back(x, y, 300.f - 40.f * std::sqrt(1 - r2) + 1.5f * std::sin(x * 0.7f) * std::cos(y * 0.9f) + noise(rng));
  }
  const PlaneSearchResult r = findPlaneCandidates(v, cameras());
  EXPECT_EQ(r.chosen, -1);
  EXPECT_FALSE(r.rule());
  for (const auto& c : r.candidates) EXPECT_LT(c.peakRatio, 3.0);
}

TEST(PlaneTool, SceneWithoutAnyPlane) {
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> u(-100.f, 100.f);
  std::vector<Eigen::Vector3f> v;
  for (int i = 0; i < 4000; ++i) v.emplace_back(u(rng), u(rng), u(rng));  // a uniform cube: no plane with 3 % of the points within 2 mm... almost
  PlaneSearchParams p;
  p.minInlierFraction = 0.2;
  const PlaneSearchResult r = findPlaneCandidates(v, cameras(), p);
  EXPECT_TRUE(r.candidates.empty());
  EXPECT_EQ(r.chosen, -1);
  EXPECT_TRUE(findPlaneCandidates({}, {}).candidates.empty());
}

TEST(PlaneTool, ThreePointsMakeTheSheetPlaneAndFlipKeepsTheOtherSide) {
  const Scene sc = makeScene(false, 400, 9000, 3000, 6);
  const Eigen::Vector3d a(-120, -120, 400), b(120, -100, 400), c(0, 130, 400);
  const PlaneFit f = planeFromPoints(a, b, c, sc.pts, cameras(), 2.0);
  ASSERT_TRUE(f.ok);
  EXPECT_NEAR(f.normal.z(), -1.0, 1e-9);  // towards the cameras (z = 0)
  EXPECT_GT(f.inliers, int(0.9 * double(sc.sheet)));
  EXPECT_GT(f.aboveFraction, 0.97);
  const PlaneFit g = planeFromPoints(a, b, c, sc.pts, cameras(), 2.0, true);
  EXPECT_NEAR(g.normal.z(), 1.0, 1e-9);
  EXPECT_LT(g.aboveFraction, 0.03);
  const PlaneFit h = flippedPlane(f);
  EXPECT_NEAR(h.normal.dot(f.normal), -1.0, 1e-12);
  EXPECT_NEAR(h.axisU.cross(h.axisV).dot(h.normal), 1.0, 1e-9);
  // collinear / needle triangles are refused
  EXPECT_FALSE(planeFromPoints(a, b, (a + b) / 2, sc.pts, cameras(), 2.0).ok);
  EXPECT_FALSE(planeFromPoints(a, b, a + (b - a) * 0.5 + Eigen::Vector3d(0, 0.5, 0), sc.pts, cameras(), 2.0).ok);
}

TEST(PlaneTool, PreviewMatchesRemovalToleranceEdgesAndFlip) {
  const Scene sc = makeScene(false, 400, 9000, 3000, 7);
  const size_t sheetPoints = sc.sheet, objectPoints = sc.object;
  ScanEngine e;
  ASSERT_TRUE(e.loadScans({asScan(1, sc)}, 2).ok);
  TaskContext ctx;
  PlaneSearchResult r;
  ASSERT_TRUE(e.findScanPlanes(1, {}, &r, ctx).ok);
  ASSERT_GE(r.chosen, 0);
  const PlaneFit sheet = r.candidates[size_t(r.chosen)].fit;
  EXPECT_NEAR(sheet.origin.z(), 400.0, 1.5);

  PlaneRemoveParams p;
  p.origin = sheet.origin;
  p.normal = sheet.normal;
  p.tolAboveMm = 3.0;
  PlanePreview pv;
  const size_t before = totalPoints(e);
  ASSERT_TRUE(e.previewBasePlane(1, p, 500, &pv, ctx).ok);
  EXPECT_EQ(totalPoints(e), before);  // a preview never changes the data
  EXPECT_EQ(pv.total, before);
  EXPECT_EQ(pv.removed + pv.kept, pv.total);
  EXPECT_LE(pv.removedPoints.size(), 500u + 8u);
  EXPECT_GE(pv.removed, size_t(0.99 * double(sheetPoints)));           // noise 0.7 mm: 3 mm = 4.3 sigma
  EXPECT_LE(pv.removed, sheetPoints + size_t(0.02 * double(objectPoints)));
  // thinned highlight points are real doomed points: all lie within the slab or behind the plane
  for (const auto& q : pv.removedPoints) EXPECT_LT((q.cast<double>() - p.origin).dot(p.normal), 3.0);

  // tolerance edges: a larger slab removes more, 0 mm removes about half of the sheet
  PlaneRemoveParams small = p, big = p;
  small.tolAboveMm = 0.0;
  big.tolAboveMm = 8.0;
  PlanePreview ps, pb;
  ASSERT_TRUE(e.previewBasePlane(1, small, 0, &ps, ctx).ok);
  ASSERT_TRUE(e.previewBasePlane(1, big, 0, &pb, ctx).ok);
  EXPECT_LT(ps.removed, pv.removed);
  EXPECT_GT(pb.removed, pv.removed);
  EXPECT_NEAR(double(ps.removed), 0.5 * double(sheetPoints), 0.05 * double(sheetPoints));
  EXPECT_EQ(ps.removedPoints.size(), ps.removed);  // maxPoints 0 = all

  // flip: the other side goes (the object and everything in front of the plane)
  PlaneRemoveParams fl = p;
  fl.normal = -p.normal;
  fl.tolBelowMm = -1e6;
  PlanePreview pf;
  ASSERT_TRUE(e.previewBasePlane(1, fl, 0, &pf, ctx).ok);
  EXPECT_GE(pf.removed, objectPoints);
  EXPECT_EQ(pf.removed, pv.total);  // nothing lies behind this sheet, so the flipped rule deletes everything
  EXPECT_LT(pv.removed, pf.removed);

  // the removal does what the preview said and is one undo step
  size_t removed = 0;
  ASSERT_TRUE(e.removeBasePlane(1, p, &removed, ctx).ok);
  EXPECT_EQ(removed, pv.removed);
  EXPECT_EQ(totalPoints(e), pv.kept);
  EXPECT_GE(pv.kept, size_t(0.97 * double(objectPoints)));  // the object stays
  ASSERT_TRUE(e.undoEdit().ok);
  EXPECT_EQ(totalPoints(e), before);
  // cancelled preview, unknown scan
  TaskContext cancelled;
  cancelled.requestCancel();
  EXPECT_TRUE(e.previewBasePlane(1, p, 10, &pv, cancelled).cancelled);
  EXPECT_EQ(e.previewBasePlane(9, p, 10, &pv, ctx).key, "app.error.noScan");
}

TEST(PlaneTool, OrientMakesThePlaneXYWithTheObjectOnPlusZAndUndoRestores) {
  const Scene sc = makeScene(false, 400, 9000, 3000, 8, 0.1);
  ScanEngine e;
  ASSERT_TRUE(e.loadScans({asScan(1, sc), asScan(2, sc, 2)}, 3).ok);
  Eigen::Matrix4d t2 = Eigen::Matrix4d::Identity();
  t2(0, 3) = 500;  // the second scan sits elsewhere: it must follow the same rigid motion
  ASSERT_TRUE(e.setScanTransform(2, t2).ok);
  TaskContext ctx;
  PlaneSearchResult r;
  ASSERT_TRUE(e.findScanPlanes(1, {}, &r, ctx).ok);
  const PlaneFit sheet = r.candidates[size_t(r.chosen)].fit;
  PlaneRemoveParams p;
  p.origin = sheet.origin;
  p.normal = sheet.normal;
  p.tolAboveMm = 3.0;
  const auto before = e.snapshotScans();
  ASSERT_TRUE(e.orientByPlane(1, p, ctx).ok);
  const auto after = e.snapshotScans();
  // the sheet points of scan 1 are now at z = 0 (+-3 mm), the object points have z > 0 and the middle of the object is at XY = 0
  size_t onPlane = 0, above = 0, n = 0;
  double sx = 0, sy = 0;
  for (const auto& f : after[0].frames) {
    const Eigen::Matrix4d T = after[0].transform * f.pose;
    for (const auto& q : f.points) {
      const Eigen::Vector3d w = T.topLeftCorner<3, 3>() * q.cast<double>() + T.topRightCorner<3, 1>();
      ++n;
      if (std::abs(w.z()) < 3.0) ++onPlane;
      if (w.z() > 3.0) {
        ++above;
        sx += w.x();
        sy += w.y();
      }
    }
  }
  EXPECT_GE(onPlane, size_t(0.97 * double(sc.sheet)));
  EXPECT_GE(above, size_t(0.97 * double(sc.object)));
  EXPECT_LT(std::abs(sx / double(above)), 5.0);
  EXPECT_LT(std::abs(sy / double(above)), 5.0);
  // the relative placement of the scans is kept (rigid motion applied to both)
  const Eigen::Matrix4d rel0 = before[0].transform.inverse() * before[1].transform;
  const Eigen::Matrix4d rel1 = after[0].transform.inverse() * after[1].transform;
  EXPECT_LT((rel0 - rel1).norm(), 1e-9);
  EXPECT_TRUE(e.canUndoAlign());  // one undoable transform entry
  EXPECT_EQ(e.undoLabels().front(), "studio.edit.orientPlane");
  ASSERT_TRUE(e.undoEdit().ok);
  const auto undone = e.snapshotScans();
  EXPECT_LT((undone[0].transform - before[0].transform).norm(), 1e-12);
  EXPECT_LT((undone[1].transform - before[1].transform).norm(), 1e-12);
  EXPECT_EQ(e.orientByPlane(7, p, ctx).key, "app.error.noScan");
}

TEST(PlaneTool, OrientToPlaneMatrixIsRigidAndMapsTheNormalToZ) {
  const Eigen::Vector3d n = Eigen::Vector3d(0.3, -0.5, 0.8).normalized();
  const Eigen::Vector3d o(10, 20, 30);
  const Eigen::Matrix4d T = orientToPlane(o, n, o + Eigen::Vector3d(5, 5, 5));
  const Eigen::Matrix3d R = T.topLeftCorner<3, 3>();
  EXPECT_NEAR((R * R.transpose() - Eigen::Matrix3d::Identity()).norm(), 0.0, 1e-12);
  EXPECT_NEAR(R.determinant(), 1.0, 1e-12);
  const Eigen::Vector3d zz = R * n;
  EXPECT_NEAR((zz - Eigen::Vector3d::UnitZ()).norm(), 0.0, 1e-12);
  const Eigen::Vector3d on = T.topLeftCorner<3, 3>() * o + T.topRightCorner<3, 1>();
  EXPECT_NEAR(on.z(), 0.0, 1e-9);
}
