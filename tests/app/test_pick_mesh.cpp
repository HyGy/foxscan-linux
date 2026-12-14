// Picking, measuring and the mesh object set (task 18, phase A3).
#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "app/mesh_set.h"
#include "app/pick.h"

using namespace fox::app;
using namespace fox::app::pick;

namespace {
// OpenGL style perspective * lookAt for tests (column vectors, pixel (0,0) top left).
Eigen::Matrix4d perspective(double fovyDeg, double aspect, double n, double f) {
  const double t = 1.0 / std::tan(fovyDeg * M_PI / 360.0);
  Eigen::Matrix4d m = Eigen::Matrix4d::Zero();
  m(0, 0) = t / aspect;
  m(1, 1) = t;
  m(2, 2) = (f + n) / (n - f);
  m(2, 3) = 2 * f * n / (n - f);
  m(3, 2) = -1;
  return m;
}
Eigen::Matrix4d lookAt(const Eigen::Vector3d& eye, const Eigen::Vector3d& center, const Eigen::Vector3d& up) {
  const Eigen::Vector3d f = (center - eye).normalized();
  const Eigen::Vector3d s = f.cross(up).normalized();
  const Eigen::Vector3d u = s.cross(f);
  Eigen::Matrix4d m = Eigen::Matrix4d::Identity();
  m.block<1, 3>(0, 0) = s.transpose();
  m.block<1, 3>(1, 0) = u.transpose();
  m.block<1, 3>(2, 0) = -f.transpose();
  m.block<3, 1>(0, 3) = -m.block<3, 3>(0, 0) * eye;
  return m;
}
fox::app::edit::ScreenView camera(const Eigen::Vector3d& eye, const Eigen::Vector3d& center, int w = 800, int h = 600) {
  fox::app::edit::ScreenView v;
  v.width = w;
  v.height = h;
  v.viewProj = perspective(40, double(w) / h, 1.0, 5000.0) * lookAt(eye, center, Eigen::Vector3d(0, -1, 0));
  return v;
}

// Icosphere-like UV sphere with `n` x `n` quads, radius r, centre c.
fox::exp::TriMesh sphere(double r, const Eigen::Vector3d& c, int n) {
  fox::exp::TriMesh m;
  for (int i = 0; i <= n; ++i)
    for (int j = 0; j <= n; ++j) {
      const double th = M_PI * i / n, ph = 2 * M_PI * j / n;
      m.vertices.push_back((c + r * Eigen::Vector3d(std::sin(th) * std::cos(ph), std::cos(th), std::sin(th) * std::sin(ph))).cast<float>());
    }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      const int a = i * (n + 1) + j, b = a + n + 1;
      m.triangles.push_back({a, b, a + 1});
      m.triangles.push_back({a + 1, b, b + 1});
    }
  return m;
}
}  // namespace

TEST(Pick, RayTriangleHitMissAndBarycentrics) {
  const Eigen::Vector3d a(0, 0, 0), b(10, 0, 0), c(0, 10, 0);
  Ray r{Eigen::Vector3d(2, 3, -5), Eigen::Vector3d(0, 0, 1)};
  double t, u, v;
  ASSERT_TRUE(rayTriangle(r, a, b, c, &t, &u, &v));
  EXPECT_NEAR(t, 5.0, 1e-12);
  EXPECT_NEAR(u, 0.2, 1e-12);
  EXPECT_NEAR(v, 0.3, 1e-12);
  r.origin = Eigen::Vector3d(8, 8, -5);  // outside the triangle
  EXPECT_FALSE(rayTriangle(r, a, b, c, &t));
  r.origin = Eigen::Vector3d(2, 3, 5);  // triangle behind the origin
  EXPECT_FALSE(rayTriangle(r, a, b, c, &t));
  r = Ray{Eigen::Vector3d(2, 3, -5), Eigen::Vector3d(1, 0, 0)};  // parallel to the plane
  EXPECT_FALSE(rayTriangle(r, a, b, c, &t));
  // double sided: the same triangle from the other side
  r = Ray{Eigen::Vector3d(2, 3, 5), Eigen::Vector3d(0, 0, -1)};
  ASSERT_TRUE(rayTriangle(r, a, b, c, &t));
  EXPECT_NEAR(t, 5.0, 1e-12);
}

TEST(Pick, PixelRayThroughTheScreenCentreAndUnprojectRoundTrip) {
  const auto view = camera(Eigen::Vector3d(0, 0, -400), Eigen::Vector3d(0, 0, 0));
  Ray r;
  ASSERT_TRUE(pixelRay(view, 400, 300, &r));
  EXPECT_NEAR(r.dir.x(), 0, 1e-9);
  EXPECT_NEAR(r.dir.y(), 0, 1e-9);
  EXPECT_NEAR(r.dir.z(), 1, 1e-9);
  // project a world point to pixels, the ray through those pixels passes through the point
  const Eigen::Vector3d p(37, -22, 15);
  double sx, sy, depth;
  ASSERT_TRUE(view.project(p, sx, sy, depth));
  ASSERT_TRUE(pixelRay(view, sx, sy, &r));
  const Eigen::Vector3d toP = p - r.origin;
  EXPECT_LT((toP - r.dir * toP.dot(r.dir)).norm(), 1e-6);
  edit::ScreenView singular;
  singular.viewProj.setZero();
  EXPECT_FALSE(pixelRay(singular, 1, 1, &r));
}

TEST(Pick, BvhFindsTheNearestHitOnASphereAndMatchesBruteForce) {
  const fox::exp::TriMesh m = sphere(50, Eigen::Vector3d(0, 0, 0), 60);  // 7200 triangles
  MeshBvh bvh;
  bvh.build(m);
  ASSERT_FALSE(bvh.empty());
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> u(-40, 40);
  int hits = 0;
  for (int k = 0; k < 200; ++k) {
    Ray r{Eigen::Vector3d(u(rng), u(rng), -300), Eigen::Vector3d(0, 0, 1)};
    MeshHit h;
    const bool hit = bvh.intersect(r, &h);
    double best = 1e30;
    for (const auto& t : m.triangles) {
      double tt;
      if (rayTriangle(r, m.vertices[t[0]].cast<double>(), m.vertices[t[1]].cast<double>(), m.vertices[t[2]].cast<double>(), &tt)) best = std::min(best, tt);
    }
    ASSERT_EQ(hit, best < 1e29);
    if (hit) {
      ++hits;
      EXPECT_NEAR(h.t, best, 1e-9);
      EXPECT_NEAR(h.point.norm(), 50.0, 0.3);  // on the sphere (tessellation error)
      EXPECT_LT(h.point.z(), 0.0);              // the near side
    }
  }
  EXPECT_GT(hits, 100);
}

TEST(Pick, BvhEmptyMeshAndRayStartingBehindTheMesh) {
  fox::exp::TriMesh empty;
  MeshBvh bvh;
  bvh.build(empty);
  EXPECT_TRUE(bvh.empty());
  MeshHit h;
  EXPECT_FALSE(bvh.intersect(Ray{}, &h));
  const fox::exp::TriMesh m = sphere(10, Eigen::Vector3d(0, 0, 0), 12);
  bvh.build(m);
  EXPECT_FALSE(bvh.intersect(Ray{Eigen::Vector3d(0, 0, 100), Eigen::Vector3d(0, 0, 1)}, &h));  // looking away
}

TEST(Pick, PointPickTakesTheFrontmostPointWithinTheRadius) {
  const auto view = camera(Eigen::Vector3d(0, 0, -400), Eigen::Vector3d(0, 0, 0));
  std::vector<Eigen::Vector3f> pts = {{0, 0, 10}, {0.5f, 0, -5}, {60, 0, 0}, {0, 0, 80}};
  PointHit h;
  ASSERT_TRUE(pickPoint(pts, view, 400, 300, 6, &h));
  EXPECT_EQ(h.index, 1u);  // nearer to the camera than index 0 (z -5 vs 10), both within the radius
  EXPECT_FALSE(pickPoint(pts, view, 100, 100, 6, &h));
  // behind the camera is never picked
  std::vector<Eigen::Vector3f> behind = {{0, 0, -500}};
  EXPECT_FALSE(pickPoint(behind, view, 400, 300, 50, &h));
  // within the depth tolerance the closer pixel wins
  std::vector<Eigen::Vector3f> close = {{3, 0, 0}, {0.2f, 0, 0.5f}};
  ASSERT_TRUE(pickPoint(close, view, 400, 300, 12, &h, 2.0));
  EXPECT_EQ(h.index, 1u);
}

TEST(Pick, MeasurementDistanceAndDeltas) {
  Measurement m;
  m.a = Eigen::Vector3d(1, 2, 3);
  m.b = Eigen::Vector3d(4, 6, 15);
  EXPECT_NEAR(m.distanceMm(), 13.0, 1e-12);  // 3-4-12 triangle
  EXPECT_EQ(m.delta(), Eigen::Vector3d(3, 4, 12));
  // two surface points of a sphere (r = 50) picked through the pixel pipeline: both are on the visible side, so the
  // first hit of the ray through their pixel is the point itself; the picked distance is 80 mm
  const fox::exp::TriMesh s = sphere(50, Eigen::Vector3d(0, 0, 0), 120);
  MeshBvh bvh;
  bvh.build(s);
  const auto view = camera(Eigen::Vector3d(-400, 0, 0), Eigen::Vector3d(0, 0, 0));
  const Eigen::Vector3d p0(-30, -40, 0), p1(-30, 40, 0);
  double sx0, sy0, d0, sx1, sy1, d1;
  ASSERT_TRUE(view.project(p0, sx0, sy0, d0));
  ASSERT_TRUE(view.project(p1, sx1, sy1, d1));
  Ray r0, r1;
  ASSERT_TRUE(pixelRay(view, sx0, sy0, &r0));
  ASSERT_TRUE(pixelRay(view, sx1, sy1, &r1));
  MeshHit h0, h1;
  ASSERT_TRUE(bvh.intersect(r0, &h0));
  ASSERT_TRUE(bvh.intersect(r1, &h1));
  Measurement mm;
  mm.a = h0.point;
  mm.b = h1.point;
  EXPECT_NEAR(mm.distanceMm(), 80.0, 0.5);
  EXPECT_NEAR((h0.point - p0).norm(), 0.0, 0.3);
}

TEST(MeshSet, AddDefaultNameVisibleTrianglesAndIds) {
  MeshSet s;
  auto m = std::make_shared<fox::exp::TriMesh>(sphere(10, Eigen::Vector3d::Zero(), 4));  // 32 triangles
  const int a = s.add(m);
  const int b = s.add(m, "mine");
  EXPECT_EQ(s.find(a)->name, "Fusion_M_1");
  EXPECT_EQ(s.find(b)->name, "mine");
  EXPECT_EQ(s.visibleTriangles(), 64u);
  s.setVisible(a, false);
  EXPECT_EQ(s.visibleTriangles(), 32u);
  EXPECT_EQ(s.totalTriangles(), 64u);
  EXPECT_TRUE(s.rename(b, "other"));
  EXPECT_FALSE(s.rename(b, ""));
  EXPECT_FALSE(s.setVisible(99, true));
}

TEST(MeshSet, DeleteUndoRedoRestoresPositionAndStampsOrderTheOperations) {
  MeshSet s;
  auto m = std::make_shared<fox::exp::TriMesh>(sphere(10, Eigen::Vector3d::Zero(), 4));
  const int a = s.add(m, "a", 0), b = s.add(m, "b", 0), c = s.add(m, "c", 2);
  EXPECT_EQ(s.undoStamp(), 2);
  ASSERT_TRUE(s.remove(b, 3));
  ASSERT_EQ(s.objects().size(), 2u);
  EXPECT_EQ(s.undoStamp(), 3);
  const uint64_t rev = s.revision();
  ASSERT_TRUE(s.undo());
  EXPECT_GT(s.revision(), rev);
  ASSERT_EQ(s.objects().size(), 3u);
  EXPECT_EQ(s.objects()[1].id, b);  // back at its place
  EXPECT_EQ(s.redoStamp(), 3);
  ASSERT_TRUE(s.redo());
  EXPECT_EQ(s.objects().size(), 2u);
  EXPECT_EQ(s.find(b), nullptr);
  ASSERT_TRUE(s.undo());
  ASSERT_TRUE(s.undo());  // undo of the add of c
  EXPECT_EQ(s.find(c), nullptr);
  EXPECT_EQ(s.objects().size(), 2u);
  ASSERT_TRUE(s.redo());
  EXPECT_NE(s.find(c), nullptr);
  // a new operation clears the redo list; ids are never reused
  ASSERT_TRUE(s.undo());
  EXPECT_TRUE(s.canRedo());
  const int d = s.add(m);
  EXPECT_FALSE(s.canRedo());
  EXPECT_GT(d, c);
  (void)a;
}

TEST(MeshSet, UndoOfAddKeepsRenameForRedoAndLoadRaisesNextId) {
  MeshSet s;
  auto m = std::make_shared<fox::exp::TriMesh>(sphere(10, Eigen::Vector3d::Zero(), 4));
  const int a = s.add(m);
  s.rename(a, "renamed");
  ASSERT_TRUE(s.undo());
  EXPECT_TRUE(s.objects().empty());
  ASSERT_TRUE(s.redo());
  EXPECT_EQ(s.find(a)->name, "renamed");
  MeshObject o;
  o.id = 12;
  o.name = "x";
  o.mesh = m;
  s.load({o}, 3);
  EXPECT_EQ(s.nextId(), 13);
  EXPECT_FALSE(s.canUndo());
  s.clear();
  EXPECT_EQ(s.nextId(), 1);
  EXPECT_TRUE(s.objects().empty());
}
