// Process-panel steps on synthetic data (task 18, A3 part 3): outliers, floating parts, hole filling with a perimeter limit,
// quadric simplification, smoothing with bounded shrinkage, cancel.
#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "export/mesh.h"
#include "export/mesh_ops.h"

using namespace fox::exp;

namespace {

// Closed UV sphere with merged poles and a wrapped seam; `noise` perturbs every vertex radially (sigma in mm).
TriMesh sphere(double r, const Eigen::Vector3d& c, int rings, int segs, double noise = 0, unsigned seed = 1) {
  std::mt19937 g(seed);
  std::normal_distribution<double> nd(0, noise > 0 ? noise : 1.0);
  TriMesh m;
  auto add = [&](const Eigen::Vector3d& dir) {
    const double rr = r + (noise > 0 ? nd(g) : 0.0);
    m.vertices.push_back((c + rr * dir).cast<float>());
  };
  add({0, 1, 0});
  for (int i = 1; i < rings; ++i)
    for (int j = 0; j < segs; ++j) {
      const double th = M_PI * i / rings, ph = 2 * M_PI * j / segs;
      add({std::sin(th) * std::cos(ph), std::cos(th), std::sin(th) * std::sin(ph)});
    }
  add({0, -1, 0});
  const int south = static_cast<int>(m.vertices.size()) - 1;
  auto idx = [&](int ring, int j) { return 1 + (ring - 1) * segs + (j % segs); };
  for (int j = 0; j < segs; ++j) m.triangles.push_back({0, idx(1, j + 1), idx(1, j)});
  for (int i = 1; i < rings - 1; ++i)
    for (int j = 0; j < segs; ++j) {
      m.triangles.push_back({idx(i, j), idx(i, j + 1), idx(i + 1, j)});
      m.triangles.push_back({idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)});
    }
  for (int j = 0; j < segs; ++j) m.triangles.push_back({south, idx(rings - 1, j), idx(rings - 1, j + 1)});
  computeNormals(m);
  return m;
}

void append(TriMesh& a, const TriMesh& b) {
  const int off = static_cast<int>(a.vertices.size());
  a.vertices.insert(a.vertices.end(), b.vertices.begin(), b.vertices.end());
  for (auto t : b.triangles) a.triangles.push_back({t[0] + off, t[1] + off, t[2] + off});
}

// Flat n x n grid of 1 mm quads in the z = 0 plane; quads in [x0,x1) x [y0,y1) are left out (holes).
TriMesh grid(int n, std::vector<std::array<int, 4>> holes = {}) {
  TriMesh m;
  for (int j = 0; j <= n; ++j)
    for (int i = 0; i <= n; ++i) m.vertices.emplace_back(static_cast<float>(i), static_cast<float>(j), 0.f);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      bool skip = false;
      for (const auto& h : holes) skip |= i >= h[0] && i < h[2] && j >= h[1] && j < h[3];
      if (skip) continue;
      const int a = j * (n + 1) + i, b = a + 1, c = a + n + 1, d = c + 1;
      m.triangles.push_back({a, b, c});
      m.triangles.push_back({b, d, c});
    }
  computeNormals(m);
  return m;
}

double meanRadius(const TriMesh& m, const Eigen::Vector3d& c) {
  double s = 0;
  for (const auto& v : m.vertices) s += (v.cast<double>() - c).norm();
  return s / static_cast<double>(m.vertices.size());
}

}  // namespace

TEST(MeshOpsNoise, PlantedOutliersAreFoundAndTheSurfaceIsKept) {
  std::mt19937 g(5);
  std::normal_distribution<double> nd(0, 0.1);
  std::vector<Eigen::Vector3f> pts;
  for (int i = 0; i < 20000; ++i) {
    std::normal_distribution<double> unit;
    const Eigen::Vector3d u = Eigen::Vector3d(unit(g), unit(g), unit(g)).normalized();
    pts.push_back((u * (50.0 + nd(g))).cast<float>());
  }
  const size_t surface = pts.size();
  std::uniform_real_distribution<double> ud(-1, 1);
  for (int i = 0; i < 30; ++i) {
    Eigen::Vector3d d(ud(g), ud(g), ud(g));
    d.normalize();
    pts.push_back((d * (65.0 + 15.0 * (ud(g) * 0.5 + 0.5))).cast<float>());  // 15..30 mm off the surface
  }
  std::vector<uint8_t> out;
  ASSERT_TRUE(statisticalOutliers(pts, 20, 2.0, out).ok);
  size_t planted = 0, wrong = 0;
  for (size_t i = 0; i < pts.size(); ++i) {
    if (i >= surface) planted += out[i];
    else wrong += out[i];
  }
  EXPECT_EQ(planted, 30u) << "all planted outliers must be flagged";
  EXPECT_LT(wrong, surface / 50) << "at most 2 % of the surface may be flagged";
}

TEST(MeshOpsNoise, CancelAndBadParameters) {
  std::vector<Eigen::Vector3f> pts(1000, Eigen::Vector3f::Zero());
  std::vector<uint8_t> out;
  EXPECT_FALSE(statisticalOutliers(pts, 0, 2.0, out).ok);
  EXPECT_TRUE(statisticalOutliers(pts, 20, 2.0, out, [](double, const char*) { return false; }).cancelled);
  EXPECT_TRUE(statisticalOutliers({}, 20, 2.0, out).ok);  // nothing to judge
}

TEST(MeshOpsFloating, KeepLargestAndAreaRatio) {
  TriMesh m = sphere(30, {0, 0, 0}, 40, 80);
  const size_t mainTris = m.triangles.size();
  append(m, sphere(8, {100, 0, 0}, 16, 32));  // medium part, area ~ 7 % of the big one
  append(m, sphere(1, {0, 100, 0}, 8, 16));   // tiny part, area ~ 0.1 %
  size_t parts = 0;
  TriMesh a = m;
  EXPECT_GT(removeFloatingParts(a, {1, 0}, &parts), 0u);
  EXPECT_EQ(parts, 3u);
  EXPECT_EQ(a.triangles.size(), mainTris);
  EXPECT_EQ(analyseMesh(a).components, 1u);
  EXPECT_EQ(a.vertices.size(), static_cast<size_t>(2 + 39 * 80));  // vertices of the removed parts are gone too

  TriMesh b = m;  // 1 % of the area: only the tiny part goes
  removeFloatingParts(b, {0, 0.01});
  EXPECT_EQ(analyseMesh(b).components, 2u);
  TriMesh c = m;  // keep 2 largest
  removeFloatingParts(c, {2, 0});
  EXPECT_EQ(analyseMesh(c).components, 2u);
  TriMesh d = m;  // nothing selected = nothing removed
  EXPECT_EQ(removeFloatingParts(d, {0, 0}), 0u);
  EXPECT_EQ(d.triangles.size(), m.triangles.size());
}

TEST(MeshOpsHoles, PerimeterLimitFillsSmallHolesAndLeavesBigOnesOpen) {
  // 60 x 60 mm sheet: a 1-quad hole (perimeter 4 mm) and a 6 x 6 hole (perimeter 24 mm); the outer rim is 240 mm.
  const TriMesh sheet = grid(60, {{10, 10, 11, 11}, {30, 30, 36, 36}});
  EXPECT_EQ(analyseMesh(sheet).holes, 3u);
  TriMesh a = sheet;
  EXPECT_EQ(fillSmallHoles(a, 6.0), 1u);  // the 6 mm default closes only the pinhole
  EXPECT_EQ(analyseMesh(a).holes, 2u);
  TriMesh b = sheet;
  EXPECT_EQ(fillSmallHoles(b, 30.0), 2u);
  EXPECT_EQ(analyseMesh(b).holes, 1u) << "the rim (240 mm) stays open";
  TriMesh c = sheet;
  EXPECT_EQ(fillSmallHoles(c, 0.0), 0u);  // 0 = off
  EXPECT_EQ(c.triangles.size(), sheet.triangles.size());
  TriMesh d = sheet;
  EXPECT_EQ(fillSmallHoles(d, 300.0), 3u);
  EXPECT_TRUE(analyseMesh(d).boundaryEdges == 0 || analyseMesh(d).holes == 0);
}

TEST(MeshOpsSimplify, HitsTheTargetAndKeepsTheShape) {
  TriMesh m = sphere(40, {5, -3, 20}, 200, 400);  // ~160 k triangles
  const size_t before = m.triangles.size();
  const size_t target = before / 4;
  ASSERT_TRUE(simplifyQuadric(m, target).ok);
  EXPECT_NEAR(static_cast<double>(m.triangles.size()), static_cast<double>(target), 0.05 * static_cast<double>(target));
  EXPECT_NEAR(meanRadius(m, {5, -3, 20}), 40.0, 0.2);
  EXPECT_EQ(m.normals.size(), m.vertices.size());
  TriMesh n = sphere(40, {0, 0, 0}, 40, 80);
  const size_t keep = n.triangles.size();
  ASSERT_TRUE(simplifyQuadric(n, keep * 2).ok);  // target above the current count: unchanged
  EXPECT_EQ(n.triangles.size(), keep);
}

TEST(MeshOpsSimplify, CancelReturnsCancelled) {
  TriMesh m = sphere(40, {0, 0, 0}, 300, 600);
  EXPECT_TRUE(simplifyQuadric(m, 1000, [](double, const char*) { return false; }).cancelled);
}

TEST(MeshOpsSmooth, TaubinAndBilateralReduceRoughnessWithBoundedShrinkage) {
  const Eigen::Vector3d c(0, 0, 0);
  const TriMesh noisy = sphere(30, c, 60, 120, 0.15);
  const double r0 = meshRoughness(noisy);
  const double rad0 = meanRadius(noisy, c);
  for (const SmoothMethod method : {SmoothMethod::Taubin, SmoothMethod::Bilateral}) {
    SmoothParams p;
    p.method = method;
    p.iterations = method == SmoothMethod::Taubin ? 15 : 3;
    TriMesh m = noisy;
    ASSERT_TRUE(smoothMesh(m, p).ok);
    const double r1 = meshRoughness(m);
    EXPECT_LT(r1, 0.6 * r0) << "method " << static_cast<int>(method) << ": " << r0 << " -> " << r1;
    EXPECT_LT(std::abs(meanRadius(m, c) - rad0) / rad0, 0.01) << "shrinkage must stay below 1 %";
    EXPECT_EQ(m.triangles, noisy.triangles);
  }
}

TEST(MeshOpsSmooth, BoundaryVerticesStayAndCancelWorks) {
  TriMesh sheet = grid(30);
  std::mt19937 g(2);
  std::normal_distribution<float> nd(0, 0.05f);
  for (auto& v : sheet.vertices) v.z() = nd(g);
  const TriMesh before = sheet;
  SmoothParams p;
  p.iterations = 20;
  ASSERT_TRUE(smoothMesh(sheet, p).ok);
  for (int i = 0; i <= 30; ++i) {  // the rim is fixed
    EXPECT_EQ(sheet.vertices[static_cast<size_t>(i)], before.vertices[static_cast<size_t>(i)]);
    EXPECT_EQ(sheet.vertices[static_cast<size_t>(30 * 31 + i)], before.vertices[static_cast<size_t>(30 * 31 + i)]);
  }
  EXPECT_LT(meshRoughness(sheet), 0.5 * meshRoughness(before));
  TriMesh m = before;
  EXPECT_TRUE(smoothMesh(m, p, [](double, const char*) { return false; }).cancelled);
}
