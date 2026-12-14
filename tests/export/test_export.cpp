#include <gtest/gtest.h>

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "export/io.h"
#include "export/meshing.h"
#include "metrics.h"
#include "settings/i18n.h"

using namespace fox::exp;
using namespace fox::exp::testing;
namespace fs = std::filesystem;

namespace {

std::string tmp(const std::string& name) {
  const fs::path d = fs::path(JM_TEST_TMP_DIR);
  fs::create_directories(d);
  return (d / name).string();
}

// Octahedron-based closed mesh (subdivided icosahedron-free: simple UV sphere).
TriMesh uvSphere(int nu, int nv, float r) {
  TriMesh m;
  m.vertices.emplace_back(0, 0, r);
  for (int j = 1; j < nv; ++j)
    for (int i = 0; i < nu; ++i) {
      const float th = static_cast<float>(M_PI) * static_cast<float>(j) / static_cast<float>(nv);
      const float ph = 2 * static_cast<float>(M_PI) * static_cast<float>(i) / static_cast<float>(nu);
      m.vertices.emplace_back(r * std::sin(th) * std::cos(ph), r * std::sin(th) * std::sin(ph), r * std::cos(th));
    }
  m.vertices.emplace_back(0, 0, -r);
  const int last = static_cast<int>(m.vertices.size()) - 1;
  auto id = [&](int j, int i) { return 1 + (j - 1) * nu + (i % nu); };
  for (int i = 0; i < nu; ++i) m.triangles.push_back({0, id(1, i), id(1, i + 1)});
  for (int j = 1; j < nv - 1; ++j)
    for (int i = 0; i < nu; ++i) {
      m.triangles.push_back({id(j, i), id(j + 1, i), id(j + 1, i + 1)});
      m.triangles.push_back({id(j, i), id(j + 1, i + 1), id(j, i + 1)});
    }
  for (int i = 0; i < nu; ++i) m.triangles.push_back({last, id(nv - 1, i + 1), id(nv - 1, i)});
  computeNormals(m);
  return m;
}

void expectSameMesh(const TriMesh& a, const TriMesh& b, float tol) {
  ASSERT_EQ(a.vertices.size(), b.vertices.size());
  ASSERT_EQ(a.triangles.size(), b.triangles.size());
  for (size_t i = 0; i < a.vertices.size(); ++i) EXPECT_LE((a.vertices[i] - b.vertices[i]).norm(), tol);
}

}  // namespace

TEST(Mesh, AnalyseClosedSphere) {
  const TriMesh m = uvSphere(32, 16, 10.f);
  const MeshStats s = analyseMesh(m);
  EXPECT_TRUE(s.watertight);
  EXPECT_EQ(s.boundaryEdges, 0u);
  EXPECT_EQ(s.holes, 0u);
  EXPECT_EQ(s.components, 1u);
  EXPECT_NEAR(s.volume, 4.0 / 3.0 * M_PI * 1000, 4.0 / 3.0 * M_PI * 1000 * 0.05);
  EXPECT_GT(s.volume, 0);
}

TEST(Mesh, HoleFillingClosesMesh) {
  TriMesh m = uvSphere(32, 16, 10.f);
  m.triangles.erase(m.triangles.begin() + 40, m.triangles.begin() + 52);  // punch a hole
  MeshStats s = analyseMesh(m);
  EXPECT_FALSE(s.watertight);
  EXPECT_GT(s.boundaryEdges, 0u);
  EXPECT_GE(s.holes, 1u);
  EXPECT_EQ(fillHoles(m, 3), 0u);  // loop longer than the limit is left alone
  EXPECT_GE(fillHoles(m, 200), 1u);
  s = analyseMesh(m);
  EXPECT_TRUE(s.watertight);
  EXPECT_EQ(s.holes, 0u);
}

TEST(Mesh, NonManifoldDetected) {
  TriMesh m = uvSphere(8, 4, 1.f);
  m.triangles.push_back(m.triangles[0]);  // duplicate triangle: edges used twice in the same direction
  EXPECT_FALSE(analyseMesh(m).watertight);
  EXPECT_GT(analyseMesh(m).nonManifoldEdges, 0u);
}

TEST(Io, PlyMeshRoundTrip) {
  const TriMesh m = uvSphere(24, 12, 25.f);
  const std::string p = tmp("m.ply");
  ASSERT_TRUE(writePly(p, m));
  TriMesh r;
  PointSet pts;
  ASSERT_TRUE(readPly(p, &pts, &r));
  expectSameMesh(m, r, 0);
  EXPECT_EQ(r.triangles, m.triangles);
  EXPECT_EQ(pts.normals.size(), m.vertices.size());
}

TEST(Io, PlyCloudRoundTripAndAscii) {
  const Shape s = makeSphere(20, {1, 2, 3}, 500, 0.1);
  const std::string p = tmp("c.ply");
  ASSERT_TRUE(writePly(p, s.cloud));
  PointSet r;
  ASSERT_TRUE(readPly(p, &r));
  ASSERT_EQ(r.points.size(), 500u);
  EXPECT_EQ(r.points[17], s.cloud.points[17]);
  EXPECT_EQ(r.normals[17], s.cloud.normals[17]);
  // ASCII PLY with an extra colour property that must be skipped.
  const std::string a = tmp("a.ply");
  std::ofstream(a) << "ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\n"
                      "property uchar red\nend_header\n1 2 3 255\n4 5 6 0\n";
  PointSet q;
  ASSERT_TRUE(readPly(a, &q));
  ASSERT_EQ(q.points.size(), 2u);
  EXPECT_EQ(q.points[1], Eigen::Vector3f(4, 5, 6));
}

TEST(Io, StlRoundTripAndLayout) {
  const TriMesh m = uvSphere(24, 12, 25.f);
  const std::string p = tmp("m.stl");
  ASSERT_TRUE(writeStl(p, m));
  EXPECT_EQ(fs::file_size(p), 84u + 50u * m.triangles.size());  // binary STL size rule
  TriMesh r;
  ASSERT_TRUE(readStl(p, r));
  expectSameMesh(m, r, 1e-6f);
  EXPECT_TRUE(analyseMesh(r).watertight);
  // Bounds are preserved in mm.
  float maxz = -1e9f;
  for (const auto& v : r.vertices) maxz = std::max(maxz, v.z());
  EXPECT_FLOAT_EQ(maxz, 25.f);
}

TEST(Io, ObjRoundTrip) {
  const TriMesh m = uvSphere(24, 12, 25.f);
  const std::string p = tmp("m.obj");
  ASSERT_TRUE(writeObj(p, m));
  TriMesh r;
  ASSERT_TRUE(readObj(p, r));
  expectSameMesh(m, r, 1e-3f);
  EXPECT_EQ(r.triangles, m.triangles);
  EXPECT_EQ(r.normals.size(), m.vertices.size());
}

TEST(Io, AscRoundTrip) {
  const Shape s = makeSphere(20, {1, 2, 3}, 300, 0.1);
  const std::string p = tmp("c.asc");
  ASSERT_TRUE(writeAsc(p, s.cloud));
  PointSet r;
  ASSERT_TRUE(readAsc(p, r));
  ASSERT_EQ(r.points.size(), 300u);
  EXPECT_LT((r.points[5] - s.cloud.points[5]).norm(), 1e-3);
  EXPECT_EQ(r.normals.size(), 300u);
  PointSet noN;
  noN.points = s.cloud.points;
  ASSERT_TRUE(writeAsc(p, noN));
  ASSERT_TRUE(readAsc(p, r));
  EXPECT_TRUE(r.normals.empty());
}

TEST(Io, ErrorsAreReturnedAndCancelRemovesFile) {
  const TriMesh m = uvSphere(8, 4, 1.f);
  Status s = writePly("/nonexistent-dir-xyz/a.ply", m);
  EXPECT_FALSE(s);
  EXPECT_EQ(s.key, "export.error.io");
  s = writeMesh(tmp("m.xyz"), m);
  EXPECT_EQ(s.key, "export.error.format");
  TriMesh bad = m;
  bad.triangles.push_back({0, 1, 9999});
  EXPECT_EQ(writeStl(tmp("bad.stl"), bad).key, "export.error.badMesh");
  TriMesh r;
  EXPECT_EQ(readStl(tmp("missing.stl"), r).key, "export.error.io");
  std::ofstream(tmp("junk.ply")) << "not a ply";
  PointSet p;
  EXPECT_EQ(readPly(tmp("junk.ply"), &p).key, "export.error.parse");
  // Cancel at the first tick.
  const TriMesh big = uvSphere(400, 200, 1.f);
  const std::string path = tmp("cancel.stl");
  s = writeStl(path, big, [](double, const char*) { return false; });
  EXPECT_TRUE(s.cancelled);
  EXPECT_FALSE(fs::exists(path));
}

TEST(Io, FormatFromExtension) {
  Format f;
  EXPECT_TRUE(formatFromExtension(".STL", f));
  EXPECT_EQ(f, Format::Stl);
  EXPECT_FALSE(formatFromExtension("xyz", f));
}

TEST(Meshing, DepthRule) {
  MeshParams p;
  p.resolution = 0.5;
  EXPECT_EQ(poissonDepth(200, p), 9);  // factory example: ceil(log2(400)) = 9
  p.resolution = 1.7;
  EXPECT_EQ(poissonDepth(200, p), 7);
  p.depthOverride = 6;
  EXPECT_EQ(poissonDepth(200, p), 6);
}

TEST(Meshing, SphereAccuracy) {
  const Shape s = makeSphere(50, {10, 20, 30}, 60000, 0.3);
  MeshParams p;
  p.resolution = 2.0;
  TriMesh m;
  MeshReport r;
  ASSERT_TRUE(poissonMesh(s.cloud, p, m, &r));
  const Fit f = measureFit(m, s);
  EXPECT_LT(f.rmsMeshToTruth, 0.6);
  EXPECT_LT(f.maxTruthToMesh, 3.0);
  EXPECT_GT(r.stats.triangles, 1000u);
  EXPECT_EQ(r.stats.components, 1u);
}

TEST(Meshing, WatertightOptionClosesOpenScan) {
  Shape s = makeSphere(50, {0, 0, 0}, 60000, 0.3);
  PointSet c;
  for (size_t i = 0; i < s.cloud.points.size(); ++i)
    if (s.cloud.points[i].z() > -30) { c.points.push_back(s.cloud.points[i]); c.normals.push_back(s.cloud.normals[i]); }
  MeshParams p;
  p.resolution = 2.0;
  p.watertight = true;
  TriMesh m;
  MeshReport r;
  ASSERT_TRUE(poissonMesh(c, p, m, &r));
  EXPECT_TRUE(r.stats.watertight) << "holes=" << r.stats.holes << " boundary=" << r.stats.boundaryEdges
                                  << " nonmanifold=" << r.stats.nonManifoldEdges;
  EXPECT_GT(r.stats.volume, 0);
  // The normal (trimmed) mode leaves the open bottom open.
  p.watertight = false;
  p.trimBelowMedian = 0.5;
  ASSERT_TRUE(poissonMesh(c, p, m, &r));
  EXPECT_FALSE(r.stats.watertight);
}

TEST(Meshing, ErrorsAndCancel) {
  PointSet few;
  few.points.assign(10, Eigen::Vector3f::Zero());
  few.normals = few.points;
  TriMesh m;
  EXPECT_EQ(poissonMesh(few, {}, m).key, "export.error.tooFewPoints");
  PointSet noN = makeSphere(10, {0, 0, 0}, 500, 0.1).cloud;
  noN.normals.clear();
  EXPECT_EQ(poissonMesh(noN, {}, m).key, "export.error.noNormals");
  const Shape s = makeSphere(50, {0, 0, 0}, 20000, 0.3);
  const Status st = poissonMesh(s.cloud, {}, m, nullptr, [](double, const char*) { return false; });
  EXPECT_TRUE(st.cancelled);
}

TEST(Meshing, ProgressReportsStages) {
  const Shape s = makeSphere(50, {0, 0, 0}, 20000, 0.3);
  std::vector<std::string> stages;
  TriMesh m;
  MeshParams p;
  p.resolution = 3;
  ASSERT_TRUE(poissonMesh(s.cloud, p, m, nullptr, [&](double, const char* k) { stages.push_back(k); return true; }));
  EXPECT_FALSE(stages.empty());
  EXPECT_EQ(stages.front(), "export.stage.prepare");
  EXPECT_EQ(stages.back(), "export.stage.done");
}

namespace {
// Two front-scanned (open) spheres 8 mm apart: untrimmed Poisson extrapolates a skirt that joins them.
PointSet twoOpenBlobs() {
  PointSet c;
  for (double cx : {-24.0, 24.0}) {
    const Shape s = makeSphere(20, {cx, 0, 0}, 30000, 0.1, cx < 0 ? 3 : 4);
    for (size_t i = 0; i < s.cloud.points.size(); ++i)
      if (s.cloud.points[i].z() < 5) { c.points.push_back(s.cloud.points[i]); c.normals.push_back(s.cloud.normals[i]); }
  }
  return c;
}

double maxDistToCloud(const TriMesh& m, const PointSet& c) {
  std::vector<Eigen::Vector3d> pts, q;
  for (const auto& p : c.points) pts.push_back(p.cast<double>());
  for (const auto& v : m.vertices) q.push_back(v.cast<double>());
  double worst = 0;
  for (const auto& v : q) {
    double best = 1e30;
    for (const auto& p : pts) best = std::min(best, (p - v).squaredNorm());
    worst = std::max(worst, std::sqrt(best));
  }
  return worst;
}
}  // namespace

TEST(Meshing, FarFromPointsMatchesBruteForce) {
  std::mt19937 g(7);
  std::uniform_real_distribution<double> u(0, 30);
  std::vector<Eigen::Vector3d> pts, q;
  for (int i = 0; i < 400; ++i) pts.emplace_back(u(g), u(g), u(g));
  for (int i = 0; i < 6000; ++i) q.emplace_back(u(g) * 1.3 - 5, u(g) * 1.3 - 5, u(g) * 1.3 - 5);
  const double r = 3.0;
  const std::vector<bool> far = farFromPoints(pts, q, r);
  ASSERT_EQ(far.size(), q.size());
  for (size_t i = 0; i < q.size(); ++i) {
    double best = 1e30;
    for (const auto& p : pts) best = std::min(best, (p - q[i]).norm());
    EXPECT_EQ(far[i], best > r) << i;
  }
}

TEST(Meshing, MaxGapRemovesBridgeAndKeepsSurface) {
  const PointSet c = twoOpenBlobs();
  MeshParams p;
  p.resolution = 1.5;
  p.trimBelowMedian = 0.0;  // no density trim: the extrapolated skirt stays
  TriMesh base, cut;
  MeshReport rb, rc;
  ASSERT_TRUE(poissonMesh(c, p, base, &rb));
  EXPECT_EQ(rb.gapVertices, 0u);
  const double baseFar = maxDistToCloud(base, c);
  EXPECT_GT(baseFar, 4.0) << "the unfiltered mesh must bridge unsampled space";

  p.maxGapMm = 3.0;
  ASSERT_TRUE(poissonMesh(c, p, cut, &rc));
  EXPECT_GT(rc.gapVertices, 0u);
  EXPECT_GT(rc.gapTriangles, 0u);
  EXPECT_LE(maxDistToCloud(cut, c), 3.0 + 1e-3);
  EXPECT_LT(cut.triangles.size(), base.triangles.size());
  // The sampled surface stays: removed area is the skirt, not the spheres.
  EXPECT_GT(rc.stats.area, 0.5 * (2 * 2 * M_PI * 20 * 25));
}

TEST(Meshing, MaxGapIsIgnoredWhenWatertightAndMaxEdgeRemovesLongTriangles) {
  const PointSet c = twoOpenBlobs();
  MeshParams p;
  p.resolution = 1.5;
  p.watertight = true;
  p.maxGapMm = 1.0;
  TriMesh m;
  MeshReport r;
  ASSERT_TRUE(poissonMesh(c, p, m, &r));
  EXPECT_EQ(r.gapVertices, 0u);
  p.watertight = false;
  p.trimBelowMedian = 0.0;
  p.maxGapMm = 0.0;
  p.maxEdgeFactor = 1.5;
  ASSERT_TRUE(poissonMesh(c, p, m, &r));
  EXPECT_GT(r.longEdgeTriangles, 0u);
  for (const auto& t : m.triangles)
    for (int k = 0; k < 3; ++k)
      EXPECT_LE((m.vertices[static_cast<size_t>(t[k])] - m.vertices[static_cast<size_t>(t[(k + 1) % 3])]).norm(), 1.5 * 1.5 + 1e-3);
}

TEST(Mesh, HoleFillingByPerimeterLeavesRealGapsOpen) {
  TriMesh m = uvSphere(32, 16, 10.f);
  m.triangles.erase(m.triangles.begin() + 40, m.triangles.begin() + 52);
  const MeshStats s = analyseMesh(m);
  ASSERT_GE(s.holes, 1u);
  TriMesh tiny = m, big = m;
  EXPECT_EQ(fillHoles(tiny, 200, 1.0), 0u);  // the hole's perimeter is several mm: above the limit, so it stays open
  EXPECT_FALSE(analyseMesh(tiny).watertight);
  EXPECT_GE(fillHoles(big, 200, 100.0), 1u);
  EXPECT_TRUE(analyseMesh(big).watertight);
}

TEST(Meshing, KeepLargestComponentsAndSmallHoleFill) {
  const PointSet c = twoOpenBlobs();
  MeshParams p;
  p.resolution = 1.5;
  p.trimBelowMedian = 0.0;
  p.maxGapMm = 3.0;       // separates the two blobs
  p.islandAreaRatio = 0.0;
  TriMesh two, one, filled, open;
  MeshReport r2, r1, rf;
  ASSERT_TRUE(poissonMesh(c, p, two, &r2));
  ASSERT_GE(r2.stats.components, 2u);
  p.keepComponents = 1;
  ASSERT_TRUE(poissonMesh(c, p, one, &r1));
  EXPECT_EQ(r1.stats.components, 1u);
  EXPECT_GT(r1.islandTriangles, 0u);
  p.keepComponents = 0;
  p.fillHolesMm = 1.0;  // well below the open rims of the blobs: nothing is invented
  ASSERT_TRUE(poissonMesh(c, p, open, &rf));
  EXPECT_EQ(rf.holesFilled, 0u);
  p.fillHolesMm = 1e4;
  ASSERT_TRUE(poissonMesh(c, p, filled, &rf));
  EXPECT_GT(rf.holesFilled, 0u);
  EXPECT_LT(rf.stats.holes, r2.stats.holes);
}

TEST(Meshing, IslandRatioRemovesSmallFloatingPieceOnly) {
  PointSet c;
  for (const auto& [cx, r] : {std::pair{-30.0, 20.0}, std::pair{20.0, 6.0}}) {
    const Shape sh = makeSphere(r, {cx, 0, 0}, r > 10 ? 30000 : 4000, 0.05, 5);
    for (size_t i = 0; i < sh.cloud.points.size(); ++i) {
      c.points.push_back(sh.cloud.points[i]);
      c.normals.push_back(sh.cloud.normals[i]);
    }
  }
  MeshParams p;
  p.resolution = 1.0;
  p.maxGapMm = 3.0;
  p.islandAreaRatio = 0.0;
  TriMesh all, big;
  MeshReport ra, rb;
  ASSERT_TRUE(poissonMesh(c, p, all, &ra));
  EXPECT_EQ(ra.stats.components, 2u);
  p.islandAreaRatio = 0.03;  // the small sphere has about 9 % of the big one's area / 8 % of the total: kept
  ASSERT_TRUE(poissonMesh(c, p, big, &rb));
  EXPECT_EQ(rb.stats.components, 2u);
  p.islandAreaRatio = 0.2;
  ASSERT_TRUE(poissonMesh(c, p, big, &rb));
  EXPECT_EQ(rb.stats.components, 1u);
  EXPECT_LT(rb.stats.area, ra.stats.area);
}

TEST(I18n, ExportPresetKeysPresentInBothLanguages) {
  jm::i18n::Translator en, hu;
  en.load(JM_I18N_DIR, "en");
  hu.load(JM_I18N_DIR, "hu");
  for (const char* k : {"app.export.preset", "app.export.preset.factory", "app.export.preset.detailed", "app.export.preset.custom", "app.export.preset.tip",
                        "app.export.voxel", "app.export.voxel.tip", "app.export.trim", "app.export.trim.tip", "app.export.island",
                        "app.export.island.tip", "app.export.fillHoles", "app.export.fillHoles.tip", "app.export.keep", "app.export.keep.tip"}) {
    EXPECT_NE(en.tr(k), k) << k;
    EXPECT_NE(hu.tr(k), k) << k;
  }
}

TEST(I18n, ExportKeysPresentInBothLanguages) {
  fox::exp::Status errs[] = {Status::cancel(), Status::error("export.error.io", {"x"})};
  jm::i18n::Translator en, hu;
  en.load(JM_I18N_DIR, "en");
  hu.load(JM_I18N_DIR, "hu");
  for (const char* k : {"export.stage.prepare", "export.stage.poisson", "export.stage.trim", "export.stage.islands", "export.stage.gap", "app.export.maxGap", "app.export.maxGap.tip",
                        "export.stage.holes", "export.stage.write", "export.stage.done", "export.error.cancelled",
                        "export.error.io", "export.error.parse", "export.error.format", "export.error.badMesh",
                        "export.error.tooFewPoints", "export.error.noNormals", "export.error.degenerate",
                        "export.error.poisson", "export.error.emptyResult", "export.report.watertight",
                        "export.report.notWatertight"}) {
    EXPECT_NE(en.tr(k), k) << k;
    EXPECT_NE(hu.tr(k), k) << k;
  }
  EXPECT_NE(hu.tr(errs[1].key, errs[1].args).find("x"), std::string::npos);
}
