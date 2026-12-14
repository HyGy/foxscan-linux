// Process panel (task 18, A3 part 3): preset parsing, the mesh step pipeline, statistical noise removal on the scan data (undoable),
// settings and translations. No GUI.
#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>

#include "app/engine.h"
#include "app/process_task.h"
#include "settings/i18n.h"
#include "settings/settings.h"

using namespace fox::app;
using namespace fox::exp;
namespace fs = std::filesystem;

namespace {

// Flat sheet n x n of 1 mm quads with z noise, at offset (ox, oy); quads inside `hole` ({i0,j0,i1,j1}) are left out.
void addSheet(TriMesh& m, int n, double ox, double oy, double noise, std::mt19937& g, std::array<int, 4> hole = {0, 0, 0, 0}) {
  std::normal_distribution<float> nd(0, static_cast<float>(noise > 0 ? noise : 1.0));
  const int base = static_cast<int>(m.vertices.size());
  for (int j = 0; j <= n; ++j)
    for (int i = 0; i <= n; ++i) m.vertices.emplace_back(static_cast<float>(ox + i), static_cast<float>(oy + j), noise > 0 ? nd(g) : 0.f);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      if (i >= hole[0] && i < hole[2] && j >= hole[1] && j < hole[3]) continue;
      const int a = base + j * (n + 1) + i, b = a + 1, c = a + n + 1, d = c + 1;
      m.triangles.push_back({a, b, c});
      m.triangles.push_back({b, d, c});
    }
}

ScanData noisyPlane(int id, int frames, int side, double pitch, double z, std::mt19937& g, size_t outliers) {
  std::normal_distribution<double> nd(0, 0.05);
  ScanData s;
  s.id = id;
  for (int f = 0; f < frames; ++f) {
    ScanFrame fr;
    fr.pairId = f;
    for (int i = 0; i < side; ++i)
      for (int j = 0; j < side; ++j) {
        fr.points.push_back({float(i * pitch), float(j * pitch), float(z + nd(g))});
        fr.normals.push_back({0, 0, -1});
        fr.colors.push_back(cv::Vec3b(10, 20, 30));
      }
    if (f == 0)
      for (size_t k = 0; k < outliers; ++k) {
        fr.points.push_back({float(5 + 2.7 * double(k)), float(7 + 1.3 * double(k)), float(z + 25 + 3.0 * double(k))});
        fr.normals.push_back({0, 0, -1});
        fr.colors.push_back(cv::Vec3b(1, 2, 3));
      }
    s.frames.push_back(std::move(fr));
  }
  return s;
}

size_t countPoints(const ScanEngine& e, int scan) {
  size_t n = 0;
  for (const auto& s : e.snapshotScans())
    if (s.id == scan)
      for (const auto& f : s.frames) n += f.points.size();
  return n;
}

}  // namespace

TEST(ProcessPresets, ParseAndReject) {
  FloatingParams f;
  EXPECT_TRUE(parseFloatingPreset("keep3", f));
  EXPECT_EQ(f.keepLargest, 3);
  EXPECT_TRUE(parseFloatingPreset("area0.1", f));
  EXPECT_NEAR(f.minAreaRatio, 0.001, 1e-12);
  EXPECT_EQ(f.keepLargest, 0);
  for (const char* bad : {"", "keep", "keep0", "keepx", "area0", "area100", "largest", "area-3"}) EXPECT_FALSE(parseFloatingPreset(bad, f)) << bad;
  SimplifyTarget t;
  EXPECT_TRUE(parseSimplifyPreset("p25", t));
  EXPECT_TRUE(t.percent);
  EXPECT_EQ(t.trianglesFor(1000), 250u);
  EXPECT_TRUE(parseSimplifyPreset("f200000", t));
  EXPECT_FALSE(t.percent);
  EXPECT_EQ(t.trianglesFor(1000000), 200000u);
  EXPECT_EQ(t.trianglesFor(1000), 1000u);  // a target above the current count never grows the mesh
  for (const char* bad : {"", "p", "p0", "p100", "f5", "x50", "p5x"}) EXPECT_FALSE(parseSimplifyPreset(bad, t)) << bad;
  SmoothParams sp;
  EXPECT_TRUE(smoothParamsFor("generic", "high", sp));
  EXPECT_EQ(sp.method, SmoothMethod::Taubin);
  EXPECT_TRUE(smoothParamsFor("advanced", "low", sp));
  EXPECT_EQ(sp.method, SmoothMethod::Bilateral);
  EXPECT_FALSE(smoothParamsFor("generic", "extreme", sp));
  EXPECT_FALSE(smoothParamsFor("nope", "low", sp));
}

TEST(ProcessMeshSteps, AllStepsInOrderAndTheReportTellsTheTruth) {
  std::mt19937 g(3);
  TriMesh m;
  addSheet(m, 60, 0, 0, 0.12, g, {10, 10, 11, 11});  // main sheet (60 x 60 mm) with a pin hole (4 mm rim)
  const size_t mainTriangles = m.triangles.size();
  addSheet(m, 3, 200, 200, 0.0, g);  // a 3 x 3 mm floater, 0.25 % of the area
  computeNormals(m);
  const TriMesh original = m;

  MeshStepParams p;
  p.floating = p.gaps = p.simplify = p.denoise = true;
  p.floatingParams = {0, 0.01};
  p.gapsMm = 6.0;
  p.simplifyTarget = {true, 50.0};
  smoothParamsFor("generic", "moderate", p.smooth);
  TaskContext ctx;
  TriMesh out;
  MeshStepReport rep;
  const TaskOutcome o = runMeshSteps(m, p, ctx, out, rep);
  ASSERT_TRUE(o.ok) << o.key;
  ASSERT_EQ(rep.steps.size(), 4u);
  EXPECT_EQ(rep.steps[0].nameKey, "studio.process.floating");
  EXPECT_EQ(rep.steps[0].changed, 18u);  // the floater: 3 x 3 quads
  EXPECT_EQ(rep.steps[1].changed, 1u);   // the pin hole, not the rim
  EXPECT_EQ(rep.steps[2].nameKey, "studio.process.simplify");
  EXPECT_NEAR(static_cast<double>(rep.steps[2].trianglesAfter), 0.5 * static_cast<double>(rep.steps[2].trianglesBefore),
              0.06 * static_cast<double>(rep.steps[2].trianglesBefore));
  EXPECT_EQ(rep.trianglesBefore, original.triangles.size());
  EXPECT_EQ(rep.trianglesAfter, out.triangles.size());
  EXPECT_LT(out.triangles.size(), mainTriangles);
  EXPECT_GE(rep.roughnessBefore, 0.0);
  EXPECT_GE(rep.roughnessAfter, 0.0);
  EXPECT_NEAR(rep.extentAfter.x(), 60.0, 1.0);  // the sheet keeps its size (rim fixed, quadric decimation keeps the outline)
  EXPECT_EQ(m.triangles, original.triangles) << "the input mesh is never modified";
  EXPECT_EQ(out.normals.size(), out.vertices.size());
}

TEST(ProcessMeshSteps, OnlyTickedStepsRunAndTheLargeGapStaysOpenByDefault) {
  std::mt19937 g(4);
  TriMesh m;
  addSheet(m, 60, 0, 0, 0.0, g, {20, 20, 32, 32});  // a 12 x 12 gap: rim 48 mm (the "eye")
  MeshStepParams p;
  p.gaps = true;  // default 6 mm
  TaskContext ctx;
  TriMesh out;
  MeshStepReport rep;
  ASSERT_TRUE(runMeshSteps(m, p, ctx, out, rep).ok);
  ASSERT_EQ(rep.steps.size(), 1u);
  EXPECT_EQ(rep.steps[0].changed, 0u);
  EXPECT_EQ(out.triangles.size(), m.triangles.size());
  EXPECT_EQ(analyseMesh(out).holes, 2u);  // rim + the gap
  p.gapsMm = 60.0;                        // the user raises it on purpose
  ASSERT_TRUE(runMeshSteps(m, p, ctx, out, rep).ok);
  EXPECT_EQ(rep.steps[0].changed, 1u);
  EXPECT_EQ(analyseMesh(out).holes, 1u);
}

TEST(ProcessMeshSteps, CancelAndEmptyMesh) {
  std::mt19937 g(5);
  TriMesh m;
  addSheet(m, 40, 0, 0, 0.1, g);
  MeshStepParams p;
  p.denoise = true;
  smoothParamsFor("generic", "high", p.smooth);
  TaskContext ctx;
  ctx.requestCancel();
  TriMesh out;
  MeshStepReport rep;
  EXPECT_TRUE(runMeshSteps(m, p, ctx, out, rep).cancelled);
  TaskContext ctx2;
  EXPECT_FALSE(runMeshSteps(TriMesh(), p, ctx2, out, rep).ok);
}

TEST(ProcessNoise, PlantedOutliersAreRemovedUndoableAndHiddenScansAreLeftAlone) {
  std::mt19937 g(9);
  ScanEngine e;
  std::vector<ScanData> scans{noisyPlane(1, 3, 40, 0.5, 300, g, 25), noisyPlane(2, 2, 40, 0.5, 300, g, 25)};
  scans[1].visible = false;
  ASSERT_TRUE(e.loadScans(scans, 3).ok);
  const size_t before1 = countPoints(e, 1), before2 = countPoints(e, 2);
  TaskContext ctx;
  size_t removed = 0, total = 0;
  const TaskOutcome o = e.removeStatisticalNoise({}, 20, 2.0, &removed, &total, ctx);
  ASSERT_TRUE(o.ok) << o.key;
  EXPECT_EQ(total, before1);
  EXPECT_GE(removed, 25u) << "all planted outliers go";
  EXPECT_LT(removed, 25u + before1 / 100) << "at most 1 % of the surface";
  EXPECT_EQ(countPoints(e, 1), before1 - removed);
  EXPECT_EQ(countPoints(e, 2), before2) << "hidden scans are not processed";
  ASSERT_FALSE(e.undoLabels().empty());
  EXPECT_EQ(e.undoLabels().front(), "studio.edit.noise");
  ASSERT_TRUE(e.undoEdit().ok);
  EXPECT_EQ(countPoints(e, 1), before1);
  ASSERT_TRUE(e.redoEdit().ok);
  EXPECT_EQ(countPoints(e, 1), before1 - removed);
}

TEST(ProcessNoise, NothingToRemoveAndCancel) {
  std::mt19937 g(10);
  ScanEngine e;
  ASSERT_TRUE(e.loadScans({noisyPlane(1, 2, 30, 0.5, 300, g, 0)}, 2).ok);
  TaskContext ctx;
  size_t removed = 99, total = 0;
  ASSERT_TRUE(e.removeStatisticalNoise({}, 20, 20.0, &removed, &total, ctx).ok);
  EXPECT_EQ(removed, 0u);
  EXPECT_TRUE(e.undoLabels().empty()) << "no history entry when nothing was removed";
  TaskContext c2;
  c2.requestCancel();
  EXPECT_TRUE(e.removeStatisticalNoise({}, 20, 2.0, &removed, &total, c2).cancelled);
}

TEST(ProcessSettings, DefaultsRoundTripAndValidation) {
  const jm::settings::Settings d;
  EXPECT_TRUE(d.process.noise);
  EXPECT_TRUE(d.process.fusion);
  EXPECT_TRUE(d.process.floating);
  EXPECT_FALSE(d.process.simplify);
  EXPECT_DOUBLE_EQ(d.process.gapsMm, 6.0) << "default keeps real data gaps open (the eye)";
  fox::exp::FloatingParams f;
  fox::app::SimplifyTarget t;
  fox::exp::SmoothParams sp;
  EXPECT_TRUE(parseFloatingPreset(d.process.floatingPreset, f));
  EXPECT_TRUE(parseSimplifyPreset(d.process.simplifyPreset, t));
  EXPECT_TRUE(smoothParamsFor(d.process.denoiseMethod, d.process.denoiseLevel, sp));

  const fs::path dir = fs::path(JM_TEST_TMP_DIR) / "process_settings";
  fs::create_directories(dir);
  const std::string file = (dir / "s.json").string();
  jm::settings::Settings s;
  s.process.noise = false;
  s.process.simplify = true;
  s.process.gapsMm = 12.5;
  s.process.simplifyPreset = "f100000";
  s.process.denoiseMethod = "advanced";
  s.process.denoiseLevel = "high";
  ASSERT_TRUE(jm::settings::save(s, file));
  auto r = jm::settings::load(file);
  EXPECT_FALSE(r.settings.process.noise);
  EXPECT_TRUE(r.settings.process.simplify);
  EXPECT_DOUBLE_EQ(r.settings.process.gapsMm, 12.5);
  EXPECT_EQ(r.settings.process.simplifyPreset, "f100000");
  EXPECT_EQ(r.settings.process.denoiseMethod, "advanced");
  EXPECT_EQ(r.settings.process.denoiseLevel, "high");

  {
    std::ofstream f2(file);
    f2 << R"({"process": {"gapsMm": -4, "noiseNeighbours": 1, "noiseStdRatio": 0, "denoiseMethod": "x", "denoiseLevel": "y"}})";
  }
  r = jm::settings::load(file);
  EXPECT_DOUBLE_EQ(r.settings.process.gapsMm, 6.0);
  EXPECT_EQ(r.settings.process.noiseNeighbours, 20);
  EXPECT_DOUBLE_EQ(r.settings.process.noiseStdRatio, 2.0);
  EXPECT_EQ(r.settings.process.denoiseMethod, "generic");
  EXPECT_EQ(r.settings.process.denoiseLevel, "low");
}

TEST(ProcessI18n, KeysExistInBothLanguages) {
  jm::i18n::Translator en, hu;
  en.load(JM_I18N_DIR, "en");
  hu.load(JM_I18N_DIR, "hu");
  std::vector<std::string> keys = {
      "studio.process.noiseTip", "studio.process.floatingTip", "studio.process.gapsTip", "studio.process.simplifyTip", "studio.process.denoiseTip",
      "studio.process.textureTip", "studio.task.process", "studio.stage.noise", "studio.stage.floating", "studio.stage.gaps", "studio.stage.simplify",
      "studio.stage.denoise", "studio.edit.noise", "studio.info.stepNoise", "studio.info.stepFloating", "studio.info.stepGaps", "studio.info.stepSimplify",
      "studio.info.stepDenoise", "studio.info.processDone", "studio.info.processNoMesh", "studio.error.noStepTicked", "studio.error.emptyMesh",
      "studio.error.processFailed", "export.error.badParam", "export.error.noiseFailed", "export.error.simplifyFailed", "export.error.denoiseFailed"};
  for (const char* v : {"keep1", "keep2", "keep3", "area0.1", "area1", "area5"}) keys.push_back(std::string("studio.process.floating.") + v);
  for (const char* v : {"p75", "p50", "p25", "p10", "f400000", "f200000", "f100000", "f50000"}) keys.push_back(std::string("studio.process.simplify.") + v);
  for (const char* v : {"generic", "advanced", "low", "moderate", "high"}) keys.push_back(std::string("studio.process.denoise.") + v);
  for (const auto& k : keys) {
    EXPECT_NE(en.tr(k), k) << k;
    EXPECT_NE(hu.tr(k), k) << k;
  }
}
