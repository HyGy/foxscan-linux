// Editing of the scan data (task 18, phase A2): polygon selection, projection, removal diffs, undo / redo with a byte
// budget, base-plane removal, scan-level undo and the project round trip after edit + undo. No GUI.
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <random>

#include "app/edit_ops.h"
#include "app/engine.h"
#include "project/project.h"
#include "settings/i18n.h"

using namespace fox::app;
using namespace fox::app::edit;
namespace fs = std::filesystem;

namespace {

FrameKey K(int scan, int frame) { return FrameKey{scan, frame}; }

Eigen::Matrix4d perspective(double fovYDeg, double aspect, double n, double f) {
  const double t = 1.0 / std::tan(fovYDeg * M_PI / 360.0);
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
  m.block<3, 1>(0, 3) = -(m.block<3, 3>(0, 0) * eye);
  return m;
}

// Camera at z = 0 looking along +z (as the scanner), y down like the scanner frame.
ScreenView scannerView(int w = 800, int h = 600) {
  ScreenView v;
  v.width = w;
  v.height = h;
  v.viewProj = perspective(40, double(w) / h, 5, 3000) * lookAt({0, 0, 0}, {0, 0, 300}, {0, -1, 0});
  return v;
}

ScanData gridScan(int id, double z, int frames, int side = 40, double pitch = 1.0, double x0 = -20, double y0 = -20) {
  ScanData s;
  s.id = id;
  for (int f = 0; f < frames; ++f) {
    ScanFrame fr;
    fr.pairId = f;
    fr.keyframe = f % 5 == 0;
    for (int i = 0; i < side; ++i)
      for (int j = 0; j < side; ++j) {
        fr.points.push_back({float(x0 + i * pitch), float(y0 + j * pitch), float(z + 0.001 * f)});
        fr.normals.push_back({0, 0, -1});
        fr.colors.push_back(cv::Vec3b(uchar(i), uchar(j), uchar(f)));
      }
    s.frames.push_back(std::move(fr));
  }
  return s;
}

bool sameScans(const std::vector<ScanData>& a, const std::vector<ScanData>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].id != b[i].id || a[i].frames.size() != b[i].frames.size() || a[i].visible != b[i].visible) return false;
    for (size_t k = 0; k < a[i].frames.size(); ++k) {
      const auto &f = a[i].frames[k], &g = b[i].frames[k];
      if (f.points != g.points || f.normals != g.normals || f.colors != g.colors || f.pose != g.pose) return false;
    }
  }
  return true;
}

size_t totalPoints(const ScanEngine& e) {
  size_t n = 0;
  for (const auto& s : e.snapshotScans())
    for (const auto& f : s.frames) n += f.points.size();
  return n;
}

}  // namespace

TEST(EditGeometry, PointInPolygonEvenOddConcaveAndBox) {
  // an L shape
  const std::vector<Eigen::Vector2d> l = {{0, 0}, {10, 0}, {10, 4}, {4, 4}, {4, 10}, {0, 10}};
  EXPECT_TRUE(pointInPolygon(l, 2, 2));
  EXPECT_TRUE(pointInPolygon(l, 8, 2));
  EXPECT_TRUE(pointInPolygon(l, 2, 8));
  EXPECT_FALSE(pointInPolygon(l, 8, 8));   // the notch
  EXPECT_FALSE(pointInPolygon(l, -1, 5));
  EXPECT_FALSE(pointInPolygon(l, 11, 2));
  Polygon p;
  p.v = l;
  p.finish();
  EXPECT_TRUE(p.contains(2, 2));
  EXPECT_FALSE(p.contains(8, 8));
  EXPECT_FALSE(p.contains(20, 20));  // outside the box
  Polygon bowtie;  // self-intersecting: even-odd leaves the two triangles' overlap region by parity
  bowtie.v = {{0, 0}, {10, 10}, {10, 0}, {0, 10}};
  bowtie.finish();
  EXPECT_TRUE(bowtie.contains(1, 5));    // the left and the right triangle are inside
  EXPECT_TRUE(bowtie.contains(9, 5));
  EXPECT_FALSE(bowtie.contains(5, 1));   // the top and bottom triangles are outside
  EXPECT_FALSE(bowtie.contains(5, 9));
  EXPECT_FALSE(Polygon{}.valid());
  const Polygon r = Polygon::rectangle(10, 20, 30, 40);
  EXPECT_TRUE(r.contains(20, 30));
  EXPECT_FALSE(r.contains(31, 30));
}

TEST(EditGeometry, ProjectionMatchesTheViewAndRejectsBehindAndOutsideDepth) {
  const ScreenView v = scannerView();
  double sx, sy, d;
  ASSERT_TRUE(v.project({0, 0, 300}, sx, sy, d));
  EXPECT_NEAR(sx, 400, 1e-6);
  EXPECT_NEAR(sy, 300, 1e-6);
  EXPECT_NEAR(d, 300, 1e-6);
  ASSERT_TRUE(v.project({0, -20, 300}, sx, sy, d));  // the scanner frame has y down, the view up = -y: negative y is up on screen
  EXPECT_LT(sy, 300);
  ASSERT_TRUE(v.project({20, 0, 300}, sx, sy, d));
  EXPECT_GT(sx, 400);
  EXPECT_FALSE(v.project({0, 0, -50}, sx, sy, d));    // behind the camera
  EXPECT_FALSE(v.project({0, 0, 4000}, sx, sy, d));   // beyond the far plane
  EXPECT_FALSE(v.project({0, 0, 2}, sx, sy, d));      // before the near plane
}

TEST(EditSelection, PolygonSelectsThroughAndFrontOnlyAndHonoursTheFrameTransform) {
  ScanData near_ = gridScan(1, 300, 1), far_ = gridScan(2, 330, 1);
  std::vector<FrameView> views(2);
  views[0] = {{1, 0}, &near_.frames[0].points, Eigen::Matrix4d::Identity()};
  views[1] = {{2, 0}, &far_.frames[0].points, Eigen::Matrix4d::Identity()};
  SelectParams p;
  p.view = scannerView();
  // A rectangle round the centre: project the corners of a 10x10 mm square at z = 300
  double ax, ay, bx, by, d;
  ASSERT_TRUE(p.view.project({-5, -5, 300}, ax, ay, d));
  ASSERT_TRUE(p.view.project({5, 5, 300}, bx, by, d));
  p.polygon = Polygon::rectangle(std::min(ax, bx), std::min(ay, by), std::max(ax, bx), std::max(ay, by));
  SelectStats st;
  Selection through = selectInPolygon(views, p, &st);
  EXPECT_EQ(through.frames.size(), 2u);                    // both layers lie behind the outline
  const size_t nearCount = through.frames[K(1, 0)].size();  // ~10x10 grid points
  EXPECT_NEAR(double(nearCount), 100.0, 22.0);
  EXPECT_GT(through.frames[K(2, 0)].size(), 60u);           // the far layer (perspective: slightly smaller area)
  EXPECT_EQ(st.selected, through.count());
  EXPECT_EQ(st.tested, 2u * 1600u);
  for (size_t k = 1; k < through.frames[K(1, 0)].size(); ++k) EXPECT_LT(through.frames[K(1, 0)][k - 1], through.frames[K(1, 0)][k]);

  p.frontOnly = true;
  const Selection front = selectInPolygon(views, p);
  EXPECT_EQ(front.frames.count(K(2, 0)), 0u);               // the far layer is hidden behind the near one
  EXPECT_EQ(front.frames.at(K(1, 0)), through.frames.at(K(1, 0)));
  p.frontTolMm = 40;                                       // a tolerance deeper than the gap lets the far layer through
  EXPECT_EQ(selectInPolygon(views, p).frames.count(K(2, 0)), 1u);

  // The frame matrix moves the points: shifted 100 mm in x they are no longer inside the outline.
  p.frontOnly = false;
  Eigen::Matrix4d shift = Eigen::Matrix4d::Identity();
  shift(0, 3) = 100;
  views[0].toWorld = shift;
  const Selection moved = selectInPolygon(views, p);
  EXPECT_EQ(moved.frames.count(K(1, 0)), 0u);
}

TEST(EditSelection, AddAndSubtract) {
  Selection a, b;
  a.frames[K(1, 0)] = {1, 3, 5, 7};
  b.frames[K(1, 0)] = {3, 4, 5};
  b.frames[K(2, 1)] = {9};
  Selection u = a;
  selectionAdd(u, b);
  EXPECT_EQ((u.frames[K(1, 0)]), (std::vector<uint32_t>{1, 3, 4, 5, 7}));
  EXPECT_EQ(u.count(), 6u);
  Selection s = u;
  selectionSubtract(s, b);
  EXPECT_EQ((s.frames[K(1, 0)]), (std::vector<uint32_t>{1, 7}));
  EXPECT_EQ(s.frames.count(K(2, 1)), 0u);  // emptied frames disappear
  selectionSubtract(s, s);
  EXPECT_TRUE(s.empty());
}

TEST(EditDiff, RemoveAndRestoreRoundTripAndOddArrays) {
  std::vector<Eigen::Vector3f> pts, nrm;
  std::vector<cv::Vec3b> col;
  for (int i = 0; i < 20; ++i) {
    pts.push_back({float(i), 0, 0});
    nrm.push_back({0, float(i), 0});
    col.push_back(cv::Vec3b(uchar(i), 0, 0));
  }
  const auto p0 = pts;
  const auto n0 = nrm;
  const auto c0 = col;
  FrameRef ref{&pts, &nrm, &col};
  const FrameDiff d = removeIndices(ref, {3, 4}, {0, 5, 6, 19, 25 /*out of range*/});
  EXPECT_EQ(d.index, (std::vector<uint32_t>{0, 5, 6, 19}));
  EXPECT_EQ(pts.size(), 16u);
  EXPECT_EQ(nrm.size(), 16u);
  EXPECT_EQ(col.size(), 16u);
  EXPECT_FLOAT_EQ(pts[0].x(), 1);   // order of the rest is kept
  EXPECT_FLOAT_EQ(pts.back().x(), 18);
  EXPECT_LT(d.bytes(), 4u * 30 + 200);  // only the removed points are stored
  restoreIndices(ref, d);
  EXPECT_EQ(pts, p0);
  EXPECT_EQ(nrm, n0);
  EXPECT_EQ(col, c0);
  // normals of another size are not touched
  std::vector<Eigen::Vector3f> odd(3);
  FrameRef ref2{&pts, &odd, nullptr};
  removeIndices(ref2, {0, 0}, {1});
  EXPECT_EQ(odd.size(), 3u);
  EXPECT_EQ(pts.size(), 19u);
  EXPECT_EQ((indicesFromKeepMask({1, 0, 0, 1, 0})), (std::vector<uint32_t>{1, 2, 4}));
  EXPECT_EQ((indicesFromMask({1, 0, 0, 1, 0})), (std::vector<uint32_t>{0, 3}));
}

TEST(EditHistory, ByteBudgetDropsOldestKeepsNewestAndPushClearsRedo) {
  auto entry = [](int n) {
    EditEntry e;
    e.labelKey = "e" + std::to_string(n);
    FrameDiff d;
    d.index.assign(1000, 0);
    d.points.assign(1000, Eigen::Vector3f::Zero());
    e.diffs.push_back(std::move(d));
    return e;
  };
  const size_t one = entry(0).bytes();
  EditHistory h(one * 3 + one / 2);
  for (int i = 0; i < 5; ++i) h.push(entry(i));
  EXPECT_EQ(h.undoCount(), 3u);
  EXPECT_EQ(h.dropped(), 2u);
  EXPECT_EQ(h.undoLabels().front(), "e4");
  EXPECT_LE(h.bytes(), h.budget());
  h.moveUndoToRedo();
  EXPECT_TRUE(h.canRedo());
  EXPECT_EQ(h.redoLabels().front(), "e4");
  h.push(entry(9));  // a new edit forgets the redo stack
  EXPECT_FALSE(h.canRedo());
  h.setBudget(1);  // the newest edit always survives
  EXPECT_EQ(h.undoCount(), 1u);
  EXPECT_EQ(h.undoLabels().front(), "e9");
}

TEST(EngineEdit, DeleteSelectionUndoRedoKeepsTheDisplayAndTheProjectConsistent) {
  ScanEngine e;
  std::vector<ScanData> scans;
  scans.push_back(gridScan(1, 300, 6));
  scans.push_back(gridScan(2, 300, 3));
  scans[1].transform(0, 3) = 60;  // a second scan beside the first
  scans[1].visible = true;
  ASSERT_TRUE(e.loadScans(scans, 3).ok);
  const size_t before = totalPoints(e);
  EXPECT_EQ(before, (6u + 3u) * 1600u);
  const auto baseBefore = e.model().get()->base->points.size();
  EXPECT_GT(baseBefore, 0u);

  SelectParams p;
  p.view = scannerView();
  double ax, ay, bx, by, d;
  p.view.project({-6, -6, 300}, ax, ay, d);
  p.view.project({6, 6, 300}, bx, by, d);
  p.polygon = Polygon::rectangle(std::min(ax, bx), std::min(ay, by), std::max(ax, bx), std::max(ay, by));
  SelectStats st;
  Selection sel = e.selectRegion(p, &st);
  ASSERT_FALSE(sel.empty());
  EXPECT_EQ(sel.frames.count(K(2, 0)), 0u);  // the second scan lies 60 mm to the side
  EXPECT_EQ(sel.frames.size(), 6u);         // all frames of scan 1
  const size_t n = sel.count();
  EXPECT_GT(n, 6u * 100u);

  // hidden scans are not selected
  ASSERT_TRUE(e.setScanVisible(1, false).ok);
  EXPECT_TRUE(e.selectRegion(p).empty());
  ASSERT_TRUE(e.setScanVisible(1, true).ok);

  // the highlight points are in the session frame and thinned to the budget
  const auto hp = e.selectionPoints(sel, 100);
  EXPECT_LE(hp.size(), 100u + sel.frames.size());
  EXPECT_GT(hp.size(), 50u);

  const std::vector<ScanData> original = e.snapshotScans();
  size_t removed = 0;
  const TaskOutcome o = e.deleteSelection(sel, &removed);
  ASSERT_TRUE(o.ok) << o.key;
  EXPECT_EQ(removed, n);
  EXPECT_EQ(totalPoints(e), before - n);
  EXPECT_EQ(o.args.at(0), std::to_string(n));
  EXPECT_TRUE(e.canUndoEdit());
  EXPECT_FALSE(e.canRedoEdit());
  EXPECT_LT(e.model().get()->base->points.size(), baseBefore);  // the display model was rebuilt
  EXPECT_EQ(e.listing().get()->scans[0].frameList[0].points, 1600 - int(sel.frames.at(K(1, 0)).size()));
  EXPECT_FALSE(e.deleteSelection(sel).ok);  // stale: the data changed
  EXPECT_EQ(e.deleteSelection(sel).key, "studio.error.staleSelection");

  // a project round trip of the edited data, then undo restores bit-exactly and the round trip of that matches too
  const fs::path dir = fs::path(JM_TEST_TMP_DIR) / "edit-project" / "p.foxproj";
  fs::remove_all(dir.parent_path());
  fox::project::Project pr;
  pr.scans = e.snapshotScans(&pr.nextScanId);
  ASSERT_TRUE(fox::project::save(dir.string(), pr));
  fox::project::Project back;
  ASSERT_TRUE(fox::project::load(dir.string(), back));
  EXPECT_TRUE(sameScans(back.scans, pr.scans));

  ASSERT_TRUE(e.undoEdit().ok);
  EXPECT_EQ(totalPoints(e), before);
  EXPECT_TRUE(sameScans(e.snapshotScans(), original));  // exact, including order of the points, normals and colours
  EXPECT_EQ(e.model().get()->base->points.size(), baseBefore);
  EXPECT_TRUE(e.canRedoEdit());
  EXPECT_FALSE(e.canUndoEdit());
  fs::remove_all(dir.parent_path());
  fox::project::Project pr2;
  pr2.scans = e.snapshotScans(&pr2.nextScanId);
  ASSERT_TRUE(fox::project::save(dir.string(), pr2));
  fox::project::Project back2;
  ASSERT_TRUE(fox::project::load(dir.string(), back2));
  EXPECT_TRUE(sameScans(back2.scans, original));

  ASSERT_TRUE(e.redoEdit().ok);
  EXPECT_EQ(totalPoints(e), before - n);
  EXPECT_EQ(e.undoEdit().ok, true);
  EXPECT_FALSE(e.undoEdit().ok);  // nothing left
  EXPECT_EQ(e.undoEdit().errorKey, "studio.error.nothingToUndo");
  EXPECT_EQ(e.undoLabels().size(), 0u);
  EXPECT_EQ(e.redoLabels().front(), "studio.edit.deleteSelection");
}

TEST(EngineEdit, EditsAreRefusedWhileScanningAndFrameMovesClearTheHistory) {
  ScanEngine e;
  ASSERT_TRUE(e.loadScans({gridScan(1, 300, 4)}, 2).ok);
  SelectParams p;
  p.view = scannerView();
  p.polygon = Polygon::rectangle(0, 0, 800, 600);
  Selection sel = e.selectRegion(p);
  ASSERT_EQ(sel.count(), 4u * 1600u);
  e.setPhase(EnginePhase::Scanning);
  EXPECT_EQ(e.deleteSelection(sel).key, "app.error.notNow");
  EXPECT_FALSE(e.undoEdit().ok);
  e.setPhase(EnginePhase::Preview);
  ASSERT_TRUE(e.deleteSelection(sel).ok);
  EXPECT_EQ(e.status().totalFrames, 4);  // frames stay (empty), scans are not removed by a point edit
  ASSERT_TRUE(e.canUndoEdit());
  ASSERT_TRUE(e.undoEdit().ok);
  ASSERT_TRUE(e.redoEdit().ok);
  // moving frames changes the indices: the history is dropped
  ASSERT_TRUE(e.moveFrames(1, {0, 1}, true).ok);
  EXPECT_FALSE(e.canUndoEdit());
  EXPECT_FALSE(e.canRedoEdit());
}

TEST(EngineEdit, DeleteScanIsUndoableAndKeepsPositionAndId) {
  ScanEngine e;
  ASSERT_TRUE(e.loadScans({gridScan(1, 300, 2), gridScan(2, 310, 2), gridScan(3, 320, 2)}, 4).ok);
  e.setScanName(2, "middle");
  const auto orig = e.snapshotScans();
  ASSERT_TRUE(e.deleteScan(2).ok);
  EXPECT_EQ(e.snapshotScans().size(), 2u);
  EXPECT_EQ(e.status().totalFrames, 4);
  EXPECT_TRUE(e.canUndoEdit());
  ASSERT_TRUE(e.undoEdit().ok);
  const auto back = e.snapshotScans();
  ASSERT_EQ(back.size(), 3u);
  EXPECT_EQ(back[1].id, 2);
  EXPECT_EQ(back[1].name, "middle");
  EXPECT_TRUE(sameScans(back, orig));
  ASSERT_TRUE(e.redoEdit().ok);
  EXPECT_EQ(e.snapshotScans().size(), 2u);
  ASSERT_TRUE(e.undoEdit().ok);
  EXPECT_EQ(e.snapshotScans().size(), 3u);
}

TEST(EngineEdit, UndoBudgetDropsOldEditsButKeepsTheNewest) {
  ScanEngine e;
  ASSERT_TRUE(e.loadScans({gridScan(1, 300, 1, 100)}, 2).ok);  // 10 000 points
  SelectParams p;
  p.view = scannerView(800, 600);
  p.polygon = Polygon::rectangle(0, 0, 800, 600);
  e.setUndoBudget(60 * 1000);  // one removal of ~3000 points is ~100 kB: the budget fits one entry only
  size_t made = 0;
  for (int i = 0; i < 4; ++i) {
    edit::Selection s;
    s.epoch = e.editEpoch();
    std::vector<uint32_t> idx;
    for (uint32_t k = 0; k < 3000; ++k) idx.push_back(uint32_t(k));
    s.frames[K(1, 0)] = idx;
    if (e.deleteSelection(s).ok) ++made;
  }
  EXPECT_EQ(made, 4u);  // every removal works (the fourth takes the remaining 1000 points) ...
  EXPECT_EQ(e.undoLabels().size(), 1u);  // ... but only the newest entry fits the budget
  EXPECT_EQ(e.undoDropped(), 3u);
  ASSERT_TRUE(e.undoEdit().ok);
  EXPECT_FALSE(e.canUndoEdit());
}

TEST(EngineEdit, CopyAndImportScansGetNewIds) {
  ScanEngine e;
  ASSERT_TRUE(e.loadScans({gridScan(1, 300, 2), gridScan(5, 310, 2)}, 6).ok);
  const auto c = e.copyScan(1);
  ASSERT_TRUE(c.ok);
  EXPECT_EQ(c.scanId, 6);
  EXPECT_EQ(e.snapshotScans().size(), 3u);
  EXPECT_EQ(e.snapshotScans()[2].frames[1].points, e.snapshotScans()[0].frames[1].points);
  EXPECT_FALSE(e.copyScan(99).ok);
  const auto im = e.importScans({gridScan(1, 320, 1), gridScan(2, 330, 1)});
  ASSERT_TRUE(im.ok);
  EXPECT_EQ(im.scanId, 7);
  const auto all = e.snapshotScans();
  ASSERT_EQ(all.size(), 5u);
  EXPECT_EQ(all[3].id, 7);
  EXPECT_EQ(all[4].id, 8);
  EXPECT_FALSE(e.importScans({}).ok);
  // only the listed scans are merged for an export
  EXPECT_EQ(e.mergedCloud(0, {1}).points.size(), 2u * 1600u);
  EXPECT_EQ(e.mergedCloud(0, {1, 7}).points.size(), 3u * 1600u);
  ASSERT_TRUE(e.setScanVisible(5, false).ok);
  EXPECT_EQ(e.mergedCloud(0, {5}).points.size(), 2u * 1600u);  // a selected hidden scan is still exported
}

// A sheet (plane z = 400 + tilt, noise 0.6 mm) with an object standing on it and a stray blob floating above.
namespace {
ScanData sheetScan(int id, int frames, std::mt19937& rng, size_t* sheetPoints, size_t* objectPoints, size_t* strayPoints) {
  std::normal_distribution<float> noise(0.f, 0.6f);
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  ScanData s;
  s.id = id;
  *sheetPoints = *objectPoints = *strayPoints = 0;
  for (int f = 0; f < frames; ++f) {
    ScanFrame fr;
    fr.pairId = f;
    auto add = [&](float x, float y, float z, size_t* counter) {
      fr.points.push_back({x, y, z});
      fr.normals.push_back({0, 0, -1});
      fr.colors.push_back(cv::Vec3b(100, 100, 100));
      ++*counter;
    };
    for (int i = 0; i < 2500; ++i) {  // the sheet: z = 400 + 0.1 x
      const float x = uni(rng) * 90, y = uni(rng) * 70;
      add(x, y, 400.f + 0.1f * x + noise(rng), sheetPoints);
    }
    for (int i = 0; i < 700; ++i) {  // object: a dome of radius 25 standing on the sheet (towards the camera = smaller z)
      const float x = uni(rng) * 25, y = uni(rng) * 25;
      const float r2 = (x * x + y * y) / (25.f * 25.f);
      if (r2 >= 1) continue;
      add(x, y, 400.f + 0.1f * x - 30.f * std::sqrt(1 - r2) - 4.f, objectPoints);
    }
    for (int i = 0; i < 80; ++i)  // a stray blob far from the object, 40 mm above the sheet
      add(70 + uni(rng) * 3, -55 + uni(rng) * 3, 400.f + 0.1f * 70 - 40.f + uni(rng) * 3, strayPoints);
    s.frames.push_back(std::move(fr));
  }
  return s;
}
}  // namespace

TEST(EnginePlane, FitFindsTheSheetOrientsTowardsTheObjectAndRemovalIsUndoable) {
  std::mt19937 rng(5);
  size_t sheet = 0, object = 0, stray = 0;
  ScanEngine e;
  ASSERT_TRUE(e.loadScans({sheetScan(1, 6, rng, &sheet, &object, &stray)}, 2).ok);
  TaskContext ctx;
  PlaneFit fit;
  ASSERT_TRUE(e.fitScanPlane(1, 1.5, &fit, ctx).ok);
  ASSERT_TRUE(fit.ok);
  const Eigen::Vector3d trueN = Eigen::Vector3d(0.1, 0, -1).normalized();  // towards the camera (smaller z) = towards the object
  EXPECT_GT(fit.normal.dot(trueN), 0.999);
  EXPECT_NEAR(fit.rmsMm, 0.6, 0.25);
  EXPECT_GT(fit.inliers, int(0.5 * fit.total));
  EXPECT_GT(fit.aboveFraction, 0.9);
  const size_t before = totalPoints(e);

  PlaneRemoveParams rp;
  rp.origin = fit.origin;
  rp.normal = fit.normal;
  rp.tolAboveMm = 3.0;
  size_t removed = 0;
  ASSERT_TRUE(e.removeBasePlane(1, rp, &removed, ctx).ok);
  const size_t after = totalPoints(e);
  EXPECT_EQ(before - after, removed);
  EXPECT_GE(removed, size_t(0.97 * double(sheet)));            // the sheet (3 mm slab = 5 sigma) is gone
  EXPECT_LE(removed, size_t(1.02 * double(sheet)) + 20);
  EXPECT_GE(after, size_t(0.97 * double(object + stray)) - 100);  // the object and the stray blob stay

  ASSERT_TRUE(e.undoEdit().ok);
  EXPECT_EQ(totalPoints(e), before);
  // the cluster option removes the stray blob too
  rp.keepOnlyCluster = true;
  ASSERT_TRUE(e.removeBasePlane(1, rp, &removed, ctx).ok);
  const size_t kept = totalPoints(e);
  EXPECT_LE(kept, size_t(1.03 * double(object)));
  EXPECT_GE(kept, size_t(0.9 * double(object)));
  ASSERT_TRUE(e.undoEdit().ok);
  EXPECT_EQ(totalPoints(e), before);

  // a cancelled task changes nothing
  TaskContext cancelled;
  cancelled.requestCancel();
  EXPECT_TRUE(e.removeBasePlane(1, rp, &removed, cancelled).cancelled);
  EXPECT_EQ(totalPoints(e), before);
  EXPECT_EQ(e.removeBasePlane(42, rp, &removed, ctx).key, "app.error.noScan");
  PlaneFit none;
  ScanEngine empty;
  EXPECT_FALSE(empty.fitScanPlane(1, 1.5, &none, ctx).ok);
}

TEST(EnginePlane, SlabRuleHonoursTolerancesAndNoPlaneInATinyScan) {
  PlaneRemoveParams p;
  p.origin = {0, 0, 0};
  p.normal = {0, 0, 1};
  p.tolAboveMm = 3;
  p.tolBelowMm = -10;
  const std::vector<Eigen::Vector3f> pts = {{0, 0, 5}, {0, 0, 2}, {0, 0, 0}, {0, 0, -9}, {0, 0, -11}};
  EXPECT_EQ(planeKeepMask(p, pts), (std::vector<uint8_t>{1, 0, 0, 0, 1}));
  EXPECT_FALSE(fitDominantPlane({{0, 0, 0}, {1, 0, 0}}).ok);
}

TEST(EngineEdit, SelectionPerformanceOnAMaciSizedScan) {
  // 365 frames x 7.6k points = 2.77 M points, as the real hand scan project
  ScanEngine e;
  std::vector<ScanData> v;
  v.push_back(gridScan(1, 300, 365, 87, 0.8, -35, -35));
  ASSERT_TRUE(e.loadScans(std::move(v), 2).ok);
  SelectParams p;
  p.view = scannerView(1200, 800);
  std::mt19937 rng(1);
  // a wobbly 200-vertex lasso round the middle
  for (int i = 0; i < 200; ++i) {
    const double a = 2 * M_PI * i / 200, r = 75 + 15 * std::sin(7 * a) + (rng() % 6);
    p.polygon.v.push_back({600 + r * std::cos(a), 400 + r * std::sin(a)});
  }
  p.polygon.finish();
  SelectStats st;
  const auto t0 = std::chrono::steady_clock::now();
  Selection sel = e.selectRegion(p, &st);
  const double selMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  EXPECT_EQ(st.tested, size_t(365) * 87 * 87);
  EXPECT_GT(sel.count(), 100000u);
  std::printf("[perf] lasso 200 vertices over %zu points: %.1f ms (select %zu)\n", st.tested, selMs, sel.count());
  p.frontOnly = true;
  const auto t1 = std::chrono::steady_clock::now();
  const Selection front = e.selectRegion(p, &st);
  const double frontMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
  std::printf("[perf] same, visible surface only: %.1f ms (select %zu)\n", frontMs, front.count());
  const size_t before = totalPoints(e);
  const auto t2 = std::chrono::steady_clock::now();
  size_t removed = 0;
  ASSERT_TRUE(e.deleteSelection(sel, &removed).ok);
  const double delMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();
  const auto t3 = std::chrono::steady_clock::now();
  ASSERT_TRUE(e.undoEdit().ok);
  const double undoMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t3).count();
  std::printf("[perf] delete %zu points incl. display rebuild: %.1f ms, undo: %.1f ms, history %.1f MB\n", removed, delMs, undoMs, e.undoBytes() / 1e6);
  EXPECT_EQ(totalPoints(e), before);
  EXPECT_LT(selMs, 5000.0);
}

TEST(I18n, StudioEditKeysExistInBothLanguages) {
  jm::i18n::Translator en, hu;
  en.load(JM_I18N_DIR, "en");
  hu.load(JM_I18N_DIR, "hu");
  for (const char* k : {"studio.edit.deleteSelection", "studio.edit.deleteScan", "studio.edit.deleteExcess", "studio.edit.basePlane",
                        "studio.error.staleSelection", "studio.error.noSelection", "studio.error.nothingToUndo", "studio.error.nothingToRedo",
                        "studio.error.undoFailed", "studio.info.deleted", "studio.info.planeRemoved", "studio.plane.too_few_points",
                        "studio.plane.no_plane", "studio.plane.too_few_inliers", "studio.plane.line_degenerate", "studio.stage.fitPlane",
                        "studio.stage.planeMask", "studio.stage.planeCluster"}) {
    EXPECT_NE(en.tr(k), k) << k;
    EXPECT_NE(hu.tr(k), k) << k;
  }
}
