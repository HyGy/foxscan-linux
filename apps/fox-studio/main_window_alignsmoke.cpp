// --align-smoke DIR: headless check of the alignment tool (xvfb, software GL). It drives the real code paths: tool open / close,
// the auto-align task, Ctrl+Z / Ctrl+Y, project save / reopen, and the manual pair picking with synthetic Qt mouse events.
//  (a) synthetic: the opened project's first scan is split into two overlapping scans (frame ranges); the second gets a known
//      random rigid transform; auto and manual alignment must recover it.
//  (b) real (--align-with PROJECT2): the opened project and PROJECT2 (two sessions of one object) are aligned automatically and
//      with pairs picked at matching feature points.
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QMenu>
#include <QMouseEvent>
#include <QPixmap>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>

#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

#include "align_panel.h"
#include "main_window.h"
#include "theme.h"

using fox::app::Phase;
using fox::app::ScanData;
namespace fs = std::filesystem;
using Mat4 = Eigen::Matrix4d;

namespace fox::studio {

namespace {
double rotDeg(const Mat4& m) {
  const double c = std::clamp((m.topLeftCorner<3, 3>().trace() - 1.0) / 2.0, -1.0, 1.0);
  return std::acos(c) * 180.0 / M_PI;
}

// Pose error of `found` against `expected` for the scan: rotation (deg) and the RMS / max displacement (mm) of its points.
struct Residual {
  double rotDeg = 0, rmsMm = 0, maxMm = 0, transMm = 0;
};
Residual residualOf(const ScanData& s, const Mat4& found, const Mat4& expected) {
  Residual r;
  const Mat4 d = expected.inverse() * found;
  r.rotDeg = rotDeg(d);
  r.transMm = d.topRightCorner<3, 1>().norm();
  size_t total = 0;
  for (const auto& f : s.frames) total += f.points.size();
  const size_t stride = std::max<size_t>(1, total / 20000);
  size_t k = 0, n = 0;
  double sq = 0;
  for (const auto& f : s.frames) {
    const Eigen::Matrix3d R = f.pose.topLeftCorner<3, 3>();
    const Eigen::Vector3d t = f.pose.topRightCorner<3, 1>();
    for (const auto& p : f.points) {
      if (k++ % stride) continue;
      const Eigen::Vector3d q = R * p.cast<double>() + t;
      const double e = ((d.topLeftCorner<3, 3>() * q + d.topRightCorner<3, 1>()) - q).norm();
      sq += e * e;
      r.maxMm = std::max(r.maxMm, e);
      ++n;
    }
  }
  r.rmsMm = n ? std::sqrt(sq / double(n)) : 0;
  return r;
}

Mat4 randomRigid(unsigned seed, double maxDeg, double maxMm) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> g(0, 1);
  Eigen::Vector3d axis(g(rng), g(rng), g(rng));
  axis.normalize();
  std::uniform_real_distribution<double> u(0.6, 1.0);
  Mat4 T = Mat4::Identity();
  T.topLeftCorner<3, 3>() = Eigen::AngleAxisd(maxDeg * u(rng) * M_PI / 180.0, axis).toRotationMatrix();
  Eigen::Vector3d t(g(rng), g(rng), g(rng));
  T.topRightCorner<3, 1>() = t.normalized() * maxMm * u(rng);
  return T;
}
}  // namespace

void MainWindow::alignSmokeRun() {
  using namespace std::chrono;
  alignSmokeRunning_ = true;
  int fails = 0;
  auto check = [&](bool c, const std::string& what) {
    std::printf("align-smoke: %s %s\n", c ? "ok  " : "FAIL", what.c_str());
    if (!c) ++fails;
  };
  auto waitUntil = [&](const std::function<bool()>& pred, int ms) {
    const auto t0 = steady_clock::now();
    while (!pred()) {
      QApplication::processEvents(QEventLoop::AllEvents, 20);
      refresh();  // the timer does not fire inside this nested loop
      if (duration_cast<milliseconds>(steady_clock::now() - t0).count() > ms) return false;
    }
    return true;
  };
  auto settle = [&](int ms) { waitUntil([] { return false; }, ms); };
  auto idle = [&] { return !runner_.busy() && !session_.exporting(); };
  const fs::path dir = opt_.alignSmokeDir;
  fs::create_directories(dir);
  const std::string shotBase = opt_.shotPath.empty() ? (dir / "shot").string() : fs::path(opt_.shotPath).replace_extension("").string();
  auto shot = [&](const std::string& name) {
    settle(150);
    const std::string path = shotBase + "_" + name + ".png";
    grab().save(QString::fromStdString(path));
    if (alignDlg_ && alignDlg_->isVisible()) alignDlg_->grab().save(QString::fromStdString(shotBase + "_" + name + "_panel.png"));
    std::printf("align-smoke: shot %s\n", path.c_str());
  };
  auto lastMessage = [&]() -> std::string {
    const auto m = board_.snapshot();
    return m.empty() ? std::string("(none)") : m.back().text;
  };
  auto scanOf = [&](int id) {
    ScanData d;
    engine_.scanData(id, &d);
    return d;
  };
  auto click = [&](QPointF p) {
    QMouseEvent mv(QEvent::MouseMove, p, p, Qt::NoButton, Qt::NoButton, Qt::NoModifier);
    QApplication::sendEvent(viewport_, &mv);
    QMouseEvent pr(QEvent::MouseButtonPress, p, p, Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(viewport_, &pr);
    QMouseEvent re(QEvent::MouseButtonRelease, p, p, Qt::LeftButton, Qt::NoButton, Qt::NoModifier);
    QApplication::sendEvent(viewport_, &re);
    QApplication::processEvents();
  };
  auto toScreen = [&](const Eigen::Vector3d& p) {
    const QMatrix4x4 vp = viewport_->viewProjection();
    const QVector4D c = vp * QVector4D(float(p.x()), float(p.y()), float(p.z()), 1.f);
    return QPointF((c.x() / c.w() * 0.5 + 0.5) * viewport_->width(), (0.5 - c.y() / c.w() * 0.5) * viewport_->height());
  };
  auto runAuto = [&](int ref, std::set<int> targets, const char* label, double* seconds, double* maxLateMs) {
    selectedScans_ = targets;
    LatencyProbe probe(this, 10);
    probe.start();
    const int before = alignDone_;
    const auto t0 = steady_clock::now();
    // choose the reference in the panel
    for (QComboBox* c : alignDlg_->findChildren<QComboBox*>("alignReference")) c->setCurrentIndex(c->findData(ref));
    doAutoAlign();
    const bool done = waitUntil([&] { return alignDone_ > before && idle(); }, 600000);
    probe.stop();
    *seconds = duration<double>(steady_clock::now() - t0).count();
    *maxLateMs = probe.stats().maxMs;
    const auto st = probe.stats();
    std::printf("align-smoke: %s: %.2f s, event-loop lateness max %.0f ms, p99 %.0f ms (%zu ticks)\n", label, *seconds, st.maxMs, st.p99Ms, st.n);
    return done;
  };
  // manual pairs by synthetic clicks: P on the scan to move (world), Q on the reference (world)
  auto clickPair = [&](const Eigen::Vector3d& p, const Eigen::Vector3d& q) {
    click(toScreen(p));
    click(toScreen(q));
  };

  const Mat4 I = Mat4::Identity();
  const bool origTexture = colorMode_ == ColorMode::Texture;
  viewport_->setPerfMeasure(false);
  modeTabs_->setCurrentIndex(2);
  settle(300);
  std::vector<ScanData> original = engine_.snapshotScans();
  if (original.empty() || original[0].frames.size() < 8) {
    std::printf("align-smoke: FAILED: no scan data loaded\n");
    alignSmokeDone_ = true;
    return finishRun(1);
  }
  const std::string mode = origTexture ? "texture" : "scan";
  std::printf("align-smoke: loaded %zu scan(s), first has %zu frames, colour mode %s\n", original.size(), original[0].frames.size(), mode.c_str());

  // ======================================================================= (a) synthetic split with a known transform
  {
    const ScanData& src = original[0];
    const size_t n = src.frames.size();
    ScanData A = src, B = src;
    A.id = 1;
    B.id = 2;
    A.name = B.name = "";
    A.transform = B.transform = I;
    A.frames.assign(src.frames.begin(), src.frames.begin() + long(n * 0.65));
    B.frames.assign(src.frames.begin() + long(n * 0.35), src.frames.end());
    const Mat4 Ttrue = randomRigid(7, 40.0, 60.0);
    B.transform = Ttrue;
    std::printf("align-smoke: (a) scan A frames 0..%zu, scan B frames %zu..%zu, known transform of B: %.1f deg, %.1f mm\n", A.frames.size() - 1,
                size_t(n * 0.35), n - 1, rotDeg(Ttrue), Ttrue.topRightCorner<3, 1>().norm());
    std::vector<ScanData> two;
    two.push_back(std::move(A));
    two.push_back(std::move(B));
    check(engine_.loadScans(std::move(two), 3).ok, "synthetic two-scan session loaded");
    waitUntil([&] { return listing_ && listing_->scans.size() == 2 && pickBase_ && pickBase_->ranges.size() == 2; }, 20000);
    settle(300);
    fitView();

    // tool opens: scan colour mode on, restored on close
    check(!alignMode_, "tool closed at the start");
    actAlign_->trigger();
    settle(300);
    check(alignMode_ && alignDlg_ && alignDlg_->isVisible(), "Align tool opens the panel");
    if (!alignMode_ || !alignDlg_) {
      std::printf("align-smoke: tool did not open; last message: %s (phase %d, action enabled %d)\n", lastMessage().c_str(), int(session_.phase()), int(actAlign_->isEnabled()));
      alignSmokeDone_ = true;
      return finishRun(1);
    }
    check(colorMode_ == ColorMode::Scan, "viewport switched to scan colours while aligning");
    check(alignDlg_->referenceId() >= 0 && alignDlg_->moveId() >= 0 && alignDlg_->referenceId() != alignDlg_->moveId(), "panel offers two different scans");
    shot("a1_before");

    // ---- auto
    double secs = 0, late = 0;
    check(runAuto(1, {2}, "(a) auto align", &secs, &late), "auto align task finished");
    check(alignLastOk_ && alignLast_.alignedCount() == 1, "auto align aligned the scan");
    const Mat4 found = scanOf(2).transform;
    Residual r = residualOf(scanOf(2), found, I);
    std::printf("align-smoke: (a) auto residual: %.3f deg, translation %.3f mm, point RMS %.3f mm (max %.3f); overlap %.0f %%, pair RMS %.2f mm\n", r.rotDeg,
                r.transMm, r.rmsMm, r.maxMm, alignLast_.items.empty() ? 0.0 : alignLast_.items[0].overlap * 100, alignLast_.items.empty() ? 0.0 : alignLast_.items[0].rmse);
    check(r.rmsMm < 2.0 && r.rotDeg < 1.5, "auto align recovers the known transform");
    check(late < 200.0, "event loop stayed responsive during auto align (max lateness < 200 ms)");
    updateEditActions();
    check(engine_.canUndoAlign() && editInfo_ && !editInfo_->undoLabels.empty() && editInfo_->undoLabels.front() == "studio.edit.align", "alignment is on the history stack");
    shot("a2_auto_aligned");

    // ---- undo / redo exactness (Ctrl+Z / Ctrl+Y)
    doUndo();
    waitUntil(idle, 20000);
    check(scanOf(2).transform == Ttrue, "undo restores the transform bit-exactly");
    doRedo();
    waitUntil(idle, 20000);
    check(scanOf(2).transform == found, "redo restores the aligned transform bit-exactly");
    check(editInfo_ != nullptr, "history info present");
    rebuildHistoryMenu();
    check(!historyMenu_->actions().isEmpty() && historyMenu_->actions().back()->text() == tr("studio.edit.align"), "History menu lists \"Align scans\"");

    // ---- save / reopen keeps the transforms
    const std::string proj = (dir / "align_smoke.foxproj").string();
    fs::remove_all(proj);
    const int loadsBefore = projectLoads_;
    check(projectModified(), "project is flagged modified after the alignment");
    saveProjectTo(proj);
    waitUntil([&] { return projectSaves_ >= 1 && idle(); }, 120000);
    openProject(proj);
    waitUntil([&] { return projectLoads_ > loadsBefore && idle(); }, 120000);
    settle(300);
    check(scanOf(2).transform == found && scanOf(1).transform == I, "saved and reopened project keeps the scan transforms exactly");
    fs::remove_all(proj);

    // ---- cancel: responsive and nothing changes
    {
      engine_.setScanTransform(2, Ttrue);
      settle(100);
      selectedScans_ = {2};
      LatencyProbe probe(this, 10);
      probe.start();
      const int before = alignDone_;
      doAutoAlign();
      settle(120);
      const auto tc = steady_clock::now();
      runner_.cancel();
      waitUntil([&] { return alignDone_ > before && idle(); }, 60000);
      probe.stop();
      std::printf("align-smoke: (a) cancel: task ended %.0f ms after Cancel, event-loop lateness max %.0f ms\n", duration<double, std::milli>(steady_clock::now() - tc).count(),
                  probe.stats().maxMs);
      check(scanOf(2).transform == Ttrue, "cancelled align leaves the transform unchanged");
    }

    // ---- manual: four spread points of the overlap picked by synthetic clicks
    auto pickSpread = [&](const Mat4& movePose, int count) {
      // candidates: displayed points of A whose same spot is also displayed on B (within 3 mm), then farthest-point sampling
      std::vector<Eigen::Vector3d> pa, pb;
      for (const auto& rg : pickBase_->ranges) {
        auto& dst = rg.scanId == 1 ? pa : pb;
        for (size_t i = rg.begin; i < rg.end && i < pickBase_->points.size(); ++i) dst.push_back(pickBase_->points[i].cast<double>());
      }
      const Mat4 inv = movePose.inverse();
      std::vector<Eigen::Vector3d> cand;
      std::mt19937 rng(3);
      for (int tries = 0; tries < 3000 && cand.size() < 60; ++tries) {
        const Eigen::Vector3d p = pa[rng() % pa.size()];
        const Eigen::Vector3d onB = movePose.topLeftCorner<3, 3>() * p + movePose.topRightCorner<3, 1>();
        double best = 1e9;
        for (size_t k = 0; k < pb.size(); k += 3) best = std::min(best, (pb[k] - onB).squaredNorm());
        if (best < 9.0) cand.push_back(p);
      }
      std::vector<Eigen::Vector3d> out;
      if (cand.empty()) return out;
      out.push_back(cand[0]);
      while (int(out.size()) < count) {
        size_t bi = 0;
        double bd = -1;
        for (size_t i = 0; i < cand.size(); ++i) {
          double d = 1e18;
          for (const auto& o : out) d = std::min(d, (cand[i] - o).squaredNorm());
          if (d > bd) bd = d, bi = i;
        }
        out.push_back(cand[bi]);
      }
      (void)inv;
      return out;
    };
    engine_.setScanTransform(2, Ttrue);
    settle(400);
    fitView();
    for (QComboBox* c : alignDlg_->findChildren<QComboBox*>("alignReference")) c->setCurrentIndex(c->findData(1));
    for (QComboBox* c : alignDlg_->findChildren<QComboBox*>("alignMove")) c->setCurrentIndex(c->findData(2));
    settle(200);
    check(alignDlg_->referenceId() == 1 && alignDlg_->moveId() == 2, "panel: reference = scan 1, scan to move = scan 2");
    // The pair is (point on the scan to move, same spot on the reference). Scan 2 is the scan to move, scan 1 the reference, so
    // the first click goes on scan 2 (displayed at Ttrue * P) and the second on scan 1 (at P).
    const auto spots = pickSpread(Ttrue, 4);
    check(spots.size() == 4, "found 4 spread overlap spots");
    auto doPairs = [&](size_t count) {
      clearAlignPairs(true);
      for (size_t i = 0; i < count && i < spots.size(); ++i) {
        const Eigen::Vector3d onMove = Ttrue.topLeftCorner<3, 3>() * spots[i] + Ttrue.topRightCorner<3, 1>();
        clickPair(onMove, spots[i]);
      }
    };
    doPairs(4);
    check(alignPairs_.size() == 4, "four pairs picked by clicks");
    shot("a3_pairs");
    // too few pairs: clear error, nothing changes
    {
      doPairs(2);
      const int before = alignDone_;
      doManualAlign();
      waitUntil([&] { return alignDone_ > before && idle(); }, 20000);
      check(!alignLastOk_ && scanOf(2).transform == Ttrue, "2 pairs: refused, transform unchanged");
      std::printf("align-smoke: (a) message for 2 pairs: %s\n", lastMessage().c_str());
    }
    {  // three collinear pairs
      clearAlignPairs(true);
      const Eigen::Vector3d p0 = spots[0], d = (spots[1] - spots[0]).normalized() * 10.0;
      for (int i = 0; i < 3; ++i) alignPairs_.push_back({Ttrue.topLeftCorner<3, 3>() * (p0 + d * i) + Ttrue.topRightCorner<3, 1>(), p0 + d * i});
      syncAlignPanel();
      const int before = alignDone_;
      doManualAlign();
      waitUntil([&] { return alignDone_ > before && idle(); }, 20000);
      check(!alignLastOk_ && scanOf(2).transform == Ttrue, "3 collinear pairs: refused, transform unchanged");
      std::printf("align-smoke: (a) message for collinear pairs: %s\n", lastMessage().c_str());
    }
    for (bool refine : {false, true}) {
      doPairs(4);
      alignDlg_->setRefine(refine);
      const int before = alignDone_;
      doManualAlign();
      waitUntil([&] { return alignDone_ > before && idle(); }, 120000);
      check(alignLastOk_, std::string("manual align ") + (refine ? "with" : "without") + " ICP refinement succeeded");
      Residual m = residualOf(scanOf(2), scanOf(2).transform, I);
      std::printf("align-smoke: (a) manual 4 clicked pairs, refine %d: marker RMS before %.2f mm, after %.2f mm%s; residual vs truth %.3f deg, point RMS %.3f mm (max %.3f)\n",
                  refine, alignManualBefore_, alignManualReport_.pairRms,
                  alignManualReport_.icpUsed ? (" / after ICP " + std::to_string(alignManualReport_.pairRmsAfterIcp)).c_str() : "", m.rotDeg, m.rmsMm, m.maxMm);
      check(m.rmsMm < (refine ? 2.0 : 6.0), refine ? "manual+ICP recovers the transform" : "manual (clicks only) lands close to the truth");
      if (!refine) shot("a4_manual_noicp");
      else shot("a5_manual_icp");
      doUndo();
      waitUntil(idle, 20000);
      check(scanOf(2).transform == Ttrue, "undo of the manual alignment is exact");
    }
    setAlignMode(false);
    settle(200);
    check(!alignMode_ && (colorMode_ == ColorMode::Texture) == origTexture, "closing the tool restores the original colour mode");
  }

  // ======================================================================= (b) the two real scans
  if (!opt_.alignWith.empty() && !opt_.openProject.empty()) {
    std::printf("align-smoke: (b) real scans: %s + %s\n", opt_.openProject.c_str(), opt_.alignWith.c_str());
    int loads = projectLoads_;
    openProject(opt_.openProject);
    waitUntil([&] { return projectLoads_ > loads && idle(); }, 300000);
    importFrom(opt_.alignWith);
    waitUntil([&] { return listing_ && listing_->scans.size() == 2 && idle() && pickBase_ && pickBase_->ranges.size() == 2; }, 300000);
    settle(500);
    check(listing_ && listing_->scans.size() == 2, "both real projects are in the session");
    if (listing_ && listing_->scans.size() == 2) {
      const int idRef = listing_->scans[0].id, idMove = listing_->scans[1].id;
      fitView();
      actAlign_->trigger();
      settle(300);
      shot("b1_before");
      {  // the user cleans the table sheet off the first scan (base plane + keep the cluster standing on it) before aligning
        fox::app::edit::PlaneFit fit;
        fox::app::TaskContext tctx;
        const auto fo = engine_.fitScanPlane(idRef, 1.5, &fit, tctx);
        check(fo.ok, "base plane found on the first real scan");
        if (fo.ok) {
          fox::app::edit::PlaneRemoveParams pp;
          pp.origin = fit.origin;
          pp.normal = fit.normal;
          pp.tolAboveMm = 3.0;
          pp.keepOnlyCluster = true;
          const int tasks = editTasksDone_;
          runEditTask("studio.task.basePlane", [this, idRef, pp](fox::app::TaskContext& ctx) { return engine_.removeBasePlane(idRef, pp, nullptr, ctx); }, true);
          waitUntil([&] { return editTasksDone_ > tasks && idle(); }, 300000);
          settle(500);
          std::printf("align-smoke: (b) first scan cleaned: %zu points shown now\n", shownPoints_);
        }
      }
      shot("b1b_cleaned");
      double secs = 0, late = 0;
      const Mat4 start = scanOf(idMove).transform;
      check(runAuto(idRef, {idMove}, "(b) auto align (real)", &secs, &late), "real auto align task finished");
      const bool autoOk = alignLastOk_ && alignLast_.alignedCount() == 1;
      Mat4 autoT = I;
      if (autoOk) {
        autoT = scanOf(idMove).transform;
        const Residual r = residualOf(scanOf(idMove), autoT, start);
        const auto& it = alignLast_.items[0];
        std::printf("align-smoke: (b) auto: moved scan by %.2f deg / %.1f mm (point RMS %.1f mm); fitness/overlap %.0f %%, inlier RMS %.2f mm, RMS all pairs %.2f mm, voxel %.1f mm\n",
                    r.rotDeg, r.transMm, r.rmsMm, it.overlap * 100, it.rmse, alignLast_.rmsAllEdges, alignLast_.voxel);
      } else {
        std::printf("align-smoke: (b) auto align did not accept the pair: %s\n", alignLast_.items.empty() ? "(error)" : alignLast_.items[0].status.key.c_str());
      }
      check(late < 200.0, "event loop stayed responsive during the real auto align (max lateness < 200 ms)");
      check(autoOk, "real auto align accepted the pair");
      shot("b2_auto");
      doUndo();
      waitUntil(idle, 20000);
      check(scanOf(idMove).transform == start, "real: undo restores the start transform exactly");
      {  // cancel in the middle of the real auto align
        selectedScans_ = {idMove};
        LatencyProbe probe(this, 10);
        probe.start();
        const int before = alignDone_;
        doAutoAlign();
        settle(60);
        const auto tc = steady_clock::now();
        runner_.cancel();
        waitUntil([&] { return alignDone_ > before && idle(); }, 60000);
        probe.stop();
        std::printf("align-smoke: (b) cancel: task ended %.0f ms after Cancel, event-loop lateness max %.0f ms\n", duration<double, std::milli>(steady_clock::now() - tc).count(),
                    probe.stats().maxMs);
        const bool unchanged = scanOf(idMove).transform == start;
        check(unchanged, "real: cancelled align leaves the transform unchanged");
        if (!unchanged) {  // the run had already finished: back to the start pose for the manual part
          doUndo();
          waitUntil(idle, 20000);
        }
      }
      fitView();
      settle(300);
      // ---- manual with feature points found independently of the auto result: the extremes of both displayed clouds along the
      // screen axes (head top, feet, hand tips, nose: the two scans are both front views), picked by synthetic clicks
      auto cloudOf = [&](int id) {
        std::vector<Eigen::Vector3d> v;
        for (const auto& rg : pickBase_->ranges)
          if (rg.scanId == id)
            for (size_t i = rg.begin; i < rg.end && i < pickBase_->points.size(); ++i) v.push_back(pickBase_->points[i].cast<double>());
        return v;
      };
      auto features = [&](const std::vector<Eigen::Vector3d>& c) {
        std::vector<Eigen::Vector3d> out;
        for (int axis : {0, 1}) {
          size_t hi = 0, lo = 0;
          for (size_t i = 0; i < c.size(); ++i) {
            if (c[i][axis] > c[hi][axis]) hi = i;
            if (c[i][axis] < c[lo][axis]) lo = i;
          }
          out.push_back(c[lo]);
          out.push_back(c[hi]);
        }
        return out;
      };
      const auto fr = features(cloudOf(idRef)), fm = features(cloudOf(idMove));
      std::printf("align-smoke: (b) scripted features (min x, max x, min y, max y): ");
      for (size_t i = 0; i < fr.size(); ++i)
        std::printf("[ref (%.0f %.0f %.0f) <-> move (%.0f %.0f %.0f)] ", fr[i].x(), fr[i].y(), fr[i].z(), fm[i].x(), fm[i].y(), fm[i].z());
      std::printf("\n");
      for (QComboBox* c : alignDlg_->findChildren<QComboBox*>("alignReference")) c->setCurrentIndex(c->findData(idRef));
      for (QComboBox* c : alignDlg_->findChildren<QComboBox*>("alignMove")) c->setCurrentIndex(c->findData(idMove));
      settle(200);
      for (bool refine : {false, true}) {
        clearAlignPairs(true);
        for (size_t i = 0; i < fr.size(); ++i) clickPair(fm[i], fr[i]);
        check(alignPairs_.size() == 4, "four feature pairs picked by clicks on the real scans (" + std::to_string(alignPairs_.size()) + ")");
        if (!refine) shot("b3_pairs");
        alignDlg_->setRefine(refine);
        const int before = alignDone_;
        doManualAlign();
        waitUntil([&] { return alignDone_ > before && idle(); }, 300000);
        check(alignLastOk_, std::string("real manual align ") + (refine ? "with" : "without") + " ICP succeeded");
        if (alignLastOk_) {
          const Residual vsAuto = residualOf(scanOf(idMove), scanOf(idMove).transform, autoT);
          std::printf("align-smoke: (b) manual refine %d: marker RMS before %.2f mm, after %.2f mm%s; manual vs auto: %.2f deg, point RMS %.2f mm (max %.2f)\n", refine,
                      alignManualBefore_, alignManualReport_.pairRms,
                      alignManualReport_.icpUsed ? (" / after ICP " + std::to_string(alignManualReport_.pairRmsAfterIcp)).c_str() : "", vsAuto.rotDeg, vsAuto.rmsMm, vsAuto.maxMm);
          shot(refine ? "b5_manual_icp" : "b4_manual_noicp");
          if (!refine) {
            doUndo();
            waitUntil(idle, 20000);
            check(scanOf(idMove).transform == start, "real: undo of the manual alignment is exact");
          }
        }
      }
      setAlignMode(false);
      settle(200);
    }
  } else if (!opt_.alignWith.empty()) {
    check(false, "--align-with needs --open");
  }

  std::printf("align-smoke: %s (%d failed checks)\n", fails ? "FAILED" : "OK", fails);
  alignSmokeDone_ = true;
  finishRun(fails ? 1 : 0);
}

}  // namespace fox::studio
