// --table-smoke DIR (with --replay and a settings file that has scan.scanMode "table" and turntable.enabled): headless check of the
// Table Scan flow through the real code paths (xvfb, software GL). Initial -> cancel -> Initial -> Initialing -> ready (learned
// plane drawn) -> Scan refused before the init -> Scan -> Stop -> one-click table removal -> Undo, with screenshots below DIR and the
// event-loop latency of the whole run. A static recording stands in for the empty table and for the object scan (no real turntable
// recording exists), so the numbers say that the flow works, not that the plane is right on a real turntable.
#include <QApplication>
#include <QPixmap>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <functional>

#include "latency_probe.h"
#include "main_window.h"
#include "overlays.h"

namespace fs = std::filesystem;

namespace fox::studio {

using fox::app::Phase;
using fox::app::TableStep;
using fox::app::TurntableState;

namespace {
size_t totalPoints(const std::vector<fox::app::ScanData>& scans) {
  size_t n = 0;
  for (const auto& s : scans)
    for (const auto& f : s.frames) n += f.points.size();
  return n;
}
}  // namespace

void MainWindow::tableSmokeStep() {
  using namespace std::chrono;
  if (tableSmokeStage_ != 0) return;  // the run below is synchronous (it pumps the event loop itself)
  tableSmokeStage_ = 1;
  int fails = 0;
  auto check = [&](bool c, const std::string& what) {
    std::printf("table-smoke: %s %s\n", c ? "ok  " : "FAIL", what.c_str());
    if (!c) ++fails;
  };
  auto waitUntil = [&](const std::function<bool()>& pred, int ms) {
    const auto t0 = steady_clock::now();
    while (!pred()) {
      QApplication::processEvents(QEventLoop::AllEvents, 20);
      refresh();  // tick() is the caller: its own timer cannot fire again inside this nested loop
      if (duration_cast<milliseconds>(steady_clock::now() - t0).count() > ms) return false;
    }
    return true;
  };
  auto settle = [&](int ms) { waitUntil([] { return false; }, ms); };
  auto status = [&] { return engine_.status(); };
  auto flow = [&] { return tableFlowNow().step; };
  const fs::path dir = opt_.tableSmokeDir;
  fs::create_directories(dir);
  auto shot = [&](const std::string& name) {
    settle(300);
    const std::string path = (dir / (name + ".png")).string();
    grab().save(QString::fromStdString(path));
    std::printf("table-smoke: shot %s\n", path.c_str());
  };
  auto finish = [&](int rc) {
    std::printf("table-smoke: %s (%d failed checks)\n", rc == 0 ? "PASSED" : "FAILED", fails);
    finishRun(rc);
  };

  LatencyProbe probe(this);
  probe.start();

  // 1. connect, the button says Initial
  if (session_.phase() == Phase::Disconnected) doConnect();
  if (!waitUntil([&] { return session_.phase() == Phase::Preview && status().decoded >= 2; }, 60000)) {
    check(false, "connect / preview");
    return finish(1);
  }
  check(flow() == TableStep::NeedInit, "table flow starts at NeedInit (button Initial)");
  shot("01_initial");

  // 2. Scan before the init is refused with a message
  doStart();
  check(session_.phase() == Phase::Preview, "Scan is refused before the table is initialised");
  {
    const auto m = board_.snapshot();
    check(!m.empty() && m.back().text == tr("studio.error.initFirst").toStdString(), "refusal message studio.error.initFirst");
  }

  // 3a. natural init on the recording: it has no flat table, so the init must FAIL with a reason (status name, i18n) and offer Retry
  onScanButton();
  check(waitUntil([&] { return flow() == TableStep::Initialising; }, 3000), "Initial -> Initialing");
  shot("02_initialing");
  const bool failed = waitUntil([&] { return flow() == TableStep::InitFailed || flow() == TableStep::Ready; }, 60000);
  check(failed && flow() == TableStep::InitFailed, "init on a recording without a table fails (reason: " + status().turntableReason + ")");
  check(!status().turntableReason.empty(), "the failure carries a reason");
  settle(200);
  shot("03_failed_retry");
  // 3b. Retry, cancel while Initialing, Retry again; the table plane is then fed through the engine's init API (no empty-table
  // recording exists): a synthetic tilted plane through the middle of the scene, 0.3 mm noise, in camera-A coordinates
  settings_.turntable.tolUpMm = 0.0;  // the residual-table demo: the live constraint keeps the surface (tolUp 0), the removal cuts it (tolUp 4)
  applyTurntableConfig();
  const double tolUpAtRemoval = 4.0;
  onScanButton();
  check(waitUntil([&] { return flow() == TableStep::Initialising; }, 3000), "Retry -> Initialing");
  onScanButton();
  check(waitUntil([&] { return flow() == TableStep::NeedInit; }, 3000), "click while Initialing cancels (back to Initial)");
  onScanButton();
  check(waitUntil([&] { return flow() == TableStep::Initialising && status().initCollected >= 2; }, 10000), "second Retry collects frames");
  const auto tInit = steady_clock::now();
  {
    double z0 = 300;
    if (auto pv = engine_.preview().get(); pv && !pv->points.empty()) {
      std::vector<float> zs;
      for (const auto& q : pv->points) zs.push_back(q.z());
      std::nth_element(zs.begin(), zs.begin() + zs.size() / 2, zs.end());
      z0 = zs[zs.size() / 2];
    }
    const Eigen::Vector3d n = Eigen::Vector3d(0, -std::sin(0.35), -std::cos(0.35)).normalized();
    const Eigen::Vector3d u = n.cross(Eigen::Vector3d::UnitX()).normalized(), v = n.cross(u);
    std::mt19937 rng(11);
    std::normal_distribution<double> noise(0, 0.3);
    std::uniform_real_distribution<double> uni(-90, 90);
    for (int i = 0; i < 40 && status().turntable == TurntableState::Initialising; ++i) {
      std::vector<Eigen::Vector3f> pts;
      for (int k = 0; k < 6000; ++k) pts.push_back((Eigen::Vector3d(0, 0, z0) + u * uni(rng) + v * uni(rng) + n * noise(rng)).cast<float>());
      engine_.feedInitFrame(&pts);
    }
  }
  const bool done = waitUntil([&] { return flow() == TableStep::Ready || flow() == TableStep::InitFailed; }, 60000);
  const double initS = duration<double>(steady_clock::now() - tInit).count();
  if (!done || flow() != TableStep::Ready) {
    const auto st = status();
    std::printf("table-smoke: init did not succeed (state %d, reason '%s')\n", int(st.turntable), st.turntableReason.c_str());
    check(false, "the table plane was learned");
    shot("03_failed");
    return finish(1);
  }
  fox::app::edit::PlaneFit pf;
  check(engine_.learnedTablePlane(-1, &pf), "learned plane available");
  std::printf("table-smoke: init %.2f s, plane %d/%d inliers, rms %.2f mm, normal (%.3f %.3f %.3f)\n", initS, pf.inliers, pf.total, pf.rmsMm,
              pf.normal.x(), pf.normal.y(), pf.normal.z());
  check(viewport_->hasLayer("tabletop"), "the learned table is drawn in the viewport");
  check(tableFlowNow().scanNumber == 1, "counter circle shows 1");
  shot("03_ready");

  // 4. Scan -> frames counted against the auto stop -> Stop
  const int frames0 = status().fusedFrames;
  onScanButton();
  check(session_.phase() == Phase::Scanning, "Scan starts");
  check(waitUntil([&] { return status().fusedFrames >= 12; }, 60000), "frames are tracked from the first frame (constraint known)");
  check(status().fusedFrames >= 12 && frames0 == 0, "no frame was held back");
  shot("04_scanning");
  onScanButton();  // click the counter: stop
  waitUntil([&] { return session_.phase() == Phase::Optimising || session_.phase() == Phase::Review; }, 5000);
  check(waitUntil([&] { return session_.phase() == Phase::Review && !runner_.busy(); }, 240000), "optimisation finished (Review)");
  settle(500);
  check(tableRemovePending_, "after the table scan the plane tool is ready (pending)");
  shot("05_review");

  // 5. one-click table removal and Undo
  const size_t before = totalPoints(engine_.snapshotScans());
  settings_.turntable.tolUpMm = tolUpAtRemoval;
  check(actDelSel_->isEnabled(), "Del is enabled right after the table scan (no selection)");
  actDelSel_->trigger();  // the Del key path: nothing selected -> the learned table plane is removed
  check(waitUntil([&] { return !runner_.busy(); }, 60000), "removal finished");
  settle(300);
  const size_t after = totalPoints(engine_.snapshotScans());
  std::printf("table-smoke: points before %zu, after the one-click table removal %zu (removed %zu)\n", before, after, before - after);
  check(after < before, "one click removed table points");
  check(engine_.canUndoEdit(), "the removal is undoable");
  doUndo();
  waitUntil([&] { return !runner_.busy(); }, 60000);
  settle(300);
  check(totalPoints(engine_.snapshotScans()) == before, "Undo restores every point");
  shot("06_after_undo");

  // 6. Re-initialise forgets the plane
  doTableReinit();
  settle(300);
  check(flow() == TableStep::NeedInit, "Re-initialise returns to Initial");
  check(!engine_.learnedTablePlane(-1, nullptr), "the plane is forgotten");

  probe.stop();
  const LatencyProbe::Stats ls = probe.stats();
  std::printf("table-smoke: event-loop latency over the whole run: max %.0f ms (at %.1f s), p99 %.0f ms, p50 %.0f ms, %zu ticks\n", ls.maxMs,
              ls.maxAtSec, ls.p99Ms, ls.p50Ms, ls.n);
  for (const auto& sl : probe.slowTicks()) std::printf("table-smoke:   slow tick at %.1f s: %.0f ms\n", sl.atSec, sl.lateMs);
  check(ls.maxMs < 200, "event-loop latency below 200 ms");
  finish(fails == 0 ? 0 : 1);
}

}  // namespace fox::studio
