// --plane-smoke DIR: headless check of the base-plane tool on an opened project (a COPY of a real hand scan): candidate planes and
// the background choice, the removal preview, tolerance numbers, apply + undo, a plane from three clicks (synthetic Qt mouse events),
// flip and "orient by plane". It prints the numbers and writes screenshots (front and side view) below the shot base name.
#include <QApplication>
#include <QMouseEvent>
#include <QRadioButton>
#include <QTabBar>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>

#include "latency_probe.h"
#include "main_window.h"
#include "plane_panel.h"

namespace fs = std::filesystem;
namespace edit = fox::app::edit;
using Mat4 = Eigen::Matrix4d;

namespace fox::studio {

void MainWindow::planeSmokeRun() {
  using namespace std::chrono;
  planeSmokeRunning_ = true;
  int fails = 0;
  std::string stage = "start";
  auto check = [&](bool c, const std::string& what) {
    std::printf("plane-smoke: %s %s\n", c ? "ok  " : "FAIL", what.c_str());
    if (!c) ++fails;
  };
  auto waitUntil = [&](const std::function<bool()>& pred, int ms) {
    const auto t0 = steady_clock::now();
    while (!pred()) {
      const auto a = steady_clock::now();
      QApplication::processEvents(QEventLoop::AllEvents, 20);
      const auto b = steady_clock::now();
      refresh();  // the timer does not fire inside this nested loop
      const auto c = steady_clock::now();
      const double ev = duration<double, std::milli>(b - a).count(), rf = duration<double, std::milli>(c - b).count();
      if (ev > 80 || rf > 80) std::printf("plane-smoke:   one GUI-thread call took long during '%s': event processing %.0f ms, refresh() %.0f ms\n", stage.c_str(), ev, rf);
      if (duration_cast<milliseconds>(steady_clock::now() - t0).count() > ms) return false;
    }
    return true;
  };
  auto settle = [&](int ms) { waitUntil([] { return false; }, ms); };
  auto idle = [&] { return !runner_.busy() && !session_.exporting() && !planePreviewRunning_; };
  const fs::path dir = opt_.planeSmokeDir;
  fs::create_directories(dir);
  const std::string shotBase = opt_.shotPath.empty() ? (dir / "shot").string() : fs::path(opt_.shotPath).replace_extension("").string();
  auto grabTo = [&](const std::string& name) {
    const std::string prev = stage;
    stage = "screenshot (software GL grab, not the tool)";
    const std::string path = shotBase + "_" + name + ".png";
    grab().save(QString::fromStdString(path));
    if (planeDlg_ && planeDlg_->isVisible()) planeDlg_->grab().save(QString::fromStdString(shotBase + "_" + name + "_panel.png"));
    std::printf("plane-smoke: shot %s\n", path.c_str());
    stage = prev;
  };
  // front = the camera's viewing direction; side = from +X (shows how far the sheet lies behind the object)
  auto shots = [&](const std::string& name) {
    fitView();
    settle(250);
    grabTo(name + "_front");
    CameraView cv = viewport_->view();
    const QVector3D d = cv.eye - cv.center;
    cv.eye = cv.center + QVector3D(1, 0, 0) * d.length();
    viewport_->setView(cv);
    settle(250);
    grabTo(name + "_side");
    fitView();
  };
  auto snap = [&]() {  // copies all points on the GUI thread: bookkeeping of the smoke, not the tool, so it is labelled apart
    const std::string prev = stage;
    stage = "smoke bookkeeping (copy of all scan data)";
    auto v = engine_.snapshotScans();
    settle(30);  // a late tick caused by the copy is attributed to it
    stage = prev;
    return v;
  };
  auto waitPreview = [&](int before) {
    waitUntil([&] { return planePreviews_ > before && idle(); }, 120000);
    settle(150);
  };
  auto allPoints = [&]() {  // scan-frame points (pose only) of the first scan, as the plane tool sees them
    std::vector<Eigen::Vector3f> v;
    for (const auto& s : snap())
      for (const auto& f : s.frames) {
        const Eigen::Matrix3f R = f.pose.topLeftCorner<3, 3>().cast<float>();
        const Eigen::Vector3f t = f.pose.topRightCorner<3, 1>().cast<float>();
        for (const auto& p : f.points) v.push_back(R * p + t);
      }
    return v;
  };
  auto sameData = [](const std::vector<fox::app::ScanData>& a, const std::vector<fox::app::ScanData>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
      if (a[i].frames.size() != b[i].frames.size() || a[i].transform != b[i].transform) return false;
      for (size_t k = 0; k < a[i].frames.size(); ++k)
        if (a[i].frames[k].points != b[i].frames[k].points || a[i].frames[k].colors != b[i].frames[k].colors) return false;
    }
    return true;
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

  viewport_->setPerfMeasure(false);
  modeTabs_->setCurrentIndex(2);
  waitUntil([&] { return listing_ && !listing_->scans.empty() && pickBase_ && !pickBase_->points.empty() && idle(); }, 60000);
  settle(400);
  LatencyProbe probe(this, 10);
  probe.setContext([&] { return stage; });
  probe.start();
  const std::vector<fox::app::ScanData> original = engine_.snapshotScans();
  if (original.empty() || original[0].frames.empty()) {
    std::printf("plane-smoke: FAILED: no scan data loaded\n");
    planeSmokeDone_ = true;
    return finishRun(1);
  }
  size_t totalPts = 0;
  for (const auto& s : original)
    for (const auto& f : s.frames) totalPts += f.points.size();
  const int scanId = original[0].id;
  std::printf("plane-smoke: %zu scan(s), %zu frames in the first, %zu points\n", original.size(), original[0].frames.size(), totalPts);
  shots("0_loaded");

  // ---------------------------------------------------------------- automatic candidates
  stage = "search";
  selectedScans_ = {scanId};
  planeFits_ = 0;
  planePreviews_ = 0;
  const auto t0 = steady_clock::now();
  doBasePlane();
  check(waitUntil([&] { return planeFits_ >= 1 && idle(); }, 120000), "candidate search finished");
  const double searchMs = duration<double, std::milli>(steady_clock::now() - t0).count();
  check(!planeCands_.candidates.empty(), "at least one candidate plane found");
  if (planeCands_.candidates.empty()) {
    planeSmokeDone_ = true;
    return finishRun(1);
  }
  std::printf("plane-smoke: search %.0f ms (engine %.0f ms), %d points sampled, %zu candidates, chosen = %s (%s)\n", searchMs, planeCands_.ms, planeCands_.sampled,
              planeCands_.candidates.size(), planeCands_.rule() ? std::to_string(planeCands_.chosen + 1).c_str() : "none", planeCands_.rule() ? "background rule satisfied" : "NO plane satisfies the background rule, nothing preselected");
  for (size_t i = 0; i < planeCands_.candidates.size(); ++i) {
    const edit::PlaneCandidate& c = planeCands_.candidates[i];
    const Eigen::Vector3d n = c.fit.normal;
    std::printf("plane-smoke:   cand %zu: %d inliers (%.1f %% of sampled), %.0f x %.0f mm, thickness rms %.2f mm, layer/neighbour density %.1f, cameras %.0f mm in front, %.1f %% of the others in front, "
                "normal (%.3f %.3f %.3f), %s%s\n",
                i + 1, c.fit.inliers, 100.0 * c.fit.inliers / std::max(1, planeCands_.sampled), c.extentU, c.extentV, c.thicknessMm, c.peakRatio, c.cameraDistMm,
                100.0 * c.aboveFraction, n.x(), n.y(), n.z(), c.eligible ? "eligible" : "not a background", int(i) == planeCands_.chosen ? "  <== CHOSEN" : "");
  }
  if (!planeCands_.rule()) {  // a scan without a separable background: nothing is selected, the candidates can still be inspected
    check(!planeShown_ && planeSel_ < 0, "no background found: nothing is selected, nothing can be removed by accident");
    check(planeCands_.bestGuess >= 0, "the closest candidate is reported");
    settle(300);
    shots("1_candidates_none");
    for (int k = 0; k < int(planeCands_.candidates.size()); ++k) {
      const int pv = planePreviews_;
      planeStep(+1);
      waitPreview(pv);
      std::printf("plane-smoke:   candidate %d would delete %zu / keep %zu (%.1f %% deleted)\n", k + 1, planePreviewRemoved_, planePreviewKept_,
                  100.0 * double(planePreviewRemoved_) / double(std::max<size_t>(1, planePreviewRemoved_ + planePreviewKept_)));
      grabTo("cand" + std::to_string(k + 1) + "_front");
      if (k == 0) {
        CameraView cv = viewport_->view();
        const QVector3D d = cv.eye - cv.center;
        cv.eye = cv.center + QVector3D(1, 0, 0) * d.length();
        viewport_->setView(cv);
        settle(250);
        grabTo("cand1_side");
        fitView();
      }
    }
    {  // the depth distribution along the viewing axis of the best-guess candidate: is there any separate layer?
      const edit::PlaneCandidate& g = planeCands_.candidates[size_t(planeCands_.bestGuess)];
      std::vector<double> h;
      for (const auto& s : snap())
        for (const auto& f : s.frames) {
          const Eigen::Matrix3f R = f.pose.topLeftCorner<3, 3>().cast<float>();
          const Eigen::Vector3f t = f.pose.topRightCorner<3, 1>().cast<float>();
          for (size_t i = 0; i < f.points.size(); i += 5) h.push_back((R * f.points[i] + t).cast<double>().dot(g.fit.normal));
        }
      std::sort(h.begin(), h.end());
      std::printf("plane-smoke: depth of the points along the normal of the closest candidate: 0.5 %% %.1f, 50 %% %.1f, 99.5 %% %.1f mm (thickness of the whole scan %.1f mm)\n",
                  h[h.size() / 200], h[h.size() / 2], h[h.size() * 199 / 200], h[h.size() * 199 / 200] - h[h.size() / 200]);
    }
    closePlane();
    probe.stop();
    for (const auto& sl : probe.slowTicks()) std::printf("plane-smoke:   slow tick %.0f ms late at %.1f s during: %s\n", sl.lateMs, sl.atSec, sl.what.c_str());
    std::printf("plane-smoke: event-loop lateness max %.0f ms, p99 %.0f ms (%zu ticks; the smoke itself blocks 20 ms slices)\n", probe.stats().maxMs, probe.stats().p99Ms, probe.stats().n);
    std::printf("plane-smoke: %s (%d failure(s)); the scan holds no separable background plane\n", fails ? "FAILED" : "OK", fails);
    planeSmokeDone_ = true;
    return finishRun(fails ? 1 : 0);
  }
  waitPreview(0);
  std::printf("plane-smoke: preview of the chosen plane (above 3 mm): delete %zu, keep %zu (%.1f %% deleted), %.0f ms\n", planePreviewRemoved_, planePreviewKept_,
              100.0 * double(planePreviewRemoved_) / double(std::max<size_t>(1, planePreviewRemoved_ + planePreviewKept_)), planePreviewMs_);
  shots("1_candidates_preview");
  const int chosen = planeCands_.chosen;
  const edit::PlaneFit chosenPlane = plane_;

  // each candidate: what its removal would do
  for (int k = 0; k < int(planeCands_.candidates.size()); ++k) {
    if (k == chosen) continue;
    const int pv = planePreviews_;
    planeShowCandidate(k);
    waitPreview(pv);
    std::printf("plane-smoke:   candidate %d would delete %zu / keep %zu\n", k + 1, planePreviewRemoved_, planePreviewKept_);
    if (k < 3) grabTo("cand" + std::to_string(k + 1) + "_front");
  }
  {
    const int pv = planePreviews_;
    planeShowCandidate(chosen);
    waitPreview(pv);
  }

  // ---------------------------------------------------------------- measurement behind the tolerance defaults
  stage = "smoke analysis (histogram over all points on the GUI thread)";
  {
    const auto pts = allPoints();
    const Eigen::Vector3d n = chosenPlane.normal, o = chosenPlane.origin;
    std::vector<double> h;
    h.reserve(pts.size());
    for (const auto& p : pts) h.push_back((p.cast<double>() - o).dot(n));
    std::printf("plane-smoke: signed distance to the chosen plane (+ = camera side), histogram of all %zu points:\n", h.size());
    const std::vector<double> edges = {-10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 8, 12, 20, 30, 40, 60, 90};
    for (size_t b = 0; b <= edges.size(); ++b) {
      const double lo = b == 0 ? -1e18 : edges[b - 1], hi = b == edges.size() ? 1e18 : edges[b];
      size_t c = 0;
      for (double v : h)
        if (v >= lo && v < hi) ++c;
      std::printf("plane-smoke:   [%s, %s) mm: %zu (%.1f %%)\n", b == 0 ? "-inf" : std::to_string(int(lo)).c_str(), b == edges.size() ? "+inf" : std::to_string(int(hi)).c_str(), c,
                  100.0 * double(c) / double(h.size()));
    }
    // sheet thickness: robust width (MAD) of the points within 6 mm of the plane, and the share of the points removed per tolerance
    std::vector<double> near;
    for (double v : h)
      if (std::abs(v) < 6.0) near.push_back(v);
    if (!near.empty()) {
      std::sort(near.begin(), near.end());
      const double med = near[near.size() / 2];
      std::vector<double> dev;
      for (double v : near) dev.push_back(std::abs(v - med));
      std::sort(dev.begin(), dev.end());
      std::printf("plane-smoke: points within 6 mm of the plane: median %.2f mm, MAD sigma %.2f mm\n", med, 1.4826 * dev[dev.size() / 2]);
    }
    for (double tol : {1.0, 2.0, 3.0, 4.0, 5.0, 8.0}) {
      size_t c = 0;
      for (double v : h)
        if (v < tol) ++c;
      std::printf("plane-smoke:   tolerance %.0f mm above the plane: delete %zu (%.1f %%)\n", tol, c, 100.0 * double(c) / double(h.size()));
    }
  }

  // ---------------------------------------------------------------- apply (with and without the cluster rule), undo
  {
    settle(30);
  stage = "cluster preview (direct engine call by the smoke, blocks)";
  edit::PlaneRemoveParams p = planeRemoveParams();
    fox::app::TaskContext ctx;
    edit::PlanePreview pcl;
    p.keepOnlyCluster = true;
    engine_.previewBasePlane(scanId, p, 0, &pcl, ctx);
    std::printf("plane-smoke: with 'keep only the cluster standing on the plane': delete %zu, keep %zu (%.0f ms)\n", pcl.removed, pcl.kept, pcl.ms);
  }
  settle(30);
  stage = "apply";
  const int tasks = editTasksDone_;
  const size_t keptExpected = planePreviewKept_;
  stage = "apply: call (closePlane + start task)";
  const auto tApply = steady_clock::now();
  applyPlane();
  std::printf("plane-smoke: applyPlane() returned after %.0f ms (GUI thread)\n", duration<double, std::milli>(steady_clock::now() - tApply).count());
  stage = "apply: waiting for the task";
  check(waitUntil([&] { return editTasksDone_ > tasks && idle(); }, 120000), "apply finished");
  stage = "apply: after the task (settle, snapshot)";
  size_t afterPts = 0;
  for (const auto& s : snap())
    for (const auto& f : s.frames) afterPts += f.points.size();
  std::printf("plane-smoke: applied: %zu -> %zu points (%zu expected from the preview), %.0f ms\n", totalPts, afterPts, keptExpected, lastEditMs_);
  check(afterPts == keptExpected, "removal result equals the preview");
  settle(500);
  shots("2_result");
  stage = "undo";
  doUndo();
  waitUntil([&] { return editTasksDone_ > tasks + 1 && idle(); }, 120000);
  check(sameData(snap(), original), "undo restores the data exactly");

  stage = "manual";
  // ---------------------------------------------------------------- three picked points + flip
  planeFits_ = 0;
  selectedScans_ = {scanId};
  doBasePlane();
  waitUntil([&] { return planeFits_ >= 1 && idle(); }, 120000);
  waitPreview(0);
  const edit::PlaneFit auto2 = plane_;
  fitView();
  settle(300);
  // three unoccluded points of the chosen plane: the extreme inliers along three in-plane directions that are visible on screen
  std::vector<Eigen::Vector3d> want;
  {
    const Mat4 T = planeScanTransform();
    std::vector<Eigen::Vector3d> cand;
    for (size_t i = 0; i < pickBase_->points.size(); i += 3) {
      const Eigen::Vector3d w = pickBase_->points[i].cast<double>();
      const Eigen::Vector3d s = T.topLeftCorner<3, 3>().transpose() * (w - T.topRightCorner<3, 1>());
      if (std::abs((s - auto2.origin).dot(auto2.normal)) > 1.2) continue;
      const QPointF px = toScreen(w);
      if (px.x() < 30 || px.y() < 30 || px.x() > viewport_->width() - 30 || px.y() > viewport_->height() - 30) continue;
      cand.push_back(s);
    }
    for (double ang : {90.0, 210.0, 330.0}) {
      const Eigen::Vector3d dir = std::cos(ang * M_PI / 180) * auto2.axisU + std::sin(ang * M_PI / 180) * auto2.axisV;
      double best = -1e300;
      Eigen::Vector3d bp = Eigen::Vector3d::Zero();
      for (const auto& s : cand) {
        const double v = (s - auto2.centre).dot(dir) * 1.0 - 0.3 * std::abs((s - auto2.centre).dot(auto2.normal.cross(dir)));
        if (v > best) {
          best = v;
          bp = s;
        }
      }
      want.push_back(bp);
    }
    std::printf("plane-smoke: %zu visible plane points to choose the three clicks from\n", cand.size());
  }
  QRadioButton* manualRadio = nullptr;
  for (QRadioButton* r : planeDlg_->findChildren<QRadioButton*>())
    if (r->text() == tr("studio.plane.modeManual")) manualRadio = r;
  check(manualRadio != nullptr, "manual mode radio button exists");
  if (manualRadio && want.size() == 3) {
    planeFits_ = 0;
    manualRadio->setChecked(true);
    settle(200);
    check(planePicking_ && !planeShown_, "manual mode: picking on, no plane yet");
    const Mat4 T = planeScanTransform();
    for (const auto& s : want) click(toScreen(T.topLeftCorner<3, 3>() * s + T.topRightCorner<3, 1>()));
    check(planePicks_.size() == 3, "three clicks gave three picked points");
    if (planePicks_.size() == 3) {
      for (size_t i = 0; i < 3; ++i)
        std::printf("plane-smoke:   pick %zu landed %.1f mm from the intended plane point, %.1f mm from the auto plane\n", i + 1, (planePicks_[i] - want[i]).norm(),
                    std::abs((planePicks_[i] - auto2.origin).dot(auto2.normal)));
    }
    const int pv = planePreviews_;
    check(waitUntil([&] { return planeFits_ >= 1 && planeShown_ && idle(); }, 60000), "plane from three points computed");
    waitPreview(pv);
    if (planeShown_) {
      const double dot = std::clamp(plane_.normal.dot(auto2.normal), -1.0, 1.0);
      std::printf("plane-smoke: 3-point plane: %d inliers, normal differs %.2f deg from the automatic plane, offset %.2f mm; preview delete %zu / keep %zu\n", plane_.inliers,
                  std::acos(dot) * 180 / M_PI, std::abs((plane_.origin - auto2.origin).dot(auto2.normal)), planePreviewRemoved_, planePreviewKept_);
      check(dot > 0.99, "3-point plane has the same side as the automatic one");
      shots("3_manual");
      const size_t keptBefore = planePreviewKept_, removedBefore = planePreviewRemoved_;
      const int pv2 = planePreviews_;
      planeFlip();
      waitPreview(pv2);
      std::printf("plane-smoke: flipped: preview delete %zu / keep %zu (before: delete %zu / keep %zu)\n", planePreviewRemoved_, planePreviewKept_, removedBefore, keptBefore);
      check(planePreviewRemoved_ != removedBefore, "flip changes what is deleted");
      grabTo("4_flipped_front");
      const int pv3 = planePreviews_;
      planeFlip();
      waitPreview(pv3);
      check(planePreviewRemoved_ == removedBefore, "flipping back restores the preview");
    }
  }

  // ---------------------------------------------------------------- orient
  {
    const std::vector<Eigen::Vector3f> before = allPoints();
    const Mat4 tBefore = snap()[0].transform;
    stage = "orient";
    const int oc = planeOrients_;
    orientPlane();
    check(waitUntil([&] { return planeOrients_ > oc && idle(); }, 60000), "orient finished");
    settle(600);
    const auto after = snap();
    const Mat4 T = after[0].transform;
    const Eigen::Vector3d n = plane_.normal;
    std::vector<double> z;
    for (const auto& f : after[0].frames) {
      const Mat4 M = T * f.pose;
      for (size_t i = 0; i < f.points.size(); i += 7) z.push_back((M.topLeftCorner<3, 3>() * f.points[i].cast<double>() + M.topRightCorner<3, 1>()).z());
    }
    std::sort(z.begin(), z.end());
    size_t onPlane = 0, above = 0, below = 0;
    for (double v : z) {
      if (std::abs(v) < 3.0) ++onPlane;
      else if (v > 0) ++above;
      else ++below;
    }
    std::printf("plane-smoke: oriented: z of %zu sampled points: min %.1f, 5%% %.1f, median %.1f, 95%% %.1f, max %.1f mm; |z|<3 mm: %.1f %%, above: %.1f %%, below: %.1f %%\n",
                z.size(), z.front(), z[z.size() / 20], z[z.size() / 2], z[z.size() * 19 / 20], z.back(), 100.0 * onPlane / z.size(), 100.0 * above / z.size(),
                100.0 * below / z.size());
    (void)n;
    (void)before;
    check(z[z.size() / 2] > -3.0, "after orient the bulk of the points is on the +Z side");
    grabTo("5_oriented");
    viewport_->setUp(QVector3D(0, 0, 1));
    doUndo();
    waitUntil([&] { return idle(); }, 60000);
    settle(300);
    check(snap()[0].transform == tBefore, "undo of the orientation restores the transform exactly");
    check(sameData(snap(), original), "data identical to the original after all steps");
  }

  closePlane();
  probe.stop();
  for (const auto& sl : probe.slowTicks()) std::printf("plane-smoke:   slow tick %.0f ms late at %.1f s during: %s\n", sl.lateMs, sl.atSec, sl.what.c_str());
  std::printf("plane-smoke: event-loop lateness max %.0f ms, p99 %.0f ms (%zu ticks; the smoke itself blocks 20 ms slices)\n", probe.stats().maxMs, probe.stats().p99Ms, probe.stats().n);
  std::printf("plane-smoke: %s (%d failure(s))\n", fails ? "FAILED" : "OK", fails);
  planeSmokeDone_ = true;
  return finishRun(fails ? 1 : 0);
}

}  // namespace fox::studio
