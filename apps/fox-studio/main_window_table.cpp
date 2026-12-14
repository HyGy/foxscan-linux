// Table Scan quick init in fox-studio (task 18, A3 part 2b): the round button shows Initial / Initialing / counter + Scan, the
// empty table is learned before the scan, the learned plane is drawn in the viewport and removes the table points with one click.
// The logic (state machine, plane learning) lives in src/app (table_flow, engine_table.cpp); this file is only the glue.
#include <QAction>

#include "main_window.h"
#include "overlays.h"

namespace fox::studio {

using fox::app::Phase;
using fox::app::TableStep;
using fox::app::TaskOutcome;
namespace edit = fox::app::edit;

fox::app::TableFlow MainWindow::tableFlowNow() const {
  fox::app::TableFlowInput in;
  in.phase = session_.phase();
  in.mode = session_.mode();
  in.wanted = settings_.turntable.enabled;
  in.turntable = lastStatus_.turntable;
  in.scanCount = lastStatus_.scanCount;
  return fox::app::tableFlow(in);
}

bool MainWindow::tableButton(const fox::app::TableFlow& f) {
  switch (f.step) {
    case TableStep::NeedInit: scanButton_->setTableInit(tr("studio.btn.initial")); return true;
    case TableStep::InitFailed: scanButton_->setTableInit(tr("studio.btn.retryInit")); return true;
    case TableStep::Initialising:
      scanButton_->setTableInitialising(tr("studio.btn.initialing"), lastStatus_.initCollected, lastStatus_.initTarget);
      return true;
    case TableStep::Ready: scanButton_->setTableReady(f.scanNumber, tr("studio.btn.scan"), tr("studio.tip.counter")); return true;
    case TableStep::Off:
    case TableStep::Scanning: break;  // the normal button (Scanning: pause icon + frame counter / auto-stop limit)
  }
  return false;
}

bool MainWindow::tableHint(const fox::app::TableFlow& f, const fox::app::EngineStatus& st, const char** title, QString* body) {
  const Phase p = session_.phase();
  if (p != Phase::Preview && p != Phase::Review) return false;
  *title = "studio.hint.title.table";
  switch (f.step) {
    case TableStep::NeedInit: *body = tr("studio.hint.table.init"); break;
    case TableStep::Initialising:
      *body = tr("studio.hint.table.initialising", {std::to_string(st.initCollected), std::to_string(st.initTarget)});
      break;
    case TableStep::InitFailed:
      *body = tr("studio.hint.table.failed", {tr(fox::app::turntableReasonKey(st.turntableReason).c_str()).toStdString()});
      break;
    case TableStep::Ready: *body = tr(f.skipped ? "studio.hint.table.skipped" : "studio.hint.table.ready"); break;
    default: return false;
  }
  return true;
}

bool MainWindow::tableGuardScan() {
  const fox::app::TableFlow f = tableFlowNow();
  if (f.step == TableStep::NeedInit || f.step == TableStep::InitFailed || f.step == TableStep::Initialising) {
    report(jm::log::Level::Warn, "studio.error.initFirst");
    return false;
  }
  return true;
}

void MainWindow::doTableInit() {
  if (!engineReady_) return;
  if (session_.phase() == Phase::Review) doNewScan();  // the finished scan stays in the list, the init needs an empty open scan
  const auto r = engine_.startTableInit(settings_.turntable.initFrames, settings_.turntable.initPlane == "factory",
                                      settings_.turntable.initGain, settings_.turntable.initExposureLog2);
  if (!r.ok) {
    report(jm::log::Level::Warn, r.errorKey);
    return;
  }
  tableRemovePending_ = false;
  report(jm::log::Level::Info, "studio.info.tableInitStarted");
}

void MainWindow::doTableInitCancel() {
  engine_.cancelTableInit();
  report(jm::log::Level::Info, "studio.info.tableInitCancelled");
}

void MainWindow::doTableReinit() {
  const Phase p = session_.phase();
  if (!engineReady_ || p == Phase::Scanning || p == Phase::Optimising || p == Phase::Connecting || p == Phase::Disconnected) return;
  if (p == Phase::Review) doNewScan();
  engine_.resetTableInit();
  tableRemovePending_ = false;
  scheduleRefresh();
}

void MainWindow::doTableSkip() {
  engine_.continueWithoutTurntable();
  report(jm::log::Level::Info, "app.info.turntableSkipped");
}

// ---------------------------------------------------------------- the learned plane in the viewport

// The table stays where the table init measured it (camera-A frame = session frame of the scans taken since): only the object on it moves.
// The quad is therefore drawn all the time the plane is known, independent of the scans, and removed when it is forgotten.
void MainWindow::syncTableLayer() {
  if (!viewport_) return;
  edit::PlaneFit pf;
  const bool want = lastTurntable_ == fox::app::TurntableState::Active && engine_.learnedTablePlane(-1, &pf);
  if (!want) {
    if (viewport_->hasLayer("tabletop")) viewport_->removeLayer("tabletop");
    return;
  }
  const bool same = viewport_->hasLayer("tabletop") && (pf.origin - tableLayerOrigin_).norm() < 1e-9 && (pf.normal - tableLayerNormal_).norm() < 1e-9;
  if (same) return;
  tableLayerOrigin_ = pf.origin;
  tableLayerNormal_ = pf.normal;
  const Eigen::Vector3d u = pf.axisU * pf.halfU, w = pf.axisV * pf.halfV;
  const Eigen::Vector3d q[4] = {pf.centre - u - w, pf.centre + u - w, pf.centre + u + w, pf.centre - u + w};
  std::vector<GlVertex> v;
  for (int i : {0, 1, 2, 0, 2, 3}) v.push_back(GlVertex{float(q[i].x()), float(q[i].y()), float(q[i].z()), 60, 140, 255, 110});
  viewport_->setTriangles("tabletop", std::move(v));
}

// ---------------------------------------------------------------- state transitions (called from refresh())

void MainWindow::updateTableFlow(const fox::app::EngineStatus& st) {
  using fox::app::TurntableState;
  const TurntableState prev = lastTurntable_;
  lastTurntable_ = st.turntable;
  const fox::app::TableFlow f = tableFlowNow();
  if (prev == TurntableState::Initialising && st.turntable == TurntableState::Active) {
    edit::PlaneFit pf;
    if (engine_.learnedTablePlane(-1, &pf)) {
      report(jm::log::Level::Info, "studio.info.tableInitDone",
             {std::to_string(pf.inliers), std::to_string(pf.total), QString::number(pf.rmsMm, 'f', 2).toStdString()});
    }
  } else if (prev == TurntableState::Initialising && st.turntable == TurntableState::Failed) {
    report(jm::log::Level::Warn, "studio.warn.tableInitFailed", {tr(fox::app::turntableReasonKey(st.turntableReason).c_str()).toStdString()});
  }
  // A table scan has just finished: the learned plane is shown on that scan and "Remove table points" / Del is ready.
  if (tablePhase_ != Phase::Review && session_.phase() == Phase::Review && session_.mode() == fox::app::ScanMode::Table &&
      st.turntable == TurntableState::Active && listing_ && !listing_->scans.empty()) {
    tableRemovePending_ = true;
  }
  tablePhase_ = session_.phase();
  syncTableLayer();
  if (tableRemovePending_ && (st.turntable != TurntableState::Active || session_.phase() == Phase::Preview || session_.phase() == Phase::Scanning)) {
    tableRemovePending_ = false;
  }

  const Phase p = session_.phase();
  const bool idleOk = !runner_.busy() && (p == Phase::Preview || p == Phase::Review || p == Phase::Paused);
  actReinit_->setEnabled(idleOk && f.step != TableStep::Off && f.step != TableStep::Initialising && f.step != TableStep::NeedInit);
  actSkipPlane_->setEnabled(idleOk && (f.step == TableStep::InitFailed || f.step == TableStep::NeedInit));
  actRemoveTable_->setEnabled(idleOk && session_.hasData() && session_.mode() == fox::app::ScanMode::Table && engine_.learnedTablePlane(-1, nullptr));
}

// ---------------------------------------------------------------- one-click table removal (undoable)

void MainWindow::doRemoveTable() {
  if (!canEditNow()) return;
  std::vector<int> ids = selectedScanIds();
  if (ids.empty() && listing_ && !listing_->scans.empty()) ids.push_back(listing_->scans.back().id);  // the scan that was just taken
  if (ids.empty()) return;
  const double tolUp = settings_.turntable.removeAboveMm, tolDown = settings_.turntable.tolDownMm;
  tableRemovePending_ = false;
  closePlane();
  runEditTask("studio.task.basePlane", [this, ids, tolUp, tolDown](fox::app::TaskContext& ctx) -> TaskOutcome {
    size_t total = 0;
    for (int id : ids) {
      edit::PlaneFit pf;
      if (!engine_.learnedTablePlane(id, &pf)) return TaskOutcome::error("studio.error.noTablePlane");
      edit::PlaneRemoveParams p;
      p.origin = pf.origin;
      p.normal = pf.normal;
      p.tolAboveMm = tolUp;
      p.tolBelowMm = tolDown;
      size_t removed = 0;
      const TaskOutcome o = engine_.removeBasePlane(id, p, &removed, ctx);
      if (!o.ok) return o;
      total += removed;
    }
    TaskOutcome ok = TaskOutcome::success();
    ok.key = "studio.info.tableRemoved";
    ok.args = {std::to_string(total)};
    return ok;
  }, true);
}

}  // namespace fox::studio
