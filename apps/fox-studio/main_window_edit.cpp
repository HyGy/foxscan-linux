// MainWindow: scan list operations, lasso / rectangle selection, point deletion, undo / redo, base plane.
#include <QAction>
#include <QApplication>
#include <QMenu>
#include <QMouseEvent>
#include <QTabBar>
#include <QMessageBox>
#include <QToolButton>
#include <QTreeWidget>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <QTimer>

#include "main_window.h"
#include "overlays.h"
#include "plane_panel.h"
#include "theme.h"

using fox::app::Action;
using fox::app::Phase;
using fox::app::TaskOutcome;
namespace edit = fox::app::edit;

namespace fox::studio {

// ---------------------------------------------------------------- state helpers

bool MainWindow::canEditNow(bool rep) {
  const bool ok = session_.can(Action::EditScans) && !runner_.busy() && !regionFuture_.valid();
  if (!ok && rep) report(jm::log::Level::Warn, runner_.busy() ? "app.error.taskRunning" : "app.error.notNow");
  return ok;
}

std::vector<int> MainWindow::selectedScanIds() const { return std::vector<int>(selectedScans_.begin(), selectedScans_.end()); }

int MainWindow::singleSelectedScan(bool rep) const {
  if (selectedScans_.size() == 1) return *selectedScans_.begin();
  if (!selectedScans_.empty() || !listing_ || listing_->scans.size() != 1) {
    if (rep) const_cast<MainWindow*>(this)->report(jm::log::Level::Warn, "studio.error.selectOneScan");
    return -1;
  }
  return listing_->scans[0].id;  // a single scan needs no selection
}

void MainWindow::updateEditActions() {
  const Phase p = session_.phase();
  const bool idle = session_.can(Action::EditScans) && !runner_.busy() && !regionFuture_.valid();
  const bool hasSel = !selection_.empty();
  if (auto ei = engine_.editInfo().getIfNewer(seenEdit_)) editInfo_ = ei;
  const bool meshOk = !runner_.busy() && p != Phase::Scanning;
  actUndo_->setEnabled((idle && editInfo_ && !editInfo_->undoLabels.empty()) || (meshOk && meshes_.canUndo()));
  actRedo_->setEnabled((idle && editInfo_ && !editInfo_->redoLabels.empty()) || (meshOk && meshes_.canRedo()));
  const std::string undoKey = meshUndoFirst() ? meshes_.undoLabel() : editInfo_ && !editInfo_->undoLabels.empty() ? editInfo_->undoLabels.front() : std::string();
  const std::string redoKey = meshRedoFirst() ? meshes_.redoLabel() : editInfo_ && !editInfo_->redoLabels.empty() ? editInfo_->redoLabels.front() : std::string();
  actUndo_->setToolTip(tr("studio.tip.undo") + (!undoKey.empty() ? ": " + tr(undoKey.c_str()) : QString()));
  actRedo_->setToolTip(tr("studio.tip.redo") + (!redoKey.empty() ? ": " + tr(redoKey.c_str()) : QString()));
  actLasso_->setEnabled(idle);
  actRect_->setEnabled(idle);
  actDelSel_->setEnabled((idle && hasSel) || (idle && tableRemovePending_) || !selectedMeasures_.empty() || !selectedMeshes_.empty());
  actMeasure_->setEnabled(session_.hasData() && p != Phase::Scanning);
  actClearMeasure_->setEnabled(!measurements_.empty());
  actClearSel_->setEnabled(hasSel);
  actPlane_->setEnabled(idle);
  actExcess_->setEnabled(idle && lastStatus_.turntable == fox::app::TurntableState::Active);
  const bool one = selectedScans_.size() == 1;
  actFrames_->setEnabled(idle && one);
  actCopyScan_->setEnabled(idle && one);
  actDeleteScan_->setEnabled((idle && !selectedScans_.empty()) || !selectedMeshes_.empty());
  actToggleVis_->setEnabled((idle && !selectedScans_.empty()) || !selectedMeshes_.empty());
  actImport_->setEnabled(projectOpAllowed(true));
  actExport_->setEnabled(session_.can(Action::Export) && !runner_.busy());
  actNew_->setEnabled(p != Phase::Scanning && p != Phase::Optimising && p != Phase::Connecting && !runner_.busy());
  actOpen_->setEnabled(projectOpAllowed(true));
  actSave_->setEnabled(projectOpAllowed(false));
  actSaveAs_->setEnabled(projectOpAllowed(false));
  if (!shapeInit_ && modeTabs_->currentIndex() == 2 && session_.hasData()) {  // Edit Mode starts with the lasso picker
    shapeInit_ = true;
    setSelectShape(1);
  }
  if (p == Phase::Scanning && hasSel) clearSelection(true);
  if (hasSel && selection_.epoch != engine_.editEpoch()) clearSelection(true);  // the data changed: the selection is stale
  if (shape_ != 0 && !idle && p == Phase::Scanning) setSelectShape(0);
}

void MainWindow::rebuildHistoryMenu() {
  historyMenu_->clear();
  if (!editInfo_ || (editInfo_->undoLabels.empty() && editInfo_->redoLabels.empty())) {
    historyMenu_->addAction(tr("studio.history.empty"))->setEnabled(false);
    return;
  }
  for (const auto& k : editInfo_->redoLabels) historyMenu_->addAction(tr("studio.history.redo", {tr(k.c_str()).toStdString()}))->setEnabled(false);
  for (const auto& k : editInfo_->undoLabels) historyMenu_->addAction(tr(k.c_str()))->setEnabled(false);
}

// ---------------------------------------------------------------- scan list

void MainWindow::onListClicked(QTreeWidgetItem* it, int col) {
  if (col != 1 || listUpdating_) return;
  if (it->data(0, kRoleKind).toInt() == kKindMesh) {  // the eye of a mesh object (a view setting: no edit lock)
    const int mid = it->data(0, kRoleObject).toInt();
    if (const auto* o = meshes_.find(mid)) meshes_.setVisible(mid, !o->visible);
    syncMeshes();
    return;
  }
  if (!listing_) return;
  if (!canEditNow()) return;
  const int id = it->data(0, Qt::UserRole).toInt();
  if (id <= 0) {  // group eye: all visible <-> all hidden
    bool any = false;
    for (const auto& s : listing_->scans) any |= s.visible;
    for (const auto& s : listing_->scans) engine_.setScanVisible(s.id, !any);
  } else {
    const auto r = engine_.setScanVisible(id, !it->data(1, Qt::UserRole).toBool());
    if (!r.ok) report(jm::log::Level::Warn, r.errorKey);
  }
  scheduleRefresh();
}

void MainWindow::onListItemChanged(QTreeWidgetItem* it, int col) {
  if (listUpdating_ || col != 0) return;
  if (it->data(0, kRoleKind).toInt() == kKindMesh) {
    meshes_.rename(it->data(0, kRoleObject).toInt(), it->text(0).trimmed().toStdString());
    syncMeshes();
    return;
  }
  if (it->data(0, kRoleKind).toInt()) return;
  const int id = it->data(0, Qt::UserRole).toInt();
  if (id <= 0) return;
  if (!canEditNow(false)) {
    seenListing_ = 0;
    scheduleRefresh();
    return;
  }
  const std::string name = it->text(0).trimmed().toStdString();
  const auto r = engine_.setScanName(id, name);
  if (!r.ok) report(jm::log::Level::Warn, r.errorKey);
  seenListing_ = 0;
  scheduleRefresh();
}

void MainWindow::toggleVisibleSelected() {
  if (!selectedMeshes_.empty()) {
    bool hidden = false;
    for (int id : selectedMeshes_)
      if (const auto* o = meshes_.find(id)) hidden |= !o->visible;
    for (int id : selectedMeshes_) meshes_.setVisible(id, hidden);
    syncMeshes();
  }
  if (!canEditNow(false) || !listing_ || selectedScans_.empty()) return;
  bool anyHidden = false;
  for (const auto& s : listing_->scans)
    if (selectedScans_.count(s.id) && !s.visible) anyHidden = true;
  for (int id : selectedScans_) engine_.setScanVisible(id, anyHidden);
  scheduleRefresh();
}

void MainWindow::doCopyScan() {
  if (!canEditNow()) return;
  const int id = singleSelectedScan();
  if (id < 0) return;
  const auto r = engine_.copyScan(id);
  if (!r.ok) {
    report(jm::log::Level::Warn, r.errorKey);
    return;
  }
  report(jm::log::Level::Info, "studio.info.scanCopied");
  scheduleRefresh();
}

void MainWindow::doDeleteScan() {
  if (!selectedMeshes_.empty()) {  // mesh objects: no confirmation, Undo brings them back
    deleteSelectedMeshes();
    if (selectedScans_.empty()) return;
  }
  if (!canEditNow() || selectedScans_.empty()) return;
  if (QMessageBox::question(this, tr("app.delete.title"), tr("studio.delete.text")) != QMessageBox::Yes) return;
  clearSelection(true);
  const std::vector<int> ids = selectedScanIds();
  runEditTask("studio.task.deleteScan", [this, ids](fox::app::TaskContext& ctx) -> TaskOutcome {
    ctx.progress(-1, "studio.stage.rebuild");
    for (int id : ids) {
      const auto r = engine_.deleteScan(id);
      if (!r.ok) return TaskOutcome::error(r.errorKey);
    }
    TaskOutcome o = TaskOutcome::success();
    o.key = "app.info.scanDeleted";
    return o;
  }, false);
}

void MainWindow::doFrames() {
  if (!canEditNow() || !listing_) return;
  const int id = singleSelectedScan();
  if (id < 0) return;
  const fox::app::ScanInfo* info = nullptr;
  for (const auto& s : listing_->scans)
    if (s.id == id) info = &s;
  if (!info) return;
  const QString name = QString::fromStdString(info->name.empty() ? ui_.tr("app.scan.name", {std::to_string(id)}) : info->name);
  FramesDialog dlg(this, [this](const char* k) { return tr(k); }, *info, name, true);
  if (dlg.exec() != QDialog::Accepted || dlg.action() == FramesDialog::Action::None) return;
  const bool copy = dlg.action() == FramesDialog::Action::Copy;
  const std::vector<int> idx = dlg.selected();
  const auto r = engine_.moveFrames(id, idx, copy);
  if (!r.ok) {
    report(jm::log::Level::Warn, r.errorKey);
    return;
  }
  report(jm::log::Level::Info, copy ? "app.info.copied" : "app.info.moved", {std::to_string(idx.size())});
  clearSelection(true);
  selectedScans_ = {r.scanId};
  seenListing_ = 0;
  scheduleRefresh();
}

void MainWindow::doDeleteExcess() {
  if (!canEditNow()) return;
  if (QMessageBox::question(this, tr("app.excess.title"), tr("studio.excess.text")) != QMessageBox::Yes) return;
  std::vector<int> ids = selectedScanIds();
  runEditTask("app.task.deleteExcess", [this, ids](fox::app::TaskContext& ctx) { return engine_.deleteExcessData(ids, ctx); }, true);
}

// ---------------------------------------------------------------- edit tasks

void MainWindow::runEditTask(const char* nameKey, std::function<TaskOutcome(fox::app::TaskContext&)> fn, bool clearSel) {
  if (clearSel) clearSelection(true);
  const auto t0 = std::chrono::steady_clock::now();
  startTask(nameKey, std::move(fn), [this, t0](const TaskOutcome& o) {
    lastEditMs_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (o.ok) {
      if (!o.key.empty()) report(jm::log::Level::Info, o.key, o.args);
      jm::log::info("edit", "task finished in " + std::to_string(int(lastEditMs_)) + " ms");
    } else {
      reportOutcome(o);
    }
    seenModel_ = 0;
    seenListing_ = 0;
    ++editTasksDone_;
  });
}

void MainWindow::doUndo() {
  if (meshUndoFirst()) {
    undoMeshOp();
    return;
  }
  if (!canEditNow()) return;
  clearSelection(true);
  runEditTask("studio.task.undo", [this](fox::app::TaskContext& ctx) -> TaskOutcome {
    ctx.progress(-1, "studio.stage.rebuild");
    const auto r = engine_.undoEdit();
    return r.ok ? TaskOutcome::success() : TaskOutcome::error(r.errorKey);
  }, false);
}

void MainWindow::doRedo() {
  if (meshRedoFirst()) {
    redoMeshOp();
    return;
  }
  if (!canEditNow()) return;
  clearSelection(true);
  runEditTask("studio.task.redo", [this](fox::app::TaskContext& ctx) -> TaskOutcome {
    ctx.progress(-1, "studio.stage.rebuild");
    const auto r = engine_.redoEdit();
    return r.ok ? TaskOutcome::success() : TaskOutcome::error(r.errorKey);
  }, false);
}

// ---------------------------------------------------------------- selection

void MainWindow::setSelectShape(int shape) {
  shape_ = shape;
  viewport_->setSelectShape(shape == 1 ? SelectShape::Lasso : shape == 2 ? SelectShape::Rect : SelectShape::None);
  actLasso_->setChecked(shape == 1);
  actRect_->setChecked(shape == 2);
  viewport_->setCursor(shape == 0 ? Qt::ArrowCursor : Qt::CrossCursor);
  scheduleRefresh();
}

void MainWindow::onRegion(const QVector<QPointF>& poly, bool subtract) {
  if (!canEditNow()) return;
  edit::SelectParams p;
  const QMatrix4x4 m = viewport_->viewProjection();
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) p.view.viewProj(r, c) = double(m(r, c));
  p.view.width = std::max(1, viewport_->width());
  p.view.height = std::max(1, viewport_->height());
  for (const QPointF& q : poly) p.polygon.v.emplace_back(q.x(), q.y());
  p.polygon.finish();
  p.frontOnly = actFront_->isChecked();
  edit::Selection base = selection_.epoch == engine_.editEpoch() ? selection_ : edit::Selection{};
  regionFuture_ = std::async(std::launch::async, [this, p, base = std::move(base), subtract]() mutable {
    const auto t0 = std::chrono::steady_clock::now();
    RegionResult r;
    edit::Selection region = engine_.selectRegion(p, &r.stats);
    if (subtract) {
      if (base.epoch != region.epoch) base.clear();
      edit::selectionSubtract(base, region);
    } else {
      if (base.epoch != region.epoch) base.clear();
      edit::selectionAdd(base, region);
    }
    base.epoch = region.epoch;
    r.highlight = engine_.selectionPoints(base, 200000);
    r.sel = std::move(base);
    r.totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return r;
  });
  scheduleRefresh();
}

void MainWindow::pollRegion() {
  if (!regionFuture_.valid() || regionFuture_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
  try {
    RegionResult r = regionFuture_.get();
    selection_ = std::move(r.sel);
    lastRegionMs_ = r.totalMs;
    showSelection(r.highlight);
    jm::log::info("edit", "region test " + std::to_string(r.stats.tested) + " points, " + std::to_string(int(r.stats.ms)) + " ms (total " +
                              std::to_string(int(r.totalMs)) + " ms), selected " + std::to_string(selection_.count()));
    report(jm::log::Level::Info, "studio.info.selected", {std::to_string(selection_.count()), std::to_string(int(r.totalMs))});
  } catch (const std::exception& e) {
    regionFuture_ = {};
    report(jm::log::Level::Error, "app.error.internal", {e.what()});
  }
  ++regionsDone_;
  scheduleRefresh();
}

void MainWindow::showSelection(const std::vector<Eigen::Vector3f>& pts) {
  if (pts.empty()) {
    if (viewport_->hasLayer("selection")) viewport_->removeLayer("selection");
    return;
  }
  std::vector<GlVertex> v;
  v.reserve(pts.size());
  for (const auto& p : pts) v.push_back(GlVertex{p.x(), p.y(), p.z(), 255, 40, 40, 255});
  viewport_->setLayer("selection", std::move(v), 3.0f * kPointScale, QMatrix4x4(), true);
}

void MainWindow::clearSelection(bool quiet) {
  (void)quiet;
  selection_.clear();
  if (viewport_ && viewport_->hasLayer("selection")) viewport_->removeLayer("selection");
}

void MainWindow::deleteSelected() {
  if (selection_.empty() && selectedMeasures_.empty() && selectedMeshes_.empty() && tableRemovePending_) {  // after a table scan: Del removes the table
    doRemoveTable();
    return;
  }
  if (selection_.empty() && !selectedMeasures_.empty()) {  // Del removes the selected measurement(s) first, then mesh objects
    deleteSelectedMeasurements();
    return;
  }
  if (selection_.empty() && !selectedMeshes_.empty()) {
    deleteSelectedMeshes();
    return;
  }
  if (selection_.empty() || !canEditNow()) return;
  edit::Selection sel = std::move(selection_);
  clearSelection(true);
  runEditTask("studio.task.delete", [this, sel = std::move(sel)](fox::app::TaskContext& ctx) -> TaskOutcome {
    ctx.progress(-1, "studio.stage.rebuild");
    return engine_.deleteSelection(sel);
  }, false);
}

void MainWindow::setColorMode(bool scanColour) {
  colorMode_ = scanColour ? ColorMode::Scan : ColorMode::Texture;
  actTexture_->setChecked(!scanColour);
  actScanColour_->setChecked(scanColour);
  settings_.view.colorMode = scanColour ? "scan" : "texture";
  saveSettings();
  seenModel_ = 0;
  scheduleRefresh();
}

// ---------------------------------------------------------------- base plane

namespace {
std::string fmt(double v, int dec = 0) { return QString::number(v, 'f', dec).toStdString(); }
}  // namespace

Eigen::Matrix4d MainWindow::planeScanTransform() const {
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  if (listing_)
    for (const auto& s : listing_->scans)
      if (s.id == planeScan_) T = s.transform;
  return T;
}

void MainWindow::doBasePlane() {
  if (!canEditNow()) return;
  const int id = singleSelectedScan();
  if (id < 0) return;
  planeScan_ = id;
  if (!planeDlg_) {
    planeDlg_ = new PlaneDialog(this, [this](const char* k) { return tr(k); });
    connect(planeDlg_, &PlaneDialog::refitRequested, this, [this] { fitPlaneNow(); });
    connect(planeDlg_, &PlaneDialog::nextRequested, this, [this] { planeStep(+1); });
    connect(planeDlg_, &PlaneDialog::prevRequested, this, [this] { planeStep(-1); });
    connect(planeDlg_, &PlaneDialog::modeChanged, this, [this](bool manual) { planeSetMode(manual); });
    connect(planeDlg_, &PlaneDialog::pickToggled, this, [this](bool on) { planeSetPicking(on); });
    connect(planeDlg_, &PlaneDialog::flipRequested, this, [this] { planeFlip(); });
    connect(planeDlg_, &PlaneDialog::applyRequested, this, [this] { applyPlane(); });
    connect(planeDlg_, &PlaneDialog::orientRequested, this, [this] { orientPlane(); });
    connect(planeDlg_, &PlaneDialog::tolerancesChanged, this, [this] {
      updatePlaneQuad();
      schedulePlanePreview();
    });
    connect(planeDlg_, &PlaneDialog::closedByUser, this, [this] { closePlane(); });
  }
  planeCands_ = {};
  planeSel_ = -1;
  planeFlip_ = false;
  planePicks_.clear();
  planeDlg_->show();
  planeDlg_->raise();
  tablePlaneUsed_ = tableRemovePending_;  // right after a table scan the tool opens with the learned plane (no new RANSAC)
  fitPlaneNow();
}

void MainWindow::planeShowCandidate(int i) {
  if (i < 0 || size_t(i) >= planeCands_.candidates.size()) return;
  planeSel_ = i;
  planeFlip_ = false;
  plane_ = planeCands_.candidates[size_t(i)].fit;
  planeShown_ = true;
  planeCandidateText();
  updatePlaneQuad();
  schedulePlanePreview();
}

void MainWindow::planeCandidateText() {
  if (!planeDlg_) return;
  planeDlg_->setHasPlane(planeShown_);
  const size_t n = planeCands_.candidates.size();
  if (planeSel_ < 0 || size_t(planeSel_) >= n) {
    planeDlg_->setCandidateText(n ? tr("studio.plane.noneSelected", {std::to_string(n)}) : QString(), n > 1);
    return;
  }
  const edit::PlaneCandidate& c = planeCands_.candidates[size_t(planeSel_)];
  std::string verdict;
  if (planeSel_ == planeCands_.chosen && planeCands_.rule()) verdict = tr("studio.plane.bgYes").toStdString();
  else if (c.eligible) verdict = tr("studio.plane.bgNearer").toStdString();
  else verdict = tr("studio.plane.bgNo", {fmt(100.0 * (1.0 - c.aboveFraction))}).toStdString();
  planeDlg_->setCandidateText(tr("studio.plane.cand", {std::to_string(planeSel_ + 1), std::to_string(n), std::to_string(c.fit.inliers), fmt(c.extentU),
                                                       fmt(c.extentV), fmt(c.cameraDistMm), fmt(100.0 * c.aboveFraction), verdict}),
                              n > 1);
}

void MainWindow::planeStep(int dir) {
  const int n = int(planeCands_.candidates.size());
  if (n < 1) return;
  planeShowCandidate(planeSel_ < 0 ? (dir > 0 ? 0 : n - 1) : (planeSel_ + dir + n) % n);
}

void MainWindow::planeSetMode(bool manual) {
  planeSetPicking(false);
  if (manual) {
    planeCands_ = {};
    planeSel_ = -1;
    planeShown_ = false;
    plane_ = {};
    planePicks_.clear();
    if (viewport_->hasLayer("plane")) viewport_->removeLayer("plane");
    if (viewport_->hasLayer("planePreview")) viewport_->removeLayer("planePreview");
    syncPlanePicks();
    planeCandidateText();
    planeDlg_->setPreviewText(QString());
    planeDlg_->setInfo(tr("studio.plane.manualHint"));
    planeDlg_->setPickText(tr("studio.plane.picked", {"0"}));
    planeSetPicking(true);
  } else {
    syncPlanePicks();
    fitPlaneNow();
  }
}

void MainWindow::planeSetPicking(bool on) {
  if (on == planePicking_) {
    if (planeDlg_) planeDlg_->setPicking(on);
    return;
  }
  if (on) {
    if (measureMode_) setMeasureMode(false);
    if (alignMode_) setAlignMode(false);
    setSelectShape(0);
    planePicking_ = true;
    viewport_->setPickMode(true);
    viewport_->setCursor(Qt::CrossCursor);
    buildPickIndex();
  } else {
    planePicking_ = false;
    if (!measureMode_ && !alignMode_) {
      viewport_->setPickMode(false);
      if (shape_ == 0) viewport_->setCursor(Qt::ArrowCursor);
    }
  }
  if (planeDlg_) planeDlg_->setPicking(on);
}

void MainWindow::syncPlanePicks() {
  if (!viewport_) return;
  if (planePicks_.empty() || !planeDlg_ || !planeDlg_->manualMode()) {
    if (viewport_->hasLayer("planePicks")) viewport_->removeLayer("planePicks");
    return;
  }
  const Eigen::Matrix4d T = planeScanTransform();
  std::vector<GlVertex> v;
  for (const auto& p : planePicks_) {
    const Eigen::Vector3d w = T.topLeftCorner<3, 3>() * p + T.topRightCorner<3, 1>();
    v.push_back(GlVertex{float(w.x()), float(w.y()), float(w.z()), 255, 220, 40, 255});
  }
  viewport_->setLayer("planePicks", std::move(v), 12.0f * kPointScale, QMatrix4x4(), true);
}

void MainWindow::onPlanePick(const QPointF& pos) {
  if (planeScan_ < 0 || !planeDlg_) return;
  Eigen::Vector3d w;
  std::string src;
  if (!pickAt(pos, &w, &src)) {
    report(jm::log::Level::Info, "studio.info.pickMiss");
    return;
  }
  const Eigen::Matrix4d T = planeScanTransform();
  const Eigen::Vector3d p = T.topLeftCorner<3, 3>().transpose() * (w - T.topRightCorner<3, 1>());  // session -> scan frame
  if (planePicks_.size() >= 3) {
    planePicks_.clear();  // a fourth click starts a new plane
    planeShown_ = false;
    planeFlip_ = false;
    if (viewport_->hasLayer("plane")) viewport_->removeLayer("plane");
    if (viewport_->hasLayer("planePreview")) viewport_->removeLayer("planePreview");
    planeDlg_->setHasPlane(false);
    planeDlg_->setPreviewText(QString());
  }
  planePicks_.push_back(p);
  syncPlanePicks();
  planeDlg_->setPickText(tr("studio.plane.picked", {std::to_string(planePicks_.size())}));
  if (planePicks_.size() < 3) return;
  auto fit = std::make_shared<edit::PlaneFit>();
  const std::array<Eigen::Vector3d, 3> a = {planePicks_[0], planePicks_[1], planePicks_[2]};
  const double tol = planeDlg_->fitTolMm();
  const int id = planeScan_;
  afterTask([this, a, tol, id, fit] {
    startTask("studio.task.fitPlane",
              [this, a, tol, id, fit](fox::app::TaskContext& ctx) { return engine_.planeFromScanPoints(id, a[0], a[1], a[2], tol, false, fit.get(), ctx); },
              [this, fit](const TaskOutcome& o) {
                ++planeFits_;
                if (!o.ok) {
                  planePicks_.clear();
                  syncPlanePicks();
                  if (planeDlg_) {
                    planeDlg_->setInfo(o.cancelled ? QString() : tr(o.key.c_str(), o.args));
                    planeDlg_->setPickText(tr("studio.plane.picked", {"0"}));
                  }
                  reportOutcome(o);
                  return;
                }
                plane_ = *fit;
                planeShown_ = true;
                planeFlip_ = false;
                if (planeDlg_) {
                  planeDlg_->setHasPlane(true);
                  planeDlg_->setInfo(tr("studio.plane.manualFound", {std::to_string(plane_.inliers), fmt(100.0 * plane_.aboveFraction)}));
                }
                updatePlaneQuad();
                schedulePlanePreview();
              });
  });
}

void MainWindow::planeFlip() {
  if (!planeShown_) return;
  plane_ = edit::flippedPlane(plane_);
  planeFlip_ = !planeFlip_;
  if (planeDlg_) planeDlg_->setInfo(tr("studio.plane.flipped", {planeFlip_ ? "1" : "0"}));
  updatePlaneQuad();
  schedulePlanePreview();
}

void MainWindow::fitPlaneNow() {
  if (planeScan_ < 0 || !canEditNow()) return;
  if (planeDlg_ && planeDlg_->manualMode()) return;
  if (tablePlaneUsed_) {  // the plane learned by the table initialisation, in this scan's frame; "Refit" runs the RANSAC as usual
    tablePlaneUsed_ = false;
    edit::PlaneFit lf;
    if (engine_.learnedTablePlane(planeScan_, &lf)) {
      edit::PlaneCandidate c;
      c.fit = lf;
      c.eligible = true;
      c.aboveFraction = lf.aboveFraction;
      c.extentU = 2 * lf.halfU;
      c.extentV = 2 * lf.halfV;
      planeCands_ = {};
      planeCands_.candidates = {c};
      planeCands_.chosen = 0;
      ++planeFits_;
      planeShowCandidate(0);
      if (planeDlg_) planeDlg_->setInfo(tr("studio.plane.learned", {std::to_string(lf.inliers), fmt(lf.rmsMm, 2)}));
      return;
    }
  }
  auto res = std::make_shared<edit::PlaneSearchResult>();
  edit::PlaneSearchParams sp;
  sp.inlierTolMm = planeDlg_ ? planeDlg_->fitTolMm() : 2.0;
  const int id = planeScan_;
  if (planeDlg_) planeDlg_->setBusy(true);
  startTask("studio.task.fitPlane", [this, id, sp, res](fox::app::TaskContext& ctx) { return engine_.findScanPlanes(id, sp, res.get(), ctx); },
            [this, res](const TaskOutcome& o) {
              if (planeDlg_) planeDlg_->setBusy(false);
              ++planeFits_;
              if (!o.ok) {
                planeCands_ = {};
                planeSel_ = -1;
                plane_ = {};
                planeShown_ = false;
                if (viewport_->hasLayer("plane")) viewport_->removeLayer("plane");
                if (viewport_->hasLayer("planePreview")) viewport_->removeLayer("planePreview");
                if (planeDlg_) {
                  planeDlg_->setInfo(o.cancelled ? QString() : tr(o.key.c_str(), o.args));
                  planeDlg_->setHasPlane(false);
                  planeDlg_->setCandidateText(QString(), false);
                  planeDlg_->setPreviewText(QString());
                }
                reportOutcome(o);
                return;
              }
              planeCands_ = *res;
              if (planeCands_.rule()) {
                planeShowCandidate(planeCands_.chosen);
              } else {  // nothing is a background: the candidates are drawn dim, no plane is selected (Remove stays disabled)
                planeSel_ = -1;
                plane_ = {};
                planeShown_ = false;
                planeFlip_ = false;
                if (viewport_->hasLayer("planePreview")) viewport_->removeLayer("planePreview");
                if (planeDlg_) planeDlg_->setPreviewText(QString());
                planeCandidateText();
                updatePlaneQuad();
              }
              if (!planeDlg_) return;
              const size_t n = planeCands_.candidates.size();
              if (planeCands_.rule()) {
                const edit::PlaneCandidate& c = planeCands_.candidates[size_t(planeCands_.chosen)];
                planeDlg_->setInfo(tr("studio.plane.chosen", {std::to_string(planeCands_.chosen + 1), std::to_string(n), fmt(c.cameraDistMm),
                                                              std::to_string(c.fit.inliers), fmt(c.extentU), fmt(c.extentV), fmt(100.0 * c.aboveFraction)}));
              } else {
                planeDlg_->setInfo(tr("studio.plane.noBackground", {std::to_string(planeCands_.bestGuess + 1), std::to_string(n)}));
              }
            });
}

void MainWindow::updatePlaneQuad() {
  if (!planeDlg_ || !listing_) return;
  if (!planeShown_ && planeCands_.candidates.empty()) {
    if (viewport_->hasLayer("plane")) viewport_->removeLayer("plane");
    return;
  }
  const Eigen::Matrix4d T = planeScanTransform();
  auto world = [&](const Eigen::Vector3d& p) { return Eigen::Vector3d(T.topLeftCorner<3, 3>() * p + T.topRightCorner<3, 1>()); };
  std::vector<GlVertex> v;
  auto quad = [&](const edit::PlaneFit& pf, double h, unsigned char r, unsigned char g, unsigned char b, unsigned char a) {
    const Eigen::Vector3d c = pf.centre + pf.normal * h;
    const Eigen::Vector3d u = pf.axisU * pf.halfU, w = pf.axisV * pf.halfV;
    const Eigen::Vector3d q[4] = {world(c - u - w), world(c + u - w), world(c + u + w), world(c - u + w)};
    for (int i : {0, 1, 2, 0, 2, 3}) v.push_back(GlVertex{float(q[i].x()), float(q[i].y()), float(q[i].z()), r, g, b, a});
  };
  // the other candidates dim and grey, the selected one (with its flip) blue, the removal height orange
  for (size_t i = 0; i < planeCands_.candidates.size(); ++i)
    if (int(i) != planeSel_) quad(planeCands_.candidates[i].fit, 0.0, 190, 190, 190, 38);
  if (planeShown_) {
    quad(plane_, 0.0, 60, 140, 255, 120);
    if (planeDlg_->tolAboveMm() > 0.05) quad(plane_, planeDlg_->tolAboveMm(), 255, 170, 40, 70);
  }
  viewport_->setTriangles("plane", std::move(v));
}

edit::PlaneRemoveParams MainWindow::planeRemoveParams() const {
  edit::PlaneRemoveParams p;
  p.origin = plane_.origin;
  p.normal = plane_.normal;
  p.tolAboveMm = planeDlg_->tolAboveMm();
  p.tolBelowMm = planeDlg_->tolBelowMm();
  p.keepOnlyCluster = planeDlg_->keepCluster();
  return p;
}

// Recomputes the removal preview shortly after the last change (the cluster rule costs a second on a big scan); the red points
// are what the rule deletes, the numbers are exact. A newer change invalidates a running preview.
void MainWindow::schedulePlanePreview() {
  ++planePreviewGen_;
  if (!planeShown_ || !planeDlg_) return;
  if (!planePreviewTimer_) {
    planePreviewTimer_ = new QTimer(this);
    planePreviewTimer_->setSingleShot(true);
    connect(planePreviewTimer_, &QTimer::timeout, this, [this] { runPlanePreview(); });
  }
  if (planePreviewRunning_) runner_.cancel();  // the running one is outdated
  planePreviewTimer_->start(220);
}

void MainWindow::runPlanePreview() {
  if (!planeShown_ || !planeDlg_ || !planeDlg_->isVisible() || planeScan_ < 0) return;
  if (runner_.busy()) {  // wait for the other task (or the cancelled outdated preview) to finish
    planePreviewTimer_->start(150);
    return;
  }
  const int gen = planePreviewGen_;
  const edit::PlaneRemoveParams p = planeRemoveParams();
  const int id = planeScan_;
  auto pv = std::make_shared<edit::PlanePreview>();
  planePreviewRunning_ = true;
  startTask("studio.task.planePreview", [this, id, p, pv](fox::app::TaskContext& ctx) { return engine_.previewBasePlane(id, p, 150000, pv.get(), ctx); },
            [this, gen, pv](const TaskOutcome& o) {
              planePreviewRunning_ = false;
              if (gen != planePreviewGen_ || !planeShown_ || !planeDlg_) return;  // outdated
              if (!o.ok) {
                if (viewport_->hasLayer("planePreview")) viewport_->removeLayer("planePreview");
                planeDlg_->setPreviewText(o.cancelled ? QString() : tr(o.key.c_str(), o.args));
                return;
              }
              ++planePreviews_;
              planePreviewRemoved_ = pv->removed;
              planePreviewKept_ = pv->kept;
              planePreviewMs_ = pv->ms;
              if (pv->removedPoints.empty()) {
                if (viewport_->hasLayer("planePreview")) viewport_->removeLayer("planePreview");
              } else {
                std::vector<GlVertex> v;
                v.reserve(pv->removedPoints.size());
                for (const auto& q : pv->removedPoints) v.push_back(GlVertex{q.x(), q.y(), q.z(), 255, 40, 40, 255});
                viewport_->setLayer("planePreview", std::move(v), 3.0f * kPointScale, QMatrix4x4(), true);
              }
              const double pct = pv->total ? 100.0 * double(pv->removed) / double(pv->total) : 0.0;
              planeDlg_->setPreviewText(tr("studio.plane.preview", {std::to_string(pv->removed), fmt(pct, 1), std::to_string(pv->kept)}));
            });
}

void MainWindow::applyPlane() {
  if (!planeShown_ || planeScan_ < 0) return;
  if (planePreviewRunning_) runner_.cancel();
  afterTask([this] {
    if (!planeShown_ || planeScan_ < 0 || !canEditNow()) return;
    const edit::PlaneRemoveParams p = planeRemoveParams();
    const int id = planeScan_;
    closePlane();
    runEditTask("studio.task.basePlane", [this, id, p](fox::app::TaskContext& ctx) { return engine_.removeBasePlane(id, p, nullptr, ctx); }, true);
  });
}

void MainWindow::orientPlane() {
  if (!planeShown_ || planeScan_ < 0) return;
  if (planePreviewRunning_) runner_.cancel();
  afterTask([this] {
    if (!planeShown_ || planeScan_ < 0 || !canEditNow()) return;
    const edit::PlaneRemoveParams p = planeRemoveParams();
    const int id = planeScan_;
    clearSelection(true);
    const auto t0 = std::chrono::steady_clock::now();
    startTask("studio.task.orient", [this, id, p](fox::app::TaskContext& ctx) { return engine_.orientByPlane(id, p, ctx); },
              [this, t0](const TaskOutcome& o) {
                lastEditMs_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (o.ok) report(jm::log::Level::Info, o.key, o.args);
                else reportOutcome(o);
                seenModel_ = 0;
                seenListing_ = 0;
                ++editTasksDone_;
                ++planeOrients_;
                // the scans moved: the plane quad and the preview points follow once the new listing is in
                QTimer::singleShot(250, this, [this] {
                  if (!planeShown_) return;
                  updatePlaneQuad();
                  syncPlanePicks();
                  schedulePlanePreview();
                  fitView();  // look at the oriented scene (Z up) from the front and above
                  CameraView cv = viewport_->view();
                  const QVector3D d = cv.eye - cv.center;
                  cv.eye = cv.center + QVector3D(0.f, -0.7f, 0.7f) * d.length();
                  cv.up = QVector3D(0, 0, 1);
                  viewport_->setView(cv);
                });
              });
  });
}

void MainWindow::closePlane() {
  planeShown_ = false;
  ++planePreviewGen_;
  if (planePreviewRunning_) runner_.cancel();
  planePicks_.clear();
  planeCands_ = {};
  planeSel_ = -1;
  planeFlip_ = false;
  planeSetPicking(false);
  if (viewport_) {
    for (const char* k : {"plane", "planePreview", "planePicks"})
      if (viewport_->hasLayer(k)) viewport_->removeLayer(k);
  }
  if (planeDlg_ && planeDlg_->isVisible()) planeDlg_->hide();
}

// ---------------------------------------------------------------- headless self test (--edit-smoke DIR)

namespace {
bool sameScanData(const std::vector<fox::app::ScanData>& a, const std::vector<fox::app::ScanData>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].id != b[i].id || a[i].frames.size() != b[i].frames.size() || a[i].name != b[i].name || a[i].visible != b[i].visible) return false;
    for (size_t k = 0; k < a[i].frames.size(); ++k) {
      const auto &f = a[i].frames[k], &g = b[i].frames[k];
      if (f.points != g.points || f.normals != g.normals || f.colors != g.colors || f.pose != g.pose) return false;
    }
  }
  return true;
}
size_t pointsOf(const std::vector<fox::app::ScanData>& s) {
  size_t n = 0;
  for (const auto& sc : s)
    for (const auto& f : sc.frames) n += f.points.size();
  return n;
}
double msSince(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
}  // namespace

// Runs one step per timer tick; returns true when the whole sequence has finished (or failed: finishRun(1) was called).
bool MainWindow::editSmokeStep() {
  if (editSmokeDone_) return true;
  auto fail = [&](const char* why) {
    std::fprintf(stderr, "edit-smoke: FAILED: %s\n", why);
    editSmokeDone_ = true;
    finishRun(1);
    return true;
  };
  if (projectFailures_ > 0) return fail("a project operation failed");
  if (runner_.busy() || regionFuture_.valid()) return false;
  auto shot = [&](const char* suffix) {
    if (opt_.shotPath.empty()) return;
    const std::string& p = opt_.shotPath;
    const auto dot = p.rfind('.');
    const std::string f = (dot == std::string::npos ? p : p.substr(0, dot)) + suffix;
    grab().save(QString::fromStdString(f));
    std::printf("shot: %s\n", f.c_str());
  };
  const std::string dir = opt_.editSmokeDir + "/smoke.foxproj";
  switch (editStage_) {
    case 0: {
      editSmokePoints_ = pointsOf(engine_.snapshotScans());
      if (editSmokePoints_ == 0) return fail("no scan data to edit");
      editSmokeOriginal_ = engine_.snapshotScans();
      std::filesystem::create_directories(opt_.editSmokeDir);
      std::filesystem::remove_all(dir);
      std::printf("edit-smoke: %zu points in %zu scans\n", editSmokePoints_, editSmokeOriginal_.size());
      if (!projectOpAllowed(false)) return fail("save not allowed in this state");
      editSmokeT_ = std::chrono::steady_clock::now();
      saveProjectTo(dir);
      editStage_ = 1;
      return false;
    }
    case 1: {
      if (projectSaves_ < 1) return fail("save did not complete");
      if (projectModified()) return fail("project still modified after save");
      smokeSaveMs_ = msSince(editSmokeT_);
      smokeLoadsBefore_ = projectLoads_;
      editSmokeT_ = std::chrono::steady_clock::now();
      openProject(dir);
      editStage_ = 2;
      return false;
    }
    case 2: {
      if (projectLoads_ <= smokeLoadsBefore_) return false;  // the load applies on the next tick after the task
      smokeReopenMs_ = msSince(editSmokeT_);
      if (!sameScanData(engine_.snapshotScans(), editSmokeOriginal_)) return fail("reopened project differs from the saved data");
      if (projectModified()) return fail("freshly opened project reports unsaved changes");
      std::printf("edit-smoke: save %.0f ms, reopen %.0f ms, round trip identical, title '%s'\n", smokeSaveMs_, smokeReopenMs_, projectTitle().toStdString().c_str());
      editStage_ = 3;
      return false;
    }
    case 3: {  // lasso over the middle of the viewport
      fitView();
      const double w = viewport_->width(), h = viewport_->height();
      QVector<QPointF> poly;
      for (int i = 0; i < 64; ++i) {
        const double a = 2 * M_PI * i / 64;
        poly.push_back(QPointF(w * 0.5 + w * 0.18 * std::cos(a), h * 0.5 + h * 0.22 * std::sin(a)));
      }
      regionsDone_ = 0;
      // the real mouse path: Ctrl + left drag along the polygon, delivered to the viewport as Qt mouse events
      setSelectShape(1);
      auto send = [&](QEvent::Type t, const QPointF& p, Qt::MouseButtons b) {
        QMouseEvent ev(t, p, viewport_->mapToGlobal(p), Qt::LeftButton, b, Qt::ControlModifier);
        QApplication::sendEvent(viewport_, &ev);
      };
      send(QEvent::MouseButtonPress, poly.first(), Qt::LeftButton);
      for (const QPointF& q : poly) send(QEvent::MouseMove, q, Qt::LeftButton);
      send(QEvent::MouseButtonRelease, poly.last(), Qt::NoButton);
      editStage_ = 4;
      return false;
    }
    case 4: {
      if (regionsDone_ < 1) return false;
      if (selection_.empty()) return fail("lasso selected nothing");
      editSmokeSelected_ = selection_.count();
      std::printf("edit-smoke: lasso selected %zu of %zu points in %.0f ms (all cores, incl. highlight points)\n", editSmokeSelected_, editSmokePoints_, lastRegionMs_);
      editStage_ = 5;
      return false;
    }
    case 5: {
      editSmokeT_ = std::chrono::steady_clock::now();
      editStage_ = 17;
      return false;
    }
    case 17: {
      if (msSince(editSmokeT_) < 500) return false;  // let the highlight render
      shot("_lasso.png");
      editTasksDone_ = 0;
      deleteSelected();
      editStage_ = 6;
      return false;
    }
    case 6: {
      if (editTasksDone_ < 1) return false;
      const size_t now = pointsOf(engine_.snapshotScans());
      std::printf("edit-smoke: delete %zu points -> %zu left, %.0f ms incl. display rebuild\n", editSmokeSelected_, now, lastEditMs_);
      if (now != editSmokePoints_ - editSmokeSelected_) return fail("point count after delete is wrong");
      if (projectTitle().endsWith("*") == false) return fail("project not marked modified after delete");
      editTasksDone_ = 0;
      doUndo();
      editStage_ = 7;
      return false;
    }
    case 7: {
      if (editTasksDone_ < 1) return false;
      std::printf("edit-smoke: undo %.0f ms\n", lastEditMs_);
      if (!sameScanData(engine_.snapshotScans(), editSmokeOriginal_)) return fail("undo did not restore the data exactly");
      editStage_ = 8;
      return false;
    }
    case 8: {  // base plane of the first scan
      selectedScans_ = {engine_.snapshotScans().front().id};
      planeFits_ = 0;
      editSmokeT_ = std::chrono::steady_clock::now();
      doBasePlane();
      editStage_ = 9;
      return false;
    }
    case 9: {
      if (planeFits_ < 1) return false;
      if (!planeShown_) {
        std::printf("edit-smoke: no base plane found in this scan (not an error for scans without a dominant plane)\n");
        editStage_ = 12;
        return false;
      }
      std::printf("edit-smoke: plane fit %.0f ms: %d of %d points, rms %.2f mm\n", msSince(editSmokeT_), plane_.inliers, plane_.total, plane_.rmsMm);
      editStage_ = 10;
      editSmokeT_ = std::chrono::steady_clock::now();
      QTimer::singleShot(600, this, [this] { editStage_ = 11; });
      return false;
    }
    case 10: return false;  // waiting for the plane quad to render
    case 11: {
      shot("_plane.png");
      editTasksDone_ = 0;
      applyPlane();
      editStage_ = 13;
      return false;
    }
    case 13: {
      if (editTasksDone_ < 1) return false;
      const size_t now = pointsOf(engine_.snapshotScans());
      std::printf("edit-smoke: base plane removal: %zu -> %zu points (%.1f %% removed), %.0f ms\n", editSmokePoints_, now,
                  100.0 * double(editSmokePoints_ - now) / double(editSmokePoints_), lastEditMs_);
      editStage_ = 14;
      editSmokeT_ = std::chrono::steady_clock::now();
      QTimer::singleShot(800, this, [this] { editStage_ = 15; });
      return false;
    }
    case 14: return false;
    case 15: {
      shot("_planeremoved.png");
      editTasksDone_ = 0;
      doUndo();
      editStage_ = 16;
      return false;
    }
    case 16: {
      if (editTasksDone_ < 1) return false;
      if (!sameScanData(engine_.snapshotScans(), editSmokeOriginal_)) return fail("undo of the base plane removal did not restore the data");
      std::printf("edit-smoke: base plane undo restored the data exactly\n");
      editStage_ = 12;
      return false;
    }
    case 12: {
      std::printf("edit-smoke: OK\n");
      editSmokeDone_ = true;
      return true;
    }
    default: return true;
  }
}

}  // namespace fox::studio
