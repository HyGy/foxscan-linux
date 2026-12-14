// MainWindow: actions, project (new / open / save / import), export and settings.
#include <QAction>
#include <QApplication>
#include <QFileDialog>
#include <QLabel>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QPushButton>
#include <QTabBar>
#include <QToolButton>
#include <filesystem>

#include "app/export_task.h"
#include "app/raw_recorder.h"
#include "main_window.h"
#include "theme.h"

namespace fs = std::filesystem;
using fox::app::Action;
using fox::app::Phase;
using fox::app::TaskOutcome;

namespace fox::studio {

namespace {
TaskOutcome toOutcome(const fox::exp::Status& st) {
  if (st.ok) return TaskOutcome::success();
  if (st.cancelled) return TaskOutcome::cancel();
  return TaskOutcome::error(st.key, st.args);
}
}  // namespace

// ---------------------------------------------------------------- actions

void MainWindow::createActions() {
  auto mk = [&](const char* key, const char* tip, auto slot, Glyph g, bool useGlyph, const QKeySequence& ks = QKeySequence(), bool checkable = false) {
    auto* a = new QAction(this);
    a->setProperty("key", key);
    if (tip) a->setProperty("tip", tip);
    if (useGlyph) a->setIcon(glyphIcon(g));
    if (!ks.isEmpty()) a->setShortcut(ks);
    a->setCheckable(checkable);
    connect(a, &QAction::triggered, this, slot);
    return a;
  };
  actNew_ = mk("studio.act.new", nullptr, [this] { doNewProject(); }, Glyph::Fit, false, QKeySequence::New);
  actOpen_ = mk("app.btn.openProject", nullptr, [this] { doOpenDialog(); }, Glyph::Fit, false, QKeySequence::Open);
  actSave_ = mk("app.btn.saveProject", nullptr, [this] { doSave(false); }, Glyph::Fit, false, QKeySequence::Save);
  actSaveAs_ = mk("app.btn.saveProjectAs", nullptr, [this] { doSave(true); }, Glyph::Fit, false, QKeySequence::SaveAs);
  actImport_ = mk("studio.act.import", "studio.tip.import", [this] { doImport(); }, Glyph::Import, true);
  actExport_ = mk("app.btn.export", "studio.tip.export", [this] { doExport(); }, Glyph::Export, true, QKeySequence(Qt::CTRL | Qt::Key_E));
  actSettings_ = mk("app.btn.settings", nullptr, [this] { showSettings(); }, Glyph::Fit, false);
  actUndo_ = mk("studio.act.undo", "studio.tip.undo", [this] { doUndo(); }, Glyph::Undo, true, QKeySequence(Qt::CTRL | Qt::Key_Z));
  actRedo_ = mk("studio.act.redo", "studio.tip.redo", [this] { doRedo(); }, Glyph::Redo, true, QKeySequence(Qt::CTRL | Qt::Key_Y));
  actRedo_->setShortcuts({QKeySequence(Qt::CTRL | Qt::Key_Y), QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_Z)});
  actLasso_ = mk("studio.act.lasso", "studio.tool.lasso", [this] { setSelectShape(actLasso_->isChecked() ? 1 : 0); }, Glyph::Lasso, true, QKeySequence(), true);
  actRect_ = mk("studio.act.rect", "studio.tool.select", [this] { setSelectShape(actRect_->isChecked() ? 2 : 0); }, Glyph::Select, true, QKeySequence(), true);
  actClearSel_ = mk("studio.act.clearSel", nullptr, [this] { clearSelection(); }, Glyph::Fit, false);
  actDelSel_ = mk("studio.act.deleteSel", "studio.tool.delete", [this] { deleteSelected(); }, Glyph::Trash, true, QKeySequence(Qt::Key_Delete));
  actPlane_ = mk("studio.act.plane", "studio.tool.table", [this] { doBasePlane(); }, Glyph::Laptop, true);
  actExcess_ = mk("studio.act.excess", "studio.tip.excess", [this] { doDeleteExcess(); }, Glyph::Fit, false);
  actFrames_ = mk("studio.act.frames", "studio.tip.frames", [this] { doFrames(); }, Glyph::Fit, false);
  actCopyScan_ = mk("studio.act.copyScan", "studio.tip.copy", [this] { doCopyScan(); }, Glyph::Copy, true);
  actDeleteScan_ = mk("studio.act.deleteScan", "studio.tip.deleteScan", [this] { doDeleteScan(); }, Glyph::Trash, true);
  actToggleVis_ = mk("studio.act.toggleVis", "studio.tip.eye", [this] { toggleVisibleSelected(); }, Glyph::Eye, true);
  actFront_ = mk("studio.act.frontOnly", "studio.tip.frontOnly", [] {}, Glyph::Fit, false, QKeySequence(), true);
  actTexture_ = mk("studio.act.colorTexture", "studio.tip.colorTexture", [this] { setColorMode(false); }, Glyph::Fit, false, QKeySequence(), true);
  actScanColour_ = mk("studio.act.colorScan", "studio.tip.colorScan", [this] { setColorMode(true); }, Glyph::Fit, false, QKeySequence(), true);
  actFull_ = mk("studio.act.fullscreen", nullptr, [this] { toggleFullScreen(); }, Glyph::Fit, false, QKeySequence(Qt::Key_F11), true);
  actTexture_->setChecked(settings_.view.colorMode != "scan");
  actScanColour_->setChecked(settings_.view.colorMode == "scan");
  colorMode_ = settings_.view.colorMode == "scan" ? ColorMode::Scan : ColorMode::Texture;
  actMeshSolid_ = mk("studio.act.meshSolid", "studio.tip.meshDisplay", [this] { setMeshDisplay(MeshDisplay::Solid); }, Glyph::Fit, false, QKeySequence(), true);
  actMeshWire_ = mk("studio.act.meshWire", "studio.tip.meshDisplay", [this] { setMeshDisplay(MeshDisplay::Wire); }, Glyph::Fit, false, QKeySequence(), true);
  actMeshSolidWire_ = mk("studio.act.meshSolidWire", "studio.tip.meshDisplay", [this] { setMeshDisplay(MeshDisplay::SolidWire); }, Glyph::Fit, false, QKeySequence(), true);
  actMeshPoints_ = mk("studio.act.meshPoints", "studio.tip.meshDisplay", [this] { setMeshDisplay(MeshDisplay::Points); }, Glyph::Fit, false, QKeySequence(), true);
  actMeshSolid_->setChecked(true);
  actMeshCull_ = mk("studio.act.meshCull", "studio.tip.meshCull", [this] { viewport_->setMeshCullBack(actMeshCull_->isChecked()); }, Glyph::Fit, false, QKeySequence(), true);
  actMeshBack_ = mk("studio.act.meshBack", "studio.tip.meshBack", [this] { viewport_->setMeshHighlightBack(actMeshBack_->isChecked()); }, Glyph::Fit, false, QKeySequence(), true);
  actMeshBlue_ = mk("studio.act.meshBlue", "studio.tip.meshColor", [this] { setMeshColour(0); }, Glyph::Fit, false, QKeySequence(), true);
  actMeshGrey_ = mk("studio.act.meshGrey", "studio.tip.meshColor", [this] { setMeshColour(1); }, Glyph::Fit, false, QKeySequence(), true);
  actMeshBlue_->setChecked(true);
  actMeasure_ = mk("studio.act.measure", "studio.tool.measure", [this] { setMeasureMode(actMeasure_->isChecked()); }, Glyph::Ruler, true, QKeySequence(), true);
  actAlign_ = mk("studio.act.align", "studio.tool.align", [this] { setAlignMode(actAlign_->isChecked()); }, Glyph::Align, true, QKeySequence(), true);
  actClearMeasure_ = mk("studio.act.clearMeasure", "studio.tip.clearMeasure", [this] { clearMeasurements(); }, Glyph::Fit, false);
}

void MainWindow::rebuildRecentMenu() {
  recentMenu_->clear();
  for (const std::string& p : settings_.scan.recentProjects) {
    QAction* a = recentMenu_->addAction(QString::fromStdString(fs::path(p).filename().string()) + "   " + QString::fromStdString(p));
    connect(a, &QAction::triggered, this, [this, p] {
      if (projectModified()) askUnsaved([this, p] { openProject(p); });
      else openProject(p);
    });
  }
  recentMenu_->setEnabled(!settings_.scan.recentProjects.empty());
}

void MainWindow::rememberRecent(const std::string& dir) {
  auto& r = settings_.scan.recentProjects;
  r.erase(std::remove(r.begin(), r.end(), dir), r.end());
  r.insert(r.begin(), dir);
  if (r.size() > 10) r.resize(10);
  saveSettings();
  rebuildRecentMenu();
}

void MainWindow::applyTurntableConfig() {
  if (!engineReady_) return;
  fox::fusion::TurntableParams tp;
  const auto& t = settings_.turntable;
  tp.enabled = t.enabled;
  tp.tolUpMm = t.tolUpMm;
  tp.tolDownMm = t.tolDownMm;
  tp.radiusMm = t.radiusMm;
  tp.baseTolMm = t.baseTolMm;
  engine_.setTurntableConfig(session_.mode() == fox::app::ScanMode::Table, tp);
}

// ---------------------------------------------------------------- state helpers

bool MainWindow::projectModified() const { return session_.hasData() && (engine_.revision() != savedRevision_ || meshes_.revision() != savedMeshRev_); }

bool MainWindow::projectOpAllowed(bool open) const {
  if (runner_.busy() || session_.exporting() || regionFuture_.valid()) return false;
  const Phase p = session_.phase();
  if (open) return p == Phase::Disconnected || p == Phase::Preview || p == Phase::Review;
  return session_.hasData() && (p == Phase::Disconnected || p == Phase::Preview || p == Phase::Review || p == Phase::Paused);
}

QString MainWindow::projectTitle() const {
  QString name = projectName_.empty() ? tr("studio.title.untitled") : QString::fromStdString(projectName_);
  if (projectModified()) name += "*";
  return name;
}

void MainWindow::askUnsaved(std::function<void()> proceed) {
  QMessageBox box(this);
  box.setWindowTitle(tr("app.project.unsavedTitle"));
  box.setText(tr("app.project.unsavedText"));
  box.setIcon(QMessageBox::Question);
  QPushButton* save = box.addButton(tr("action.save"), QMessageBox::AcceptRole);
  QPushButton* discard = box.addButton(tr("app.btn.dontSave"), QMessageBox::DestructiveRole);
  box.addButton(tr("action.cancel"), QMessageBox::RejectRole);
  box.exec();
  if (box.clickedButton() == static_cast<QAbstractButton*>(save)) {
    if (!projectDir_.empty()) saveProjectTo(projectDir_, proceed);
    else chooseSaveFolder([this, proceed](const std::string& dir) { saveProjectTo(dir, proceed); });
  } else if (box.clickedButton() == static_cast<QAbstractButton*>(discard)) {
    proceed();
  }
}

// ---------------------------------------------------------------- new / open / save / import

void MainWindow::doNewProject() {
  if (session_.phase() == Phase::Scanning || session_.phase() == Phase::Optimising || session_.phase() == Phase::Connecting || runner_.busy()) {
    report(jm::log::Level::Warn, "app.error.notNow");
    return;
  }
  if (projectModified()) askUnsaved([this] { newProjectNow(); });
  else newProjectNow();
}

void MainWindow::newProjectNow() {
  clearSelection(true);
  closePlane();
  if (session_.can(Action::Reset)) session_.apply(Action::Reset, true);
  engine_.reset();
  if (engineReady_) engine_.setPhase(fox::app::EnginePhase::Preview);
  scene_.reset(*viewport_);
  seenModel_ = 0;
  shownPoints_ = 0;
  cameraPlaced_ = false;
  projectName_.clear();
  projectDir_.clear();
  savedRevision_ = engine_.revision();
  meshes_.clear();
  savedMeshRev_ = meshes_.revision();
  selectedMeshes_.clear();
  clearMeasurements();
  selectedScans_.clear();
  report(jm::log::Level::Info, "studio.info.newProject");
}

void MainWindow::doOpenDialog() {
  if (!projectOpAllowed(true)) {
    report(jm::log::Level::Warn, "app.error.notNow");
    return;
  }
  auto choose = [this] {
    const QString start = !projectDir_.empty() ? QString::fromStdString(fs::path(projectDir_).parent_path().string()) : QString::fromStdString(settings_.scan.exportDir);
    const QString dir = QFileDialog::getExistingDirectory(this, tr("app.project.dialogOpen"), start);
    if (!dir.isEmpty()) openProject(dir.toStdString());
  };
  if (projectModified()) askUnsaved(choose);
  else choose();
}

void MainWindow::openProject(const std::string& dir) {
  if (!projectOpAllowed(true)) {
    report(jm::log::Level::Warn, "app.error.notNow");
    return;
  }
  auto proj = std::make_shared<fox::project::Project>();
  auto t0 = std::make_shared<std::chrono::steady_clock::time_point>(std::chrono::steady_clock::now());
  startTask("app.task.openProject",
            [dir, proj](fox::app::TaskContext& ctx) -> TaskOutcome {
              ctx.progress(0.0, "project.stage.manifest");
              return toOutcome(fox::project::load(dir, *proj, [&ctx](double f, const char* stage) {
                ctx.progress(f, stage);
                return !ctx.cancelled();
              }));
            },
            [this, dir, proj, t0](const TaskOutcome& o) {
              if (!o.ok) {
                ++projectFailures_;
                reportOutcome(o);
                return;
              }
              projectLoadMs_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - *t0).count();
              applyLoadedProject(dir, std::move(*proj));
            });
}

void MainWindow::applyLoadedProject(const std::string& dir, fox::project::Project&& p) {
  if (!projectOpAllowed(true)) {  // the state changed while loading
    ++projectFailures_;
    report(jm::log::Level::Warn, "app.error.notNow");
    return;
  }
  clearSelection(true);
  closePlane();
  if (session_.can(Action::Reset)) session_.apply(Action::Reset, true);
  const bool hand = p.settings.scanMode == "hand";
  if (session_.setMode(hand ? fox::app::ScanMode::Hand : fox::app::ScanMode::Table)) {
    QSignalBlocker b(modeTabs_);
    modeTabs_->setCurrentIndex(hand ? 0 : 1);
  }
  applyTurntableConfig();
  int frames = 0;
  for (const auto& s : p.scans) frames += static_cast<int>(s.frames.size());
  const size_t scans = p.scans.size();
  std::vector<fox::app::MeshObject> meshObjects = std::move(p.meshes);
  const int meshNext = p.nextMeshId;
  const std::vector<std::string> meshWarnings = p.meshWarnings;
  restoreProjectCalibration(p);
  const std::string name = p.name.empty() ? fs::path(dir).stem().string() : p.name;
  const auto r = engine_.loadScans(std::move(p.scans), p.nextScanId);
  if (!r.ok) {
    ++projectFailures_;
    report(jm::log::Level::Warn, r.errorKey);
    return;
  }
  engine_.setPhase(fox::app::EnginePhase::Preview);
  projectName_ = name;
  projectDir_ = dir;
  savedRevision_ = engine_.revision();
  ++projectLoads_;
  scene_.reset(*viewport_);
  seenModel_ = 0;
  seenListing_ = 0;
  cameraPlaced_ = false;
  meshes_.load(std::move(meshObjects), meshNext);
  savedMeshRev_ = meshes_.revision();
  selectedMeshes_.clear();
  clearMeasurements();
  for (const std::string& w : meshWarnings) report(jm::log::Level::Warn, "studio.warn.meshSkipped", {w});
  selectedScans_.clear();
  rememberRecent(dir);
  report(jm::log::Level::Info, "app.info.projectOpened", {name, std::to_string(scans), std::to_string(frames)});
  modeTabs_->setCurrentIndex(2);  // an opened project is for editing
}

void MainWindow::chooseSaveFolder(std::function<void(const std::string&)> done) {
  const QString start = !projectDir_.empty() ? QString::fromStdString(projectDir_) : QString::fromStdString(settings_.scan.exportDir);
  QString p = QFileDialog::getSaveFileName(this, tr("app.project.dialogSave"), start, tr("app.project.filter") + " (*" + fox::project::kFolderExtension + ")");
  if (p.isEmpty()) return;
  std::string dir = p.toStdString();
  if (fs::path(dir).extension() != fox::project::kFolderExtension) dir += fox::project::kFolderExtension;
  done(dir);
}

void MainWindow::doSave(bool saveAs) {
  if (!projectOpAllowed(false)) {
    report(jm::log::Level::Warn, session_.hasData() ? "app.error.notNow" : "app.project.noData");
    return;
  }
  if (!saveAs && !projectDir_.empty()) {
    saveProjectTo(projectDir_);
    return;
  }
  chooseSaveFolder([this](const std::string& dir) { saveProjectTo(dir); });
}

void MainWindow::saveProjectTo(const std::string& dir, std::function<void()> afterOk) {
  if (!projectOpAllowed(false)) {
    report(jm::log::Level::Warn, "app.error.notNow");
    return;
  }
  const uint64_t rev = engine_.revision();  // read before the copy: a later change shows as modified
  const uint64_t meshRev = meshes_.revision();
  const std::vector<fox::app::MeshObject> meshObjects = meshes_.objects();
  const int nextMesh = meshes_.nextId();
  const std::string mode = session_.mode() == fox::app::ScanMode::Hand ? "hand" : "table";
  const std::string calib = opt_.calibOverride.empty() ? settings_.scan.calibrationFile : opt_.calibOverride;
  std::string calibText, calibSn;  // the calibration the scans were made with travels inside the project (calib.txt)
  fillProjectCalibration(&calibText, &calibSn);
  startTask("app.task.saveProject",
            [this, dir, mode, calib, calibText, calibSn, meshObjects, nextMesh](fox::app::TaskContext& ctx) -> TaskOutcome {
              ctx.progress(0.0, "project.stage.prepare");
              fox::project::Project p;
              p.name = fs::path(dir).stem().string();
              p.settings.scanMode = mode;
              p.settings.calibrationFile = calib;
              p.calibrationText = calibText;
              p.calibrationSn = calibSn;
              p.scans = engine_.snapshotScans(&p.nextScanId);
              p.meshes = meshObjects;
              p.nextMeshId = nextMesh;
              return toOutcome(fox::project::save(dir, p, [&ctx](double f, const char* stage) {
                ctx.progress(f, stage);
                return !ctx.cancelled();
              }));
            },
            [this, dir, rev, meshRev, afterOk = std::move(afterOk)](const TaskOutcome& o) {
              if (o.ok) {
                savedMeshRev_ = meshRev;
                projectDir_ = dir;
                projectName_ = fs::path(dir).stem().string();
                savedRevision_ = rev;
                ++projectSaves_;
                report(jm::log::Level::Info, "app.info.projectSaved", {dir});
                rememberRecent(dir);
                if (afterOk) afterOk();
              } else {
                ++projectFailures_;
                if (o.cancelled) report(jm::log::Level::Info, "app.info.projectCancelled");
                else reportOutcome(o);
              }
            });
}

void MainWindow::doImport() {
  if (!projectOpAllowed(true)) {
    report(jm::log::Level::Warn, "app.error.notNow");
    return;
  }
  const QString dir = QFileDialog::getExistingDirectory(this, tr("studio.import.dialog"), QString::fromStdString(settings_.scan.exportDir));
  if (!dir.isEmpty()) importFrom(dir.toStdString());
}

void MainWindow::importFrom(const std::string& dir) {
  if (!projectOpAllowed(true)) {
    report(jm::log::Level::Warn, "app.error.notNow");
    return;
  }
  auto proj = std::make_shared<fox::project::Project>();
  startTask("studio.task.import",
            [dir, proj](fox::app::TaskContext& ctx) -> TaskOutcome {
              ctx.progress(0.0, "project.stage.manifest");
              return toOutcome(fox::project::load(dir, *proj, [&ctx](double f, const char* stage) {
                ctx.progress(f, stage);
                return !ctx.cancelled();
              }));
            },
            [this, dir, proj](const TaskOutcome& o) {
              if (!o.ok) {
                reportOutcome(o);
                return;
              }
              const size_t scans = proj->scans.size();
              int frames = 0;
              for (const auto& s : proj->scans) frames += static_cast<int>(s.frames.size());
              const auto r = engine_.importScans(std::move(proj->scans));
              if (!r.ok) {
                report(jm::log::Level::Warn, r.errorKey);
                return;
              }
              if (session_.phase() == Phase::Disconnected || session_.phase() == Phase::Preview) engine_.setPhase(fox::app::EnginePhase::Preview);
              report(jm::log::Level::Info, "studio.info.imported", {fs::path(dir).stem().string(), std::to_string(scans), std::to_string(frames)});
            });
}

// ---------------------------------------------------------------- export

void MainWindow::doExport() {
  if (!session_.can(Action::Export) || runner_.busy()) {
    report(jm::log::Level::Warn, "app.error.notNow");
    return;
  }
  if (selectedMeshes_.size() == 1 && selectedScans_.empty()) {  // a mesh object is exported as it is, without remeshing
    exportMeshObject();
    return;
  }
  const std::vector<int> ids = selectedScanIds();
  QString scope = tr("studio.export.scopeAll");
  if (!ids.empty()) {
    QStringList names;
    if (listing_)
      for (const auto& s : listing_->scans)
        if (std::find(ids.begin(), ids.end(), s.id) != ids.end())
          names << QString::fromStdString(s.name.empty() ? ui_.tr("app.scan.name", {std::to_string(s.id)}) : s.name);
    scope = tr("studio.export.scopeSelected", {names.join(", ").toStdString()});
  }
  ExportDialog dlg(this, [this](const char* k) { return tr(k); }, settings_, scope);
  if (dlg.exec() != QDialog::Accepted) return;
  startExport(dlg.choice(), ids);
}

void MainWindow::startExport(const ExportChoice& c, std::vector<int> scanIds) {
  const auto o = session_.apply(Action::Export);
  if (!o) {
    report(jm::log::Level::Warn, o.errorKey);
    return;
  }
  const std::string path = c.path.toStdString();
  settings_.scan.exportWatertight = c.watertight;
  settings_.scan.exportResolutionMm = c.resolution;
  settings_.scan.exportMaxGapMm = c.maxGapMm;
  settings_.scan.exportFactoryLevel = c.factoryLevel;
  settings_.scan.exportLevelOffset = c.levelOffset;
  settings_.scan.exportVoxelMm = c.voxelMm;
  settings_.scan.exportTrimBelowMedian = c.trimBelowMedian;
  settings_.scan.exportIslandRatio = c.islandRatio;
  settings_.scan.exportFillHolesMm = c.fillHolesMm;
  settings_.scan.exportKeepComponents = c.keepComponents;
  settings_.scan.exportPreset = jm::settings::matchExportPreset(settings_.scan);
  settings_.scan.exportDir = fs::path(path).parent_path().string();
  saveSettings();
  fox::app::ExportRequest req;
  req.path = path;
  req.kind = c.type >= 3 ? fox::app::ExportKind::PointCloud : fox::app::ExportKind::Mesh;
  fox::app::applyExportSettings(req, settings_.scan);
  req.handScan = session_.mode() == fox::app::ScanMode::Hand;
  startTask("app.task.export",
            [this, req, scanIds](fox::app::TaskContext& ctx) {
              ctx.progress(0.02, "export.stage.prepare");
              const fox::exp::PointSet cloud = scanIds.empty() ? engine_.mergedCloud(req.voxelMm) : engine_.mergedCloud(req.voxelMm, scanIds);  // factory: voxel_filter 1 mm
              return fox::app::runExport(cloud, req, ctx);
            },
            [this, path](const TaskOutcome& o) {
              session_.onExportFinished();
              if (o.ok) {
                report(jm::log::Level::Info, "app.info.exported", {path});
              } else {
                reportOutcome(o);
              }
            });
}

// ---------------------------------------------------------------- settings (same keys and rules as fox-scan)

void MainWindow::showSettings() {
  SettingsDialog dlg(this, [this](const char* k) { return tr(k); }, settings_, opt_.minFirstPoints >= 0 ? opt_.minFirstPoints : settings_.fusion.minFirstFramePoints,
                     fox::app::defaultRecordDir());
  if (dlg.exec() != QDialog::Accepted) return;
  jm::settings::Settings n = dlg.result();
  std::string err;
  if (!jm::settings::save(n, opt_.settingsPath, &err)) {
    report(jm::log::Level::Error, "error.settings.saveFailed", {err});
    return;
  }
  // A new calibration file is used at the next Connect when no scan data is held; otherwise after a restart.
  const bool calibChanged = n.scan.calibrationFile != settings_.scan.calibrationFile;
  if (calibChanged && session_.phase() == Phase::Disconnected && !session_.hasData()) {
    engineReady_ = false;
    opt_.calibOverride.clear();
  }
  const bool restart = n.general.language != settings_.general.language || n.scan.renderGpu != settings_.scan.renderGpu || (calibChanged && engineReady_);
  const bool liveChanged = n.scan.liveVoxelMm != settings_.scan.liveVoxelMm || n.scan.finishedVoxelMm != settings_.scan.finishedVoxelMm || n.scan.liveFrames != settings_.scan.liveFrames ||
                           n.scan.liveMaxPoints != settings_.scan.liveMaxPoints || n.scan.liveUpdateEveryFrames != settings_.scan.liveUpdateEveryFrames;
  if (n.fusion.minFirstFramePoints != settings_.fusion.minFirstFramePoints || (opt_.minFirstPoints >= 0 && opt_.minFirstPoints != n.fusion.minFirstFramePoints)) {
    opt_.minFirstPoints = -1;
    if (engineReady_) engine_.setMinFirstFramePoints(n.fusion.minFirstFramePoints);
  }
  const bool reconnect = n.scan.exposureMode != settings_.scan.exposureMode;
  // Scan mode and frame limit apply at once when the session allows it (the mode is locked while data exists).
  if (n.scan.scanMode != settings_.scan.scanMode) {
    const auto o = session_.setMode(n.scan.scanMode == "hand" ? fox::app::ScanMode::Hand : fox::app::ScanMode::Table);
    if (!o) {
      report(jm::log::Level::Warn, o.errorKey);
      n.scan.scanMode = settings_.scan.scanMode;
      jm::settings::save(n, opt_.settingsPath, &err);
    } else {
      QSignalBlocker b(modeTabs_);
      if (modeTabs_->currentIndex() != 2) modeTabs_->setCurrentIndex(n.scan.scanMode == "hand" ? 0 : 1);
    }
  }
  session_.setFrameLimit(n.scan.scanFrameCount);
  const bool colourChanged = n.scan.liveColor != settings_.scan.liveColor || n.view.pointScale != settings_.view.pointScale ||
                             n.view.pointBrightness != settings_.view.pointBrightness;
  settings_ = n;
  scene_.setPointStyle(static_cast<float>(n.view.pointScale), static_cast<float>(n.view.pointBrightness));
  follow_ = n.view.followCamera;
  actFollow_->setChecked(follow_);
  followHaveCur_ = false;
  applyTurntableConfig();
  engine_.setRawRecording(n.scan.recordRaw, n.scan.recordDir);
  if (colourChanged) {
    scene_.reset(*viewport_);
    seenModel_ = 0;
  }
  report(jm::log::Level::Info, "app.info.settingsSaved");
  if (restart) report(jm::log::Level::Info, "app.info.restartNeeded");
  if (liveChanged) report(jm::log::Level::Info, "studio.info.liveRestart");
  if (reconnect) report(jm::log::Level::Info, "app.info.reconnectNeeded");
  scheduleRefresh();
}

void MainWindow::toggleFullScreen() {
  if (isFullScreen()) showNormal();
  else showFullScreen();
  actFull_->setChecked(isFullScreen());
}

}  // namespace fox::studio
