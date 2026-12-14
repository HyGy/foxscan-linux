// MainWindow: the Process panel of Edit Mode (task 18, A3 part 3): the step list with its parameters, and the background task that
// runs the ticked steps in the factory order: Statistical Noise Removal (scan points, undoable) -> Fusion (new mesh object) ->
// Remove Floating Parts -> Repair Gaps -> Simplify -> Mesh Denoising (together one more mesh object; the source mesh stays).
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QVBoxLayout>
#include <algorithm>
#include <chrono>
#include <cmath>

#include "app/export_task.h"
#include "app/process_task.h"
#include "main_window.h"

using fox::app::TaskOutcome;

namespace fox::studio {

namespace {

constexpr const char* kFloating[] = {"keep1", "keep2", "keep3", "area0.1", "area1", "area5"};
constexpr const char* kSimplify[] = {"p75", "p50", "p25", "p10", "f400000", "f200000", "f100000", "f50000"};
constexpr const char* kMethods[] = {"generic", "advanced"};
constexpr const char* kLevels[] = {"low", "moderate", "high"};

// Everything one Process run produced; filled on the task thread, read by the completion handler on the GUI thread.
struct ProcessResult {
  size_t noiseRemoved = 0, noiseTotal = 0;
  bool noiseDone = false;
  std::shared_ptr<fox::exp::TriMesh> fusionMesh, finalMesh;
  fox::app::MeshStepReport steps;
  double fusionSeconds = 0;
};

}  // namespace

QWidget* MainWindow::buildProcessPage() {
  auto* page = new QWidget(this);
  auto* v = new QVBoxLayout(page);
  v->setContentsMargins(20, 10, 20, 12);
  v->setSpacing(2);
  auto title = [&](const char* key) {
    auto* t = new QLabel(page);
    t->setObjectName("bigTitle");
    t->setProperty("key", key);
    v->addSpacing(6);
    v->addWidget(t);
  };
  // A step: its check box (ticked state from the settings) and, when `sub` is given, a row of parameter widgets under it.
  auto step = [&](const char* key, const char* tipKey, bool ticked, bool enabled = true) {
    auto* c = new QCheckBox(page);
    c->setProperty("key", key);
    c->setChecked(ticked);
    c->setEnabled(enabled);
    tooltipKeys_.push_back({c, tipKey});
    v->addWidget(c);
    connect(c, &QCheckBox::toggled, this, [this] {
      readProcessWidgets();
      scheduleRefresh();
    });
    return c;
  };
  auto combo = [&](QHBoxLayout* row, const char* const* values, size_t n, const char* tipKey, const char* prefix, const std::string& current) {
    auto* cb = new QComboBox(page);
    for (size_t i = 0; i < n; ++i) cb->addItem(tr((std::string(prefix) + values[i]).c_str()), QString::fromUtf8(values[i]));
    const int at = cb->findData(QString::fromStdString(current));
    cb->setCurrentIndex(at >= 0 ? at : 0);
    tooltipKeys_.push_back({cb, tipKey});
    connect(cb, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int) { readProcessWidgets(); });
    row->addWidget(cb, 1);
    return cb;
  };
  auto subRow = [&]() {
    auto* row = new QHBoxLayout();
    row->setContentsMargins(24, 0, 0, 4);
    row->setSpacing(6);
    v->addLayout(row);
    return row;
  };
  const jm::settings::ProcessSettings& ps = settings_.process;
  // The parameter widgets of a step are usable only while the step is ticked.
  auto bindEnabled = [this](QCheckBox* c, std::initializer_list<QWidget*> subs) {
    for (QWidget* w : subs) w->setEnabled(c->isChecked());
    connect(c, &QCheckBox::toggled, this, [subs = std::vector<QWidget*>(subs)](bool on) {
      for (QWidget* w : subs) w->setEnabled(on);
    });
  };
  title("studio.process.cloud");
  chkNoise_ = step("studio.process.noise", "studio.process.noiseTip", ps.noise);
  chkFusion_ = step("studio.process.fusion", "studio.process.fusionTip", ps.fusion);
  title("studio.process.mesh");
  chkFloating_ = step("studio.process.floating", "studio.process.floatingTip", ps.floating);
  cmbFloating_ = combo(subRow(), kFloating, std::size(kFloating), "studio.process.floatingTip", "studio.process.floating.", ps.floatingPreset);
  chkGaps_ = step("studio.process.gaps", "studio.process.gapsTip", ps.gaps);
  {
    QHBoxLayout* row = subRow();
    spnGaps_ = new QDoubleSpinBox(page);
    spnGaps_->setRange(0.0, 1000.0);
    spnGaps_->setDecimals(1);
    spnGaps_->setSingleStep(1.0);
    spnGaps_->setSuffix(" mm");
    spnGaps_->setValue(ps.gapsMm);
    tooltipKeys_.push_back({spnGaps_, "studio.process.gapsTip"});
    connect(spnGaps_, &QDoubleSpinBox::editingFinished, this, [this] { readProcessWidgets(); });
    row->addWidget(spnGaps_, 1);
  }
  chkSimplify_ = step("studio.process.simplify", "studio.process.simplifyTip", ps.simplify);
  cmbSimplify_ = combo(subRow(), kSimplify, std::size(kSimplify), "studio.process.simplifyTip", "studio.process.simplify.", ps.simplifyPreset);
  chkDenoise_ = step("studio.process.denoise", "studio.process.denoiseTip", ps.denoise);
  {
    QHBoxLayout* row = subRow();
    cmbDenoiseMethod_ = combo(row, kMethods, std::size(kMethods), "studio.process.denoiseTip", "studio.process.denoise.", ps.denoiseMethod);
    cmbDenoiseLevel_ = combo(row, kLevels, std::size(kLevels), "studio.process.denoiseTip", "studio.process.denoise.", ps.denoiseLevel);
  }
  chkTexture_ = step("studio.process.texture", "studio.process.textureTip", false, false);  // needs the camera-B images: not stored yet
  bindEnabled(chkFloating_, {cmbFloating_});
  bindEnabled(chkGaps_, {spnGaps_});
  bindEnabled(chkSimplify_, {cmbSimplify_});
  bindEnabled(chkDenoise_, {cmbDenoiseMethod_, cmbDenoiseLevel_});
  v->addStretch();
  btnProcess_ = new QPushButton(page);
  btnProcess_->setProperty("key", "studio.panel.process");
  btnProcess_->setObjectName("primary");
  btnProcess_->setCursor(Qt::PointingHandCursor);
  connect(btnProcess_, &QPushButton::clicked, this, [this] { runProcess(); });
  v->addWidget(btnProcess_);
  return page;
}

void MainWindow::readProcessWidgets() {
  if (!chkNoise_ || !spnGaps_) return;  // the page is still being built
  jm::settings::ProcessSettings& ps = settings_.process;
  ps.noise = chkNoise_->isChecked();
  ps.fusion = chkFusion_->isChecked();
  ps.floating = chkFloating_->isChecked();
  ps.gaps = chkGaps_->isChecked();
  ps.simplify = chkSimplify_->isChecked();
  ps.denoise = chkDenoise_->isChecked();
  ps.floatingPreset = cmbFloating_->currentData().toString().toStdString();
  ps.gapsMm = spnGaps_->value();
  ps.simplifyPreset = cmbSimplify_->currentData().toString().toStdString();
  ps.denoiseMethod = cmbDenoiseMethod_->currentData().toString().toStdString();
  ps.denoiseLevel = cmbDenoiseLevel_->currentData().toString().toStdString();
  saveSettings();
}

bool MainWindow::processAnyTicked() const {
  return chkNoise_ && (chkNoise_->isChecked() || chkFusion_->isChecked() || chkFloating_->isChecked() || chkGaps_->isChecked() ||
                       chkSimplify_->isChecked() || chkDenoise_->isChecked());
}

void MainWindow::runProcess() {
  readProcessWidgets();
  ProcessPlan p;
  p.noise = chkNoise_->isChecked();
  p.fusion = chkFusion_->isChecked();
  p.floating = chkFloating_->isChecked();
  p.gaps = chkGaps_->isChecked();
  p.simplify = chkSimplify_->isChecked();
  p.denoise = chkDenoise_->isChecked();
  startProcess(p);
}

void MainWindow::runFusion() {
  ProcessPlan p;
  p.fusion = true;
  startProcess(p);
}

void MainWindow::startProcess(const ProcessPlan& planIn) {
  ProcessPlan plan = planIn;
  if (!plan.noise && !plan.fusion && !plan.anyMesh()) {
    report(jm::log::Level::Warn, "studio.error.noStepTicked");
    return;
  }
  if (!canEditNow()) return;
  std::vector<int> ids;
  if (listing_)
    for (const auto& s : listing_->scans)
      if (s.visible) ids.push_back(s.id);
  // Mesh steps work on the Fusion result of this run; without Fusion on the selected mesh object, else the newest one; with
  // no mesh at all Fusion runs first.
  std::shared_ptr<const fox::exp::TriMesh> srcMesh;
  std::string srcName;
  int srcId = 0;
  if (plan.anyMesh() && !plan.fusion) {
    const fox::app::MeshObject* o = nullptr;
    if (selectedMeshes_.size() == 1) o = meshes_.find(*selectedMeshes_.begin());
    else if (!meshes_.objects().empty()) o = &meshes_.objects().back();
    if (o && o->mesh) {
      srcMesh = o->mesh;
      srcName = o->name;
      srcId = o->id;
    } else {
      plan.fusion = true;
    }
  }
  if ((plan.noise || plan.fusion) && ids.empty()) {
    report(jm::log::Level::Warn, "studio.error.noVisibleScans");
    return;
  }

  const jm::settings::ProcessSettings ps = settings_.process;
  fox::app::ExportRequest req;
  fox::app::applyExportSettings(req, settings_.scan);
  req.handScan = session_.mode() == fox::app::ScanMode::Hand;
  fox::app::MeshStepParams mp;
  mp.floating = plan.floating;
  mp.gaps = plan.gaps;
  mp.simplify = plan.simplify;
  mp.denoise = plan.denoise;
  const jm::settings::ProcessSettings defaults;
  if (!fox::app::parseFloatingPreset(ps.floatingPreset, mp.floatingParams)) fox::app::parseFloatingPreset(defaults.floatingPreset, mp.floatingParams);
  if (!fox::app::parseSimplifyPreset(ps.simplifyPreset, mp.simplifyTarget)) fox::app::parseSimplifyPreset(defaults.simplifyPreset, mp.simplifyTarget);
  if (!fox::app::smoothParamsFor(ps.denoiseMethod, ps.denoiseLevel, mp.smooth)) fox::app::smoothParamsFor(defaults.denoiseMethod, defaults.denoiseLevel, mp.smooth);
  mp.gapsMm = ps.gapsMm;
  const bool runSteps = plan.anyMesh();

  auto res = std::make_shared<ProcessResult>();
  const auto t0 = std::chrono::steady_clock::now();
  startTask("studio.task.process",
            [this, plan, ids, req, mp, ps, srcMesh, runSteps, res](fox::app::TaskContext& ctx) -> TaskOutcome {
              if (plan.noise) {
                const TaskOutcome o = engine_.removeStatisticalNoise(ids, ps.noiseNeighbours, ps.noiseStdRatio, &res->noiseRemoved, &res->noiseTotal, ctx);
                if (!o.ok) return o;
                res->noiseDone = true;
              }
              if (ctx.cancelled()) return TaskOutcome::cancel();
              if (plan.fusion) {
                const auto tf = std::chrono::steady_clock::now();
                ctx.progress(0.02, "export.stage.prepare");
                const fox::exp::PointSet cloud = engine_.mergedCloud(req.voxelMm, ids);  // factory: voxel_filter 1 mm of the visible scans
                auto mesh = std::make_shared<fox::exp::TriMesh>();
                const TaskOutcome o = fox::app::runMeshing(cloud, req, ctx, *mesh);
                if (!o.ok) return o;
                if (mesh->normals.size() != mesh->vertices.size()) fox::exp::computeNormals(*mesh);
                res->fusionMesh = std::move(mesh);
                res->fusionSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tf).count();
              }
              if (runSteps) {
                const fox::exp::TriMesh& in = res->fusionMesh ? *res->fusionMesh : *srcMesh;
                auto out = std::make_shared<fox::exp::TriMesh>();
                const TaskOutcome o = fox::app::runMeshSteps(in, mp, ctx, *out, res->steps);
                if (!o.ok) return o;
                res->finalMesh = std::move(out);
              }
              return TaskOutcome::success();
            },
            [this, plan, res, srcName, srcId, t0](const TaskOutcome& o) {
              if (res->noiseDone) {
                const double pct = res->noiseTotal ? 100.0 * static_cast<double>(res->noiseRemoved) / static_cast<double>(res->noiseTotal) : 0.0;
                report(jm::log::Level::Info, "studio.info.stepNoise",
                       {std::to_string(res->noiseRemoved), std::to_string(res->noiseTotal), QString::number(pct, 'f', 2).toStdString()});
              }
              if (o.cancelled) {  // a cancelled run drops its meshes; a finished noise removal stays (Ctrl+Z undoes it)
                reportOutcome(o);
                return;
              }
              if (auto ei = engine_.editInfo().getIfNewer(seenEdit_)) editInfo_ = ei;  // the stamp must include the noise removal
              int fusionId = 0, finalId = 0;
              std::string base = srcName;
              if (res->fusionMesh) {
                fusionId = meshes_.add(res->fusionMesh, {}, engineUndoDepth());
                meshes_.setColorIndex(fusionId, meshColorDefault_);
                base = meshes_.find(fusionId)->name;
              }
              if (o.ok && res->finalMesh) {
                std::string name = base + "_P";  // a second processed copy of the same mesh gets _P2, _P3, ...
                for (int k = 2;; ++k) {
                  const bool taken = std::any_of(meshes_.objects().begin(), meshes_.objects().end(), [&](const fox::app::MeshObject& m) { return m.name == name; });
                  if (!taken) break;
                  name = base + "_P" + std::to_string(k);
                }
                finalId = meshes_.add(res->finalMesh, name, engineUndoDepth());
                meshes_.setColorIndex(finalId, meshColorDefault_);
                meshes_.setVisible(fusionId ? fusionId : srcId, false);  // the processed copy replaces its source in the view
              }
              if (!o.ok) reportOutcome(o);
              for (const fox::app::StepReport& s : res->steps.steps) {
                const auto n = [](size_t x) { return std::to_string(x); };
                if (s.nameKey == "studio.process.floating") {
                  report(jm::log::Level::Info, "studio.info.stepFloating", {n(s.changed), n(s.trianglesBefore), n(s.trianglesAfter)});
                } else if (s.nameKey == "studio.process.gaps") {
                  report(jm::log::Level::Info, "studio.info.stepGaps", {QString::number(settings_.process.gapsMm, 'f', 1).toStdString(), n(s.changed)});
                } else if (s.nameKey == "studio.process.simplify") {
                  report(jm::log::Level::Info, "studio.info.stepSimplify", {n(s.trianglesBefore), n(s.trianglesAfter)});
                } else if (s.nameKey == "studio.process.denoise") {
                  const Eigen::Vector3f de = (res->steps.extentAfter - res->steps.extentBefore).cwiseAbs();
                  const double areaPct = res->steps.areaBefore > 0 ? 100.0 * (res->steps.areaAfter - res->steps.areaBefore) / res->steps.areaBefore : 0.0;
                  report(jm::log::Level::Info, "studio.info.stepDenoise",
                         {QString::number(res->steps.roughnessBefore, 'f', 3).toStdString(), QString::number(res->steps.roughnessAfter, 'f', 3).toStdString(),
                          QString::number(de.maxCoeff(), 'f', 2).toStdString(), QString::number(areaPct, 'f', 2).toStdString()});
                }
              }
              const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
              const int shownId = finalId ? finalId : fusionId;
              if (shownId) {
                const fox::app::MeshObject* made = meshes_.find(shownId);
                selectedMeshes_ = {shownId};
                if (plan.fusion && !finalId)
                  report(jm::log::Level::Info, "studio.info.fusionDone",
                         {made->name, std::to_string(made->mesh->triangles.size()), QString::number(secs, 'f', 1).toStdString()});
                else
                  report(jm::log::Level::Info, "studio.info.processDone",
                         {QString::number(secs, 'f', 1).toStdString(), made->name, std::to_string(made->mesh->triangles.size())});
              } else if (o.ok) {
                report(jm::log::Level::Info, "studio.info.processNoMesh", {QString::number(secs, 'f', 1).toStdString()});
              }
              syncMeshes();
            });
}

}  // namespace fox::studio
