#include "dialogs.h"

#include <QCheckBox>
#include <QCloseEvent>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QPushButton>
#include <QSpinBox>
#include <QTabWidget>
#include <QVBoxLayout>
#include <algorithm>
#include <filesystem>

#include "app/raw_recorder.h"

namespace fox::studio {

namespace {
QComboBox* combo(QWidget* parent, const TrFn& tr, std::initializer_list<const char*> keys, int sel) {
  auto* c = new QComboBox(parent);
  for (const char* k : keys) c->addItem(tr(k));
  c->setCurrentIndex(sel);
  return c;
}
QDoubleSpinBox* dspin(QWidget* parent, double lo, double hi, double val, int decimals = 1, double step = 1.0) {
  auto* s = new QDoubleSpinBox(parent);
  s->setDecimals(decimals);
  s->setRange(lo, hi);
  s->setSingleStep(step);
  s->setValue(val);
  s->setKeyboardTracking(false);
  return s;
}
QSpinBox* ispin(QWidget* parent, int lo, int hi, int val) {
  auto* s = new QSpinBox(parent);
  s->setRange(lo, hi);
  s->setValue(val);
  s->setKeyboardTracking(false);
  return s;
}
}  // namespace

// ---------------------------------------------------------------- settings

SettingsDialog::SettingsDialog(QWidget* parent, TrFn tr, const jm::settings::Settings& cur, int minFirstPoints, const std::string& defaultRecordDir)
    : QDialog(parent), tr_(tr), cur_(cur), result_(cur) {
  setWindowTitle(tr("app.settings.title"));
  setMinimumWidth(560);
  auto* root = new QVBoxLayout(this);
  auto* tabs = new QTabWidget(this);
  root->addWidget(tabs);
  const auto& sc = cur.scan;
  auto page = [&](const char* titleKey) {
    auto* w = new QWidget(tabs);
    auto* f = new QFormLayout(w);
    f->setLabelAlignment(Qt::AlignLeft);
    f->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
    tabs->addTab(w, tr(titleKey));
    return f;
  };
  // General / scanning
  {
    QFormLayout* f = page("studio.settings.tab.general");
    lang_ = combo(this, tr, {"app.lang.en", "app.lang.hu"}, cur.general.language == "hu" ? 1 : 0);
    f->addRow(tr("settings.language"), lang_);
    calib_ = new QLineEdit(QString::fromStdString(sc.calibrationFile), this);
    calib_->setPlaceholderText(tr("app.settings.calibrationAuto"));
    f->addRow(tr("app.settings.calibration"), calib_);
    exposure_ = combo(this, tr, {"app.settings.exposure.factory", "app.settings.exposure.custom"}, sc.exposureMode == "custom" ? 1 : 0);
    f->addRow(tr("app.settings.exposure"), exposure_);
    orient_ = combo(this, tr, {"app.settings.orientation.auto", "app.settings.orientation.landscape", "app.settings.orientation.portrait"},
                    cur.view.orientation == "landscape" ? 1 : cur.view.orientation == "portrait" ? 2 : 0);
    f->addRow(tr("app.settings.orientation"), orient_);
    rot_ = combo(this, tr, {"app.settings.rotation.cw", "app.settings.rotation.ccw"}, cur.view.portraitRotation == "ccw" ? 1 : 0);
    f->addRow(tr("app.settings.portraitRotation"), rot_);
    mode_ = combo(this, tr, {"app.settings.mode.table", "app.settings.mode.hand"}, sc.scanMode == "hand" ? 1 : 0);
    f->addRow(tr("app.settings.scanMode"), mode_);
    frames_ = ispin(this, 10, 100000, sc.scanFrameCount);
    f->addRow(tr("app.settings.frameCount"), frames_);
    minFirst_ = ispin(this, 1, 1000000, minFirstPoints);
    f->addRow(tr("app.settings.minFirstPoints"), minFirst_);
  }
  // Turntable
  {
    QFormLayout* f = page("studio.settings.tab.turntable");
    ttEnable_ = new QCheckBox(tr("app.settings.turntableEnable"), this);
    ttEnable_->setChecked(cur.turntable.enabled);
    f->addRow(tr("app.settings.turntable"), ttEnable_);
    tolUp_ = dspin(this, -1000, 1000, cur.turntable.tolUpMm);
    f->addRow(tr("app.settings.tolUp"), tolUp_);
    removeAbove_ = dspin(this, 0, 1000, cur.turntable.removeAboveMm);
    f->addRow(tr("studio.settings.removeAbove"), removeAbove_);
    tolDown_ = dspin(this, -100000, 0, cur.turntable.tolDownMm);
    f->addRow(tr("app.settings.tolDown"), tolDown_);
    radius_ = dspin(this, 1, 100000, cur.turntable.radiusMm);
    f->addRow(tr("app.settings.radius"), radius_);
  }
  // Live view
  {
    QFormLayout* f = page("studio.settings.tab.live");
    liveColor_ = new QCheckBox(tr("studio.settings.liveColor"), this);
    liveColor_->setChecked(sc.liveColor);
    f->addRow(QString(), liveColor_);
    liveVoxel_ = dspin(this, 0.2, 20, sc.liveVoxelMm, 1, 0.5);
    f->addRow(tr("studio.settings.liveVoxel"), liveVoxel_);
    finishedVoxel_ = dspin(this, 0.0, 20, sc.finishedVoxelMm, 2, 0.1);
    f->addRow(tr("studio.settings.finishedVoxel"), finishedVoxel_);
    liveFrames_ = ispin(this, 1, 1000, sc.liveFrames);
    f->addRow(tr("studio.settings.liveFrames"), liveFrames_);
    liveMaxPoints_ = ispin(this, 1000, 50000000, sc.liveMaxPoints);
    liveMaxPoints_->setSingleStep(50000);
    f->addRow(tr("studio.settings.liveMaxPoints"), liveMaxPoints_);
    liveEvery_ = ispin(this, 1, 100, sc.liveUpdateEveryFrames);
    f->addRow(tr("studio.settings.liveEvery"), liveEvery_);
    follow_ = new QCheckBox(tr("app.chk.follow"), this);
    follow_->setChecked(cur.view.followCamera);
    f->addRow(QString(), follow_);
    followDist_ = dspin(this, 50, 5000, cur.view.followDistanceMm, 0, 10);
    f->addRow(tr("studio.settings.followDistance"), followDist_);
    pointScale_ = dspin(this, 0.3, 4.0, cur.view.pointScale, 2, 0.1);
    f->addRow(tr("studio.settings.pointScale"), pointScale_);
    pointBright_ = dspin(this, 0.2, 1.0, cur.view.pointBrightness, 2, 0.05);
    f->addRow(tr("studio.settings.pointBrightness"), pointBright_);
  }
  // Device / recording
  {
    QFormLayout* f = page("studio.settings.tab.device");
    gpu_ = combo(this, tr, {"app.settings.gpu.auto", "app.settings.gpu.integrated", "app.settings.gpu.discrete"},
                 sc.renderGpu == "integrated" ? 1 : sc.renderGpu == "discrete" ? 2 : 0);
    f->addRow(tr("app.settings.renderGpu"), gpu_);
    device_ = combo(this, tr, {"app.settings.device.cpu", "app.settings.device.cuda"}, sc.computeDevice == "cuda" ? 1 : 0);
    f->addRow(tr("app.settings.computeDevice"), device_);
    recRaw_ = new QCheckBox(tr("app.settings.recordRaw"), this);
    recRaw_->setChecked(sc.recordRaw);
    f->addRow(QString(), recRaw_);
    recDir_ = new QLineEdit(QString::fromStdString(sc.recordDir), this);
    recDir_->setPlaceholderText(tr("app.settings.recordDirDefault") + ": " + QString::fromStdString(defaultRecordDir));
    f->addRow(tr("app.settings.recordDir"), recDir_);
  }
  error_ = new QLabel(this);
  error_->setStyleSheet("color: #ff6a8a;");
  error_->setWordWrap(true);
  root->addWidget(error_);
  root->addWidget(new QLabel(tr("app.settings.note"), this));
  auto* bb = new QDialogButtonBox(QDialogButtonBox::Save | QDialogButtonBox::Cancel, this);
  bb->button(QDialogButtonBox::Save)->setText(tr("action.save"));
  bb->button(QDialogButtonBox::Cancel)->setText(tr("action.cancel"));
  connect(bb, &QDialogButtonBox::accepted, this, &SettingsDialog::accept);
  connect(bb, &QDialogButtonBox::rejected, this, &QDialog::reject);
  root->addWidget(bb);
}

void SettingsDialog::accept() {
  jm::settings::Settings n = cur_;
  n.general.language = lang_->currentIndex() == 1 ? "hu" : "en";
  n.scan.calibrationFile = calib_->text().toStdString();
  n.scan.exposureMode = exposure_->currentIndex() == 1 ? "custom" : "factory";
  n.scan.scanMode = mode_->currentIndex() == 1 ? "hand" : "table";
  n.view.orientation = orient_->currentIndex() == 1 ? "landscape" : orient_->currentIndex() == 2 ? "portrait" : "auto";
  n.view.portraitRotation = rot_->currentIndex() == 1 ? "ccw" : "cw";
  n.scan.scanFrameCount = std::max(10, frames_->value());
  n.fusion.minFirstFramePoints = std::max(1, minFirst_->value());
  n.turntable.enabled = ttEnable_->isChecked();
  n.turntable.tolUpMm = tolUp_->value();
  n.turntable.removeAboveMm = std::max(0.0, removeAbove_->value());
  n.turntable.tolDownMm = std::min(0.0, tolDown_->value());
  n.turntable.radiusMm = std::max(1.0, radius_->value());
  const int g = gpu_->currentIndex();
  n.scan.renderGpu = g == 1 ? "integrated" : g == 2 ? "discrete" : "auto";
  n.scan.computeDevice = device_->currentIndex() == 1 ? "cuda" : "cpu";
  n.scan.recordRaw = recRaw_->isChecked();
  n.scan.recordDir = recDir_->text().trimmed().toStdString();
  n.scan.liveColor = liveColor_->isChecked();
  n.scan.liveVoxelMm = liveVoxel_->value();
  n.scan.finishedVoxelMm = finishedVoxel_->value();
  n.scan.liveFrames = liveFrames_->value();
  n.scan.liveMaxPoints = liveMaxPoints_->value();
  n.scan.liveUpdateEveryFrames = liveEvery_->value();
  n.view.followCamera = follow_->isChecked();
  n.view.followDistanceMm = followDist_->value();
  n.view.pointScale = pointScale_->value();
  n.view.pointBrightness = pointBright_->value();
  if (!n.scan.recordDir.empty() && n.scan.recordDir.front() != '/') {  // same rule as fox-scan: the dialog stays open
    error_->setText(tr_("app.error.recordDirInvalid"));
    return;
  }
  result_ = n;
  QDialog::accept();
}

// ---------------------------------------------------------------- export

const char* ExportDialog::extension(int type) {
  static const char* kExt[] = {".ply", ".stl", ".obj", ".ply", ".asc"};
  return kExt[std::clamp(type, 0, 4)];
}

ExportDialog::ExportDialog(QWidget* parent, TrFn tr, const jm::settings::Settings& cur, const QString& scopeText) : QDialog(parent), tr_(tr) {
  setWindowTitle(tr("app.export.title"));
  setMinimumWidth(520);
  startDir_ = QString::fromStdString(cur.scan.exportDir);
  if (startDir_.isEmpty()) startDir_ = QDir::homePath();
  auto* f = new QFormLayout(this);
  f->addRow(new QLabel(scopeText, this));
  type_ = new QComboBox(this);
  for (const char* k : {"app.export.meshPly", "app.export.meshStl", "app.export.meshObj", "app.export.cloudPly", "app.export.cloudAsc"})
    type_->addItem(tr(k));
  f->addRow(tr("app.export.type"), type_);
  watertight_ = new QCheckBox(tr("app.export.watertight"), this);
  watertight_->setChecked(cur.scan.exportWatertight);
  f->addRow(QString(), watertight_);
  preset_ = new QComboBox(this);
  for (const char* k : {"app.export.preset.factory", "app.export.preset.detailed", "app.export.preset.custom"}) preset_->addItem(tr(k));
  preset_->setToolTip(tr("app.export.preset.tip"));
  f->addRow(tr("app.export.preset"), preset_);
  voxel_ = dspin(this, 0.0, 5.0, cur.scan.exportVoxelMm, 2, 0.1);
  voxel_->setToolTip(tr("app.export.voxel.tip"));
  f->addRow(tr("app.export.voxel"), voxel_);
  trim_ = dspin(this, 0.0, 5.0, cur.scan.exportTrimBelowMedian, 2, 0.1);
  trim_->setToolTip(tr("app.export.trim.tip"));
  f->addRow(tr("app.export.trim"), trim_);
  res_ = dspin(this, 0.05, 20.0, cur.scan.exportResolutionMm, 2, 0.1);
  f->addRow(tr("app.export.resolution"), res_);
  factory_ = new QCheckBox(tr("app.export.factoryLevel"), this);
  factory_->setChecked(cur.scan.exportFactoryLevel);
  f->addRow(QString(), factory_);
  levelOffset_ = new QSpinBox(this);
  levelOffset_->setRange(-3, 3);
  levelOffset_->setValue(cur.scan.exportLevelOffset);
  levelOffset_->setToolTip(tr("app.export.levelOffset.tip"));
  f->addRow(tr("app.export.levelOffset"), levelOffset_);
  gap_ = dspin(this, 0.0, 50.0, cur.scan.exportMaxGapMm, 1, 0.5);
  gap_->setToolTip(tr("app.export.maxGap.tip"));
  f->addRow(tr("app.export.maxGap"), gap_);
  island_ = dspin(this, 0.0, 50.0, cur.scan.exportIslandRatio * 100.0, 3, 0.5);
  island_->setToolTip(tr("app.export.island.tip"));
  f->addRow(tr("app.export.island"), island_);
  keep_ = ispin(this, 0, 20, cur.scan.exportKeepComponents);
  keep_->setToolTip(tr("app.export.keep.tip"));
  f->addRow(tr("app.export.keep"), keep_);
  fill_ = dspin(this, 0.0, 100.0, cur.scan.exportFillHolesMm, 1, 1.0);
  fill_->setToolTip(tr("app.export.fillHoles.tip"));
  f->addRow(tr("app.export.fillHoles"), fill_);
  auto* row = new QHBoxLayout();
  path_ = new QLineEdit(this);
  auto* browse = new QPushButton(tr("app.btn.chooseFile"), this);
  row->addWidget(path_, 1);
  row->addWidget(browse);
  f->addRow(tr("studio.export.file"), row);
  auto* bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
  bb->button(QDialogButtonBox::Ok)->setText(tr("studio.export.go"));
  bb->button(QDialogButtonBox::Cancel)->setText(tr("action.cancel"));
  f->addRow(bb);
  connect(bb, &QDialogButtonBox::accepted, this, &ExportDialog::accept);
  connect(bb, &QDialogButtonBox::rejected, this, &QDialog::reject);
  connect(browse, &QPushButton::clicked, this, [this] { this->browse(); });
  connect(watertight_, &QCheckBox::toggled, this, [this] { typeChanged(); });
  connect(preset_, &QComboBox::activated, this, [this] { presetSelected(); });
  for (QDoubleSpinBox* sb : {voxel_, trim_, res_, gap_, island_, fill_}) connect(sb, &QDoubleSpinBox::valueChanged, this, [this] { fieldsChanged(); });
  connect(keep_, &QSpinBox::valueChanged, this, [this] { fieldsChanged(); });
  connect(factory_, &QCheckBox::toggled, this, [this] { fieldsChanged(); });
  connect(levelOffset_, &QSpinBox::valueChanged, this, [this] { fieldsChanged(); });
  connect(type_, &QComboBox::currentIndexChanged, this, [this] { typeChanged(); });
  fieldsChanged();
  typeChanged();
}

// The combo shows which preset the fields currently equal ("custom" otherwise); the point-cloud types only use the voxel.
void ExportDialog::fieldsChanged() {
  jm::settings::ScanSettings sc;
  sc.exportVoxelMm = voxel_->value();
  sc.exportTrimBelowMedian = trim_->value();
  sc.exportResolutionMm = res_->value();
  sc.exportFactoryLevel = factory_->isChecked();
  sc.exportLevelOffset = levelOffset_->value();
  sc.exportMaxGapMm = gap_->value();
  sc.exportIslandRatio = island_->value() / 100.0;
  sc.exportFillHolesMm = fill_->value();
  sc.exportKeepComponents = keep_->value();
  const std::string m = jm::settings::matchExportPreset(sc);
  preset_->setCurrentIndex(m == "factory" ? 0 : m == "detailed" ? 1 : 2);
}

void ExportDialog::presetSelected() {
  const int i = preset_->currentIndex();
  if (i > 1) return;  // "custom" is only a label for hand-edited values
  jm::settings::ScanSettings sc;
  jm::settings::applyExportPreset(sc, i == 1 ? "detailed" : "factory");
  const QSignalBlocker b1(voxel_), b2(trim_), b3(res_), b4(gap_), b5(island_), b6(fill_), b7(factory_), b8(keep_), b9(levelOffset_);
  voxel_->setValue(sc.exportVoxelMm);
  trim_->setValue(sc.exportTrimBelowMedian);
  res_->setValue(sc.exportResolutionMm);
  factory_->setChecked(sc.exportFactoryLevel);
  levelOffset_->setValue(sc.exportLevelOffset);
  gap_->setValue(sc.exportMaxGapMm);
  island_->setValue(sc.exportIslandRatio * 100.0);
  fill_->setValue(sc.exportFillHolesMm);
  keep_->setValue(sc.exportKeepComponents);
  typeChanged();
}

void ExportDialog::typeChanged() {
  const bool mesh = type_->currentIndex() < 3;
  watertight_->setEnabled(mesh);
  preset_->setEnabled(true);
  res_->setEnabled(mesh && !factory_->isChecked());
  factory_->setEnabled(mesh);
  trim_->setEnabled(mesh);
  island_->setEnabled(mesh);
  keep_->setEnabled(mesh);
  gap_->setEnabled(mesh && !watertight_->isChecked());
  fill_->setEnabled(mesh && !watertight_->isChecked());
  QString p = path_->text();
  if (!p.isEmpty()) {  // keep the file name, follow the extension of the chosen type
    const QString ext = extension(type_->currentIndex());
    const int dot = p.lastIndexOf('.');
    if (dot > p.lastIndexOf('/')) p = p.left(dot);
    path_->setText(p + ext);
  }
}

void ExportDialog::browse() {
  const int t = type_->currentIndex();
  const QString ext = extension(t);
  QString start = path_->text().isEmpty() ? startDir_ + "/export" + ext : path_->text();
  const QString p = QFileDialog::getSaveFileName(this, tr_("app.export.title"), start, tr_("app.export.filter") + " (*" + ext + ")");
  if (!p.isEmpty()) path_->setText(p.endsWith(ext) ? p : p + ext);
}

ExportChoice ExportDialog::choice() const {
  ExportChoice c;
  c.type = type_->currentIndex();
  c.watertight = watertight_->isChecked();
  c.factoryLevel = factory_->isChecked();
  c.levelOffset = levelOffset_->value();
  c.resolution = res_->value();
  c.maxGapMm = gap_->value();
  c.voxelMm = voxel_->value();
  c.trimBelowMedian = trim_->value();
  c.islandRatio = island_->value() / 100.0;
  c.fillHolesMm = fill_->value();
  c.keepComponents = keep_->value();
  c.preset = preset_->currentIndex() == 0 ? "factory" : preset_->currentIndex() == 1 ? "detailed" : "custom";
  c.path = path_->text();
  return c;
}

void ExportDialog::accept() {
  if (path_->text().trimmed().isEmpty()) {
    browse();
    if (path_->text().trimmed().isEmpty()) return;
  }
  QString p = path_->text().trimmed();
  const QString ext = extension(type_->currentIndex());
  if (!p.endsWith(ext)) p += ext;
  path_->setText(p);
  QDialog::accept();
}

// ---------------------------------------------------------------- frames

FramesDialog::FramesDialog(QWidget* parent, TrFn tr, const fox::app::ScanInfo& scan, const QString& scanName, bool allowMove)
    : QDialog(parent), tr_(tr), scan_(scan) {
  setWindowTitle(tr("studio.frames.title").replace("{0}", scanName));
  setMinimumSize(420, 520);
  auto* v = new QVBoxLayout(this);
  keyOnlyBox_ = new QCheckBox(tr("app.chk.keyOnly"), this);
  v->addWidget(keyOnlyBox_);
  list_ = new QListWidget(this);
  v->addWidget(list_, 1);
  auto* row = new QHBoxLayout();
  auto* all = new QPushButton(tr("app.btn.selectAll"), this);
  auto* inv = new QPushButton(tr("app.btn.invertSel"), this);
  row->addWidget(all);
  row->addWidget(inv);
  row->addStretch();
  v->addLayout(row);
  count_ = new QLabel(this);
  v->addWidget(count_);
  auto* bb = new QHBoxLayout();
  auto* move = new QPushButton(tr("app.btn.moveToNew"), this);
  auto* copy = new QPushButton(tr("app.btn.copyToNew"), this);
  auto* close = new QPushButton(tr("app.btn.close"), this);
  move->setEnabled(allowMove);
  bb->addWidget(move);
  bb->addWidget(copy);
  bb->addStretch();
  bb->addWidget(close);
  v->addLayout(bb);
  connect(keyOnlyBox_, &QCheckBox::toggled, this, [this](bool on) {
    keyOnly_ = on;
    rebuild();
  });
  connect(all, &QPushButton::clicked, this, [this] { selectAll(false); });
  connect(inv, &QPushButton::clicked, this, [this] { selectAll(true); });
  connect(list_, &QListWidget::itemChanged, this, [this](QListWidgetItem* it) {
    if (rebuilding_) return;
    const int idx = it->data(Qt::UserRole).toInt();
    if (it->checkState() == Qt::Checked) sel_.insert(idx);
    else sel_.erase(idx);
    updateCount();
  });
  connect(move, &QPushButton::clicked, this, [this] {
    if (sel_.empty()) return;
    action_ = Action::Move;
    accept();
  });
  connect(copy, &QPushButton::clicked, this, [this] {
    if (sel_.empty()) return;
    action_ = Action::Copy;
    accept();
  });
  connect(close, &QPushButton::clicked, this, &QDialog::reject);
  rebuild();
}

void FramesDialog::rebuild() {
  rebuilding_ = true;
  list_->clear();
  for (const auto& fi : scan_.frameList) {
    if (keyOnly_ && !fi.keyframe) continue;
    QString t = tr_("app.frame.item").replace("{0}", QString::number(fi.index)).replace("{1}", QString::number(fi.pairId));
    if (fi.keyframe) t += "  " + tr_("app.frame.key");
    t += QString("  (%1)").arg(fi.points);
    auto* it = new QListWidgetItem(t, list_);
    it->setFlags(it->flags() | Qt::ItemIsUserCheckable);
    it->setCheckState(sel_.count(fi.index) ? Qt::Checked : Qt::Unchecked);
    it->setData(Qt::UserRole, fi.index);
  }
  rebuilding_ = false;
  updateCount();
}

void FramesDialog::selectAll(bool invert) {  // frames hidden by the key-frame filter keep their state when inverting (as fox-scan)
  std::set<int> next;
  for (const auto& fi : scan_.frameList) {
    if (keyOnly_ && !fi.keyframe) {
      if (sel_.count(fi.index)) next.insert(fi.index);
      continue;
    }
    const bool was = sel_.count(fi.index) > 0;
    if (!invert || !was) next.insert(fi.index);
  }
  sel_ = std::move(next);
  rebuild();
}

void FramesDialog::updateCount() {
  count_->setText(tr_("app.frames.selected").replace("{0}", QString::number(sel_.size())).replace("{1}", QString::number(scan_.frames)));
}

std::vector<int> FramesDialog::selected() const { return std::vector<int>(sel_.begin(), sel_.end()); }

}  // namespace fox::studio
