#include "calib_dialog.h"

#include <QFileDialog>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QMessageBox>
#include <QPushButton>
#include <QTreeWidget>
#include <QVBoxLayout>
#include <algorithm>

#include "settings/log.h"

namespace fox::studio {

namespace {
QString fill(QString s, const std::vector<QString>& a) {
  for (size_t i = 0; i < a.size(); ++i) s.replace(QString("{%1}").arg(i), a[i]);
  return s;
}
const char* stateKey(jm::cloud::CalibState s) {
  switch (s) {
    case jm::cloud::CalibState::Valid: return "studio.calib.state.valid";
    case jm::cloud::CalibState::Corrupt: return "studio.calib.state.corrupt";
    default: return "studio.calib.state.missing";
  }
}
}  // namespace

CalibrationDialog::CalibrationDialog(QWidget* parent, TrFn tr, std::function<std::string()> calibDir, std::string detectedSn)
    : QDialog(parent), tr_(std::move(tr)), dir_(std::move(calibDir)), detected_(std::move(detectedSn)) {
  setWindowTitle(t("studio.calib.title"));
  setMinimumWidth(680);
  setStyleSheet("QDialog { background: #2b2b2b; }");
  auto* v = new QVBoxLayout(this);
  scanner_ = new QLabel(this);
  scanner_->setWordWrap(true);
  v->addWidget(scanner_);
  status_ = new QLabel(this);
  status_->setWordWrap(true);
  status_->setObjectName("calibStatus");
  v->addWidget(status_);
  hint_ = new QLabel(this);
  hint_->setWordWrap(true);
  hint_->setTextInteractionFlags(Qt::TextSelectableByMouse);
  v->addWidget(hint_);
  tree_ = new QTreeWidget(this);
  tree_->setRootIsDecorated(false);
  tree_->setColumnCount(4);
  tree_->setHeaderLabels({t("studio.calib.col.sn"), t("studio.calib.col.state"), t("studio.calib.col.date"), t("studio.calib.col.file")});
  tree_->header()->setStretchLastSection(true);
  tree_->setMinimumHeight(110);
  v->addWidget(tree_);
  result_ = new QLabel(this);
  result_->setWordWrap(true);
  v->addWidget(result_);
  auto* row = new QHBoxLayout;
  btnFile_ = new QPushButton(t("studio.calib.importFile"), this);
  btnFolder_ = new QPushButton(t("studio.calib.importFolder"), this);
  btnDownload_ = new QPushButton(t("studio.calib.download"), this);
  btnClose_ = new QPushButton(t("studio.calib.close"), this);
  row->addWidget(btnFile_);
  row->addWidget(btnFolder_);
  row->addWidget(btnDownload_);
  row->addStretch(1);
  row->addWidget(btnClose_);
  v->addLayout(row);
  connect(btnFile_, &QPushButton::clicked, this, [this] { pickFile(); });
  connect(btnFolder_, &QPushButton::clicked, this, [this] { pickFolder(); });
  connect(btnDownload_, &QPushButton::clicked, this, [this] {
    const std::string sn = targetSn();
    if (!sn.empty()) emit downloadRequested(QString::fromStdString(sn));
  });
  connect(btnClose_, &QPushButton::clicked, this, [this] { close(); });
  connect(tree_, &QTreeWidget::itemSelectionChanged, this, [this] { refresh(); });
  refresh();
}

void CalibrationDialog::setDetectedSn(const std::string& sn) {
  detected_ = sn;
  refresh();
}

void CalibrationDialog::setDownloadAvailable(bool available, const QString& disabledTip) {
  downloadAvailable_ = available;
  downloadTip_ = disabledTip;
  refresh();
}

void CalibrationDialog::setDownloadBusy(bool busy) {
  downloadBusy_ = busy;
  refresh();
}

std::string CalibrationDialog::targetSn() const {
  if (!detected_.empty()) return detected_;
  if (tree_) {
    const auto sel = tree_->selectedItems();
    if (!sel.isEmpty()) return sel.first()->text(0).toStdString();
    if (tree_->topLevelItemCount() == 1) return tree_->topLevelItem(0)->text(0).toStdString();
  }
  return {};
}

std::string CalibrationDialog::stateName() const {
  const std::string sn = targetSn();
  if (sn.empty()) return "none";
  switch (jm::cloud::calibrationStatus(dir_(), sn).state) {
    case jm::cloud::CalibState::Valid: return "valid";
    case jm::cloud::CalibState::Corrupt: return "corrupt";
    default: return "missing";
  }
}

bool CalibrationDialog::downloadVisible() const { return btnDownload_ && !btnDownload_->isHidden(); }
bool CalibrationDialog::downloadEnabled() const { return btnDownload_ && btnDownload_->isEnabled(); }
QString CalibrationDialog::downloadTip() const { return btnDownload_ ? btnDownload_->toolTip() : QString(); }

void CalibrationDialog::refresh() {
  if (!tree_) return;
  const std::string dir = dir_();
  const std::string keepSel = [&] {
    const auto s = tree_->selectedItems();
    return s.isEmpty() ? std::string() : s.first()->text(0).toStdString();
  }();
  tree_->blockSignals(true);
  tree_->clear();
  auto stored = jm::cloud::listStoredCalibrations(dir);
  if (!detected_.empty() &&
      std::none_of(stored.begin(), stored.end(), [&](const jm::cloud::CalibStatus& s) { return s.sn == detected_; }))
    stored.push_back(jm::cloud::calibrationStatus(dir, detected_));  // the connected scanner always has a row (missing)
  for (const auto& s : stored) {
    auto* it = new QTreeWidgetItem(tree_);
    it->setText(0, QString::fromStdString(s.sn));
    it->setText(1, t(stateKey(s.state)));
    it->setText(2, QString::fromStdString(s.calibDate));
    it->setText(3, s.state == jm::cloud::CalibState::Missing ? QString() : QString::fromStdString(s.path));
    if (s.sn == keepSel) it->setSelected(true);
  }
  tree_->blockSignals(false);
  for (int c = 0; c < 3; ++c) tree_->resizeColumnToContents(c);

  scanner_->setText(detected_.empty() ? t("studio.calib.noScanner") : fill(t("studio.calib.scanner"), {QString::fromStdString(detected_)}));
  const std::string sn = targetSn();
  const std::string state = stateName();
  if (sn.empty()) {
    statusLabelText_ = t("studio.calib.status.none");
  } else {
    const auto st = jm::cloud::calibrationStatus(dir, sn);
    QString detail = state == "valid"
                         ? fill(t("studio.calib.status.validDetail"), {QString::fromStdString(st.path), QString::fromStdString(st.calibDate)})
                         : state == "corrupt" ? fill(t("studio.calib.status.corruptDetail"), {QString::fromStdString(st.path)}) : QString();
    statusLabelText_ = fill(t("studio.calib.status.line"), {QString::fromStdString(sn), t(stateKey(st.state)), detail});
  }
  status_->setText(statusLabelText_);
  hint_->setText(state == "valid" ? QString() : fill(t("studio.calib.hint"), {QString::fromStdString(jm::cloud::defaultCalibDir())}));
  hint_->setVisible(state != "valid");

  btnDownload_->setVisible(true);
  const bool can = downloadAvailable_ && !sn.empty() && !downloadBusy_;
  btnDownload_->setEnabled(can);
  btnDownload_->setToolTip(!downloadAvailable_ ? downloadTip_ : sn.empty() ? t("studio.calib.downloadNoSn") : QString());
  layout()->activate();
  adjustSize();
}

bool CalibrationDialog::importFrom(const QString& path, QString* message, bool replace) {
  const std::string dir = dir_();
  auto r = jm::cloud::importCalibrationSource(path.toStdString(), dir, detected_, replace);
  if (r.error && r.error.key == "error.cloud.exists" && !replace) {
    const auto a = QMessageBox::question(this, t("studio.calib.replaceTitle"), fill(t("studio.calib.replaceBody"), {QString::fromStdString(r.sn)}));
    if (a == QMessageBox::Yes) r = jm::cloud::importCalibrationSource(path.toStdString(), dir, detected_, true);
  }
  QString msg;
  if (r.error) {
    std::vector<QString> a;
    for (const auto& s : r.error.args) a.push_back(QString::fromStdString(s));
    msg = fill(t(r.error.key.c_str()), a);
    jm::log::warn("calib", "import failed: " + r.error.detail);
  } else {
    msg = fill(t("studio.calib.imported"), {QString::fromStdString(r.sn), QString::fromStdString(r.path)});
    jm::log::info("calib", "calibration for " + r.sn + " imported from " + path.toStdString());
  }
  result_->setText(msg);
  result_->setStyleSheet(r.error ? "color:#e57373;" : "color:#81c784;");
  if (message) *message = msg;
  refresh();
  if (!r.error) emit imported(QString::fromStdString(r.sn));
  return !r.error;
}

void CalibrationDialog::pickFile() {
  const QString f = QFileDialog::getOpenFileName(this, t("studio.calib.pickFile"), QString(), t("studio.calib.fileFilter"));
  if (!f.isEmpty()) importFrom(f);
}

void CalibrationDialog::pickFolder() {
  const QString d = QFileDialog::getExistingDirectory(this, t("studio.calib.pickFolder"));
  if (!d.isEmpty()) importFrom(d);
}

}  // namespace fox::studio
