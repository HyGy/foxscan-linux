#include "plane_panel.h"

#include <QCheckBox>
#include <QCloseEvent>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QRadioButton>
#include <QSignalBlocker>
#include <QVBoxLayout>
#include <algorithm>

namespace fox::studio {

namespace {
QDoubleSpinBox* dspin(QWidget* parent, double lo, double hi, double val, int decimals, double step) {
  auto* s = new QDoubleSpinBox(parent);
  s->setDecimals(decimals);
  s->setRange(lo, hi);
  s->setSingleStep(step);
  s->setValue(val);
  s->setKeyboardTracking(false);
  return s;
}
}  // namespace

PlaneDialog::PlaneDialog(QWidget* parent, PlaneTrFn tr) : QDialog(parent, Qt::Tool) {
  setWindowTitle(tr("studio.plane.title"));
  setModal(false);
  auto* f = new QFormLayout(this);
  info_ = new QLabel(this);
  info_->setWordWrap(true);
  setMinimumWidth(480);
  f->addRow(info_);
  auto* modeRow = new QHBoxLayout();
  auto_ = new QRadioButton(tr("studio.plane.modeAuto"), this);
  manual_ = new QRadioButton(tr("studio.plane.modeManual"), this);
  auto_->setChecked(true);
  modeRow->addWidget(auto_);
  modeRow->addWidget(manual_);
  modeRow->addStretch();
  f->addRow(modeRow);
  // automatic: candidates
  fitTol_ = dspin(this, 0.2, 20, 2.0, 1, 0.5);
  f->addRow(tr("studio.plane.fitTol"), fitTol_);
  auto* candRow = new QHBoxLayout();
  refit_ = new QPushButton(tr("studio.plane.refit"), this);
  prev_ = new QPushButton(tr("studio.plane.prev"), this);
  next_ = new QPushButton(tr("studio.plane.next"), this);
  candRow->addWidget(refit_);
  candRow->addStretch();
  candRow->addWidget(prev_);
  candRow->addWidget(next_);
  f->addRow(candRow);
  cand_ = new QLabel(this);
  cand_->setWordWrap(true);
  f->addRow(cand_);
  // manual: three points
  auto* pickRow = new QHBoxLayout();
  pick_ = new QPushButton(tr("studio.plane.pick"), this);
  pick_->setCheckable(true);
  pickInfo_ = new QLabel(this);
  pickRow->addWidget(pick_);
  pickRow->addWidget(pickInfo_, 1);
  f->addRow(pickRow);
  flip_ = new QPushButton(tr("studio.plane.flip"), this);
  f->addRow(QString(), flip_);
  // what is removed
  above_ = dspin(this, 0, 200, 3.0, 1, 0.5);
  f->addRow(tr("studio.plane.above"), above_);
  allBelow_ = new QCheckBox(tr("studio.plane.allBelow"), this);
  allBelow_->setChecked(true);
  f->addRow(QString(), allBelow_);
  below_ = dspin(this, 0, 100000, 100, 0, 10);
  below_->setEnabled(false);
  f->addRow(tr("studio.plane.below"), below_);
  cluster_ = new QCheckBox(tr("studio.plane.cluster"), this);
  f->addRow(QString(), cluster_);
  preview_ = new QLabel(this);
  preview_->setWordWrap(true);
  preview_->setStyleSheet("color: #ff6a5c; font-weight: bold;");
  f->addRow(preview_);
  auto* row = new QHBoxLayout();
  orient_ = new QPushButton(tr("studio.plane.orient"), this);
  apply_ = new QPushButton(tr("studio.plane.apply"), this);
  auto* close = new QPushButton(tr("app.btn.close"), this);
  row->addWidget(orient_);
  row->addStretch();
  row->addWidget(apply_);
  row->addWidget(close);
  f->addRow(row);

  connect(refit_, &QPushButton::clicked, this, &PlaneDialog::refitRequested);
  connect(next_, &QPushButton::clicked, this, &PlaneDialog::nextRequested);
  connect(prev_, &QPushButton::clicked, this, &PlaneDialog::prevRequested);
  connect(flip_, &QPushButton::clicked, this, &PlaneDialog::flipRequested);
  connect(pick_, &QPushButton::toggled, this, &PlaneDialog::pickToggled);
  connect(apply_, &QPushButton::clicked, this, &PlaneDialog::applyRequested);
  connect(orient_, &QPushButton::clicked, this, &PlaneDialog::orientRequested);
  connect(close, &QPushButton::clicked, this, &QDialog::reject);
  connect(manual_, &QRadioButton::toggled, this, [this](bool on) {
    if (!on) pick_->setChecked(false);
    refreshEnabled();
    emit modeChanged(on);
  });
  connect(above_, &QDoubleSpinBox::valueChanged, this, &PlaneDialog::tolerancesChanged);
  connect(below_, &QDoubleSpinBox::valueChanged, this, &PlaneDialog::tolerancesChanged);
  connect(allBelow_, &QCheckBox::toggled, this, [this](bool on) {
    below_->setEnabled(!on);
    emit tolerancesChanged();
  });
  connect(cluster_, &QCheckBox::toggled, this, &PlaneDialog::tolerancesChanged);
  refreshEnabled();
}

void PlaneDialog::refreshEnabled() {
  const bool man = manual_->isChecked();
  fitTol_->setEnabled(!busy_);
  refit_->setEnabled(!busy_ && !man);
  next_->setEnabled(!busy_ && !man && canCycle_);
  prev_->setEnabled(!busy_ && !man && canCycle_);
  pick_->setEnabled(man);
  pickInfo_->setVisible(man);
  flip_->setEnabled(!busy_ && has_);
  apply_->setEnabled(!busy_ && has_);
  orient_->setEnabled(!busy_ && has_);
}

double PlaneDialog::fitTolMm() const { return fitTol_->value(); }
double PlaneDialog::tolAboveMm() const { return above_->value(); }
double PlaneDialog::tolBelowMm() const { return allBelow_->isChecked() ? -1e6 : -below_->value(); }
bool PlaneDialog::keepCluster() const { return cluster_->isChecked(); }
bool PlaneDialog::manualMode() const { return manual_->isChecked(); }
// Word-wrapped labels in a form layout do not grow with their text by themselves: reserve the height for the dialog's width.
void PlaneDialog::setWrapped(QLabel* l, const QString& text) {
  l->setText(text);
  l->setMinimumHeight(text.isEmpty() ? 0 : l->heightForWidth(std::max(300, width() - 40)));
  adjustSize();
}
void PlaneDialog::setInfo(const QString& text) { setWrapped(info_, text); }
void PlaneDialog::setCandidateText(const QString& text, bool canCycle) {
  setWrapped(cand_, text);
  canCycle_ = canCycle;
  refreshEnabled();
}
void PlaneDialog::setPreviewText(const QString& text) { setWrapped(preview_, text); }
void PlaneDialog::setPickText(const QString& text) { pickInfo_->setText(text); }
void PlaneDialog::setPicking(bool on) {
  const QSignalBlocker b(pick_);
  pick_->setChecked(on);
}
void PlaneDialog::setBusy(bool busy) {
  busy_ = busy;
  refreshEnabled();
}
void PlaneDialog::setHasPlane(bool has) {
  has_ = has;
  refreshEnabled();
}
void PlaneDialog::closeEvent(QCloseEvent* e) {
  emit closedByUser();
  e->accept();
}
void PlaneDialog::reject() {
  emit closedByUser();
  QDialog::reject();
}

}  // namespace fox::studio
