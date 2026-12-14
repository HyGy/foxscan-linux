#include "align_panel.h"

#include <QCheckBox>
#include <QColor>
#include <QFrame>
#include <QCloseEvent>
#include <QComboBox>
#include <QFontMetrics>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QListWidget>
#include <QPainter>
#include <QPixmap>
#include <QPushButton>
#include <QVBoxLayout>

#include "viewport.h"

namespace fox::studio {

namespace {
QIcon swatchIcon(const QColor& c) {
  QPixmap pm(14, 14);
  pm.fill(c);
  return QIcon(pm);
}
}  // namespace

AlignDialog::AlignDialog(QWidget* parent, TrFn tr) : QDialog(parent, Qt::Tool) {
  setWindowTitle(tr("studio.align.title"));
  setModal(false);
  setMinimumWidth(400);
  auto* v = new QVBoxLayout(this);
  auto* form = new QFormLayout();
  reference_ = new QComboBox(this);
  reference_->setObjectName("alignReference");
  form->addRow(tr("studio.align.reference"), reference_);
  v->addLayout(form);
  autoBtn_ = new QPushButton(tr("studio.align.auto"), this);
  autoBtn_->setToolTip(tr("studio.align.autoTip"));
  v->addWidget(autoBtn_);
  auto* line = new QFrame(this);
  line->setFrameShape(QFrame::HLine);
  v->addWidget(line);
  auto* manualTitle = new QLabel(tr("studio.align.manual"), this);
  QFont f = manualTitle->font();
  f.setBold(true);
  manualTitle->setFont(f);
  v->addWidget(manualTitle);
  auto* form2 = new QFormLayout();
  move_ = new QComboBox(this);
  move_->setObjectName("alignMove");
  form2->addRow(tr("studio.align.move"), move_);
  v->addLayout(form2);
  hint_ = new QLabel(this);
  hint_->setWordWrap(true);
  v->addWidget(hint_);
  pairs_ = new QListWidget(this);
  pairs_->setMinimumHeight(110);
  v->addWidget(pairs_);
  auto* row = new QHBoxLayout();
  delBtn_ = new QPushButton(tr("studio.align.deletePair"), this);
  clearBtn_ = new QPushButton(tr("studio.align.clearPairs"), this);
  row->addWidget(delBtn_);
  row->addWidget(clearBtn_);
  row->addStretch();
  v->addLayout(row);
  refine_ = new QCheckBox(tr("studio.align.refine"), this);
  refine_->setChecked(true);
  v->addWidget(refine_);
  manualBtn_ = new QPushButton(tr("studio.align.manualRun"), this);
  v->addWidget(manualBtn_);
  info_ = new QLabel(this);
  info_->setWordWrap(true);
  v->addWidget(info_);
  auto* close = new QPushButton(tr("app.btn.close"), this);
  auto* crow = new QHBoxLayout();
  crow->addStretch();
  crow->addWidget(close);
  v->addLayout(crow);

  connect(autoBtn_, &QPushButton::clicked, this, &AlignDialog::autoRequested);
  connect(manualBtn_, &QPushButton::clicked, this, &AlignDialog::manualRequested);
  connect(delBtn_, &QPushButton::clicked, this, [this] {
    if (selectedPair() >= 0) emit deletePairRequested(selectedPair());
  });
  connect(clearBtn_, &QPushButton::clicked, this, &AlignDialog::clearPairsRequested);
  connect(close, &QPushButton::clicked, this, &QDialog::reject);
  for (QComboBox* c : {reference_, move_})
    connect(c, &QComboBox::currentIndexChanged, this, [this] {
      if (!filling_) emit scansChanged();
    });
}

void AlignDialog::setScans(const std::vector<Entry>& scans, int preferredReference, int preferredMove) {
  const int keepRef = reference_->currentData().isValid() ? reference_->currentData().toInt() : -1;
  const int keepMove = move_->currentData().isValid() ? move_->currentData().toInt() : -1;
  filling_ = true;
  for (QComboBox* c : {reference_, move_}) c->clear();
  for (const Entry& e : scans)
    for (QComboBox* c : {reference_, move_}) c->addItem(swatchIcon(e.colour), e.name, e.id);
  auto choose = [&](QComboBox* c, int want, int fallback) {
    int i = want >= 0 ? c->findData(want) : -1;
    if (i < 0) i = fallback >= 0 ? c->findData(fallback) : -1;
    if (i >= 0) c->setCurrentIndex(i);
  };
  choose(reference_, keepRef, preferredReference);
  int moveWant = keepMove;
  if (moveWant < 0 || moveWant == referenceId()) moveWant = preferredMove;
  if (moveWant < 0 || moveWant == referenceId())
    for (const Entry& e : scans)
      if (e.id != referenceId()) {
        moveWant = e.id;
        break;
      }
  choose(move_, moveWant, -1);
  filling_ = false;
}

int AlignDialog::referenceId() const { return reference_->currentData().isValid() ? reference_->currentData().toInt() : -1; }
int AlignDialog::moveId() const { return move_->currentData().isValid() ? move_->currentData().toInt() : -1; }
bool AlignDialog::refine() const { return refine_->isChecked(); }
void AlignDialog::setRefine(bool on) { refine_->setChecked(on); }
int AlignDialog::selectedPair() const { return pairs_->currentRow(); }

void AlignDialog::setPairs(const QStringList& rows) {
  const int keep = pairs_->currentRow();
  pairs_->clear();
  pairs_->addItems(rows);
  if (keep >= 0 && keep < rows.size()) pairs_->setCurrentRow(keep);
  delBtn_->setEnabled(!rows.isEmpty());
  clearBtn_->setEnabled(!rows.isEmpty());
}

void AlignDialog::setHint(const QString& text) { hint_->setText(text); }
void AlignDialog::setInfo(const QString& text) { info_->setText(text); }

void AlignDialog::setBusy(bool busy, bool canAuto, bool canManual) {
  autoBtn_->setEnabled(!busy && canAuto);
  manualBtn_->setEnabled(!busy && canManual);
  reference_->setEnabled(!busy);
  move_->setEnabled(!busy);
}

void AlignDialog::closeEvent(QCloseEvent* e) {
  emit closedByUser();
  e->accept();
}

void AlignDialog::reject() {
  emit closedByUser();
  QDialog::reject();
}

// ---------------------------------------------------------------- overlay

AlignOverlay::AlignOverlay(Viewport* vp, QWidget* parent) : QWidget(parent), vp_(vp) {
  setAttribute(Qt::WA_TransparentForMouseEvents);
  setAttribute(Qt::WA_TranslucentBackground);
}

void AlignOverlay::setColours(const QColor& m, const QColor& r) {
  moveColour_ = m;
  refColour_ = r;
  update();
}

void AlignOverlay::setPairs(const QVector<Pair>& pairs) {
  pairs_ = pairs;
  update();
}

void AlignOverlay::setPending(bool on, const QVector3D& a, int number) {
  pending_ = on;
  pendingPoint_ = a;
  pendingNumber_ = number;
  if (!on) haveCursor_ = false;
  update();
}

void AlignOverlay::setCursor(const QPointF& p) {
  cursor_ = p;
  haveCursor_ = true;
  if (pending_) update();
}

bool AlignOverlay::project(const QVector3D& w, QPointF* out) const {
  const QVector4D c = vp_->viewProjection() * QVector4D(w, 1.f);
  if (c.w() <= 1e-6f) return false;
  *out = QPointF((c.x() / c.w() * 0.5f + 0.5f) * width(), (0.5f - c.y() / c.w() * 0.5f) * height());
  return true;
}

void AlignOverlay::paintEvent(QPaintEvent*) {
  if (pairs_.isEmpty() && !pending_) return;
  QPainter p(this);
  p.setRenderHint(QPainter::Antialiasing);
  QFont f = p.font();
  f.setBold(true);
  p.setFont(f);
  auto marker = [&](const QPointF& q, const QColor& c, int number, bool sel) {
    p.setPen(QPen(QColor(0, 0, 0, 220), 4.2));
    p.setBrush(Qt::NoBrush);
    p.drawEllipse(q, 7, 7);
    p.setPen(QPen(sel ? QColor(255, 255, 255) : c, 2.2));
    p.drawEllipse(q, 7, 7);
    const QString t = QString::number(number);
    const QPointF tp = q + QPointF(10, -9);
    p.setPen(QColor(0, 0, 0, 230));
    for (int dx = -1; dx <= 1; ++dx)
      for (int dy = -1; dy <= 1; ++dy) p.drawText(tp + QPointF(dx, dy), t);
    p.setPen(c);
    p.drawText(tp, t);
  };
  int row = 0;
  for (const Pair& pr : pairs_) {
    QPointF a, b;
    const bool ha = project(pr.a, &a), hb = project(pr.b, &b);
    const bool sel = row++ == selected_;
    if (ha && hb) {
      p.setPen(QPen(QColor(0, 0, 0, 160), 2.6));
      p.drawLine(a, b);
      p.setPen(QPen(QColor(235, 235, 235, 190), 1.0, Qt::DashLine));
      p.drawLine(a, b);
    }
    if (ha) marker(a, moveColour_, pr.number, sel);
    if (hb) marker(b, refColour_, pr.number, sel);
  }
  if (pending_) {
    QPointF a;
    if (project(pendingPoint_, &a)) {
      if (haveCursor_) {
        p.setPen(QPen(QColor(235, 235, 235, 200), 1.2, Qt::DashLine));
        p.drawLine(a, cursor_);
      }
      marker(a, moveColour_, pendingNumber_, false);
    }
  }
}

}  // namespace fox::studio
