#include "overlays.h"
#include "viewport.h"

#include <QFontMetrics>
#include <QLinearGradient>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <algorithm>
#include <cmath>

#include "theme.h"

namespace fox::studio {

namespace {
void transparent(QWidget* w) {
  w->setAttribute(Qt::WA_TranslucentBackground);
  w->setAutoFillBackground(false);
}
}  // namespace

// ---------------------------------------------------------------- thumbnail

ThumbnailWidget::ThumbnailWidget(QWidget* parent) : QWidget(parent) { transparent(this); }

void ThumbnailWidget::setImage(const QImage& img) {
  img_ = img;
  update();
}

void ThumbnailWidget::setPortrait(bool portrait) {
  if (portrait_ == portrait) return;
  portrait_ = portrait;
  updateGeometry();
  update();
}

QSize ThumbnailWidget::sizeHint() const { return portrait_ ? QSize(160, 290) : QSize(240, 135); }

void ThumbnailWidget::paintEvent(QPaintEvent*) {
  QPainter p(this);
  p.setRenderHint(QPainter::Antialiasing);
  const QRectF r = rect().adjusted(1, 1, -1, -1);
  QPainterPath clip;
  clip.addRoundedRect(r, 14, 14);
  p.save();
  p.setClipPath(clip);
  p.fillRect(r, QColor(0x20, 0x20, 0x20));
  if (!img_.isNull()) p.drawImage(r, img_);
  p.restore();
  QPen pen(QColor(70, 100, 255), 2);
  p.setPen(pen);
  const qreal l = 22, m = 18;
  for (int i = 0; i < 4; ++i) {
    const qreal x = (i & 1) ? r.right() - m : r.left() + m, y = (i & 2) ? r.bottom() - m : r.top() + m;
    const qreal dx = (i & 1) ? -l : l, dy = (i & 2) ? -l : l;
    p.drawLine(QPointF(x, y), QPointF(x + dx, y));
    p.drawLine(QPointF(x, y), QPointF(x, y + dy));
  }
}

// ---------------------------------------------------------------- depth histogram

DepthHistogramWidget::DepthHistogramWidget(QWidget* parent) : QWidget(parent) { transparent(this); }

void DepthHistogramWidget::setHistogram(const fox::app::DepthHistogram& h, bool problem) {
  h_ = h;
  problem_ = problem;
  update();
}

void DepthHistogramWidget::paintEvent(QPaintEvent*) {
  QPainter p(this);
  p.setRenderHint(QPainter::Antialiasing);
  const double zMin = h_.zMin, zMax = h_.zMax;
  const qreal top = 8, bottom = height() - 8, left = 22, axisX = left, maxW = width() - left - 6;
  const auto yOf = [&](double z) { return top + (zMax - z) / (zMax - zMin) * (bottom - top); };
  // axis with a tick every 30 mm from the far end (400, 370, ... 250)
  QFont f = font();
  f.setPixelSize(10);
  p.setFont(f);
  p.setPen(QPen(QColor(150, 150, 150), 1));
  p.drawLine(QPointF(axisX, top), QPointF(axisX, bottom));
  for (double z = zMax; z >= zMin - 1e-6; z -= 30.0) {
    const qreal y = yOf(z);
    p.setPen(QColor(150, 150, 150));
    p.drawLine(QPointF(axisX - 5, y), QPointF(axisX, y));
    p.setPen(QColor(140, 140, 140));
    p.drawText(QRectF(axisX + 4, y - 7, 40, 14), Qt::AlignLeft | Qt::AlignVCenter, QString::number(int(std::lround(z))));
  }
  const int n = int(h_.bins.size());
  if (n < 2 || h_.maxCount <= 0) return;
  QPainterPath path;
  const double w = (zMax - zMin) / n;
  path.moveTo(axisX, yOf(zMin + 0.5 * w));
  QVector<QPointF> pts;
  for (int i = 0; i < n; ++i) {  // bins[0] = nearest = bottom
    const double z = zMin + (i + 0.5) * w;
    pts.push_back(QPointF(axisX + maxW * h_.bins[size_t(i)] / h_.maxCount, yOf(z)));
  }
  std::reverse(pts.begin(), pts.end());  // top (far) to bottom (near)
  path = QPainterPath();
  path.moveTo(axisX, pts.front().y());
  for (const auto& pt : pts) path.lineTo(pt);
  path.lineTo(axisX, pts.back().y());
  path.closeSubpath();
  QLinearGradient g(axisX, 0, axisX + maxW, 0);
  if (problem_) {
    g.setColorAt(0, QColor(255, 26, 80, 60));
    g.setColorAt(1, QColor(255, 26, 80, 220));
  } else {
    g.setColorAt(0, QColor(110, 60, 190, 90));
    g.setColorAt(1, QColor(90, 120, 255, 230));
  }
  p.setPen(Qt::NoPen);
  p.setBrush(g);
  p.drawPath(path);
}

// ---------------------------------------------------------------- hint box

HintBox::HintBox(QWidget* parent) : QWidget(parent) {
  setObjectName("hintBox");
  setCursor(Qt::PointingHandCursor);
  updateSize();
}

void HintBox::setTexts(const QString& title, const QString& body) {
  title_ = title;
  body_ = body;
  updateSize();
  update();
}

void HintBox::updateSize() {
  QFont f = font();
  f.setPixelSize(15);
  QFontMetrics fm(f);
  const int w = 400;
  const QRect br = fm.boundingRect(QRect(0, 0, w - 40, 1000), Qt::TextWordWrap, body_);
  setFixedSize(w, collapsed_ ? 52 : 52 + br.height() + 24);
}

void HintBox::mousePressEvent(QMouseEvent* e) {
  if (e->position().y() < 52) {
    collapsed_ = !collapsed_;
    updateSize();
    update();
  }
}

void HintBox::paintEvent(QPaintEvent*) {
  QPainter p(this);
  p.setRenderHint(QPainter::Antialiasing);
  p.setPen(Qt::NoPen);
  p.setBrush(QColor(0x2d, 0x2d, 0x2d, 235));
  p.drawRoundedRect(rect(), 14, 14);
  QFont f = font();
  f.setPixelSize(16);
  p.setFont(f);
  p.setPen(QColor(0xa8, 0xa8, 0xa8));
  p.drawText(QRect(20, 0, width() - 60, 52), Qt::AlignVCenter | Qt::AlignLeft, title_);
  p.setBrush(QColor(0xa8, 0xa8, 0xa8));
  QPolygonF tri;
  if (collapsed_) tri << QPointF(width() - 36, 20) << QPointF(width() - 18, 20) << QPointF(width() - 27, 31);
  else tri << QPointF(width() - 36, 31) << QPointF(width() - 18, 31) << QPointF(width() - 27, 20);
  p.drawPolygon(tri);
  if (collapsed_) return;
  p.setPen(QPen(QColor(0x44, 0x44, 0x44), 1));
  p.drawLine(18, 52, width() - 18, 52);
  f.setPixelSize(15);
  p.setFont(f);
  p.setPen(QColor(0xd8, 0xd8, 0xd8));
  p.drawText(QRect(20, 60, width() - 40, height() - 64), Qt::TextWordWrap, body_);
}

// ---------------------------------------------------------------- scan button

ScanButton::ScanButton(QWidget* parent) : QWidget(parent) {
  setFixedSize(300, 70);
  setCursor(Qt::PointingHandCursor);
}

void ScanButton::setIdle(const QString& text, bool enabled) {
  if (mode_ == Mode::Idle && text_ == text && enabled_ == enabled) return;
  mode_ = Mode::Idle;
  text_ = text;
  enabled_ = enabled;
  setCursor(enabled ? Qt::PointingHandCursor : Qt::ArrowCursor);
  update();
}

void ScanButton::setScanning(int frames, const QString& unit, int limit) {
  const QString t = QString::number(frames) + (limit > 0 ? " / " + QString::number(limit) : QString()) + " " + unit;
  if (mode_ == Mode::Scanning && text_ == t) return;
  mode_ = Mode::Scanning;
  text_ = t;
  enabled_ = true;
  setCursor(Qt::PointingHandCursor);
  update();
}

void ScanButton::setBusy(const QString& text) {
  if (mode_ == Mode::Busy && text_ == text) return;
  mode_ = Mode::Busy;
  text_ = text;
  enabled_ = false;
  setCursor(Qt::ArrowCursor);
  update();
}

void ScanButton::setTableInit(const QString& text) {
  if (mode_ == Mode::TableInit && text_ == text) return;
  mode_ = Mode::TableInit;
  text_ = text;
  enabled_ = true;
  setCursor(Qt::PointingHandCursor);
  setToolTip(QString());
  update();
}

void ScanButton::setTableInitialising(const QString& text, int done, int total) {
  if (mode_ == Mode::TableInitialising && text_ == text && done_ == done && total_ == total) return;
  mode_ = Mode::TableInitialising;
  text_ = text;
  done_ = done;
  total_ = total;
  enabled_ = true;
  setCursor(Qt::PointingHandCursor);
  setToolTip(QString());
  update();
}

void ScanButton::setTableReady(int number, const QString& scanText, const QString& counterTip) {
  if (mode_ == Mode::TableReady && text_ == scanText && number_ == number && tip_ == counterTip) return;
  mode_ = Mode::TableReady;
  text_ = scanText;
  number_ = number;
  tip_ = counterTip;
  enabled_ = true;
  setCursor(Qt::PointingHandCursor);
  setToolTip(counterTip);
  update();
}

void ScanButton::mousePressEvent(QMouseEvent* e) {
  if (!enabled_) return;
  pressed_ = true;
  pressedCounter_ = mode_ == Mode::TableReady && e->pos().x() < height();
  update();
}

void ScanButton::mouseReleaseEvent(QMouseEvent* e) {
  const bool hit = pressed_ && rect().contains(e->pos());
  const bool counter = pressedCounter_ && e->pos().x() < height();
  pressed_ = pressedCounter_ = false;
  update();
  if (!hit) return;
  if (mode_ == Mode::TableReady && counter) emit counterClicked();
  else if (!(mode_ == Mode::TableReady && e->pos().x() < height() + 8)) emit clicked();  // the gap is no button
}

void ScanButton::paintEvent(QPaintEvent*) {
  QPainter p(this);
  p.setRenderHint(QPainter::Antialiasing);
  p.setPen(Qt::NoPen);
  const bool scanning = mode_ == Mode::Scanning || mode_ == Mode::TableInitialising;
  QColor bg = scanning ? QColor(255, 255, 255) : enabled_ ? QColor(90, 125, 255) : QColor(70, 80, 120);
  if (pressed_) bg = bg.darker(120);
  QFont f = font();
  f.setPixelSize(26);
  f.setBold(true);
  auto playIcon = [&](int x, const QColor& col) {
    p.setPen(Qt::NoPen);
    p.setBrush(col);
    const QPointF tri[3] = {QPointF(x, 21), QPointF(x, 49), QPointF(x + 24, 35)};
    p.drawPolygon(tri, 3);
  };
  if (mode_ == Mode::TableReady) {
    // separate round counter (left) and Scan button (right)
    const int d = height();
    QColor ring = QColor(255, 255, 255);
    if (pressed_ && pressedCounter_) ring = ring.darker(120);
    p.setBrush(QColor(40, 44, 60));
    p.setPen(QPen(ring, 3));
    p.drawEllipse(QRectF(2, 2, d - 4, d - 4));
    p.setFont(f);
    p.setPen(ring);
    p.drawText(QRect(0, 0, d, d), Qt::AlignCenter, QString::number(number_));
    const QRect pill(d + 10, 0, width() - d - 10, height());
    p.setPen(Qt::NoPen);
    p.setBrush(pressed_ && !pressedCounter_ ? QColor(90, 125, 255).darker(120) : QColor(90, 125, 255));
    p.drawRoundedRect(pill, height() / 2.0, height() / 2.0);
    const int tw = QFontMetrics(f).horizontalAdvance(text_);
    const int x0 = pill.x() + (pill.width() - (34 + tw)) / 2;
    playIcon(x0, Qt::white);
    p.setFont(f);
    p.setPen(Qt::white);
    p.drawText(QRect(x0 + 34, 0, tw + 4, height()), Qt::AlignVCenter | Qt::AlignLeft, text_);
    return;
  }
  p.setBrush(bg);
  p.drawRoundedRect(rect(), height() / 2.0, height() / 2.0);
  p.setFont(f);
  if (mode_ == Mode::TableInit) {
    const int tw = QFontMetrics(f).horizontalAdvance(text_);
    const int x0 = (width() - (34 + tw)) / 2;
    playIcon(x0, Qt::white);
    p.setPen(Qt::white);
    p.drawText(QRect(x0 + 34, 0, tw + 4, height()), Qt::AlignVCenter | Qt::AlignLeft, text_);
    return;
  }
  if (mode_ == Mode::TableInitialising) {
    const QColor pink(255, 26, 168);
    if (total_ > 0) {  // progress under the label
      p.setPen(Qt::NoPen);
      p.setBrush(QColor(255, 26, 168, 70));
      const int w = (width() - 60) * std::clamp(done_, 0, total_) / total_;
      p.drawRoundedRect(QRect(30, height() - 14, width() - 60, 5), 2.5, 2.5);
      p.setBrush(pink);
      p.drawRoundedRect(QRect(30, height() - 14, w, 5), 2.5, 2.5);
    }
    const int tw = QFontMetrics(f).horizontalAdvance(text_);
    const int cx = (width() - (34 + tw)) / 2;
    p.setPen(Qt::NoPen);
    p.setBrush(pink);
    p.drawRect(cx, 16, 7, 26);
    p.drawRect(cx + 15, 16, 7, 26);
    p.setPen(pink);
    p.drawText(QRect(cx + 34, 0, tw + 4, height() - 12), Qt::AlignVCenter | Qt::AlignLeft, text_);
    return;
  }
  if (scanning) {
    const QColor pink(255, 26, 168);
    p.setPen(Qt::NoPen);
    p.setBrush(pink);
    const int cx = width() / 2 - QFontMetrics(f).horizontalAdvance(text_) / 2 - 22;
    p.drawRect(cx, 22, 7, 26);
    p.drawRect(cx + 15, 22, 7, 26);
    p.setPen(pink);
    p.drawText(QRect(cx + 34, 0, width() - cx - 34, height()), Qt::AlignVCenter | Qt::AlignLeft, text_);
  } else {
    p.setPen(enabled_ ? Qt::white : QColor(150, 155, 185));
    p.drawText(rect(), Qt::AlignCenter, text_);
  }
}

// ---------------------------------------------------------------- axis gizmo

AxisGizmo::AxisGizmo(QWidget* parent) : QWidget(parent) {
  transparent(this);
  setFixedSize(90, 90);
}

void AxisGizmo::setRotation(const QMatrix4x4& m) {
  rot_ = m;
  update();
}

void AxisGizmo::paintEvent(QPaintEvent*) {
  QPainter p(this);
  p.setRenderHint(QPainter::Antialiasing);
  const QPointF c(width() / 2.0, height() / 2.0);
  const qreal s = 22;
  auto proj = [&](QVector3D v) {
    const QVector3D r = rot_.mapVector(v);  // camera space: x right, y up, z towards the viewer
    return std::pair<QPointF, float>(QPointF(c.x() + r.x() * s, c.y() - r.y() * s), r.z());
  };
  // cube outline
  QPen cube(QColor(190, 190, 190, 200), 1.2);
  p.setPen(cube);
  QPointF cp[8];
  for (int i = 0; i < 8; ++i) cp[i] = proj(QVector3D((i & 1) ? 0.5f : -0.5f, (i & 2) ? 0.5f : -0.5f, (i & 4) ? 0.5f : -0.5f)).first;
  for (int i = 0; i < 8; ++i)
    for (int b = 0; b < 3; ++b)
      if (!(i & (1 << b))) p.drawLine(cp[i], cp[i | (1 << b)]);
  struct Ax { QVector3D v; QColor col; const char* name; } axes[3] = {
      {{1, 0, 0}, QColor(235, 60, 60), "X"}, {{0, 1, 0}, QColor(80, 220, 80), "Y"}, {{0, 0, 1}, QColor(70, 120, 255), "Z"}};
  QFont f = font();
  f.setPixelSize(10);
  f.setBold(true);
  p.setFont(f);
  for (const auto& a : axes) {  // scan-frame axes: x right, y down, z forward -> shown as given
    const auto e = proj(a.v * 1.0f);
    p.setPen(QPen(a.col, 2));
    p.drawLine(c, e.first);
    p.drawText(QRectF(e.first.x() - 6, e.first.y() - 6, 12, 12), Qt::AlignCenter, a.name);
  }
}

RegionOverlay::RegionOverlay(QWidget* parent) : QWidget(parent) {
  setAttribute(Qt::WA_TransparentForMouseEvents);
  setAttribute(Qt::WA_TranslucentBackground);
}

void RegionOverlay::setPolygon(const QPolygonF& p) {
  poly_ = p;
  update();
}

void RegionOverlay::paintEvent(QPaintEvent*) {
  if (poly_.size() < 2) return;
  QPainter p(this);
  p.setRenderHint(QPainter::Antialiasing);
  p.setPen(QPen(QColor(255, 255, 255, 230), 1.5, Qt::DashLine));
  p.setBrush(QColor(255, 60, 60, 40));
  p.drawPolygon(poly_);
}

MeasureOverlay::MeasureOverlay(Viewport* vp, QWidget* parent) : QWidget(parent), vp_(vp) {
  setAttribute(Qt::WA_TransparentForMouseEvents);
  setAttribute(Qt::WA_TranslucentBackground);
}

void MeasureOverlay::setItems(const QVector<Item>& items) {
  items_ = items;
  update();
}

void MeasureOverlay::setPending(bool on, const QVector3D& a) {
  pending_ = on;
  pendingPoint_ = a;
  if (!on) haveCursor_ = false;
  update();
}

void MeasureOverlay::setCursor(const QPointF& p) {
  cursor_ = p;
  haveCursor_ = true;
  if (pending_) update();
}

bool MeasureOverlay::project(const QVector3D& w, QPointF* out) const {
  const QVector4D c = vp_->viewProjection() * QVector4D(w, 1.f);
  if (c.w() <= 1e-6f) return false;
  *out = QPointF((c.x() / c.w() * 0.5f + 0.5f) * width(), (0.5f - c.y() / c.w() * 0.5f) * height());
  return true;
}

void MeasureOverlay::paintEvent(QPaintEvent*) {
  if (items_.isEmpty() && !pending_) return;
  QPainter p(this);
  p.setRenderHint(QPainter::Antialiasing);
  auto marker = [&](const QPointF& q, const QColor& c) {
    p.setPen(QPen(QColor(0, 0, 0, 200), 3));
    p.setBrush(Qt::NoBrush);
    p.drawEllipse(q, 5.5, 5.5);
    p.setPen(QPen(c, 1.6));
    p.drawEllipse(q, 5.5, 5.5);
    p.drawLine(q + QPointF(-9, 0), q + QPointF(9, 0));
    p.drawLine(q + QPointF(0, -9), q + QPointF(0, 9));
  };
  for (const Item& it : items_) {
    QPointF a, b;
    const bool ha = project(it.a, &a), hb = project(it.b, &b);
    const QColor c = it.selected ? QColor(255, 210, 60) : QColor(60, 230, 255);
    if (ha && hb) {
      p.setPen(QPen(QColor(0, 0, 0, 200), 3.4));
      p.drawLine(a, b);
      p.setPen(QPen(c, 1.8));
      p.drawLine(a, b);
    }
    if (ha) marker(a, c);
    if (hb) marker(b, c);
    if (ha && hb) {
      QFont f = p.font();
      f.setBold(true);
      p.setFont(f);
      const QFontMetrics fm(f);
      const QRectF tr = QRectF(fm.boundingRect(it.label)).adjusted(-6, -3, 6, 3);
      QRectF box = tr;
      box.moveCenter((a + b) * 0.5 + QPointF(0, -16));
      p.setPen(Qt::NoPen);
      p.setBrush(QColor(20, 20, 20, 215));
      p.drawRoundedRect(box, 4, 4);
      p.setPen(c);
      p.drawText(box, Qt::AlignCenter, it.label);
    }
  }
  if (pending_) {
    QPointF a;
    if (project(pendingPoint_, &a)) {
      marker(a, QColor(255, 210, 60));
      if (haveCursor_) {
        p.setPen(QPen(QColor(255, 210, 60, 200), 1.4, Qt::DashLine));
        p.drawLine(a, cursor_);
      }
    }
  }
}

}  // namespace fox::studio
