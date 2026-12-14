#include "theme.h"

#include <QPainter>
#include <QPainterPath>
#include <QPixmap>

namespace fox::studio {

QString darkStyleSheet() {
  return R"(
* { font-family: "Noto Sans", "DejaVu Sans", sans-serif; font-size: 13px; }
QMainWindow, QWidget#root { background: #252525; }
QWidget { color: #c8c8c8; }
QMenuBar { background: #1f1f1f; color: #b8b8b8; padding: 4px 8px; }
QMenuBar::item { padding: 6px 12px; background: transparent; }
QMenuBar::item:selected { background: #333; color: #fff; }
QMenu { background: #2b2b2b; border: 1px solid #444; padding: 4px; }
QMenu::item { padding: 6px 24px; }
QMenu::item:selected { background: #3d4a80; }
QMenu::item:disabled { color: #666; }
QStatusBar { background: #1f1f1f; color: #aaa; }
QStatusBar QLabel { padding: 2px 8px; }
QToolTip { background: #333; color: #ddd; border: 1px solid #555; padding: 4px; }
QTabBar { background: transparent; }
QTabBar::tab { background: transparent; color: #8a8a8a; font-size: 22px; padding: 10px 28px 8px 28px; border-bottom: 3px solid transparent; }
QTabBar::tab:selected { color: #ffffff; border-bottom: 3px solid #e8e8e8; }
QTabBar::tab:disabled { color: #555; }
QWidget#toolbar { background: #1f1f1f; }
QToolButton { background: transparent; border: none; border-radius: 6px; padding: 6px; }
QToolButton:hover:enabled { background: #3a3a3a; }
QToolButton:checked { background: #3d4a80; }
QToolButton:disabled { opacity: 0.4; }
QWidget#rightPanel { background: #2b2b2b; }
QPushButton#panelTab { background: transparent; border: none; color: #8a8a8a; font-size: 18px; padding: 10px 14px; border-bottom: 2px solid transparent; }
QPushButton#panelTab:checked { color: #fff; border-bottom: 2px solid #e8e8e8; }
QPushButton#segment { background: #343434; border: none; padding: 7px 16px; color: #aaa; }
QPushButton#segment:checked { background: #5a7dff; color: white; }
QPushButton#segment:disabled { color: #666; background: #2e2e2e; }
QPushButton#primary { background: #5a7dff; color: white; border: none; border-radius: 22px; font-size: 17px; font-weight: bold; padding: 12px 36px; }
QPushButton#primary:disabled { background: #3a4366; color: #8890b0; }
QPushButton { background: #3a3a3a; border: 1px solid #4a4a4a; border-radius: 4px; padding: 5px 12px; }
QPushButton:hover:enabled { background: #444; }
QSlider { min-height: 24px; }
QSlider::groove:horizontal { height: 3px; background: #555; }
QSlider::sub-page:horizontal { background: #5a7dff; }
QSlider::handle:horizontal { background: #e6e6e6; width: 18px; margin: -8px 0; border-radius: 9px; }
QSlider::handle:horizontal:disabled { background: #777; }
QLabel#sectionTitle { color: #9a9a9a; font-size: 15px; }
QLabel#bigTitle { color: #d8d8d8; font-size: 17px; }
QCheckBox { spacing: 8px; padding: 4px 0; }
QCheckBox:disabled { color: #666; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #666; background: #333; border-radius: 3px; }
QCheckBox::indicator:checked { background: #5a7dff; border-color: #5a7dff; }
QTreeWidget { background: #2b2b2b; border: none; outline: 0; alternate-background-color: #2b2b2b; }
QTreeWidget::item { padding: 5px 2px; }
QTreeWidget::item:selected { background: #3d4a80; color: #fff; }
QProgressBar { background: #333; border: none; border-radius: 3px; height: 8px; text-align: center; color: transparent; }
QProgressBar::chunk { background: #5a7dff; border-radius: 3px; }
QLabel#overlayStat { color: #bdbdbd; font-size: 15px; background: transparent; }
QLabel#slamLabel { font-size: 18px; font-weight: bold; background: transparent; }
QWidget#hintBox { background: #2d2d2d; border-radius: 12px; }
QSplitter::handle { background: #1f1f1f; }
)";
}

namespace {
void drawGlyph(QPainter& p, Glyph g, const QColor& c, int s) {
  p.setRenderHint(QPainter::Antialiasing);
  QPen pen(c, 1.8);
  pen.setCapStyle(Qt::RoundCap);
  pen.setJoinStyle(Qt::RoundJoin);
  p.setPen(pen);
  p.setBrush(Qt::NoBrush);
  const qreal a = s * 0.16, b = s * 0.84, m = s * 0.5;
  switch (g) {
    case Glyph::Fit: {
      const qreal l = s * 0.28;
      for (int i = 0; i < 4; ++i) {
        const qreal x = (i & 1) ? b : a, y = (i & 2) ? b : a;
        const qreal dx = (i & 1) ? -l : l, dy = (i & 2) ? -l : l;
        p.drawLine(QPointF(x, y), QPointF(x + dx, y));
        p.drawLine(QPointF(x, y), QPointF(x, y + dy));
      }
      p.drawRect(QRectF(s * 0.34, s * 0.34, s * 0.32, s * 0.32));
      break;
    }
    case Glyph::Select: case Glyph::Lasso: {
      if (g == Glyph::Lasso) {
        pen.setStyle(Qt::DashLine);
        p.setPen(pen);
        p.drawEllipse(QRectF(a, a, s * 0.55, s * 0.5));
        pen.setStyle(Qt::SolidLine);
        p.setPen(pen);
      } else {
        p.drawRect(QRectF(a, a, s * 0.5, s * 0.5));
      }
      QPainterPath arrow;
      arrow.moveTo(m, m);
      arrow.lineTo(m, b);
      arrow.lineTo(m + s * 0.12, b - s * 0.14);
      arrow.lineTo(b - s * 0.04, b - s * 0.08);
      arrow.closeSubpath();
      p.setBrush(c);
      p.drawPath(arrow);
      break;
    }
    case Glyph::Laptop:
      p.drawRect(QRectF(s * 0.22, s * 0.22, s * 0.56, s * 0.4));
      p.drawLine(QPointF(a, s * 0.74), QPointF(b, s * 0.74));
      break;
    case Glyph::Trash:
      p.drawLine(QPointF(s * 0.2, s * 0.26), QPointF(s * 0.8, s * 0.26));
      p.drawRect(QRectF(s * 0.38, s * 0.14, s * 0.24, s * 0.12));
      p.drawRoundedRect(QRectF(s * 0.26, s * 0.3, s * 0.48, s * 0.54), 3, 3);
      p.drawLine(QPointF(s * 0.42, s * 0.4), QPointF(s * 0.42, s * 0.74));
      p.drawLine(QPointF(s * 0.58, s * 0.4), QPointF(s * 0.58, s * 0.74));
      break;
    case Glyph::AddScan:
      p.drawRect(QRectF(s * 0.28, s * 0.14, s * 0.56, s * 0.56));
      p.drawRect(QRectF(s * 0.14, s * 0.3, s * 0.56, s * 0.56));
      p.drawLine(QPointF(s * 0.42, s * 0.58), QPointF(s * 0.42, s * 0.78));
      p.drawLine(QPointF(s * 0.32, s * 0.68), QPointF(s * 0.52, s * 0.68));
      break;
    case Glyph::Ruler: {
      p.save();
      p.translate(m, m);
      p.rotate(-45);
      p.drawRect(QRectF(-s * 0.4, -s * 0.1, s * 0.8, s * 0.2));
      for (int i = -3; i <= 3; ++i) p.drawLine(QPointF(i * s * 0.1, -s * 0.1), QPointF(i * s * 0.1, -s * 0.02));
      p.restore();
      break;
    }
    case Glyph::Box: {
      QPen d = pen;
      d.setStyle(Qt::DotLine);
      p.setPen(d);
      p.drawRect(QRectF(a, a, b - a, b - a));
      break;
    }
    case Glyph::Checker: {
      const int n = 4;
      const qreal w = (b - a) / n;
      p.setPen(Qt::NoPen);
      p.setBrush(c);
      for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x)
          if ((x + y) % 2 == 0) p.drawRect(QRectF(a + x * w, a + y * w, w, w));
      break;
    }
    case Glyph::Mouse:
      p.drawRoundedRect(QRectF(s * 0.3, s * 0.12, s * 0.4, s * 0.76), s * 0.2, s * 0.2);
      p.drawLine(QPointF(m, s * 0.12), QPointF(m, s * 0.4));
      break;
    case Glyph::Import: case Glyph::Export: {
      const bool imp = g == Glyph::Import;
      p.drawLine(QPointF(s * 0.14, s * 0.2), QPointF(s * 0.14, s * 0.8));
      p.drawLine(QPointF(s * 0.14, s * 0.2), QPointF(s * 0.34, s * 0.2));
      p.drawLine(QPointF(s * 0.14, s * 0.8), QPointF(s * 0.34, s * 0.8));
      const qreal x0 = imp ? s * 0.86 : s * 0.3, x1 = imp ? s * 0.3 : s * 0.86;
      p.drawLine(QPointF(x0, m), QPointF(x1, m));
      const qreal d = imp ? s * 0.12 : -s * 0.12;
      p.drawLine(QPointF(x1, m), QPointF(x1 + d, m - s * 0.12));
      p.drawLine(QPointF(x1, m), QPointF(x1 + d, m + s * 0.12));
      break;
    }
    case Glyph::Copy:
      p.drawRect(QRectF(s * 0.34, s * 0.14, s * 0.5, s * 0.5));
      p.drawRect(QRectF(s * 0.16, s * 0.34, s * 0.5, s * 0.5));
      break;
    case Glyph::Eye: case Glyph::EyeOff:
      p.drawEllipse(QRectF(s * 0.12, s * 0.3, s * 0.76, s * 0.4));
      p.drawEllipse(QRectF(s * 0.42, s * 0.42, s * 0.16, s * 0.16));
      if (g == Glyph::EyeOff) p.drawLine(QPointF(a, b), QPointF(b, a));
      break;
    case Glyph::Undo: case Glyph::Redo: {
      p.save();
      if (g == Glyph::Redo) {
        p.translate(s, 0);
        p.scale(-1, 1);
      }
      QPainterPath path;
      path.moveTo(s * 0.3, s * 0.34);
      path.cubicTo(s * 0.8, s * 0.2, s * 0.9, s * 0.8, s * 0.5, s * 0.8);
      p.drawPath(path);
      p.drawLine(QPointF(s * 0.3, s * 0.34), QPointF(s * 0.46, s * 0.2));
      p.drawLine(QPointF(s * 0.3, s * 0.34), QPointF(s * 0.46, s * 0.46));
      p.restore();
      break;
    }
    case Glyph::Link:
      p.drawRoundedRect(QRectF(s * 0.12, s * 0.36, s * 0.42, s * 0.28), s * 0.14, s * 0.14);
      p.drawRoundedRect(QRectF(s * 0.46, s * 0.36, s * 0.42, s * 0.28), s * 0.14, s * 0.14);
      break;
    case Glyph::Align:  // two overlapping squares and a joint dot
      p.drawRect(QRectF(s * 0.12, s * 0.12, s * 0.4, s * 0.4));
      p.drawRect(QRectF(s * 0.48, s * 0.48, s * 0.4, s * 0.4));
      p.setBrush(c);
      p.drawEllipse(QPointF(s * 0.5, s * 0.5), s * 0.06, s * 0.06);
      break;
  }
}
}  // namespace

QIcon glyphIcon(Glyph g, const QColor& c, int size) {
  QIcon icon;
  for (auto mode : {QIcon::Normal, QIcon::Disabled}) {
    QPixmap pm(size * 2, size * 2);
    pm.fill(Qt::transparent);
    QPainter p(&pm);
    p.scale(2, 2);
    QColor col = mode == QIcon::Disabled ? QColor(0x55, 0x55, 0x55) : c;
    drawGlyph(p, g, col, size);
    p.end();
    pm.setDevicePixelRatio(2);
    icon.addPixmap(pm, mode);
  }
  return icon;
}

}  // namespace fox::studio

namespace fox::studio {
QColor scanSwatch(int scanId) {
  static const QColor kSwatches[] = {{0x8c, 0x7b, 0xff}, {0xc8, 0xf0, 0x10}, {0xe0, 0xa0, 0x00}, {0xff, 0x8a, 0x3d}, {0x3d, 0xd6, 0xd0}, {0xff, 0x5c, 0x8a},
                                     {0x6b, 0xcf, 0x5e}, {0x4d, 0x9f, 0xff}, {0xe0, 0xc0, 0x50}, {0xb0, 0x60, 0xe0}, {0xe0, 0x60, 0x60}, {0x60, 0xe0, 0xa0},
                                     {0xa0, 0xa0, 0xff}, {0xff, 0xb0, 0xd0}, {0x90, 0xd0, 0x40}, {0x40, 0x90, 0x90}};
  const int n = static_cast<int>(sizeof(kSwatches) / sizeof(kSwatches[0]));
  return kSwatches[((scanId - 1) % n + n) % n];
}
}  // namespace fox::studio
