// Custom-drawn overlay widgets of the fox-studio viewport (all transparent children of the 3D view).
#pragma once
#include <QImage>
#include <QMatrix4x4>
#include <QPolygonF>
#include <QWidget>

#include <QVector3D>
#include <QVector>

#include "app/depth_histogram.h"

namespace fox::studio {

// Camera-B thumbnail with rounded corners and blue corner brackets (the factory "aim here" frame).
class ThumbnailWidget : public QWidget {
  Q_OBJECT
 public:
  explicit ThumbnailWidget(QWidget* parent = nullptr);
  void setImage(const QImage& img);
  void setPortrait(bool portrait);
  QSize sizeHint() const override;
 protected:
  void paintEvent(QPaintEvent*) override;
 private:
  QImage img_;
  bool portrait_ = true;
};

// Vertical depth histogram: nearest (zMin) at the bottom, labels every 30 mm from zMax down to zMin.
class DepthHistogramWidget : public QWidget {
  Q_OBJECT
 public:
  explicit DepthHistogramWidget(QWidget* parent = nullptr);
  void setHistogram(const fox::app::DepthHistogram& h, bool problem);
  QSize sizeHint() const override { return QSize(150, 290); }
 protected:
  void paintEvent(QPaintEvent*) override;
 private:
  fox::app::DepthHistogram h_;
  bool problem_ = false;
};

// Collapsible instruction box ("In Preview" / "In Scan").
class HintBox : public QWidget {
  Q_OBJECT
 public:
  explicit HintBox(QWidget* parent = nullptr);
  void setTexts(const QString& title, const QString& body);
 protected:
  void paintEvent(QPaintEvent*) override;
  void mousePressEvent(QMouseEvent*) override;
 private:
  void updateSize();
  QString title_, body_;
  bool collapsed_ = false;
};

// Big rounded Scan button; while scanning it shows a pause glyph and the frame counter.
class ScanButton : public QWidget {
  Q_OBJECT
 public:
  explicit ScanButton(QWidget* parent = nullptr);
  void setIdle(const QString& text, bool enabled);
  // `limit` > 0 (table scan auto stop, factory Algo/ScanFrameCnt) is shown as "frames / limit".
  void setScanning(int frames, const QString& unit, int limit = 0);
  void setBusy(const QString& text);  // disabled, shows a text (e.g. "Optimising")
  // Table Scan flow (task 18, A3 part 2b): "Initial" / "Retry" with a play icon, "Initialing" with a pause icon and a progress
  // bar (click = cancel), and a counter circle with a separate "Scan" button. Circle number = ASSUMPTION (scan number).
  void setTableInit(const QString& text);
  void setTableInitialising(const QString& text, int done, int total);
  void setTableReady(int number, const QString& scanText, const QString& counterTip);
 signals:
  void clicked();
  void counterClicked();  // table flow: the circle (ASSUMPTION: the factory meaning is unknown; the app does nothing with it)
 protected:
  void paintEvent(QPaintEvent*) override;
  void mousePressEvent(QMouseEvent*) override;
  void mouseReleaseEvent(QMouseEvent*) override;
 private:
  enum class Mode { Idle, Scanning, Busy, TableInit, TableInitialising, TableReady } mode_ = Mode::Idle;
  QString text_, tip_;
  int number_ = 0, done_ = 0, total_ = 0;
  bool enabled_ = true, pressed_ = false, pressedCounter_ = false;
};

// Small axis cube / gizmo showing the orientation of the view.
class AxisGizmo : public QWidget {
  Q_OBJECT
 public:
  explicit AxisGizmo(QWidget* parent = nullptr);
  void setRotation(const QMatrix4x4& worldToCamera);
 protected:
  void paintEvent(QPaintEvent*) override;
 private:
  QMatrix4x4 rot_;
};

// Rubber band of the lasso / rectangle selection (transparent for the mouse).
class RegionOverlay : public QWidget {
  Q_OBJECT
 public:
  explicit RegionOverlay(QWidget* parent = nullptr);
  void setPolygon(const QPolygonF& p);
 protected:
  void paintEvent(QPaintEvent*) override;
 private:
  QPolygonF poly_;
};

class Viewport;

// Measurements drawn over the 3D view: line, end markers and a distance label per measurement, the pending first point with a
// rubber line to the cursor. Projects with the viewport's current matrices; transparent for the mouse.
class MeasureOverlay : public QWidget {
  Q_OBJECT
 public:
  struct Item {
    QVector3D a, b;
    QString label;
    bool selected = false;
  };
  MeasureOverlay(Viewport* vp, QWidget* parent);
  void setItems(const QVector<Item>& items);
  void setPending(bool on, const QVector3D& a);
  void setCursor(const QPointF& p);
 protected:
  void paintEvent(QPaintEvent*) override;
 private:
  bool project(const QVector3D& w, QPointF* out) const;
  Viewport* vp_;
  QVector<Item> items_;
  bool pending_ = false;
  QVector3D pendingPoint_;
  QPointF cursor_;
  bool haveCursor_ = false;
};

}  // namespace fox::studio
