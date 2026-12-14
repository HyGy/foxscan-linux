// Alignment tool of fox-studio (task 18, A3 part 2a): the non-modal Align panel and the overlay with the numbered marker pairs.
#pragma once
#include <QColor>
#include <QDialog>
#include <QVector3D>
#include <QVector>
#include <QWidget>
#include <functional>
#include <vector>

class QCheckBox;
class QComboBox;
class QLabel;
class QListWidget;
class QPushButton;

namespace fox::studio {

class Viewport;
using TrFn = std::function<QString(const char*)>;

// Reference scan, automatic alignment of the selected scans, and the manual point-pair alignment. It holds no state of the
// alignment itself: the main window feeds it the scan names, pair texts and messages and reacts to its signals.
class AlignDialog : public QDialog {
  Q_OBJECT
 public:
  AlignDialog(QWidget* parent, TrFn tr);
  struct Entry {
    int id = 0;
    QString name;
    QColor colour;
  };
  // Refills the scan combos (keeps the chosen scans when they still exist).
  void setScans(const std::vector<Entry>& scans, int preferredReference, int preferredMove);
  int referenceId() const;
  int moveId() const;
  bool refine() const;
  void setRefine(bool on);
  int selectedPair() const;  // row of the pair list or -1
  void setPairs(const QStringList& rows);
  void setHint(const QString& text);
  void setInfo(const QString& text);
  void setBusy(bool busy, bool canAuto, bool canManual);
 signals:
  void autoRequested();
  void manualRequested();
  void scansChanged();  // another reference / scan to move: the pairs no longer apply
  void deletePairRequested(int row);
  void clearPairsRequested();
  void closedByUser();
 protected:
  void closeEvent(QCloseEvent*) override;
  void reject() override;

 private:
  QComboBox *reference_, *move_;
  QListWidget* pairs_;
  QCheckBox* refine_;
  QLabel *hint_, *info_;
  QPushButton *autoBtn_, *manualBtn_, *delBtn_, *clearBtn_;
  bool filling_ = false;
};

// Markers over the 3D view: a numbered ring per picked point in the colour of its scan, a thin line between the two points of
// a pair, the pending first point with a rubber line to the cursor. Transparent for the mouse.
class AlignOverlay : public QWidget {
  Q_OBJECT
 public:
  struct Pair {
    QVector3D a, b;
    int number = 0;
  };
  AlignOverlay(Viewport* vp, QWidget* parent);
  void setColours(const QColor& moveColour, const QColor& refColour);
  void setPairs(const QVector<Pair>& pairs);
  void setPending(bool on, const QVector3D& a, int number);
  void setCursor(const QPointF& p);
  void setSelected(int row) {
    selected_ = row;
    update();
  }

 protected:
  void paintEvent(QPaintEvent*) override;

 private:
  bool project(const QVector3D& w, QPointF* out) const;
  Viewport* vp_;
  QVector<Pair> pairs_;
  QColor moveColour_{255, 150, 60}, refColour_{80, 170, 255};
  bool pending_ = false, haveCursor_ = false;
  QVector3D pendingPoint_;
  int pendingNumber_ = 0, selected_ = -1;
  QPointF cursor_;
};

}  // namespace fox::studio
