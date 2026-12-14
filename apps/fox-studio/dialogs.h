// Dialogs of fox-studio: settings, export, frame move/copy. They edit plain values; the main window
// applies them (same keys and validation as fox-scan).
#pragma once
#include <QDialog>
#include <functional>
#include <set>
#include <string>
#include <vector>

#include "app/scan_data.h"
#include "settings/settings.h"

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QListWidget;
class QPushButton;
class QSpinBox;

namespace fox::studio {

using TrFn = std::function<QString(const char*)>;

class SettingsDialog : public QDialog {
  Q_OBJECT
 public:
  SettingsDialog(QWidget* parent, TrFn tr, const jm::settings::Settings& cur, int minFirstPoints, const std::string& defaultRecordDir);
  jm::settings::Settings result() const { return result_; }  // valid after exec() == Accepted
  void accept() override;                                    // validates; the dialog stays open on an invalid value

 private:
  TrFn tr_;
  jm::settings::Settings cur_, result_;
  QComboBox *lang_, *exposure_, *orient_, *rot_, *mode_, *gpu_, *device_;
  QLineEdit *calib_, *recDir_;
  QSpinBox *frames_, *minFirst_, *liveFrames_, *liveMaxPoints_, *liveEvery_;
  QDoubleSpinBox *tolUp_, *removeAbove_, *tolDown_, *radius_, *liveVoxel_, *finishedVoxel_, *followDist_, *pointScale_, *pointBright_;
  QCheckBox *ttEnable_, *recRaw_, *liveColor_, *follow_;
  QLabel* error_;
};

struct ExportChoice {
  int type = 0;  // 0 mesh PLY, 1 mesh STL, 2 mesh OBJ, 3 cloud PLY, 4 cloud ASC
  bool watertight = false, factoryLevel = false;
  int levelOffset = 0;
  double resolution = 1.7;
  double maxGapMm = 0.0;
  std::string preset = "factory";  // "factory" | "detailed" | "custom" (what the fields equal when the dialog was accepted)
  double voxelMm = 1.0, trimBelowMedian = 0.5, islandRatio = 5e-5, fillHolesMm = 0.0;
  int keepComponents = 0;
  QString path;
};

class ExportDialog : public QDialog {
  Q_OBJECT
 public:
  ExportDialog(QWidget* parent, TrFn tr, const jm::settings::Settings& cur, const QString& scopeText);
  ExportChoice choice() const;
  static const char* extension(int type);
  void accept() override;

 private:
  void browse();
  void typeChanged();
  void presetSelected();
  void fieldsChanged();
  TrFn tr_;
  QString startDir_;
  QComboBox *type_, *preset_;
  QCheckBox *watertight_, *factory_;
  QDoubleSpinBox *res_, *gap_, *voxel_, *trim_, *island_, *fill_;
  QSpinBox *keep_, *levelOffset_;
  QLineEdit* path_;
};

// Frames of one scan with check boxes: "Show key frames only" filter, select all / invert, move or copy to a new scan.
class FramesDialog : public QDialog {
  Q_OBJECT
 public:
  enum class Action { None, Move, Copy };
  FramesDialog(QWidget* parent, TrFn tr, const fox::app::ScanInfo& scan, const QString& scanName, bool allowMove);
  Action action() const { return action_; }
  std::vector<int> selected() const;

 private:
  void rebuild();
  void selectAll(bool invert);
  void updateCount();
  TrFn tr_;
  fox::app::ScanInfo scan_;
  std::set<int> sel_;
  bool keyOnly_ = false;
  Action action_ = Action::None;
  QListWidget* list_;
  QCheckBox* keyOnlyBox_;
  QLabel* count_;
  bool rebuilding_ = false;
};

}  // namespace fox::studio
