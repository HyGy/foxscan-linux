// Calibration dialog (Device > Calibration...): which calibration files the local store holds, the state for the connected
// scanner's serial number, import from a file / project folder, and (only with a vendor key in config/local.json) a
// confirmed, cancellable download. The dialog itself never touches the network: it emits downloadRequested().
#pragma once
#include <QDialog>
#include <functional>
#include <string>

#include "cloud/store.h"

class QLabel;
class QPushButton;
class QTreeWidget;

namespace fox::studio {

using TrFn = std::function<QString(const char*)>;

class CalibrationDialog : public QDialog {
  Q_OBJECT
 public:
  // `calibDir` is read at every refresh through the callback (the store location may change in tests).
  CalibrationDialog(QWidget* parent, TrFn tr, std::function<std::string()> calibDir, std::string detectedSn);

  void setDetectedSn(const std::string& sn);
  void setDownloadAvailable(bool available, const QString& disabledTip);
  void setDownloadBusy(bool busy);
  void refresh();

  // The SN the dialog is about: the detected one, else the selected row, else the only stored one.
  std::string targetSn() const;
  // "valid" | "missing" | "corrupt" | "none" (no SN known and nothing stored): state of targetSn().
  std::string stateName() const;
  QString statusText() const { return status_ ? statusLabelText_ : QString(); }
  bool downloadEnabled() const;
  QString downloadTip() const;
  bool downloadVisible() const;

  // Imports `path` (calib file, .scanproj or project folder). Returns true on success; `message` gets the text shown.
  // An existing different valid calibration is replaced only after confirmation (`replace` answers it without asking).
  bool importFrom(const QString& path, QString* message = nullptr, bool replace = false);

 signals:
  void downloadRequested(const QString& sn);
  void imported(const QString& sn);

 private:
  void pickFile();
  void pickFolder();
  QString t(const char* key) const { return tr_(key); }

  TrFn tr_;
  std::function<std::string()> dir_;
  std::string detected_;
  bool downloadAvailable_ = false, downloadBusy_ = false;
  QString downloadTip_;
  QLabel *scanner_ = nullptr, *status_ = nullptr, *hint_ = nullptr, *result_ = nullptr;
  QString statusLabelText_;
  QTreeWidget* tree_ = nullptr;
  QPushButton *btnFile_ = nullptr, *btnFolder_ = nullptr, *btnDownload_ = nullptr, *btnClose_ = nullptr;
};

}  // namespace fox::studio
