// Non-modal panel of the base-plane tool: automatic candidates or three picked points, flip side, tolerances, the removal preview
// numbers, Remove and "Orient object by plane". It holds only the controls; MainWindow runs the engine tasks and draws the viewport.
#pragma once
#include <QDialog>
#include <functional>

class QCheckBox;
class QDoubleSpinBox;
class QLabel;
class QPushButton;
class QRadioButton;

namespace fox::studio {

using PlaneTrFn = std::function<QString(const char*)>;

class PlaneDialog : public QDialog {
  Q_OBJECT
 public:
  PlaneDialog(QWidget* parent, PlaneTrFn tr);
  double fitTolMm() const;
  double tolAboveMm() const;
  double tolBelowMm() const;  // -1e6 = everything below
  bool keepCluster() const;
  bool manualMode() const;
  void setInfo(const QString& text);         // the explanation of the choice / errors
  void setCandidateText(const QString& text, bool canCycle);
  void setPreviewText(const QString& text);
  void setPickText(const QString& text);
  void setPicking(bool on);                  // the "pick 3 points" button state
  void setBusy(bool busy);
  void setHasPlane(bool has);                // enables flip / remove / orient
 signals:
  void refitRequested();
  void nextRequested();
  void prevRequested();
  void modeChanged(bool manual);
  void pickToggled(bool on);
  void flipRequested();
  void tolerancesChanged();  // above / below / cluster: the preview and the slab quad update
  void applyRequested();
  void orientRequested();
  void closedByUser();
 protected:
  void closeEvent(QCloseEvent*) override;
  void reject() override;

 private:
  QDoubleSpinBox *fitTol_, *above_, *below_;
  QCheckBox *allBelow_, *cluster_;
  QRadioButton *auto_, *manual_;
  QLabel *info_, *cand_, *preview_, *pickInfo_;
  QPushButton *refit_, *next_, *prev_, *pick_, *flip_, *apply_, *orient_;
  bool busy_ = false, has_ = false, canCycle_ = false;
  void refreshEnabled();
  void setWrapped(QLabel* l, const QString& text);
};

}  // namespace fox::studio
