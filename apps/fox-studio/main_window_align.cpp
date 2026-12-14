// MainWindow: alignment tool (task 18, A3 part 2a). Auto alignment of the selected scans to a reference scan and manual
// alignment from point pairs picked in the viewport; both write the scan transforms through the engine as one undoable entry.
#include <QAction>
#include <QShortcut>
#include <QToolButton>
#include <algorithm>
#include <cmath>

#include "align_panel.h"
#include "main_window.h"
#include "theme.h"

using fox::app::Action;
using fox::app::TaskOutcome;
namespace pick = fox::app::pick;

namespace fox::studio {

namespace {
QVector3D toQ(const Eigen::Vector3d& p) { return QVector3D(float(p.x()), float(p.y()), float(p.z())); }
std::string num(double v, int decimals = 2) { return QString::number(v, 'f', decimals).toStdString(); }
}  // namespace

std::string MainWindow::alignScanName(int id) const {
  if (listing_)
    for (const auto& si : listing_->scans)
      if (si.id == id) return si.name.empty() ? ui_.tr("app.scan.name", {std::to_string(id)}) : si.name;
  return ui_.tr("app.scan.name", {std::to_string(id)});
}

void MainWindow::setAlignMode(bool on) {
  if (on == alignMode_) {
    if (actAlign_) actAlign_->setChecked(on);
    if (on && alignDlg_) {
      alignDlg_->show();
      alignDlg_->raise();
    }
    return;
  }
  if (on) {
    if (!session_.can(Action::EditScans)) {
      report(jm::log::Level::Warn, "app.error.notNow");
      actAlign_->setChecked(false);
      return;
    }
    if (measureMode_) setMeasureMode(false);
    setSelectShape(0);
    if (!alignDlg_) {
      alignDlg_ = new AlignDialog(this, [this](const char* k) { return tr(k); });
      connect(alignDlg_, &AlignDialog::autoRequested, this, [this] { doAutoAlign(); });
      connect(alignDlg_, &AlignDialog::manualRequested, this, [this] { doManualAlign(); });
      connect(alignDlg_, &AlignDialog::scansChanged, this, [this] { clearAlignPairs(true); });
      connect(alignDlg_, &AlignDialog::deletePairRequested, this, [this](int row) { deleteAlignPair(row); });
      connect(alignDlg_, &AlignDialog::clearPairsRequested, this, [this] { clearAlignPairs(false); });
      connect(alignDlg_, &AlignDialog::closedByUser, this, [this] { setAlignMode(false); });
    }
    alignMode_ = true;
    actAlign_->setChecked(true);
    // scans stay distinguishable: the swatch colour of the list, restored when the tool closes
    alignColourSwitched_ = colorMode_ != ColorMode::Scan;
    alignSavedMode_ = colorMode_;
    if (alignColourSwitched_) setColorModeTransient(true);
    viewport_->setPickMode(true);
    viewport_->setCursor(Qt::CrossCursor);
    buildPickIndex();
    alignShownListing_.reset();
    alignEpoch_ = engine_.editEpoch();
    updateAlignUi();
    alignDlg_->show();
    alignDlg_->raise();
    return;
  }
  alignMode_ = false;
  if (actAlign_) actAlign_->setChecked(false);
  cancelAlignPending();
  alignPairs_.clear();
  syncAlignPanel();
  if (alignDlg_ && alignDlg_->isVisible()) alignDlg_->hide();
  if (!measureMode_ && viewport_) {
    viewport_->setPickMode(false);
    if (shape_ == 0) viewport_->setCursor(Qt::ArrowCursor);
  }
  if (alignColourSwitched_) {
    alignColourSwitched_ = false;
    setColorModeTransient(alignSavedMode_ == ColorMode::Scan);
  }
  scheduleRefresh();
}

// Changes the viewport colour mode without touching the persistent setting (the tool restores it when it closes).
void MainWindow::setColorModeTransient(bool scanColour) {
  colorMode_ = scanColour ? ColorMode::Scan : ColorMode::Texture;
  actTexture_->setChecked(!scanColour);
  actScanColour_->setChecked(scanColour);
  seenModel_ = 0;
  scheduleRefresh();
}

void MainWindow::updateAlignUi() {
  if (!actAlign_) return;
  int withData = 0;
  if (listing_)
    for (const auto& s : listing_->scans) withData += s.frames > 0 ? 1 : 0;
  actAlign_->setEnabled(alignMode_ || (withData >= 2 && session_.can(Action::EditScans) && !runner_.busy()));
  if (!alignMode_ || !alignDlg_) return;
  if (listing_ != alignShownListing_) {  // the scans changed: refill the combos
    alignShownListing_ = listing_;
    std::vector<AlignDialog::Entry> entries;
    if (listing_)
      for (const auto& s : listing_->scans)
        if (s.frames > 0) entries.push_back({s.id, QString::fromStdString(alignScanName(s.id)), scanSwatch(s.id)});
    int prefRef = -1, prefMove = -1;
    for (int id : selectedScans_) {
      if (prefRef < 0) prefRef = id;
      else if (prefMove < 0) prefMove = id;
    }
    alignDlg_->setScans(entries, prefRef, prefMove);
    syncAlignPanel();
  }
  if (alignEpoch_ != engine_.editEpoch()) {  // an edit / undo / redo moved or removed scan data: the picked points no longer apply
    alignEpoch_ = engine_.editEpoch();
    if (!alignPairs_.empty() || alignPending_) clearAlignPairs(true);
  }
  const bool idle = !runner_.busy() && session_.can(Action::EditScans);
  const int ref = alignDlg_->referenceId(), mv = alignDlg_->moveId();
  alignDlg_->setBusy(!idle, withData >= 2 && ref >= 0, withData >= 2 && ref >= 0 && mv >= 0 && mv != ref && !alignPairs_.empty());
}

void MainWindow::syncAlignPanel() {
  if (!alignOverlay_) return;
  QVector<AlignOverlay::Pair> pairs;
  QStringList rows;
  int n = 0;
  for (const AlignPair& p : alignPairs_) {
    AlignOverlay::Pair q;
    q.a = toQ(p.a);
    q.b = toQ(p.b);
    q.number = ++n;
    pairs.push_back(q);
    rows << tr("studio.align.pairRow", {std::to_string(n), num(p.a.x(), 1), num(p.a.y(), 1), num(p.a.z(), 1), num(p.b.x(), 1), num(p.b.y(), 1), num(p.b.z(), 1)});
  }
  alignOverlay_->setPairs(pairs);
  alignOverlay_->setPending(alignPending_, toQ(alignPendA_), int(alignPairs_.size()) + 1);
  if (!alignDlg_) return;
  const int ref = alignDlg_->referenceId(), mv = alignDlg_->moveId();
  alignOverlay_->setColours(scanSwatch(mv), scanSwatch(ref));
  alignDlg_->setPairs(rows);
  if (ref < 0 || mv < 0) alignDlg_->setHint(tr("studio.align.needTwoScans"));
  else if (ref == mv) alignDlg_->setHint(tr("studio.align.sameScan"));
  else if (alignPending_) alignDlg_->setHint(tr("studio.align.hintRef", {std::to_string(alignPairs_.size() + 1), alignScanName(ref)}));
  else alignDlg_->setHint(tr("studio.align.hintMove", {std::to_string(alignPairs_.size() + 1), alignScanName(mv), alignScanName(ref)}));
}

void MainWindow::cancelAlignPending() {
  if (!alignPending_) return;
  alignPending_ = false;
  if (escShortcut_) escShortcut_->setEnabled(false);
  syncAlignPanel();
}

void MainWindow::clearAlignPairs(bool quiet) {
  const bool had = !alignPairs_.empty() || alignPending_;
  alignPairs_.clear();
  cancelAlignPending();
  syncAlignPanel();
  if (had && !quiet) report(jm::log::Level::Info, "studio.align.pairsCleared");
}

void MainWindow::deleteAlignPair(int row) {
  if (row < 0 || row >= int(alignPairs_.size())) return;
  alignPairs_.erase(alignPairs_.begin() + row);
  syncAlignPanel();
}

fox::app::edit::ScreenView MainWindow::currentScreenView() const {
  fox::app::edit::ScreenView v;
  const QMatrix4x4 m = viewport_->viewProjection();
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) v.viewProj(r, c) = double(m(r, c));
  v.width = std::max(1, viewport_->width());
  v.height = std::max(1, viewport_->height());
  return v;
}

// Picks the displayed point of scan `scanId` under the cursor (the nearest to the camera within a few pixels).
bool MainWindow::pickScanPoint(const QPointF& pos, int scanId, Eigen::Vector3d* out) {
  if (!pickBase_) return false;
  for (const auto& r : pickBase_->ranges) {
    if (r.scanId != scanId) continue;
    const size_t end = std::min(r.end, pickBase_->points.size());
    if (r.begin >= end) return false;
    const std::vector<Eigen::Vector3f> slice(pickBase_->points.begin() + long(r.begin), pickBase_->points.begin() + long(end));
    pick::PointHit h;
    if (!pick::pickPoint(slice, currentScreenView(), pos.x(), pos.y(), 10.0, &h)) return false;
    *out = h.point;
    return true;
  }
  return false;
}

void MainWindow::onAlignClick(const QPointF& pos) {
  if (!alignDlg_ || runner_.busy()) return;
  const int ref = alignDlg_->referenceId(), mv = alignDlg_->moveId();
  if (ref < 0 || mv < 0 || ref == mv) {
    report(jm::log::Level::Warn, ref == mv && ref >= 0 ? "studio.align.sameScan" : "studio.align.needTwoScans");
    return;
  }
  const int want = alignPending_ ? ref : mv;
  Eigen::Vector3d p;
  if (!pickScanPoint(pos, want, &p)) {
    report(jm::log::Level::Info, "studio.align.pickMiss", {alignScanName(want)});
    return;
  }
  if (!alignPending_) {
    alignPending_ = true;
    alignPendA_ = p;
    escShortcut_->setEnabled(true);
  } else {
    alignPairs_.push_back({alignPendA_, p});
    alignPending_ = false;
    escShortcut_->setEnabled(false);
  }
  syncAlignPanel();
}

// Alignment works on closed scans: the open scan (stopped or paused) is closed with the New-scan mechanism first.
bool MainWindow::closeOpenScanForAlign() {
  bool open = false;
  if (listing_)
    for (const auto& si : listing_->scans) open |= si.open && si.frames > 0;
  if (!open) return true;
  if (!session_.can(Action::NewScan)) {
    report(jm::log::Level::Warn, "app.error.alignOpen");
    return false;
  }
  doNewScan();
  listing_ = engine_.listing().get();
  return true;
}

void MainWindow::reportAlign(const fox::app::AlignReport& rep) {
  for (const auto& it : rep.items) {
    if (it.aligned)
      report(jm::log::Level::Info, "app.info.alignScan",
             {alignScanName(it.scanId), alignScanName(it.parent >= 0 ? it.parent : rep.reference), num(it.overlap * 100.0, 0), num(it.rmse)});
    else
      report(jm::log::Level::Warn, "app.warn.alignScanFailed", {alignScanName(it.scanId), tr(it.status.key.c_str(), it.status.args).toStdString()});
  }
  const std::vector<std::string> args = {std::to_string(rep.alignedCount()), std::to_string(rep.items.size()), alignScanName(rep.reference), num(rep.voxel, 1),
                                         num(rep.rmsAllEdges)};
  report(jm::log::Level::Info, "app.info.alignDone", args);
  if (alignDlg_) alignDlg_->setInfo(tr("app.info.alignDone", args));
}

void MainWindow::doAutoAlign() {
  if (!alignDlg_ || !canEditNow()) return;
  const int ref = alignDlg_->referenceId();
  if (ref < 0) {
    report(jm::log::Level::Warn, "studio.align.needTwoScans");
    return;
  }
  std::vector<int> targets;  // the scans selected in the list; none selected = every other visible scan (engine default)
  for (int id : selectedScans_)
    if (id != ref) targets.push_back(id);
  if (!closeOpenScanForAlign()) return;
  auto rep = std::make_shared<fox::app::AlignReport>();
  alignDlg_->setInfo(QString());
  ++alignRuns_;
  startTask("app.task.align",
            [this, ref, targets, rep](fox::app::TaskContext& ctx) { return engine_.alignToReference(ref, targets, rep.get(), ctx); },
            [this, rep](const TaskOutcome& o) {
              ++alignDone_;
              alignLast_ = *rep;
              alignLastOk_ = o.ok;
              if (!o.ok) {
                reportOutcome(o);
                if (alignDlg_) alignDlg_->setInfo(tr(o.key.c_str(), o.args));
                return;
              }
              reportAlign(*rep);
              clearAlignPairs(true);
              seenModel_ = 0;
              seenListing_ = 0;
            });
}

void MainWindow::doManualAlign() {
  if (!alignDlg_ || !canEditNow()) return;
  const int ref = alignDlg_->referenceId(), mv = alignDlg_->moveId();
  if (ref < 0 || mv < 0 || ref == mv) {
    report(jm::log::Level::Warn, ref == mv && ref >= 0 ? "studio.align.sameScan" : "studio.align.needTwoScans");
    return;
  }
  std::vector<fox::align::MarkerPair> pairs;
  double sq = 0;
  for (const AlignPair& p : alignPairs_) {
    pairs.push_back({p.a, p.b});
    sq += (p.a - p.b).squaredNorm();
  }
  const double before = pairs.empty() ? 0.0 : std::sqrt(sq / double(pairs.size()));
  if (!closeOpenScanForAlign()) return;
  const bool refine = alignDlg_->refine();
  auto rep = std::make_shared<fox::app::ManualAlignReport>();
  alignDlg_->setInfo(QString());
  ++alignRuns_;
  startTask("app.task.alignManual",
            [this, mv, ref, pairs, refine, rep](fox::app::TaskContext& ctx) { return engine_.alignByMarkers(mv, ref, pairs, refine, rep.get(), ctx); },
            [this, rep, before, mv, ref, refine](const TaskOutcome& o) {
              ++alignDone_;
              alignLastOk_ = o.ok;
              if (!o.ok) {  // too few / collinear pairs and the like: the pairs stay so that more can be added
                reportOutcome(o);
                if (alignDlg_) alignDlg_->setInfo(tr(o.key.c_str(), o.args));
                return;
              }
              alignManualBefore_ = before;
              alignManualReport_ = *rep;
              const double after = rep->icpUsed ? rep->pairRmsAfterIcp : rep->pairRms;
              const std::vector<std::string> args = {alignScanName(mv), alignScanName(ref), num(before), num(rep->pairRms), num(after)};
              const char* key = rep->icpUsed ? "studio.align.manualDoneIcp" : (refine ? "studio.align.manualDoneNoIcp" : "studio.align.manualDone");
              report(jm::log::Level::Info, key, args);
              if (alignDlg_) alignDlg_->setInfo(tr(key, args));
              clearAlignPairs(true);
              seenModel_ = 0;
              seenListing_ = 0;
            });
}

}  // namespace fox::studio
