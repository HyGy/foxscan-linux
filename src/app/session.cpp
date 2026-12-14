#include "app/session.h"

#include <algorithm>

namespace fox::app {

const char* phaseKey(Phase p) {
  switch (p) {
    case Phase::Disconnected: return "app.phase.disconnected";
    case Phase::Connecting: return "app.phase.connecting";
    case Phase::Preview: return "app.phase.preview";
    case Phase::Scanning: return "app.phase.scanning";
    case Phase::Paused: return "app.phase.paused";
    case Phase::Optimising: return "app.phase.optimising";
    case Phase::Review: return "app.phase.review";
  }
  return "app.phase.disconnected";
}

bool ScanSession::can(Action a) const {
  const bool busy = phase_ == Phase::Optimising || exporting_;
  switch (a) {
    case Action::Connect: return phase_ == Phase::Disconnected;
    case Action::Disconnect: return (phase_ == Phase::Preview || phase_ == Phase::Review) && !exporting_;
    case Action::StartScan: return (phase_ == Phase::Preview || phase_ == Phase::Review) && frames_ == 0 && !exporting_;
    case Action::Pause: return phase_ == Phase::Scanning;
    case Action::Resume: return phase_ == Phase::Paused || (phase_ == Phase::Preview && frames_ > 0);
    case Action::Stop: return phase_ == Phase::Scanning || phase_ == Phase::Paused;
    case Action::Reset:
      return !busy && phase_ != Phase::Connecting && (phase_ != Phase::Disconnected || hasData());
    case Action::Export:  // also without the camera (a loaded project)
      return (phase_ == Phase::Review || phase_ == Phase::Preview || phase_ == Phase::Disconnected) && !exporting_ && hasData();
    case Action::NewScan: return (phase_ == Phase::Review || phase_ == Phase::Preview) && frames_ > 0 && !exporting_;
    case Action::EditScans:
      return !exporting_ && total_ > 0 &&
             (phase_ == Phase::Disconnected || phase_ == Phase::Preview || phase_ == Phase::Paused || phase_ == Phase::Review);
    case Action::SetMode: return !hasData() && (phase_ == Phase::Disconnected || phase_ == Phase::Preview);
  }
  return false;
}

Outcome ScanSession::apply(Action a, bool confirmed) {
  if (!can(a)) {
    const char* key = "app.error.notNow";
    if (a == Action::SetMode) key = "app.error.modeLocked";
    if (a == Action::Reset && (phase_ == Phase::Optimising || exporting_)) key = "app.error.dataBusy";
    return {false, false, key};
  }
  switch (a) {
    case Action::Connect: phase_ = Phase::Connecting; break;
    case Action::Disconnect: phase_ = Phase::Disconnected; linkUp_ = false; break;
    case Action::StartScan:
    case Action::Resume: phase_ = Phase::Scanning; break;
    case Action::Pause: phase_ = Phase::Paused; break;
    case Action::Stop:
      if (frames_ == 0) {
        phase_ = Phase::Preview;
        return {false, false, "app.error.noFrames"};
      }
      phase_ = Phase::Optimising;
      break;
    case Action::Reset:
      if (!confirmed) return {true, true, {}};
      frames_ = total_ = 0;
      phase_ = phase_ == Phase::Disconnected ? Phase::Disconnected : Phase::Preview;
      break;
    case Action::Export: exporting_ = true; break;
    case Action::SetMode: break;
    case Action::NewScan:
      frames_ = 0;
      phase_ = Phase::Preview;
      break;
    case Action::EditScans: break;
  }
  return {};
}

Outcome ScanSession::setMode(ScanMode m) {
  const Outcome o = apply(Action::SetMode);
  if (o) mode_ = m;
  return o;
}

void ScanSession::onConnectResult(bool ok) {
  if (phase_ != Phase::Connecting) return;
  phase_ = ok ? Phase::Preview : Phase::Disconnected;
  linkUp_ = ok;
}

void ScanSession::onOptimiseDone() {
  if (phase_ == Phase::Optimising) phase_ = Phase::Review;
}

}  // namespace fox::app

namespace fox::app {
void ScanSession::onScans(int openFrames, int totalFrames) {
  frames_ = openFrames;
  total_ = std::max(totalFrames, openFrames);
  if (phase_ == Phase::Paused && frames_ == 0) phase_ = Phase::Preview;
}
}  // namespace fox::app
