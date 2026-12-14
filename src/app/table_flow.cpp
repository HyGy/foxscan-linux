#include "app/table_flow.h"

namespace fox::app {

TableFlow tableFlow(const TableFlowInput& in) {
  TableFlow f;
  if (in.mode != ScanMode::Table || !in.wanted) return f;
  switch (in.phase) {
    case Phase::Disconnected:
    case Phase::Connecting:
    case Phase::Optimising: return f;
    case Phase::Scanning: f.step = TableStep::Scanning; return f;
    case Phase::Preview:
    case Phase::Paused:
    case Phase::Review: break;
  }
  switch (in.turntable) {
    case TurntableState::Initialising: f.step = TableStep::Initialising; break;
    case TurntableState::Failed: f.step = TableStep::InitFailed; break;
    case TurntableState::Active:
    case TurntableState::Skipped:
      f.step = TableStep::Ready;
      f.canScan = true;
      f.skipped = in.turntable == TurntableState::Skipped;
      // A paused scan is continued (its own number); otherwise the next scan is the one after those taken.
      f.scanNumber = in.phase == Phase::Paused && in.scanCount > 0 ? in.scanCount : in.scanCount + 1;
      break;
    case TurntableState::Off:
    case TurntableState::Searching: f.step = TableStep::NeedInit; break;
  }
  return f;
}

}  // namespace fox::app
