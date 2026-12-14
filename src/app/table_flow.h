// Table Scan button flow (task 18, A3 part 2b): which step the round bottom button shows in the Table Scan tab. Pure
// function of the session and the engine state, so it is unit-tested without a GUI.
//   NeedInit -> Initialising -> Ready(scan n) -> Scanning -> (Review) -> Ready(scan n+1) ...
// Factory look (tester video, described by the user): "Initial" (play icon) -> "Initialing" (pause icon, press = cancel) ->
// a circle with a number and, separate, "Scan" (play icon). ASSUMPTION: the number is the number of the scan about to be
// taken (scans of the session + 1); what the factory circle does when clicked is UNKNOWN (here: nothing).
#pragma once
#include "app/engine.h"
#include "app/session.h"

namespace fox::app {

enum class TableStep {
  Off,           // not a table flow: hand mode, base plane disabled, not connected, or busy (use the normal button)
  NeedInit,      // no plane yet: button "Initial"
  Initialising,  // collecting the empty table: button "Initialing" (cancellable)
  InitFailed,    // the last init failed (reason in the engine status): button "Initial" again (retry) + skip offered
  Ready,         // plane known (or skipped): counter circle + "Scan"
  Scanning       // scanning: pause icon + frame counter (normal scanning button)
};

struct TableFlowInput {
  Phase phase = Phase::Disconnected;
  ScanMode mode = ScanMode::Table;
  bool wanted = false;  // table mode with the base plane enabled in the settings
  TurntableState turntable = TurntableState::Off;
  int scanCount = 0;    // scans of the session (EngineStatus::scanCount)
};

struct TableFlow {
  TableStep step = TableStep::Off;
  int scanNumber = 0;       // the number shown in the circle (Ready)
  bool canScan = false;     // Ready: the Scan button may start / continue a scan
  bool skipped = false;     // Ready without a plane (the user chose to continue without it)
};

TableFlow tableFlow(const TableFlowInput& in);

}  // namespace fox::app
