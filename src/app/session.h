// Scan session state machine (no GUI, no hardware). Workflow per re/notes/workflow.md section 2: scanner status
// 0 stop / 1 preview / 2 scan; Reset Scan asks for confirmation; the table mode stops itself after ScanFrameCnt frames;
// the scan mode cannot be switched while data exists or is being processed.
#pragma once
#include <string>

namespace fox::app {

enum class Phase {
  Disconnected,  // no capture running
  Connecting,    // capture is being started (background task)
  Preview,       // status 1: live images and the current frame's cloud, nothing is fused
  Scanning,      // status 2: frames are tracked and fused
  Paused,        // scan data kept, frames are not fused (preview continues)
  Optimising,    // post-scan optimisation running (background task)
  Review         // optimised model available: export, reset
};

enum class Action { Connect, Disconnect, StartScan, Pause, Resume, Stop, Reset, Export, SetMode, NewScan, EditScans };
enum class ScanMode { Table, Hand };

const char* phaseKey(Phase p);  // i18n key "app.phase.*"

struct Outcome {
  bool ok = true;
  bool needConfirm = false;  // Reset: call again with confirmed = true
  std::string errorKey;      // i18n key "app.error.*" when !ok
  explicit operator bool() const { return ok; }
};

class ScanSession {
 public:
  Phase phase() const { return phase_; }
  bool hasData() const { return frames_ > 0 || total_ > 0; }  // any scan of the session
  int frames() const { return frames_; }              // frames of the open scan
  int totalFrames() const { return total_; }          // frames of all scans
  bool exporting() const { return exporting_; }
  bool linkUp() const { return linkUp_; }  // camera link currently delivering (false after a USB drop)
  ScanMode mode() const { return mode_; }
  int frameLimit() const { return limit_; }

  bool can(Action a) const;
  // Performs the action's state change; Connect/Stop/Export are completed by the on*() calls below.
  Outcome apply(Action a, bool confirmed = false);
  Outcome setMode(ScanMode m);
  void setFrameLimit(int n) { limit_ = n > 0 ? n : 1; }

  void onConnectResult(bool ok);        // Connecting -> Preview | Disconnected
  void onLink(bool up) { linkUp_ = up; }
  void onFramesFused(int openFrames) { onScans(openFrames, openFrames); }
  // Frames of the open scan and of all scans. A paused scan that disappeared (moved away / deleted) ends the pause.
  void onScans(int openFrames, int totalFrames);
  void onOptimiseDone();                // Optimising -> Review
  void onExportFinished() { exporting_ = false; }
  // True when the table mode must stop now (Scanning and frames >= limit).
  bool autoStopDue() const { return phase_ == Phase::Scanning && mode_ == ScanMode::Table && frames_ >= limit_; }

 private:
  Phase phase_ = Phase::Disconnected;
  ScanMode mode_ = ScanMode::Table;
  int frames_ = 0, total_ = 0, limit_ = 1000;
  bool exporting_ = false, linkUp_ = false;
};

}  // namespace fox::app
