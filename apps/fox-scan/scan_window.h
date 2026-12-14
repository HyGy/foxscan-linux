// The fox-scan main window (Open3D GUI). Everything here runs on the GUI thread; worker threads only post work to it.
#pragma once
#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>

#include "app/engine.h"
#include "app/messages.h"
#include "app/session.h"
#include "project/project.h"
#include "app/task_runner.h"
#include "app/view_orient.h"
#include "open3d/geometry/PointCloud.h"
#include "open3d/visualization/gui/Label3D.h"
#include "open3d/visualization/gui/Window.h"
#include "settings/i18n.h"
#include "settings/settings.h"

namespace open3d::visualization::rendering {
struct MaterialRecord;
}

namespace fox::scan {

struct Options {
  std::string settingsPath;
  std::string replayDir;       // non-empty: frames from a recording instead of the camera
  double replayFps = 10.0;
  bool replayLoop = false;
  std::string calibOverride;   // --calib (wins over the settings)
  int minFirstPoints = -1;     // --min-first-points (experiments only; default from the settings)
  int* smokeResultOut = nullptr;  // set by the window (it must not outlive the Open3D engine, see main)
  double smokeHold = 0;        // --smoke-hold S: keep the window open S seconds after the smoke run (screenshots)
  std::string smokeOutput;     // --smoke FILE: connect, scan, stop, optimise, export to FILE, save + reload the project, exit (exit code 0 = ok)
};

class ScanWindow : public open3d::visualization::gui::Window {
 public:
  ScanWindow(const Options& opt, jm::settings::Settings settings, const jm::i18n::Translator& ui,
             const jm::i18n::Translator& en, fox::app::MessageBoard& board);
  ~ScanWindow() override;

 protected:
  void Layout(const open3d::visualization::gui::LayoutContext& ctx) override;

 private:
  struct Widgets;
  std::string tr(const char* key, const std::vector<std::string>& args = {}) const { return ui_.tr(key, args); }

  void buildUi();
  void applyTexts();
  void refresh();                      // pull snapshots from the engine, update widgets (GUI thread)
  void scheduleRefresh();              // any thread
  void updateButtons();
  void updateScene(bool force);
  void resetCamera();
  void updateScanPanel();
  void updateWarnings(const fox::app::EngineStatus& st);
  void rememberCalibration();
  std::string wrap(const std::string& text, size_t width = 36) const;

  // Actions (buttons, also driven by --smoke)
  void doConnect();
  void doDisconnect();
  void doStart();
  void doPauseResume();
  void doStop(bool automatic);
  void doReset();
  void doNewScan();
  void doMoveFrames(bool copy);
  void doDeleteScan();
  void doDeleteExcess();
  // Alignment (task 14)
  void doAlign();
  void doUndoAlign();
  void doManualAlign();
  void showManualDialog();
  void startPicking();
  void finishPicking();
  void startManualAlign(const std::string& pairText);
  void onPointsPicked(const std::map<std::string, std::vector<std::pair<size_t, Eigen::Vector3d>>>& picked);
  void clearPickLabels();
  bool closeOpenScanForAlign(int keepSelected);
  std::string scanName(int id) const;
  void reportAlign(const fox::app::AlignReport& rep);
  void applyTurntableConfig();
  void selectFrames(bool invert);
  void showConfirm(const char* titleKey, const char* textKey, std::function<void()> onYes);
  // Project save / open (task 15)
  void doSaveProject(bool saveAs);
  void doOpenProject();
  void saveProjectTo(const std::string& dir, std::function<void()> afterOk = {});
  void openProjectFrom(const std::string& dir);
  void applyLoadedProject(const std::string& dir, fox::project::Project&& project);
  void askUnsaved(std::function<void()> proceed);
  void chooseSaveFolder(std::function<void(const std::string&)> done);
  void performReset();
  bool projectModified() const;
  bool projectOpAllowed(bool open) const;
  void updateTitle();
  void doExportDialog();
  void doExport(const std::string& path, int typeIndex, const jm::settings::ScanSettings& chosen);
  void showSettings();
  void showConfirmReset();
  void startTask(const char* nameKey, fox::app::TaskRunner::Fn fn, std::function<void(const fox::app::TaskOutcome&)> done);
  void post(std::function<void()> f);
  void report(jm::log::Level l, const std::string& key, const std::vector<std::string>& args = {});
  void reportOutcome(const fox::app::TaskOutcome& o);
  void shutdown();
  void clearLiveGeometry();
  void updateModelGeometry(const fox::app::ModelSnapshot& m, const open3d::visualization::rendering::MaterialRecord& mat);
  void applyViewMode();
  fox::app::DisplayOrientation orientation() const;
  fox::app::PortraitRotation portraitRotation() const;
  void applyOrientation();             // thumbnail layout + 3D up vector after a mode / settings change
  void updateFollowTarget(const fox::app::ModelSnapshot& m);
  bool followTick();                   // GUI tick: moves the 3D camera towards the follow target (true = redraw)
  void updateSlamLabel(const fox::app::EngineStatus& st);
  void onColorScanningToggled(bool on);
  void restartCapture();
  void onScanOptionChanged();          // scan panel sliders / combos -> settings, engine, camera
  void smokeStep();

  Options opt_;
  jm::settings::Settings settings_;
  const jm::i18n::Translator& ui_;
  const jm::i18n::Translator& en_;
  fox::app::MessageBoard& board_;
  fox::app::ScanSession session_;
  fox::app::ScanEngine engine_;
  fox::app::TaskRunner runner_;
  std::unique_ptr<Widgets> w_;
  std::shared_ptr<std::atomic<bool>> alive_ = std::make_shared<std::atomic<bool>>(true);
  std::atomic<bool> refreshPending_{false};
  uint64_t seenPreview_ = 0, seenModel_ = 0, seenMessages_ = 0;
  bool cameraPlaced_ = false;
  bool engineReady_ = false;
  int smokeResult_ = 0;
  int smokeStage_ = 0;
  int smokeAlignOther_ = -1;
  bool shutDown_ = false;
  // Project (task 15)
  std::string projectDir_;          // empty = not saved yet
  uint64_t savedRevision_ = 0;      // engine revision at the last save / open
  std::string shownTitle_;
  bool closeConfirmed_ = false;
  int projectSaves_ = 0, projectOpens_ = 0, projectFailures_ = 0;  // counters (also used by --smoke)
  std::vector<fox::app::ScanData> smokeRef_;
  // Scan list panel state (GUI thread)
  uint64_t seenListing_ = 0;
  std::shared_ptr<const fox::app::ScanListing> listing_;
  int selScan_ = -1;
  std::set<int> selFrames_;
  bool keyOnly_ = false;
  // 3D live view
  struct LiveGeom {
    std::string name;
    bool newest = false;
  };
  std::map<int, LiveGeom> liveGeoms_;  // recent tracked frames shown as separate geometries, by frame index
  uint64_t baseShown_ = 0;
  // View orientation and follow camera (display only)
  bool follow_ = true;                 // "follow the scanner" checkbox
  bool followHaveTarget_ = false, followHaveCur_ = false;
  fox::app::ViewParams followTarget_, followCur_;
  int followFrame_ = -1;               // index of the frame the target was computed from
  std::chrono::steady_clock::time_point followLast_{};
  fox::app::DisplayOrientation shownOrientation_ = fox::app::DisplayOrientation::Landscape;
  fox::app::PortraitRotation shownRotation_ = fox::app::PortraitRotation::Cw;
  bool viewKey_ = true;                // "show key frames (every 5th) in the 3D view" once the scan is finished
  int liveUpdates_ = 0;
  double liveUpdateSumMs_ = 0, liveUpdateMaxMs_ = 0, liveFrameUpdateMaxMs_ = 0;  // GUI-thread time of updateModelGeometry
  std::vector<int> scanRowIds_, frameRowIdx_;
  std::vector<std::string> shownScanRows_, shownFrameRows_;
  bool panelDirty_ = true;
  // Warnings
  bool warnedFirst_ = false, wasLost_ = false;
  std::chrono::steady_clock::time_point lastFirstWarn_{};
  int seenReloc_ = 0;
  int seenRestarts_ = 0;
  // Manual alignment state (GUI thread)
  int manualSrc_ = -1;
  bool picking_ = false, manualRefine_ = true;
  std::vector<fox::align::MarkerPair> manualPairs_;
  std::vector<Eigen::Vector3d> pendingSrc_, pendingRef_;
  std::shared_ptr<open3d::geometry::PointCloud> pickSrcCloud_, pickRefCloud_;
  std::vector<std::shared_ptr<open3d::visualization::gui::Label3D>> pickLabels_;
  fox::app::TurntableState seenTurntable_ = fox::app::TurntableState::Off;
  std::string seenTurntableReason_;
};

}  // namespace fox::scan
