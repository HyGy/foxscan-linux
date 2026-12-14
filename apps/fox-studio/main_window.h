// fox-studio main window (Qt 6): factory JMStudio layout around the engine in src/app. All widgets live on the GUI thread;
// engine worker threads only set a dirty flag, a timer pulls the snapshots.
#pragma once
#include <QMainWindow>
#include <QTimer>
#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <set>

#include "app/edit_ops.h"
#include "app/engine.h"
#include "app/mesh_set.h"
#include "app/messages.h"
#include "app/pick.h"
#include "app/session.h"
#include "app/table_flow.h"
#include "app/task_runner.h"
#include "app/view_orient.h"
#include "project/project.h"
#include "calib_dialog.h"
#include "dialogs.h"
#include "latency_probe.h"
#include "settings/i18n.h"
#include "settings/settings.h"
#include "studio_scene.h"
#include "viewport.h"

class QLabel;
class QPushButton;
class QSlider;
class QStackedWidget;
class QTabBar;
class QTreeWidget;
class QProgressBar;
class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QAction;
class QToolButton;
class QMenu;
class QTreeWidgetItem;
class QShortcut;

namespace fox::studio {

class ThumbnailWidget;
class DepthHistogramWidget;
class HintBox;
class ScanButton;
class AxisGizmo;
class RegionOverlay;
class PlaneDialog;
class MeasureOverlay;
class AlignDialog;
class AlignOverlay;

// Scan list rows: kind 0 = scan / group (id in Qt::UserRole), others carry their object id in kRoleObject.
constexpr int kRoleKind = Qt::UserRole + 1, kRoleObject = Qt::UserRole + 2;
constexpr int kKindMesh = 1, kKindMeasureGroup = 2, kKindMeasure = 3;

struct Options {
  std::string settingsPath;
  std::string replayDir;
  double replayFps = 10.0;
  bool replayLoop = false;
  std::string calibOverride;
  int minFirstPoints = -1;
  std::string smokeOutput;   // --smoke OUT: connect, scan, stop, optimise, export OUT, exit (0 = ok)
  std::string exportPreset;  // --export-preset factory|detailed: applies the preset to the settings before the --smoke export
  std::string openProject;   // --open PROJECT.foxproj: load read-only into the viewport
  std::string shotPath;      // --shot FILE: save a window screenshot (after the smoke run / project load / hold time)
  double hold = 0;           // seconds to keep running after the smoke run / project load before the screenshot
  std::string editSmokeDir;  // --edit-smoke DIR: with --open/--smoke also run save/open, lasso delete + undo, base plane (writes only under DIR)
  bool resizeTest = false;   // --resize-test (with --open): resize / fullscreen the window several times and time the repaint
  bool keyFrames = false;    // --key-frames: start with the key-frame view (every 5th frame) after a scan / project load; default = all frames like the factory
  bool perfRaw = false;      // --perf-raw: also draw every stored point of every frame (stress test)
  bool latencyTest = false;  // --latency-test: measure the event-loop latency during the smoke run (fails above latencyMaxMs)
  std::string latencyScenario = "finish";  // finish | cancel (Cancel button) | disconnect (Disconnect during the optimisation)
  double latencyMaxMs = 200;
  std::string meshSmokeDir;  // --mesh-smoke DIR (with --open): Fusion mesh, display modes, save / reopen, export, delete / undo, measure tool (writes only below DIR)
  std::string processSmokeDir;  // --process-smoke DIR (with --open): the Process panel steps on a project copy: noise, Fusion + all mesh steps, cancel, save / reopen, undo (writes only below DIR)
  std::string planeSmokeDir;  // --plane-smoke DIR (with --open): base-plane tool on a project copy: candidates, preview, apply, orient (writes only below DIR)
  std::string alignSmokeDir;  // --align-smoke DIR (with --open [--align-with PROJECT2]): alignment tool checks (writes only below DIR)
  std::string tableSmokeDir;  // --table-smoke DIR (with --replay): quick init -> Ready -> Scan -> Stop -> one-click table removal, screenshots (writes only below DIR)
  std::string alignWith;      // --align-with PROJECT2: second project imported for the real-scan part of --align-smoke
  double meshRes = 0;        // --mesh-res MM: resolution of the Fusion mesh in --mesh-smoke (0 = the settings value)
  bool perf = false;         // --perf: measure GL upload and frame time of the loaded model
  size_t pointBudget = 0;    // --point-budget N: display decimation per layer (0 = off)
  std::string calibSmokeDir;  // --calib-smoke DIR (with --open and --calib-src): empty store -> import -> save -> reopen from another store (writes only below DIR)
  std::string calibSrc;       // --calib-src DIR: a COPY of an original JMStudio project folder (calib.txt + .scanproj) for --calib-smoke
  std::string fakeSn;         // --fake-sn SN: pretend a scanner with this serial number is connected (tests, --calib-smoke)
  std::string localConfig;    // --local-config FILE: where the vendor key is looked for (default config/local.json)
  int* resultOut = nullptr;
};

using TaskOutcomeAlias = fox::app::TaskOutcome;

class MainWindow : public QMainWindow {
 public:
  MainWindow(const Options& opt, jm::settings::Settings settings, const jm::i18n::Translator& ui, const jm::i18n::Translator& en,
             fox::app::MessageBoard& board);
  ~MainWindow() override;

 protected:
  void closeEvent(QCloseEvent*) override;
  bool eventFilter(QObject*, QEvent*) override;

 private:
  QString tr(const char* key, const std::vector<std::string>& args = {}) const { return QString::fromStdString(ui_.tr(key, args)); }
  void buildUi();
  void buildMenus();
  QWidget* buildToolbar();
  QWidget* buildRightPanel();
  QWidget* buildAdjustPage();
  QWidget* buildProcessPage();
  void buildOverlays();
  void layoutOverlays();
  void applyTexts();

  void tick();                         // timer: pull snapshots and refresh the widgets
  void refresh();
  void updateScene();
  void updateOverlays(const fox::app::EngineStatus& st);
  void updateButtons();
  void updateList();
  void updateStatusBar(const fox::app::EngineStatus& st);
  void updateTitle();
  void applyOrientation();
  void applyViewMode();
  void followTick();
  void fitView();
  fox::app::DisplayOrientation orientation() const;
  fox::app::PortraitRotation portraitRotation() const;

  void post(std::function<void()> f);
  void scheduleRefresh() { dirty_ = true; }
  void report(jm::log::Level l, const std::string& key, const std::vector<std::string>& args = {});
  void reportOutcome(const fox::app::TaskOutcome& o);
  void startTask(const char* nameKey, fox::app::TaskRunner::Fn fn, std::function<void(const fox::app::TaskOutcome&)> done);
  void saveSettings();

  void onScanButton();
  void doConnect();
  void doDisconnect();
  void doStart();
  void doPauseResume();
  void doStop();
  void doNewScan();
  void doReset();
  // ---- Table Scan quick init (main_window_table.cpp, main_window_tablesmoke.cpp)
  fox::app::TableFlow tableFlowNow() const;
  void doTableInit();
  void doTableInitCancel();
  void doTableReinit();
  void doTableSkip();
  void doRemoveTable();
  void updateTableFlow(const fox::app::EngineStatus& st);  // from refresh(): transitions, messages, plane quad
  bool tableButton(const fox::app::TableFlow& f);          // sets the round button for the table flow; false = use the normal one
  bool tableHint(const fox::app::TableFlow& f, const fox::app::EngineStatus& st, const char** title, QString* body);
  void syncTableLayer();
  bool tableGuardScan();                                   // false (with a message) while the table has not been initialised
  void tableSmokeStep();
  void onTabChanged(int index);
  void onScanOptionChanged();
  void onColorScanningToggled(bool on);
  void restartCapture();  // factory: a Color Scanning change re-initialises the cameras (stop + start preview)
  void syncColorScanningControl();
  void applyLoadedProject(const std::string& dir, fox::project::Project&& p);

  // ---- calibration (main_window_calib.cpp)
  std::string calibDir() const;
  std::string detectedSn() const;
  std::string wantedSn() const;
  bool calibOverridden() const;
  bool downloadKeyAvailable() const;
  void openCalibrationDialog();
  void syncCalibDialog();
  void checkCalibrationAtStartup();
  QString calibDownloadPreview(const std::string& sn) const;
  void startCalibDownload(const std::string& sn);
  void fillProjectCalibration(std::string* text, std::string* sn) const;
  void restoreProjectCalibration(const fox::project::Project& p);
  void calibSmokeRun();

  // ---- project / files (main_window_project.cpp)
  void createActions();
  bool projectModified() const;
  bool projectOpAllowed(bool open) const;
  void askUnsaved(std::function<void()> proceed);
  void doNewProject();
  void newProjectNow();
  void doOpenDialog();
  void openProject(const std::string& dir);
  void doSave(bool saveAs);
  void saveProjectTo(const std::string& dir, std::function<void()> afterOk = {});
  void chooseSaveFolder(std::function<void(const std::string&)> done);
  void doImport();
  void importFrom(const std::string& dir);
  void doExport();
  void startExport(const ExportChoice& c, std::vector<int> scanIds);
  void applyTurntableConfig();
  void showSettings();
  void rememberRecent(const std::string& dir);
  void rebuildRecentMenu();
  void rebuildHistoryMenu();
  QString projectTitle() const;

  // ---- mesh objects (main_window_mesh.cpp)
  // ---- Process panel (main_window_process.cpp)
  struct ProcessPlan {
    bool noise = false, fusion = false, floating = false, gaps = false, simplify = false, denoise = false;
    bool anyMesh() const { return floating || gaps || simplify || denoise; }
  };
  void runProcess();  // the ticked steps of the panel
  void runFusion();   // the Fusion step alone
  void startProcess(const ProcessPlan& plan);
  void readProcessWidgets();  // widgets -> settings_.process (+ save)
  bool processAnyTicked() const;
  void syncMeshes();
  void setMeshDisplay(MeshDisplay m);
  void setMeshColour(int index);
  void deleteSelectedMeshes();
  void exportMeshObject();
  void exportMeshTo(int id, const std::string& path);
  void undoMeshOp();
  void redoMeshOp();
  bool meshUndoFirst() const;
  bool meshRedoFirst() const;
  int engineUndoDepth() const;
  QColor meshColor(int index) const;
  void meshSmokeRun();
  void processSmokeRun();
  // ---- measure tool (main_window_measure.cpp)
  void setMeasureMode(bool on);
  void onViewportClick(const QPointF& pos);
  bool pickAt(const QPointF& pos, Eigen::Vector3d* out, std::string* source);
  void cancelPending();
  void deleteSelectedMeasurements();
  void clearMeasurements();
  void syncMeasureOverlay(bool rebuildList = true);
  void buildPickIndex();

  // ---- align tool (main_window_align.cpp, main_window_alignsmoke.cpp)
  void setAlignMode(bool on);
  void setColorModeTransient(bool scanColour);
  void updateAlignUi();
  void syncAlignPanel();
  void cancelAlignPending();
  void clearAlignPairs(bool quiet);
  void deleteAlignPair(int row);
  fox::app::edit::ScreenView currentScreenView() const;
  bool pickScanPoint(const QPointF& pos, int scanId, Eigen::Vector3d* out);
  void onAlignClick(const QPointF& pos);
  bool closeOpenScanForAlign();
  void reportAlign(const fox::app::AlignReport& rep);
  void doAutoAlign();
  void doManualAlign();
  std::string alignScanName(int id) const;
  void alignSmokeRun();

  // ---- scan list and editing (main_window_edit.cpp)
  bool canEditNow(bool report = true);
  std::vector<int> selectedScanIds() const;
  int singleSelectedScan(bool report = true) const;
  void onListItemChanged(QTreeWidgetItem* it, int col);
  void onListClicked(QTreeWidgetItem* it, int col);
  void toggleVisibleSelected();
  void doDeleteScan();
  void doCopyScan();
  void doFrames();
  void doDeleteExcess();
  void setSelectShape(int shape);  // 0 none, 1 lasso, 2 rectangle
  void onRegion(const QVector<QPointF>& poly, bool subtract);
  void pollRegion();
  void clearSelection(bool quiet = false);
  void showSelection(const std::vector<Eigen::Vector3f>& pts);
  void deleteSelected();
  void doUndo();
  void doRedo();
  void doBasePlane();
  void fitPlaneNow();
  void applyPlane();
  void updatePlaneQuad();
  void closePlane();
  // base-plane tool, part 3 (candidates, three points, flip, preview, orient): main_window_edit.cpp
  void planeShowCandidate(int i);
  void planeCandidateText();
  void planeStep(int dir);
  void planeSetMode(bool manual);
  void planeSetPicking(bool on);
  void syncPlanePicks();
  void onPlanePick(const QPointF& pos);
  void planeFlip();
  void schedulePlanePreview();
  void runPlanePreview();
  void orientPlane();
  fox::app::edit::PlaneRemoveParams planeRemoveParams() const;
  Eigen::Matrix4d planeScanTransform() const;
  void planeSmokeRun();
  void updateEditActions();
  void setColorMode(bool scanColour);
  void toggleFullScreen();
  void runEditTask(const char* nameKey, std::function<TaskOutcomeAlias(fox::app::TaskContext&)> fn, bool clearSel);
  void smokeStep();
  bool editSmokeStep();
  bool editSmokeActive() const { return !opt_.editSmokeDir.empty(); }
  bool automated() const;
  void finishRun(int rc);
  void saveShot();
  void perfRun();
  void afterTask(std::function<void()> f);
  void latencyStep();
  bool latencyFinish();
  void resizeRun();

  Options opt_;
  jm::settings::Settings settings_;
  const jm::i18n::Translator& ui_;
  const jm::i18n::Translator& en_;
  fox::app::MessageBoard& board_;
  fox::app::ScanSession session_;
  fox::app::ScanEngine engine_;
  fox::app::TaskRunner runner_;
  SceneSync scene_;
  std::atomic<bool> dirty_{true};
  bool shutDown_ = false, engineReady_ = false, cameraPlaced_ = false;
  QTimer timer_, followTimer_;

  // widgets
  Viewport* viewport_ = nullptr;
  QTabBar* modeTabs_ = nullptr;
  QWidget* leftOverlay_ = nullptr;
  ThumbnailWidget* thumb_ = nullptr;
  DepthHistogramWidget* histogram_ = nullptr;
  QLabel *slamLabel_ = nullptr, *fpsLabel_ = nullptr, *objectLabel_ = nullptr, *faceLabel_ = nullptr, *vertexLabel_ = nullptr;
  HintBox* hint_ = nullptr;
  ScanButton* scanButton_ = nullptr;
  AxisGizmo* gizmo_ = nullptr;
  QStackedWidget* pages_ = nullptr;
  QPushButton *tabAdjust_ = nullptr, *tabProcess_ = nullptr;
  QSlider *sldBrightness_ = nullptr, *sldSensitivity_ = nullptr;
  QLabel *valBrightness_ = nullptr, *valSensitivity_ = nullptr;
  QPushButton *segNormal_ = nullptr, *segFine_ = nullptr, *segTexture_ = nullptr, *segGeometry_ = nullptr;
  QCheckBox* chkColor_ = nullptr;  // factory "Color Scanning" (Adjust panel, under SLAM mode)
  QLabel* statusLed_ = nullptr;    // status bar: white LEDs off
  QTreeWidget* list_ = nullptr;
  RegionOverlay* region_ = nullptr;
  PlaneDialog* planeDlg_ = nullptr;
  QMenu *recentMenu_ = nullptr, *historyMenu_ = nullptr;
  QToolButton *toolSelect_ = nullptr, *toolLasso_ = nullptr, *toolPlane_ = nullptr, *toolDelete_ = nullptr, *btnUndo_ = nullptr, *btnRedo_ = nullptr;
  QAction *actNew_ = nullptr, *actOpen_ = nullptr, *actSave_ = nullptr, *actSaveAs_ = nullptr, *actImport_ = nullptr, *actExport_ = nullptr,
          *actSettings_ = nullptr, *actUndo_ = nullptr, *actRedo_ = nullptr, *actLasso_ = nullptr, *actRect_ = nullptr, *actClearSel_ = nullptr,
          *actDelSel_ = nullptr, *actPlane_ = nullptr, *actExcess_ = nullptr, *actFrames_ = nullptr, *actCopyScan_ = nullptr,
          *actDeleteScan_ = nullptr, *actToggleVis_ = nullptr, *actFront_ = nullptr, *actTexture_ = nullptr, *actScanColour_ = nullptr,
          *actFull_ = nullptr;
  QLabel *statusMsg_ = nullptr, *statusMem_ = nullptr, *statusTask_ = nullptr, *titleLabel_ = nullptr;
  QProgressBar* progress_ = nullptr;
  QPushButton* cancelBtn_ = nullptr;
  QAction *actConnect_ = nullptr, *actPause_ = nullptr, *actStop_ = nullptr, *actReset_ = nullptr, *actReinit_ = nullptr, *actSkipPlane_ = nullptr, *actRemoveTable_ = nullptr, *actFollow_ = nullptr, *actKey_ = nullptr;
  std::vector<QWidget*> adjustControls_;
  std::vector<std::pair<QWidget*, const char*>> tooltipKeys_;

  // pulled state
  uint64_t seenPreview_ = 0, seenModel_ = 0, seenListing_ = 0, seenMessages_ = 0;
  size_t shownPoints_ = 0;
  fox::app::EngineStatus lastStatus_;
  fox::app::DisplayOrientation shownOrientation_ = fox::app::DisplayOrientation::Landscape;
  fox::app::PortraitRotation shownRotation_ = fox::app::PortraitRotation::Cw;
  bool viewKey_ = true;
  std::string projectName_, projectDir_;
  uint64_t savedRevision_ = 0;
  bool closeApproved_ = false, listUpdating_ = false;
  std::set<int> selectedScans_;
  std::shared_ptr<const fox::app::ScanListing> listing_;
  std::shared_ptr<const fox::app::ScanEngine::EditInfo> editInfo_;
  uint64_t seenEdit_ = 0;
  // selection (lasso) state
  fox::app::edit::Selection selection_;
  struct RegionResult {
    fox::app::edit::Selection sel;
    std::vector<Eigen::Vector3f> highlight;
    fox::app::edit::SelectStats stats;
    double totalMs = 0;
  };
  std::future<RegionResult> regionFuture_;
  int shape_ = 0;
  ColorMode colorMode_ = ColorMode::Texture;
  // base plane
  fox::app::edit::PlaneFit plane_;
  int planeScan_ = -1;
  bool planeShown_ = false;
  Eigen::Vector3d tableLayerOrigin_ = Eigen::Vector3d::Zero(), tableLayerNormal_ = Eigen::Vector3d::Zero();  // the drawn table quad
  fox::app::edit::PlaneSearchResult planeCands_;
  int planeSel_ = -1, planePreviewGen_ = 0, planePreviews_ = 0, planeOrients_ = 0;
  bool planeFlip_ = false, planePicking_ = false, planePreviewRunning_ = false, planeSmokeRunning_ = false, planeSmokeDone_ = false;
  std::vector<Eigen::Vector3d> planePicks_;  // scan frame
  QTimer* planePreviewTimer_ = nullptr;
  size_t planePreviewRemoved_ = 0, planePreviewKept_ = 0;
  double planePreviewMs_ = 0;
  // mesh objects (A3): the set, what the viewport shows of it, display options
  fox::app::MeshSet meshes_;
  struct MeshShown {
    std::shared_ptr<const fox::exp::TriMesh> mesh;
    bool visible = true;
    int colorIndex = 0;
  };
  std::map<int, MeshShown> meshShown_;
  uint64_t meshSyncedRev_ = 0, savedMeshRev_ = 0;
  std::set<int> selectedMeshes_, selectedMeasures_;
  int meshColorDefault_ = 0;  // palette index of new meshes (Display menu)
  QAction *actMeshSolid_ = nullptr, *actMeshWire_ = nullptr, *actMeshSolidWire_ = nullptr, *actMeshPoints_ = nullptr, *actMeshCull_ = nullptr,
          *actMeshBack_ = nullptr, *actMeshBlue_ = nullptr, *actMeshGrey_ = nullptr, *actMeasure_ = nullptr, *actClearMeasure_ = nullptr;
  QToolButton* toolMeasure_ = nullptr;
  QCheckBox *chkNoise_ = nullptr, *chkFusion_ = nullptr, *chkFloating_ = nullptr, *chkGaps_ = nullptr, *chkSimplify_ = nullptr, *chkDenoise_ = nullptr,
            *chkTexture_ = nullptr;
  QComboBox *cmbFloating_ = nullptr, *cmbSimplify_ = nullptr, *cmbDenoiseMethod_ = nullptr, *cmbDenoiseLevel_ = nullptr;
  QDoubleSpinBox* spnGaps_ = nullptr;
  QPushButton* btnProcess_ = nullptr;
  MeasureOverlay* measureOverlay_ = nullptr;
  QShortcut* escShortcut_ = nullptr;
  // measure tool: picks from the visible meshes (BVH built in the background) or from the displayed points
  struct PickMesh {
    std::shared_ptr<const fox::exp::TriMesh> mesh;
    std::shared_future<std::shared_ptr<fox::app::pick::MeshBvh>> bvh;
  };
  std::map<int, PickMesh> pickMeshes_;
  std::shared_ptr<const fox::app::ModelBase> pickBase_;
  std::vector<fox::app::pick::Measurement> measurements_;
  int nextMeasureId_ = 1;
  bool measureMode_ = false, measurePending_ = false;
  Eigen::Vector3d measureFirst_ = Eigen::Vector3d::Zero();
  bool meshSmokeRunning_ = false, meshSmokeDone_ = false, processSmokeRunning_ = false, processSmokeDone_ = false;
  // align tool: panel, marker overlay, the picked pairs (session frame, point on the scan to move / on the reference)
  AlignDialog* alignDlg_ = nullptr;
  AlignOverlay* alignOverlay_ = nullptr;
  QAction* actAlign_ = nullptr;
  QToolButton* toolAlign_ = nullptr;
  struct AlignPair {
    Eigen::Vector3d a, b;
  };
  std::vector<AlignPair> alignPairs_;
  bool alignMode_ = false, alignPending_ = false, alignColourSwitched_ = false;
  Eigen::Vector3d alignPendA_ = Eigen::Vector3d::Zero();
  ColorMode alignSavedMode_ = ColorMode::Texture;
  std::shared_ptr<const fox::app::ScanListing> alignShownListing_;
  uint64_t alignEpoch_ = 0;
  int alignRuns_ = 0, alignDone_ = 0;  // started / finished alignment tasks (smoke)
  CalibrationDialog* calibDlg_ = nullptr;
  std::string calibFileInUse_, projectCalibText_, projectCalibSn_;
  bool calibDownloading_ = false, calibSmokeRunning_ = false, calibSmokeDone_ = false;
  fox::app::TurntableState lastTurntable_ = fox::app::TurntableState::Off;
  fox::app::Phase tablePhase_ = fox::app::Phase::Disconnected;
  bool tableRemovePending_ = false;  // a table scan just finished: the learned plane is shown and "Remove table points" is ready
  bool tablePlaneUsed_ = false;      // the plane tool opens with the learned plane (no RANSAC) once
  int tableSmokeStage_ = 0, tableRemoved_ = 0;
  std::chrono::steady_clock::time_point tableSmokeT_{};
  bool alignLastOk_ = false, alignSmokeRunning_ = false, alignSmokeDone_ = false;
  fox::app::AlignReport alignLast_;
  fox::app::ManualAlignReport alignManualReport_;
  double alignManualBefore_ = 0;
  std::string lastPickSource_;
  // measured numbers (smoke / log)
  double lastRegionMs_ = 0, lastEditMs_ = 0;
  std::chrono::steady_clock::time_point editStart_{};
  std::string lastStatusMsg_;
  // follow camera
  bool follow_ = true, followHaveTarget_ = false, followHaveCur_ = false;
  fox::app::ViewParams followTarget_, followCur_;
  int followFrame_ = -1;
  std::chrono::steady_clock::time_point followLast_{};
  // smoke / project load
  int smokeStage_ = 0, projectLoads_ = 0, projectFailures_ = 0, projectSaves_ = 0;
  int editStage_ = 0, editTasksDone_ = 0, regionsDone_ = 0, planeFits_ = 0, smokeLoadsBefore_ = 0;
  bool shapeInit_ = false, editSmokeDone_ = false;
  int viewerExport_ = 0;  // --open + --smoke OUT: 0 = not started, 1 = running, 2 = done, 3 = failed
  std::chrono::steady_clock::time_point editSmokeT_{};
  double smokeSaveMs_ = 0, smokeReopenMs_ = 0;
  std::string editSmokeDir_;
  std::vector<fox::app::ScanData> editSmokeOriginal_;
  size_t editSmokePoints_ = 0, editSmokeSelected_ = 0;
  std::chrono::steady_clock::time_point started_ = std::chrono::steady_clock::now(), holdStart_{};
  bool finished_ = false;
  double projectLoadMs_ = 0;
  // responsiveness test (--latency-test)
  LatencyProbe* probe_ = nullptr;
  std::chrono::steady_clock::time_point optStart_{};
  bool latencyActionDone_ = false;
  int latencyStage_ = 0;
  std::chrono::steady_clock::time_point latencyT_{};
  QString slamStyle_, hintKey_;  // last values pushed to the overlays (a repaint of an overlay repaints the GL viewport)
  std::chrono::steady_clock::time_point memShown_{};
  bool closeWhenIdle_ = false, reconnectAfterDisconnect_ = false;
  bool disconnectAfterTask_ = false;  // Disconnect pressed while a task runs: done as soon as the task has ended
};

}  // namespace fox::studio
