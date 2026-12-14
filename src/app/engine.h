// ScanEngine: the capture -> decode -> fusion pipeline behind the GUI, without any GUI dependency.
//
// Threads: the frame source thread pushes pairs into a bounded DropQueue (oldest dropped and counted); ONE worker
// thread decodes (OneShotDecoder::process), publishes the preview and, while scanning, preprocesses + tracks the frame
// (fox_fusion) and extends the live model. The GUI only reads thread-safe snapshots (Latest<>, status()).
// Post-scan optimisation and merged-cloud building are called from a TaskRunner thread.
#pragma once
#include <atomic>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "app/align_task.h"
#include "app/edit_ops.h"
#include "app/frame_source.h"
#include "app/plane_tool.h"
#include "app/latest.h"
#include "app/live_view.h"
#include "app/raw_recorder.h"
#include "app/scan_data.h"
#include "app/task_runner.h"
#include "depth/oneshot.h"
#include "export/mesh.h"
#include "fusion/fusion.h"
#include "fusion/posegraph.h"
#include "pipeline.h"  // fox::live::DropQueue (apps/fox-live, header only)

namespace fox::app {

struct EngineConfig {
  std::string calibrationFile;
  fox::OneShotParams decoder;
  int minFirstFramePoints = 501;     // factory first-frame minimum (fusion.minFirstFramePoints)
  bool postScanOptimisation = true;  // optimize_poses (factory: always)
  bool offlineRefinement = true;     // optimize_offline
  bool reanchorWhenLost = false;     // fusion.reanchorWhenLost (deviation, see FusionParams)
  int reanchorLostFrames = 15;
  int reanchorMinSift = 30;
  int minFirstFrameSift = 0;
  // Post-scan loop-pair speedups (fusion.loop*, off = factory exhaustive loop; see FusionParams).
  bool keyframeCheckIcp = false;
  bool offlineFastNN = false;
  bool loopFastMatch = false;
  double loopMaxAngleDeg = 0;
  double loopMaxDistMm = 0;
  int loopMaxPairs = 0;
  // Tracking robustness (fusion.track*, deviations, all off = factory; see fox::fusion::FusionParams::track*).
  bool trackMotionPrior = false;
  int trackRetryFrames = 0;
  std::vector<double> trackIcpSchedule;
  double trackIcpFinalDistance = 3.0;
  int trackFinalIterations = 3;
  int trackMaxPredictGap = 5;
  double trackMaxPredictionErrorMm = 0;
  double trackMaxLastStepMm = 0;
  int trackIcpRelocalisation = 0;
  int trackRansacRetries = 0;
  bool trackPerFrameSeed = false;
  bool slamGeometry = false;         // scan.slamMode == "geometry": FusionParams::factoryGeometry (FPFH-only + point-to-plane)
  double liveVoxelMm = 2.0;          // live model voxel size (while scanning)
  double finishedVoxelMm = 0.0;      // display voxel size of finished scans (after the post-scan optimisation, closed scans, loaded projects); 0 = every stored point
  int liveEvery = 3;                 // the merged history batch is rebuilt every N retired frames
  int liveFrames = 30;               // recent tracked frames kept as separate point sets (factory: all, ~10 fps)
  size_t liveMaxPoints = 600000;     // cap on the points of the separate recent frames (older ones are merged)
  size_t queueCapacity = 2;
  double nearFarMarginMm = 15.0;     // heuristic: closer than zMin+margin = near, farther than zMax-margin = far
  // Table scan mode with a (manual) turntable: base-plane exclusion (task 16). Active when tableMode && turntable.enabled.
  bool tableMode = false;
  fox::fusion::TurntableParams turntable;
  int turntablePlaneFrames = 3;      // first frames whose camera-A points feed the base-plane detector (held back)
  int turntableInitFrames = 15;      // quick init (A3 2b): decoded preview frames collected for the table plane (~1.5 s at 10 fps)
};

// Copies the fusion.track* settings into the engine configuration.
inline void applyTrackSettings(EngineConfig& cfg, const jm::settings::FusionSettings& f) {
  cfg.trackMotionPrior = f.trackMotionPrior;
  cfg.trackRetryFrames = f.trackRetryFrames;
  cfg.trackIcpSchedule = f.trackIcpSchedule;
  cfg.trackIcpFinalDistance = f.trackIcpFinalDistance;
  cfg.trackFinalIterations = f.trackFinalIterations;
  cfg.trackMaxPredictGap = f.trackMaxPredictGap;
  cfg.trackMaxPredictionErrorMm = f.trackMaxPredictionErrorMm;
  cfg.trackMaxLastStepMm = f.trackMaxLastStepMm;
  cfg.trackIcpRelocalisation = f.trackIcpRelocalisation;
  cfg.trackRansacRetries = f.trackRansacRetries;
  cfg.trackPerFrameSeed = f.trackPerFrameSeed;
}

// Base-plane state of the open/next scan (task 16).
enum class TurntableState {
  Off,        // not wanted (hand mode or switched off)
  Searching,  // waiting for the first frames; they are held back until the plane is known
  Active,     // plane known, the constraint filters tracking and the stored clouds
  Failed,     // the last detection failed (reason in EngineStatus::turntableReason); retried with the next frames
  Skipped,    // the user chose to continue without the constraint
  Initialising  // quick init running: the empty table is being learned from preview frames (no tracking)
};
const char* turntableStateKey(TurntableState s);  // i18n key "app.turntable.state.*"
// i18n key of a BasePlaneStatus name ("too_few_points", ...): "app.turntable.reason.*"
std::string turntableReasonKey(const std::string& reason);

enum class EnginePhase { Preview, Scanning, Paused };
enum class Tracking { None, Ok, Lost, NoData, Near, Far };
const char* trackingKey(Tracking t);  // i18n key "app.tracking.*"

// What the camera panels and the per-frame cloud need (already downscaled / converted on the worker thread).
struct PreviewFrame {
  cv::Mat gray;   // CV_8UC3 RGB (camera A, shown as gray), downscaled
  cv::Mat color;  // CV_8UC3 RGB (camera B), downscaled
  int pairId = 0;
  int decodeStatus = 4;  // OneShotResult::status, 0 = ok
  std::vector<Eigen::Vector3f> points;  // camera-A frame, mm
  std::vector<cv::Vec3b> colors;        // BGR
  double medianZ = 0;
};

// The merged part of the model (closed scans, retired frames of the open scan); rebuilt rarely, shared between snapshots.
struct ModelBase {
  std::vector<Eigen::Vector3f> points;  // world frame, mm
  std::vector<cv::Vec3b> colors;        // BGR
  // The points are appended scan by scan: [begin, end) of every contributing scan (for per-scan colouring).
  struct ScanRange {
    int scanId = 0;
    size_t begin = 0, end = 0;
  };
  std::vector<ScanRange> ranges;
  uint64_t version = 0;                 // changes whenever the content changes (the GUI re-uploads only then)
};

// What the 3D view shows. While scanning: `base` (merged history) + `recent` (the last tracked frames, each its own point
// set, oldest first, newest last = highlighted). Otherwise `recent` is empty and `base` is the whole model.
struct ModelSnapshot {
  std::shared_ptr<const ModelBase> base;
  std::vector<LiveFramePtr> recent;      // scan frame of the open scan; apply `recentTransform` to get the world frame
  Eigen::Matrix4d recentTransform = Eigen::Matrix4d::Identity();
  int frames = 0;
  int openScanId = -1;                   // the scan the `recent` frames belong to (-1 = none)
  bool keyFramesOnly = false;            // base holds only every 5th frame (post-scan key-frame view)
};

struct EngineStatus {
  bool sourceUp = false;
  std::string sourceMessage;
  Tracking tracking = Tracking::None;
  EnginePhase phase = EnginePhase::Preview;
  uint64_t received = 0, decoded = 0, decodeFailed = 0, queueDrops = 0, errors = 0;
  int fusedFrames = 0, keyframes = 0, lostFrames = 0;  // of the open scan (counters restart with a new scan)
  int restarts = 0;         // tracking restarts on a better first frame (fusion.reanchorWhenLost, open scan)
  int relocalisations = 0;  // frames recovered by relocalisation against stored keyframes (open scan)
  int totalFrames = 0, scanCount = 0;                  // all scans of the session
  int lastValidPoints = 0;
  // Scanning, but the first frame was rejected: it has `lastValidPoints` low-res points, the minimum is
  // `minFirstFramePoints` (factory 501). Cleared as soon as a frame is tracked or the scan is not running.
  bool waitingFirstFrame = false;
  int minFirstFramePoints = 501;
  TurntableState turntable = TurntableState::Off;
  std::string turntableReason;  // basePlaneStatusName of the last failed detection (state Failed), else empty
  int turntableHeld = 0;        // frames consumed by the detector so far
  int initCollected = 0, initTarget = 0;  // quick init progress (state Initialising)
  SlamState slam = SlamState::Excellent;  // factory tracking-state label (see live_view.h)
  double meanDepthMm = 0;                 // mean depth of the last decoded frame (0 = none)
  double fps = 0;       // received pairs per second (smoothed)
  double decodeMs = 0, trackMs = 0;
  SourceStats source;
  // Raw-pair recording (settings scan.recordRaw): active while scanning with recording switched on.
  bool recording = false;
  uint64_t recordWritten = 0, recordDropped = 0, recordErrors = 0;  // of the current recording
  std::string recordDir;
};

class ScanEngine {
 public:
  ScanEngine();
  ~ScanEngine();
  ScanEngine(const ScanEngine&) = delete;
  ScanEngine& operator=(const ScanEngine&) = delete;

  // Loads the calibration and builds the decoder and the tracker. Returns false and sets *error on failure.
  bool init(const EngineConfig& cfg, std::string* error);
  // Without calibration/decoder: only feedFrame() delivers frames (tests, offline use). The cameras are the
  // low/high resolution fusion cameras; camera A and B coincide (E = identity).
  bool initSynthetic(const EngineConfig& cfg, const fox::fusion::Camera& lo, const fox::fusion::Camera& hi);
  bool initialised() const { return ready_; }

  // Starts the worker and the source. On failure the worker is stopped again and the error is returned.
  fox::capture::Result start(std::unique_ptr<FrameSource> source);
  void stop();
  bool running() const { return running_.load(); }
  bool colorScanning() const { return colorScanning_.load(); }  // of the running (or last) source

  void setPhase(EnginePhase p);
  // Raw-pair recording (task 07 addendum): while the phase is Scanning every delivered pair is written to a new
  // <root>/rec_YYYYMMDD_HHMMSS/ folder (fox-capture format, replayable). `root` empty = default dir. Applies at once
  // (starts/stops a running scan's recording). Failures are logged (-> message area) and never stop the scan.
  void setRawRecording(bool on, const std::string& root);
  // Post-scan 3D view (factory "Show key frames", ASSUMPTION idx%5==0): outside Scanning the model holds only every 5th
  // frame of every scan. Default off; the GUI switches it on when a scan has finished.
  void setKeyFrameView(bool on);
  bool keyFrameView() const;
  // Clears all scans (new tracker, empty live model). The source keeps running.
  void reset();
  // Minimum valid low-res points of the first frame (applies at once when nothing is tracked, else to the next scan).
  void setMinFirstFramePoints(int n);
  // Easy Scan options. `geometry`: SLAM mode Geometry (applies at once when the open scan has no frames, else to the next
  // scan, as the factory reads the mode at scan start). `sensitivity` (1..10): decoder smooth, applies to the next decoded
  // frame.
  void setScanOptions(bool geometry, int sensitivity);
  // Brightness slider (own exposure approximation, see FrameSource::setBrightness): forwarded to the running source.
  void setBrightness(int level);
  // Table mode / turntable settings (task 16). Applies at once when the open scan has no frames, else to the next scan;
  // switching it off (hand mode) clears the constraint of the running tracker. A changed on/off state forgets the plane.
  void setTurntableConfig(bool tableMode, const fox::fusion::TurntableParams& p);
  // After a failed (or pending) plane detection: scan on without the constraint.
  void continueWithoutTurntable();
  // "Delete excess data": removes every stored point the base-plane constraint rejects from the given scans (empty =
  // all scans), open scan included. Needs state Active. Not undoable. Success key "app.info.excessDeleted" {count}.
  TaskOutcome deleteExcessData(std::vector<int> scanIds, TaskContext& ctx);

  // ---- scans of the session (task 13). Exactly one scan is "open" (frames come from the tracker, it can be
  // paused/continued); the others are closed plain data. Edits are refused while scanning (error key returned).
  // Snapshot for the UI, updated on every change (never blocks, also not during the post-scan optimisation).
  const Latest<ScanListing>& listing() const { return listing_; }
  struct EditResult {
    bool ok = true;
    std::string errorKey;  // app.error.*
    int scanId = -1;       // the new scan
  };
  // Closes the open scan (keeps it as a closed scan) and starts a fresh tracker for the next one.
  EditResult newScan();
  // Move/copy the frames `indices` (positions in scan `scanId`) to a new scan. Moving out of the open scan closes it.
  EditResult moveFrames(int scanId, std::vector<int> indices, bool copy);
  EditResult deleteScan(int scanId);
  EditResult setScanVisible(int scanId, bool visible);
  EditResult setScanTransform(int scanId, const Eigen::Matrix4d& t);  // for alignment (task 14)
  EditResult setScanName(int scanId, const std::string& name);
  // Duplicates a scan (all frames, same transform) as a new closed scan; the open scan is copied from the tracker.
  EditResult copyScan(int scanId);
  // Adds scans of another project: they get new ids (the order is kept); `result.scanId` is the first new id. Not undoable.
  EditResult importScans(std::vector<ScanData> scans);

  // ---- Table Scan quick init (task 18, A3 part 2b; implementation in engine_table.cpp). The empty table is learned from
  // `frames` decoded preview frames (0 = EngineConfig::turntableInitFrames) WITHOUT tracking: their camera-A points go to
  // fitBasePlane and on success the plane is handed to the fusion exactly like the first-frames detection (state Active),
  // so the first scan frame already has the constraint. Needs table mode + enabled turntable, not Scanning, and an open
  // scan without frames. Forgets the old plane; failure = state Failed + reason (call again to retry), cancel = state
  // Searching. The plane stays for later scans of the session until resetTableInit() or a mode/setting change.
  // `factoryPlane`: fit the plane like the factory (fitBasePlaneFactory: >= 10 points, one PCA, no RANSAC / plausibility checks) and
  // do not give up when most frames fail to decode - whatever points were collected are used.
  // `boostGain` (1..100, 0 = off) / `boostExposureLog2`: while the init runs camera A uses this gain and exposure (a dark table
  // needs far more gain than the factory profile), and the user's brightness profile is restored when it ends, whatever the outcome.
  EditResult startTableInit(int frames = 0, bool factoryPlane = false, int boostGain = 0, double boostExposureLog2 = -7.0);
  void cancelTableInit();
  void resetTableInit();  // "Re-initialise": forget the plane (state Searching)
  // One preview frame for the init (the worker calls it; tests call it directly). nullptr = a frame that failed to decode.
  void feedInitFrame(const std::vector<Eigen::Vector3f>* points);
  // The learned table plane in the frame of scan `scanId` (origin/normal/rectangle for the base-plane tool; "above" =
  // towards the camera). With scanId < 0: in the camera-A frame. False when no plane is known.
  bool learnedTablePlane(int scanId, edit::PlaneFit* out) const;

  // ---- editing of the point data (task 18, phase A2). Refused while scanning (error key "app.error.notNow"). Edits work
  // on closed scans and on the open scan (stored clouds; the display model is rebuilt). All point removals - lasso delete,
  // base plane, delete excess data - and "delete scan" are undoable: the removed points are kept as compact per-frame
  // diffs (index + data of the removed points only) in a history with a byte budget (oldest entries are dropped first).
  // Frame moves, loading and reset clear the history. Selections carry the edit epoch: a selection made before a data
  // change is stale and refused ("studio.error.staleSelection").
  uint64_t editEpoch() const { return editEpoch_.load(); }
  // Undo / redo state for the UI, published on every change (never blocks, also not while an edit task runs).
  struct EditInfo {
    std::vector<std::string> undoLabels, redoLabels;  // i18n keys, newest / next first
    size_t bytes = 0;
    size_t dropped = 0;
  };
  const Latest<EditInfo>& editInfo() const { return editInfo_; }
  // Points of the visible scans whose projection falls inside the outline (all their frames, key frames included).
  edit::Selection selectRegion(const edit::SelectParams& p, edit::SelectStats* stats = nullptr) const;
  // Session-frame positions of the selected points for the highlight, evenly thinned to at most `maxPoints`.
  std::vector<Eigen::Vector3f> selectionPoints(const edit::Selection& s, size_t maxPoints) const;
  TaskOutcome deleteSelection(const edit::Selection& s, size_t* removed = nullptr);
  // Base plane of a scan (hand-scan counterpart of the factory turntable plane): `out->origin/normal` are in the scan
  // frame; "above" is the positive side. ok = false with a "studio.plane.*" status key in the outcome.
  TaskOutcome fitScanPlane(int scanId, double inlierTolMm, edit::PlaneFit* out, TaskContext& ctx);
  // Deletes the points on/below the plane (scan-frame plane in `p`) of one scan, optionally keeping only the cluster
  // standing on the plane. Undoable. Success key "studio.info.planeRemoved" {removed, kept}.
  TaskOutcome removeBasePlane(int scanId, const edit::PlaneRemoveParams& p, size_t* removed, TaskContext& ctx);
  // Statistical outlier removal (Process panel "Statistical Noise Removal") on the points of the given scans (empty = every visible
  // scan) in the session frame: a point goes when the mean distance to its `neighbours` nearest points is above mean + `stdRatio`
  // standard deviations of that mean. Undoable (label "studio.edit.noise"). `removed` / `total` (optional) receive the counts.
  // Success key "studio.info.noiseRemoved" {removed, total}. Refused while scanning; a data change meanwhile gives
  // "studio.error.staleSelection".
  TaskOutcome removeStatisticalNoise(std::vector<int> scanIds, int neighbours, double stdRatio, size_t* removed, size_t* total, TaskContext& ctx);
  // Hand-scan base plane, several candidates (plane_tool.h): iterative RANSAC over the scan, the background plane = the large
  // plane farthest from the cameras on the far side of the object. Planes are in the scan frame, "above" = camera side.
  TaskOutcome findScanPlanes(int scanId, const edit::PlaneSearchParams& p, edit::PlaneSearchResult* out, TaskContext& ctx);
  // Plane through three points given in the scan frame (e.g. picked on the sheet); `flip` keeps the other side.
  TaskOutcome planeFromScanPoints(int scanId, const Eigen::Vector3d& a, const Eigen::Vector3d& b, const Eigen::Vector3d& c, double tolMm,
                                  bool flip, edit::PlaneFit* out, TaskContext& ctx);
  // What removeBasePlane would delete with `p`, without changing anything: counts and up to `maxPoints` of the doomed points in
  // the session frame (for the red highlight). Needs the same state as removeBasePlane.
  TaskOutcome previewBasePlane(int scanId, const edit::PlaneRemoveParams& p, size_t maxPoints, edit::PlanePreview* out, TaskContext& ctx);
  // "Orient by plane": rotates / translates ALL scans (one undoable transform entry, label "studio.edit.orientPlane") so the plane
  // of scan `scanId` (scan-frame plane in `p`; its origin/normal/tolAbove) becomes the XY plane, the kept side +Z and the middle
  // of the object (points above the plane) the XY origin.
  TaskOutcome orientByPlane(int scanId, const edit::PlaneRemoveParams& p, TaskContext& ctx);
  bool canUndoEdit() const;
  bool canRedoEdit() const;
  EditResult undoEdit();
  EditResult redoEdit();
  std::vector<std::string> undoLabels() const;  // i18n keys, newest first
  std::vector<std::string> redoLabels() const;
  void setUndoBudget(size_t bytes);  // default 1 GiB
  size_t undoBytes() const;
  size_t undoDropped() const;
  // Several transforms at once (alignment). With `recordUndo` the change is one entry of the edit history (labelKey, e.g.
  // "studio.edit.align"), undone / redone with undoEdit() / redoEdit() like point edits. Unknown ids are an error and nothing
  // is changed.
  EditResult setScanTransforms(const std::vector<std::pair<int, Eigen::Matrix4d>>& t, bool recordUndo = false,
                               const char* labelKey = "studio.edit.align");
  bool canUndoAlign() const;  // the newest undo entry is an alignment
  EditResult undoAlign();     // undoEdit() when the newest entry is an alignment, else error "app.error.noUndo"
  // ---- alignment of closed scans (task 14), for a TaskRunner thread. Refused while scanning; the open scan must be
  // closed first (newScan()). The transforms of the aligned scans are written like setScanTransforms(..., true).
  // `targets` empty = every other visible scan. A scan that fails does not stop the others (see the report).
  TaskOutcome alignToReference(int reference, std::vector<int> targets, AlignReport* report, TaskContext& ctx);
  // Manual alignment: marker pairs in the session (world) frame, source -> reference. Moves only `source`.
  TaskOutcome alignByMarkers(int source, int reference, const std::vector<fox::align::MarkerPair>& pairs, bool refine,
                             ManualAlignReport* report, TaskContext& ctx);
  // The visible, closed scan as world-frame points (transform applied) for picking; false if unknown or open.
  bool scanWorldPoints(int scanId, fox::exp::PointSet* out);
  // Plain copy of a scan with all its frames (task 14/15); the open scan is copied from the tracker. False if unknown.
  bool scanData(int scanId, ScanData* out) const;
  // All scans with their frames in one consistent copy (task 15, save) and the next unused scan id.
  std::vector<ScanData> snapshotScans(int* nextScanId = nullptr) const;
  // Counter that increases whenever the scan data (frames, poses, visibility, transforms, names) may have changed;
  // the GUI compares it with the value at the last save to show the "modified" flag.
  uint64_t revision() const { return revision_.load(); }
  // Replaces all scans by loaded ones (task 15, open). They are closed scans: they cannot be continued, only shown,
  // aligned, edited, exported; new scanning starts a new scan. Allowed before the first Connect. Refused while scanning.
  EditResult loadScans(std::vector<ScanData> scans, int nextScanId);

  // The scanning step for an already decoded frame (the worker calls it after the decoder; tests call it directly).
  // Only acts while the phase is Scanning. Returns false when the frame was not processed.
  bool feedFrame(fox::fusion::FrameInput in, FrameCloud&& cloud, fox::fusion::TrackResult* result = nullptr);

  // Called from the worker thread after every processed pair and on source status changes; keep it cheap.
  void setUpdateCallback(std::function<void()> fn);

  EngineStatus status() const;
  const Latest<PreviewFrame>& preview() const { return preview_; }
  const Latest<ModelSnapshot>& model() const { return model_; }

  // Post-scan optimisation (optimize_poses, then optimize_offline) for a TaskRunner thread. It works on a private copy of
  // the tracker and holds no engine lock while it computes, so the GUI never waits for it; the poses are replaced in one
  // short step at the end. Progress (stage names, fraction) goes to `ctx`; cancel is honoured within about a second and
  // keeps the tracking poses. Call only while the phase is not Scanning.
  TaskOutcome optimise(TaskContext& ctx);
  bool optimising() const { return optimising_.load(); }
  // Merged world cloud of all tracked frames with the current poses, factory voxel filter at `voxelMm`.
  fox::exp::PointSet mergedCloud(double voxelMm);
  // Only the listed scans (hidden ones included), e.g. the scans selected in the list for an export.
  fox::exp::PointSet mergedCloud(double voxelMm, const std::vector<int>& scanIds);
  int trackedFrames() const;

 private:
  struct FeedOutcome {
    bool processed = false;
    fox::fusion::TrackResult track;
    int validPoints = -1;
    double trackMs = -1;
  };
  FeedOutcome feedInternal(fox::fusion::FrameInput in, FrameCloud&& cloud);
  void updateCountsLocked();           // status counters of the open scan + totals, publishes the listing
  void publishListingLocked();
  void closeOpenScanLocked();          // open scan -> plain data, fresh tracker
  void freshTrackerLocked();
  bool turntableWantedLocked() const { return cfg_.tableMode && cfg_.turntable.enabled; }
  void applyTurntableLocked();         // fusion constraint + state from havePlane_/skipPlane_/config
  void setTurntableStatus(TurntableState s, const std::string& reason);
  bool detectPlaneLocked(const FrameCloud& cloud);  // collects the frame; true = the frame may be processed now
  ScanData* findScanLocked(int id);
  const ScanData* findScanLocked(int id) const;
  // The arrays of one frame (stored cloud for the open scan) and its pose into the scan frame.
  bool frameRefLocked(int scanId, int frame, edit::FrameRef* ref, fox::fusion::Mat4* pose) const;
  size_t frameCountLocked(const ScanData& s) const;
  // Removes the listed point indices (sorted) per frame as one undoable edit and refreshes caches / listing / model.
  // Subsample (about maxPoints) of a scan's points in the scan frame and the camera centres (<= 300) for the plane tool.
  bool samplePlaneSceneLocked(int scanId, size_t maxPoints, std::vector<Eigen::Vector3f>* pts, std::vector<Eigen::Vector3f>* cams, size_t* total) const;
  // Per-frame removal indices of the plane rule (slab + optional cluster) for one scan; false = cancelled / error key in `err`.
  bool planeRemovalLocked(int scanId, const edit::PlaneRemoveParams& p, TaskContext& ctx, std::map<edit::FrameKey, std::vector<uint32_t>>* idx,
                          size_t* total, const char** err);
  size_t commitRemovalLocked(const std::map<edit::FrameKey, std::vector<uint32_t>>& idx, const char* labelKey);
  void invalidateScanLocked(int scanId);
  bool applyEntryLocked(edit::EditEntry& e, bool undo);
  void clearHistoryLocked();
  void publishEditInfoLocked();
  const fox::fusion::Cloud& closedCloudLocked(const ScanData& s);  // cached voxel-filtered cloud, scan frame
  static fox::fusion::Cloud buildScanCloud(const ScanData& s, bool keyOnly);   // points, scan frame
  const fox::fusion::Cloud& closedKeyCloudLocked(const ScanData& s);  // same, only every 5th frame
  void eraseClosedCache(int scanId);
  void clearClosedCache();
  void retireRecentLocked(bool all);   // moves the oldest recent frames into the history cloud
  ScanFrame openFrameLocked(size_t i) const;
  int openFrameCountLocked() const;
  EditResult refuseWhenScanning() const;
  void run(fox::live::DropQueue<SourcePair>* q);
  void finishKeyViewThread();
  void finishRecorders();  // stops the raw recording and waits for the writers (destructor)
  void keyViewLoop();
  void processPair(SourcePair& p);
  void notify();
  void publishModelLocked(bool rebuildBase = true);
  fox::fusion::Cloud worldCloudWithPoses(const std::vector<Eigen::Matrix4d>& poses) const;  // all visible stored frames, no lock taken
  fox::fusion::Cloud worldCloudLocked(bool keyOnly = false) const;  // open scan only: stored frames with the current poses
  void resetLocked();
  void resetKeepingScansLocked();
  Eigen::Matrix4d poseA(const Eigen::Matrix4d& poseB) const;

  EngineConfig cfg_;
  std::unique_ptr<fox::OneShotDecoder> decoder_;
  fox::fusion::Camera camLo_, camHi_;
  Eigen::Matrix4d E_ = Eigen::Matrix4d::Identity();  // camera A -> camera B

  mutable std::mutex fuMu_;  // guards fusion_, stored_, liveCloud_ and the counters below
  std::unique_ptr<fox::fusion::Fusion> fusion_;
  std::vector<FrameCloud> stored_;  // clouds of the open scan, by tracked-frame index
  fox::fusion::Cloud liveCloud_;    // open scan, scan frame: the history (frames retired from ring_), voxel-filtered
  LiveFrameRing ring_;              // open scan: the recent frames, scan frame
  int retiredSince_ = 0;            // frames merged into liveCloud_ since its last voxel filter
  std::shared_ptr<const ModelBase> base_;  // last published merged part
  uint64_t baseVersion_ = 0;
  bool keyView_ = false;              // the view the published model has (fuMu_)
  std::atomic<bool> keyViewWanted_{false};  // what the GUI asked for; the model is rebuilt by keyViewThread_, never on the GUI thread
  bool havePlane_ = false, skipPlane_ = false;
  fox::fusion::BasePlane planeA_;   // base plane in the (fixed) camera-A frame, kept for the session
  std::shared_ptr<const fox::fusion::TurntableConstraint> constraintA_;  // same, with tolerances (null = none)
  std::vector<Eigen::Vector3f> planePts_;
  int planeFrames_ = 0;
  // Quick init state (fuMu_): points of the collected preview frames, counters, and the learned plane's drawing rectangle.
  bool initFactory_ = false;              // fuMu_: quick init uses the factory plane fit
  std::atomic<bool> initRunning_{false};  // quick init collecting (written under fuMu_; the worker reads it without the lock)
  // Camera-A boost of the quick init: syncInitBoost() (worker thread, every pair) switches the source's boost on while the init
  // runs and off afterwards, only when the wanted state differs from the applied one.
  std::atomic<int> initBoostGain_{0};
  std::atomic<double> initBoostExp_{-7.0};
  std::atomic<bool> initBoostApplied_{false};
  void syncInitBoost();
  int initTarget_ = 0, initCollected_ = 0, initAttempts_ = 0;
  std::vector<Eigen::Vector3f> initPts_;
  edit::PlaneFit planeInfoA_;       // learned plane with its in-plane rectangle, camera-A frame
  std::vector<ScanData> scans_;     // the open scan has no frames here while it is open
  int openScanId_ = -1, nextScanId_ = 1;
  std::atomic<uint64_t> revision_{0};
  std::atomic<uint64_t> editEpoch_{1};
  edit::EditHistory history_;
  std::map<int, fox::fusion::Cloud> closedCloud_;  // voxel-filtered, scan frame, by scan id (cache)
  std::map<int, fox::fusion::Cloud> closedKeyCloud_;  // same, only every 5th frame
  bool ready_ = false;
  int sinceSnapshot_ = 0;

  mutable std::mutex srcMu_;  // guards source_ / queue_ (the pointers; status() reads them on the GUI thread)
  std::unique_ptr<FrameSource> source_;
  std::unique_ptr<fox::live::DropQueue<SourcePair>> queue_;
  std::thread worker_;
  std::atomic<bool> running_{false};
  // Post-scan optimisation runs on a private copy of the tracker (no engine lock held); `optimising_` makes the edit
  // operations that would change the data refuse, `fusionGen_` detects a tracker replaced meanwhile (the result is dropped).
  std::atomic<bool> optimising_{false};
  std::atomic<uint64_t> fusionGen_{0};
  bool liveFiltered_ = false;  // liveCloud_ is already voxel-filtered (skip the filter of publishModelLocked once)
  std::thread keyViewThread_;
  std::mutex keyViewMu_;
  std::condition_variable keyViewCv_;
  bool keyViewPending_ = false, keyViewStop_ = false;
  std::atomic<EnginePhase> phase_{EnginePhase::Preview};
  // Colour Scanning of the running source: false = camera A only, B is synthetic, the points get a neutral grey (the factory
  // stores no colour then: plugin colour flag 0, re/notes/color_scanning.md).
  std::atomic<bool> colorScanning_{true};

  void startRecordingLocked();   // recMu_ held
  void stopRecordingLocked();    // recMu_ held; the writer drains in the background
  void reapRecordersLocked() const;  // recMu_ held; joins finished writers and logs their totals
  static void logRecorderSummary(const RecorderStats& s);
  mutable std::mutex recMu_;
  bool recWanted_ = false;
  std::string recRoot_;
  std::shared_ptr<RawRecorder> rec_;
  mutable std::vector<std::shared_ptr<RawRecorder>> recRetired_;

  mutable std::mutex stMu_;
  EngineStatus st_;
  double lastArrival_ = 0;  // seconds, steady clock
  Latest<PreviewFrame> preview_;
  Latest<ModelSnapshot> model_;
  Latest<ScanListing> listing_;
  Latest<EditInfo> editInfo_;
  std::mutex cbMu_;
  std::function<void()> onUpdate_;
};

}  // namespace fox::app
