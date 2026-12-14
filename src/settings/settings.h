// Typed application settings persisted as JSON (config/settings.json) plus read-only secrets (config/local.json).
//
// Decisions:
//  * Unknown keys in settings.json are PRESERVED: they are kept verbatim in Settings::extraJson and written back
//    on save (known keys are overwritten), so newer/other versions of the app do not lose each other's data.
//  * Missing file -> defaults (no warning). Invalid JSON -> defaults plus a visible warning (log + LoadResult).
//    A wrongly typed or out-of-range single field falls back to its default with a warning; the rest is kept.
//  * Secrets (config/local.json) never enter Settings, never get saved and are never logged.
#pragma once
#include <string>
#include <vector>

namespace jm::settings {

struct GeneralSettings {
  std::string language = "en";  // "en" or "hu" (i18n/<lang>.json)
  std::string logLevel = "info";  // debug|info|warn|error
  std::string logDir;  // empty -> jm::log::defaultLogDir()
};

// Fox capture profile. Factory values: re/notes/JMDeviceCore.md ("level == 1" profile of MooseLite_KYT, i.e. the Fox)
// and 1280x720 @ 10 fps from the same notes. Exposure units are V4L2 exposure_time_absolute (100 us).
// Only the level-1 profile is known; the behaviour of the other JMStudio brightness levels is an open question.
struct CaptureSettings {
  int width = 1280;
  int height = 720;
  int fps = 10;
  int exposureA = 20;  // camera A (depth), ~2^-9 s
  int gainA = 20;
  int exposureB = 10;  // camera B (texture), ~2^-10 s
  int gainB = 0;
};

// One-shot decoder: re/notes/oneshot_and_calib.md. Factory: [Algo] smooth=5 in default_settings.ini
// ("<JMStudio>/Config/default_settings.ini" under the Wine prefix), Fox depth window {250..400} mm.
struct DecoderSettings {
  int smooth = 5;
  double distanceMinMm = 250.0;
  double distanceMaxMm = 400.0;
};

// Fusion. The two factory ini values (AutoFusionLevel=2, ManualFusionLevel=4) are kept raw: their meaning is NOT
// established yet (Poisson level, task 08). minFirstFramePoints is the factory literal of FUN_18004ed90 (a first
// frame whose RGBDFrame::to_cloud has fewer points - low-res pixels with a valid normal - is discarded; task 06).
// postScanOptimisation runs optimize_poses after a scan (factory: always); offlineRefinement runs optimize_offline
// (factory: SingleBuildAFScan=1, the default).
struct FusionSettings {
  int factoryAutoFusionLevel = 2;
  int factoryManualFusionLevel = 4;
  int minFirstFramePoints = 501;
  bool postScanOptimisation = true;
  bool offlineRefinement = true;
  // Deviations from the factory tracker (off by default). reanchorWhenLost: a model of at most 3 frames is discarded
  // after reanchorLostFrames consecutive lost frames and restarted on a frame with >= reanchorMinSift keypoints.
  // minFirstFrameSift: first-frame quality gate (SIFT keypoints, 0 = factory behaviour).
  bool reanchorWhenLost = false;
  int reanchorLostFrames = 15;
  int reanchorMinSift = 30;
  int minFirstFrameSift = 0;
  // Post-scan speedups (docs/tasks/18-qt-gui.md): loopFastMatch / offlineFastNN give the same result as the factory-style
  // code (measured identical poses and loop pairs) and are on; the options below change what is computed and are off (factory =
  // exhaustive keyframe pairs): loopMaxAngleDeg / loopMaxDistMm = skip keyframe pairs whose camera poses differ more (0 = no limit),
  // loopMaxPairs = evaluate at most this many pairs, most similar viewpoints first (0 = all).
  bool keyframeCheckIcp = false;  // keyframe check by chained-pose ICP when the feature match fails (deviation, off = factory)
  bool offlineFastNN = true;  // optimize_offline inter-group refinement: grid nearest neighbours instead of the KD-tree (same result)
  bool loopFastMatch = true;  // loop pairs: matrix-product descriptor matching instead of cv::BFMatcher (same matches)
  double loopMaxAngleDeg = 0;
  double loopMaxDistMm = 0;
  int loopMaxPairs = 0;
  // Tracking robustness (deviations, all off = factory; fox::fusion::FusionParams::track*, docs/tasks/06-fusion.md).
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
};

// Scanning application (fox-scan, task 07). Values are validated on load; an unknown string falls back to the default.
// Manual turntable / base-plane exclusion (task 16). The factory reads Algo/TolUp, TolDown, TolRadius, BaseTol from the
// scanner ini, which is not available: these defaults are ours. `enabled` applies in table scan mode only (the
// factory clears the constraint in hand scan mode); the engine passes it to fox::fusion::FusionParams::turntable.
struct TurntableSettings {
  bool enabled = true;          // Table Scan tab: quick init learns the empty table (factory: the constraint is on in table scan)
  int initFrames = 15;          // quick init: decoded preview frames collected for the table plane (~1.5 s at 10 fps)
  std::string initPlane = "factory";  // quick init plane fit: "factory" (PCA over the points like JMStudio, accepts few points) | "robust" (RANSAC + checks, needs 300 inliers)
  // Camera A boost used only while the quick init runs, then the chosen brightness returns (deviation: a black table is invisible
  // at the factory-profile gain 20, measured: 0 decodable points; gain 60 = ~8000). initGain 0 = off, 1..100 = V4L2 gain.
  int initGain = 60;
  double initExposureLog2 = -7.0;  // DirectShow log2 seconds (-7 = 7.8 ms, the camera default)
  // Factory Fox ini (Lizard file): TolUp -5, TolDown -200, TolRadius 100, BaseTol 5. Live filter: removed = TolDown < h < TolUp or outside the radius,
  // so the table top stays during the scan (it turns with the object); the base is removed after the scan (removeAboveMm).
  double tolUpMm = -5.0;
  double tolDownMm = -200.0;
  double radiusMm = 100.0;      // radius round the turntable axis
  double removeAboveMm = 5.0;   // "Remove table points" after the scan: everything below plane + this is removed (factory BaseTol selection: h < BaseTol)
  double baseTolMm = 1.5;       // base-plane fit tolerance
};

struct ScanSettings {
  std::string calibrationFile;        // empty = automatic (first valid file in the local calibration cache)
  std::string exposureMode = "factory";  // "factory" (level-1 profile, default) | "custom" (capture.exposure*/gain*)
  std::string scanMode = "table";     // "table" (auto-stop after scanFrameCount frames) | "hand"
  // Easy Scan pre-scan options of the factory panel (re/notes/scan_settings.md). Defaults = factory values.
  //  quality    "normal" | "fine": factory Fine only selects a finer Poisson mesh level for the export (see
  //             fox::app::factoryMeshLevel); it does not change tracking.
  //  slamMode   "texture" (SIFT + photometric ICP, default) | "geometry" (FPFH-only matching + point-to-plane ICP).
  //  sensitivity 1..10 = the one-shot decoder's vertical Viterbi bonus (factory slider, default 5).
  //  brightness 1..9 (factory default 4): the factory effect on the Fox is not derivable from the code; the client maps
  //             it to an own exposure approximation (fox::capture::brightnessSettings), 4 = factory profile.
  std::string quality = "normal";
  std::string slamMode = "texture";
  int brightness = 4;
  int sensitivity = 5;
  //  colorScanning factory "Color Scanning" checkbox (Generic/CameraScanMode, default on): on = cameras A and B stream (the
  //             white LEDs strobe with B); off = camera A only (LEDs dark, B image synthesised from A, no colours). Only
  //             meaningful in slamMode "geometry": texture mode always runs with it on (use fox::app::effectiveColorScanning).
  bool colorScanning = true;
  int scanFrameCount = 1000;          // table scan auto-stop (factory Algo/ScanFrameCnt default is 320; user decision 2026-12-06: 1000)
  std::string renderGpu = "auto";     // "auto" | "integrated" | "discrete"; applied at process start (restart needed)
  std::string computeDevice = "cpu";  // "cpu" | "cuda"; stored for later GPU compute, the current pipeline is CPU only
  double liveVoxelMm = 2.0;           // voxel size of the live model shown while scanning
  double finishedVoxelMm = 0.0;       // display voxel size of finished scans and loaded projects (0 = every stored point; the factory shows all points)
  int liveUpdateEveryFrames = 3;      // the live model snapshot is rebuilt every N tracked frames
  bool liveColor = true;              // live view: older frames in camera-B colour (true) or uniform blue (0,118,170)
  int liveFrames = 30;                // live view: recent tracked frames kept as separate point sets (older are merged)
  int liveMaxPoints = 600000;         // live view: cap on the points of those separate frames
  std::string exportDir;              // last export directory (empty = home)
  bool exportWatertight = false;
  bool exportFactoryLevel = true;     // export / Fusion: factory mesh level from object size + scan.quality (default); false = use exportResolutionMm
  int exportLevelOffset = 1;          // added to the factory level (1..7 clamp): +1 = one step finer (frog table scan: level 6 = 0.2 mm instead of 0.3)
  double exportResolutionMm = 0.3;    // Poisson cell size when exportFactoryLevel is off (0.07 mm reproduced the point noise)
  double exportMaxGapMm = 3.0;        // export: remove surface farther than this from every measured point (0 = off); 3 mm = detailed preset
  std::string exportPreset = "detailed";  // "factory" | "detailed" (default) | "custom": which value set the export fields hold
  double exportVoxelMm = 0.07;        // export: voxel thinning of the merged cloud before meshing / cloud export (0 = all points)
  double exportTrimBelowMedian = 0.0; // export: Poisson density trim, vertices below (median - this) are removed (0 = off)
  double exportIslandRatio = 0.03;    // export: mesh components smaller than this fraction of the total area are removed
  int exportKeepComponents = 0;       // export: keep only this many largest mesh components (0 = off)
  double exportFillHolesMm = 6.0;     // export: close boundary loops up to this perimeter in mm (0 = off); real data gaps stay open
  bool recordRaw = false;             // write every captured pair while scanning (rec_YYYYMMDD_HHMMSS/, fox-capture format)
  std::string recordDir;              // root of the recordings; empty = <app data dir>/recordings (outside the repository)
  std::vector<std::string> recentProjects;  // fox-studio File > Open recent: project folders, newest first (max 10)
};

// Export presets: "factory" (the factory-equivalent defaults) and "detailed" (the default: the scanner's maximum, 0.07 mm input
// and Poisson cells, no density trim, max-gap + island removal; docs/tasks/08-export.md). The fields are applied to / compared with ScanSettings.
struct ExportPresetValues {
  double voxelMm = 1.0, trimBelowMedian = 0.5, maxGapMm = 0.0, islandRatio = 5e-5, fillHolesMm = 0.0;
  int keepComponents = 0;
  bool factoryLevel = true;
  int levelOffset = 0;        // added to the factory level
  double resolutionMm = 1.7;  // used when factoryLevel is off
};
// Unknown names give the factory values.
ExportPresetValues exportPresetValues(const std::string& name);
void applyExportPreset(ScanSettings& sc, const std::string& name);
// "factory", "detailed" or "custom": which preset the export fields of `sc` equal (the resolution is ignored while the
// factory level is on).
std::string matchExportPreset(const ScanSettings& sc);

// Display only (task 07): never changes stored data. `orientation`: "auto" (hand scan mode -> portrait, table -> landscape) |
// "landscape" | "portrait". `portraitRotation` "cw" | "ccw": direction in which the camera-B thumbnail is rotated for
// portrait (cw = the left edge of the sensor image becomes the top; evidence: the factory .rscan of a hand scan held
// upright, see docs/tasks/07-gui.md). `followCamera`: the live 3D view follows the scanner pose while scanning.
struct ViewSettings {
  std::string orientation = "auto";
  std::string portraitRotation = "cw";
  bool followCamera = true;
  double followDistanceMm = 450.0;  // eye distance behind the centre of the newest frame
  // fox-studio viewport colour: "texture" = camera-B grey/colour values of the points, "scan" = one colour per scan (the
  // swatch of the scan list, as the factory).
  std::string colorMode = "texture";
  // fox-studio point display (live view, preview and finished scans): point size factor (1 = 2 px, the factory size 2.0 at
  // 100 % scale; was a fixed 1.6) and brightness of the texture / uniform point colours (1 = as stored; the neutral grey of
  // a camera-A-only scan is 200 of 255 and looks white on the dark background).
  double pointScale = 1.0;
  double pointBrightness = 0.85;
};

// Process panel of fox-studio (Edit Mode): which steps are ticked and their dropdown / numeric parameters. The preset strings
// are parsed by app/process_task.h (floating "keep<N>" | "area<P>", simplify "p<P>" | "f<N>", denoise method / level).
struct ProcessSettings {
  bool noise = true, fusion = true, floating = true, gaps = false, simplify = false, denoise = false;
  int noiseNeighbours = 20;       // Statistical Noise Removal: neighbours per point
  double noiseStdRatio = 2.0;     // ... standard-deviation ratio of the mean neighbour distance
  std::string floatingPreset = "area1";   // drop parts below 1 % of the total area
  double gapsMm = 6.0;            // Repair Gaps: boundary loops up to this perimeter are filled; bigger real gaps stay open
  std::string simplifyPreset = "p50";     // keep 50 % of the faces
  std::string denoiseMethod = "generic";  // generic | advanced
  std::string denoiseLevel = "low";       // low | moderate | high
};

struct Settings {
  GeneralSettings general;
  CaptureSettings capture;
  DecoderSettings decoder;
  FusionSettings fusion;
  ScanSettings scan;
  TurntableSettings turntable;
  ViewSettings view;
  ProcessSettings process;
  std::string extraJson;  // full original document (preserved unknown keys); managed by load/save
};

struct LoadResult {
  Settings settings;
  bool fileFound = false;
  bool usedDefaults = false;  // true when the file was missing or invalid JSON
  std::vector<std::string> warnings;  // also written to the log (warn level)
};

// Loads settings; never throws. Warnings are logged under component "settings".
LoadResult load(const std::string& path);
// Atomic write (temp file + rename), creating parent directories. Returns false and sets `error` on failure
// (also logged); never throws.
bool save(const Settings& s, const std::string& path, std::string* error = nullptr);
// The defaults as a JSON string (for tests/docs).
std::string toJson(const Settings& s);

// Secrets from config/local.json (read-only). Values that are empty or placeholders like "<...>" count as unset.
struct Secrets {
  std::string calibSignKey;  // vendor.calibSignKey
  bool hasCalibSignKey() const { return !calibSignKey.empty(); }
};
struct SecretsResult {
  Secrets secrets;
  bool fileFound = false;
  std::vector<std::string> warnings;  // never contain secret values
};
SecretsResult loadSecrets(const std::string& path);

}  // namespace jm::settings
