#include "settings/settings.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>

#include "settings/log.h"

namespace jm::settings {
namespace {

using nlohmann::json;

class Reader {
 public:
  Reader(const json& root, std::vector<std::string>& w) : root_(root), w_(w) {}
  template <class T>
  void get(const char* section, const char* key, T& field) const {
    if (!root_.is_object() || !root_.contains(section)) return;
    const json& s = root_[section];
    if (!s.is_object()) {
      w_.push_back(std::string("\"") + section + "\" must be an object; using defaults");
      return;
    }
    if (!s.contains(key)) return;
    try {
      field = s[key].get<T>();
    } catch (const std::exception&) {
      w_.push_back(std::string("invalid value for ") + section + "." + key + "; using default");
    }
  }

 private:
  const json& root_;
  std::vector<std::string>& w_;
};

void validate(Settings& s, std::vector<std::string>& w) {
  auto bad = [&](const char* name) { w.push_back(std::string("out-of-range value for ") + name + "; using default"); };
  const Settings d;
  log::Level lv;
  if (!log::parseLevel(s.general.logLevel, lv)) { bad("general.logLevel"); s.general.logLevel = d.general.logLevel; }
  if (s.general.language.empty()) { bad("general.language"); s.general.language = d.general.language; }
  auto& c = s.capture;
  if (c.width <= 0) { bad("capture.width"); c.width = d.capture.width; }
  if (c.height <= 0) { bad("capture.height"); c.height = d.capture.height; }
  if (c.fps <= 0) { bad("capture.fps"); c.fps = d.capture.fps; }
  if (c.exposureA <= 0) { bad("capture.exposureA"); c.exposureA = d.capture.exposureA; }
  if (c.exposureB <= 0) { bad("capture.exposureB"); c.exposureB = d.capture.exposureB; }
  if (c.gainA < 0) { bad("capture.gainA"); c.gainA = d.capture.gainA; }
  if (c.gainB < 0) { bad("capture.gainB"); c.gainB = d.capture.gainB; }
  auto& dc = s.decoder;
  if (dc.smooth < 0) { bad("decoder.smooth"); dc.smooth = d.decoder.smooth; }
  if (dc.distanceMinMm <= 0 || dc.distanceMaxMm <= dc.distanceMinMm) {
    bad("decoder.distanceMinMm/distanceMaxMm");
    dc.distanceMinMm = d.decoder.distanceMinMm;
    dc.distanceMaxMm = d.decoder.distanceMaxMm;
  }
  if (s.fusion.minFirstFramePoints < 0) {
    bad("fusion.minFirstFramePoints");
    s.fusion.minFirstFramePoints = d.fusion.minFirstFramePoints;
  }
  if (s.fusion.reanchorLostFrames < 1) {
    bad("fusion.reanchorLostFrames");
    s.fusion.reanchorLostFrames = d.fusion.reanchorLostFrames;
  }
  if (s.fusion.reanchorMinSift < 0) {
    bad("fusion.reanchorMinSift");
    s.fusion.reanchorMinSift = d.fusion.reanchorMinSift;
  }
  if (s.fusion.minFirstFrameSift < 0) {
    bad("fusion.minFirstFrameSift");
    s.fusion.minFirstFrameSift = d.fusion.minFirstFrameSift;
  }
  if (s.fusion.loopMaxAngleDeg < 0 || s.fusion.loopMaxAngleDeg > 180) {
    bad("fusion.loopMaxAngleDeg");
    s.fusion.loopMaxAngleDeg = d.fusion.loopMaxAngleDeg;
  }
  if (s.fusion.loopMaxDistMm < 0) {
    bad("fusion.loopMaxDistMm");
    s.fusion.loopMaxDistMm = d.fusion.loopMaxDistMm;
  }
  if (s.fusion.loopMaxPairs < 0) {
    bad("fusion.loopMaxPairs");
    s.fusion.loopMaxPairs = d.fusion.loopMaxPairs;
  }
  auto& fu = s.fusion;
  if (fu.trackRetryFrames < 0 || fu.trackRetryFrames > 10) { bad("fusion.trackRetryFrames"); fu.trackRetryFrames = d.fusion.trackRetryFrames; }
  bool scheduleOk = fu.trackIcpSchedule.size() <= 5;
  for (double v : fu.trackIcpSchedule) scheduleOk = scheduleOk && v > 0 && v <= 50;
  if (!scheduleOk) { bad("fusion.trackIcpSchedule"); fu.trackIcpSchedule = d.fusion.trackIcpSchedule; }
  if (fu.trackIcpFinalDistance <= 0 || fu.trackIcpFinalDistance > 50) { bad("fusion.trackIcpFinalDistance"); fu.trackIcpFinalDistance = d.fusion.trackIcpFinalDistance; }
  if (fu.trackFinalIterations < 1 || fu.trackFinalIterations > 50) { bad("fusion.trackFinalIterations"); fu.trackFinalIterations = d.fusion.trackFinalIterations; }
  if (fu.trackMaxPredictGap < 0) { bad("fusion.trackMaxPredictGap"); fu.trackMaxPredictGap = d.fusion.trackMaxPredictGap; }
  if (fu.trackMaxLastStepMm < 0) { bad("fusion.trackMaxLastStepMm"); fu.trackMaxLastStepMm = d.fusion.trackMaxLastStepMm; }
  if (fu.trackMaxPredictionErrorMm < 0) { bad("fusion.trackMaxPredictionErrorMm"); fu.trackMaxPredictionErrorMm = d.fusion.trackMaxPredictionErrorMm; }
  if (fu.trackIcpRelocalisation < 0 || fu.trackIcpRelocalisation > 50) { bad("fusion.trackIcpRelocalisation"); fu.trackIcpRelocalisation = d.fusion.trackIcpRelocalisation; }
  if (fu.trackRansacRetries < 0 || fu.trackRansacRetries > 10) { bad("fusion.trackRansacRetries"); fu.trackRansacRetries = d.fusion.trackRansacRetries; }
  auto oneOfView = [&](std::string& v, const char* name, std::initializer_list<const char*> ok, const std::string& def) {
    for (const char* o : ok)
      if (v == o) return;
    bad(name);
    v = def;
  };
  auto& tt = s.turntable;
  if (tt.tolUpMm > 1000 || tt.tolUpMm < -1e6) { bad("turntable.tolUpMm"); tt.tolUpMm = d.turntable.tolUpMm; }
  if (tt.tolDownMm > tt.tolUpMm) { bad("turntable.tolDownMm"); tt.tolDownMm = d.turntable.tolDownMm; tt.tolUpMm = std::max(tt.tolUpMm, d.turntable.tolUpMm); }
  if (tt.removeAboveMm < 0 || tt.removeAboveMm > 1000) { bad("turntable.removeAboveMm"); tt.removeAboveMm = d.turntable.removeAboveMm; }
  if (tt.radiusMm <= 0) { bad("turntable.radiusMm"); tt.radiusMm = d.turntable.radiusMm; }
  if (tt.baseTolMm <= 0) { bad("turntable.baseTolMm"); tt.baseTolMm = d.turntable.baseTolMm; }
  if (tt.initFrames < 1 || tt.initFrames > 200) { bad("turntable.initFrames"); tt.initFrames = d.turntable.initFrames; }
  if (tt.initPlane != "factory" && tt.initPlane != "robust") { bad("turntable.initPlane"); tt.initPlane = d.turntable.initPlane; }
  if (tt.initGain < 0 || tt.initGain > 100) { bad("turntable.initGain"); tt.initGain = d.turntable.initGain; }
  if (tt.initExposureLog2 < -10 || tt.initExposureLog2 > -1) { bad("turntable.initExposureLog2"); tt.initExposureLog2 = d.turntable.initExposureLog2; }
  oneOfView(s.view.orientation, "view.orientation", {"auto", "landscape", "portrait"}, d.view.orientation);
  oneOfView(s.view.portraitRotation, "view.portraitRotation", {"cw", "ccw"}, d.view.portraitRotation);
  oneOfView(s.view.colorMode, "view.colorMode", {"texture", "scan"}, d.view.colorMode);
  {
    auto& pr = s.process;
    if (pr.noiseNeighbours < 3 || pr.noiseNeighbours > 200) { bad("process.noiseNeighbours"); pr.noiseNeighbours = d.process.noiseNeighbours; }
    if (!(pr.noiseStdRatio > 0 && pr.noiseStdRatio <= 20)) { bad("process.noiseStdRatio"); pr.noiseStdRatio = d.process.noiseStdRatio; }
    if (!(pr.gapsMm >= 0 && pr.gapsMm <= 1000)) { bad("process.gapsMm"); pr.gapsMm = d.process.gapsMm; }
    // Preset strings are validated where they are parsed (app/process_task.cpp), which falls back to the default.
    oneOfView(pr.denoiseMethod, "process.denoiseMethod", {"generic", "advanced"}, d.process.denoiseMethod);
    oneOfView(pr.denoiseLevel, "process.denoiseLevel", {"low", "moderate", "high"}, d.process.denoiseLevel);
  }
  if (!(s.view.pointScale >= 0.3 && s.view.pointScale <= 4.0)) { bad("view.pointScale"); s.view.pointScale = d.view.pointScale; }
  if (!(s.view.pointBrightness >= 0.2 && s.view.pointBrightness <= 1.0)) { bad("view.pointBrightness"); s.view.pointBrightness = d.view.pointBrightness; }
  if (!(s.view.followDistanceMm >= 50 && s.view.followDistanceMm <= 5000)) {
    bad("view.followDistanceMm");
    s.view.followDistanceMm = d.view.followDistanceMm;
  }
  auto& sc = s.scan;
  auto oneOf = [&](std::string& v, const char* name, std::initializer_list<const char*> ok, const std::string& def) {
    for (const char* o : ok)
      if (v == o) return;
    bad(name);
    v = def;
  };
  oneOf(sc.exposureMode, "scan.exposureMode", {"factory", "custom"}, d.scan.exposureMode);
  oneOf(sc.scanMode, "scan.scanMode", {"table", "hand"}, d.scan.scanMode);
  oneOf(sc.quality, "scan.quality", {"normal", "fine"}, d.scan.quality);
  oneOf(sc.slamMode, "scan.slamMode", {"texture", "geometry"}, d.scan.slamMode);
  if (sc.brightness < 1 || sc.brightness > 9) { bad("scan.brightness"); sc.brightness = d.scan.brightness; }
  if (sc.sensitivity < 1 || sc.sensitivity > 10) { bad("scan.sensitivity"); sc.sensitivity = d.scan.sensitivity; }
  oneOf(sc.renderGpu, "scan.renderGpu", {"auto", "integrated", "discrete"}, d.scan.renderGpu);
  oneOf(sc.computeDevice, "scan.computeDevice", {"cpu", "cuda"}, d.scan.computeDevice);
  if (sc.finishedVoxelMm < 0 || sc.finishedVoxelMm > 20) { bad("scan.finishedVoxelMm"); sc.finishedVoxelMm = d.scan.finishedVoxelMm; }
  if (sc.exportLevelOffset < -3 || sc.exportLevelOffset > 3) { bad("scan.exportLevelOffset"); sc.exportLevelOffset = d.scan.exportLevelOffset; }
  if (sc.scanFrameCount <= 0) { bad("scan.scanFrameCount"); sc.scanFrameCount = d.scan.scanFrameCount; }
  if (sc.liveFrames <= 0) { bad("scan.liveFrames"); sc.liveFrames = d.scan.liveFrames; }
  if (sc.liveMaxPoints <= 0) { bad("scan.liveMaxPoints"); sc.liveMaxPoints = d.scan.liveMaxPoints; }
  if (sc.liveVoxelMm <= 0) { bad("scan.liveVoxelMm"); sc.liveVoxelMm = d.scan.liveVoxelMm; }
  if (sc.liveUpdateEveryFrames <= 0) {
    bad("scan.liveUpdateEveryFrames");
    sc.liveUpdateEveryFrames = d.scan.liveUpdateEveryFrames;
  }
  if (sc.exportMaxGapMm < 0 || !std::isfinite(sc.exportMaxGapMm)) { bad("scan.exportMaxGapMm"); sc.exportMaxGapMm = d.scan.exportMaxGapMm; }
  oneOf(sc.exportPreset, "scan.exportPreset", {"factory", "detailed", "custom"}, d.scan.exportPreset);
  if (sc.exportVoxelMm < 0 || !std::isfinite(sc.exportVoxelMm)) { bad("scan.exportVoxelMm"); sc.exportVoxelMm = d.scan.exportVoxelMm; }
  if (sc.exportTrimBelowMedian < 0 || !std::isfinite(sc.exportTrimBelowMedian)) { bad("scan.exportTrimBelowMedian"); sc.exportTrimBelowMedian = d.scan.exportTrimBelowMedian; }
  if (sc.exportIslandRatio < 0 || sc.exportIslandRatio > 1 || !std::isfinite(sc.exportIslandRatio)) { bad("scan.exportIslandRatio"); sc.exportIslandRatio = d.scan.exportIslandRatio; }
  if (sc.exportKeepComponents < 0) { bad("scan.exportKeepComponents"); sc.exportKeepComponents = d.scan.exportKeepComponents; }
  if (sc.exportFillHolesMm < 0 || !std::isfinite(sc.exportFillHolesMm)) { bad("scan.exportFillHolesMm"); sc.exportFillHolesMm = d.scan.exportFillHolesMm; }
  if (sc.exportResolutionMm <= 0) { bad("scan.exportResolutionMm"); sc.exportResolutionMm = d.scan.exportResolutionMm; }
  if (!sc.recordDir.empty() && sc.recordDir.front() != '/') { bad("scan.recordDir"); sc.recordDir = d.scan.recordDir; }
  if (sc.recentProjects.size() > 10) sc.recentProjects.resize(10);
  
}

json knownToJson(const Settings& s) {
  return json{
      {"general", {{"language", s.general.language}, {"logLevel", s.general.logLevel}, {"logDir", s.general.logDir}}},
      {"capture",
       {{"width", s.capture.width}, {"height", s.capture.height}, {"fps", s.capture.fps},
        {"exposureA", s.capture.exposureA}, {"gainA", s.capture.gainA},
        {"exposureB", s.capture.exposureB}, {"gainB", s.capture.gainB}}},
      {"decoder",
       {{"smooth", s.decoder.smooth}, {"distanceMinMm", s.decoder.distanceMinMm},
        {"distanceMaxMm", s.decoder.distanceMaxMm}}},
      {"fusion",
       {{"factoryAutoFusionLevel", s.fusion.factoryAutoFusionLevel},
        {"factoryManualFusionLevel", s.fusion.factoryManualFusionLevel},
        {"minFirstFramePoints", s.fusion.minFirstFramePoints},
        {"postScanOptimisation", s.fusion.postScanOptimisation},
        {"offlineRefinement", s.fusion.offlineRefinement},
        {"reanchorWhenLost", s.fusion.reanchorWhenLost},
        {"reanchorLostFrames", s.fusion.reanchorLostFrames},
        {"reanchorMinSift", s.fusion.reanchorMinSift},
        {"minFirstFrameSift", s.fusion.minFirstFrameSift},
        {"keyframeCheckIcp", s.fusion.keyframeCheckIcp},
        {"offlineFastNN", s.fusion.offlineFastNN},
        {"loopFastMatch", s.fusion.loopFastMatch},
        {"loopMaxAngleDeg", s.fusion.loopMaxAngleDeg},
        {"loopMaxDistMm", s.fusion.loopMaxDistMm},
        {"loopMaxPairs", s.fusion.loopMaxPairs},
        {"trackMotionPrior", s.fusion.trackMotionPrior},
        {"trackRetryFrames", s.fusion.trackRetryFrames},
        {"trackIcpSchedule", s.fusion.trackIcpSchedule},
        {"trackIcpFinalDistance", s.fusion.trackIcpFinalDistance},
        {"trackFinalIterations", s.fusion.trackFinalIterations},
        {"trackMaxPredictGap", s.fusion.trackMaxPredictGap},
        {"trackMaxPredictionErrorMm", s.fusion.trackMaxPredictionErrorMm},
        {"trackMaxLastStepMm", s.fusion.trackMaxLastStepMm},
        {"trackIcpRelocalisation", s.fusion.trackIcpRelocalisation},
        {"trackRansacRetries", s.fusion.trackRansacRetries},
        {"trackPerFrameSeed", s.fusion.trackPerFrameSeed}}},
      {"scan",
       {{"calibrationFile", s.scan.calibrationFile}, {"exposureMode", s.scan.exposureMode},
        {"scanMode", s.scan.scanMode}, {"scanFrameCount", s.scan.scanFrameCount},
        {"quality", s.scan.quality}, {"slamMode", s.scan.slamMode}, {"brightness", s.scan.brightness},
        {"sensitivity", s.scan.sensitivity}, {"colorScanning", s.scan.colorScanning},
        {"renderGpu", s.scan.renderGpu}, {"computeDevice", s.scan.computeDevice},
        {"liveVoxelMm", s.scan.liveVoxelMm}, {"finishedVoxelMm", s.scan.finishedVoxelMm}, {"liveUpdateEveryFrames", s.scan.liveUpdateEveryFrames},
        {"liveColor", s.scan.liveColor}, {"liveFrames", s.scan.liveFrames}, {"liveMaxPoints", s.scan.liveMaxPoints},
        {"exportDir", s.scan.exportDir}, {"exportWatertight", s.scan.exportWatertight}, {"exportFactoryLevel", s.scan.exportFactoryLevel}, {"exportLevelOffset", s.scan.exportLevelOffset},
        {"exportResolutionMm", s.scan.exportResolutionMm}, {"exportMaxGapMm", s.scan.exportMaxGapMm},
        {"exportPreset", s.scan.exportPreset}, {"exportVoxelMm", s.scan.exportVoxelMm}, {"exportTrimBelowMedian", s.scan.exportTrimBelowMedian},
        {"exportIslandRatio", s.scan.exportIslandRatio}, {"exportFillHolesMm", s.scan.exportFillHolesMm}, {"exportKeepComponents", s.scan.exportKeepComponents},
        {"recordRaw", s.scan.recordRaw}, {"recordDir", s.scan.recordDir},
        {"recentProjects", s.scan.recentProjects}}},
      {"turntable",
       {{"enabled", s.turntable.enabled}, {"tolUpMm", s.turntable.tolUpMm}, {"removeAboveMm", s.turntable.removeAboveMm}, {"tolDownMm", s.turntable.tolDownMm},
        {"radiusMm", s.turntable.radiusMm}, {"baseTolMm", s.turntable.baseTolMm}, {"initFrames", s.turntable.initFrames},
                        {"initGain", s.turntable.initGain}, {"initExposureLog2", s.turntable.initExposureLog2},
                        {"initPlane", s.turntable.initPlane}}},
      {"view",
       {{"orientation", s.view.orientation}, {"portraitRotation", s.view.portraitRotation},
        {"followCamera", s.view.followCamera}, {"followDistanceMm", s.view.followDistanceMm},
        {"colorMode", s.view.colorMode}, {"pointScale", s.view.pointScale}, {"pointBrightness", s.view.pointBrightness}}},
      {"process",
       {{"noise", s.process.noise}, {"fusion", s.process.fusion}, {"floating", s.process.floating}, {"gaps", s.process.gaps},
        {"simplify", s.process.simplify}, {"denoise", s.process.denoise}, {"noiseNeighbours", s.process.noiseNeighbours},
        {"noiseStdRatio", s.process.noiseStdRatio}, {"floatingPreset", s.process.floatingPreset}, {"gapsMm", s.process.gapsMm},
        {"simplifyPreset", s.process.simplifyPreset}, {"denoiseMethod", s.process.denoiseMethod}, {"denoiseLevel", s.process.denoiseLevel}}}};
}

std::string readAll(const std::string& path, bool& found) {
  std::ifstream f(path, std::ios::binary);
  found = static_cast<bool>(f);
  if (!found) return {};
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

}  // namespace

LoadResult load(const std::string& path) {
  LoadResult r;
  bool found = false;
  std::string text = readAll(path, found);
  r.fileFound = found;
  if (!found) {
    r.usedDefaults = true;
    log::info("settings", "no settings file at " + path + "; using defaults");
    return r;
  }
  json doc = json::parse(text, nullptr, /*allow_exceptions=*/false);
  if (doc.is_discarded() || !doc.is_object()) {
    r.usedDefaults = true;
    r.warnings.push_back("settings file " + path + " is not a valid JSON object; using defaults");
  } else {
    Settings& s = r.settings;
    Reader rd(doc, r.warnings);
    rd.get("general", "language", s.general.language);
    rd.get("general", "logLevel", s.general.logLevel);
    rd.get("general", "logDir", s.general.logDir);
    rd.get("capture", "width", s.capture.width);
    rd.get("capture", "height", s.capture.height);
    rd.get("capture", "fps", s.capture.fps);
    rd.get("capture", "exposureA", s.capture.exposureA);
    rd.get("capture", "gainA", s.capture.gainA);
    rd.get("capture", "exposureB", s.capture.exposureB);
    rd.get("capture", "gainB", s.capture.gainB);
    rd.get("decoder", "smooth", s.decoder.smooth);
    rd.get("decoder", "distanceMinMm", s.decoder.distanceMinMm);
    rd.get("decoder", "distanceMaxMm", s.decoder.distanceMaxMm);
    rd.get("fusion", "factoryAutoFusionLevel", s.fusion.factoryAutoFusionLevel);
    rd.get("fusion", "factoryManualFusionLevel", s.fusion.factoryManualFusionLevel);
    rd.get("fusion", "minFirstFramePoints", s.fusion.minFirstFramePoints);
    rd.get("fusion", "postScanOptimisation", s.fusion.postScanOptimisation);
    rd.get("fusion", "offlineRefinement", s.fusion.offlineRefinement);
    rd.get("fusion", "reanchorWhenLost", s.fusion.reanchorWhenLost);
    rd.get("fusion", "reanchorLostFrames", s.fusion.reanchorLostFrames);
    rd.get("fusion", "reanchorMinSift", s.fusion.reanchorMinSift);
    rd.get("fusion", "minFirstFrameSift", s.fusion.minFirstFrameSift);
    rd.get("fusion", "keyframeCheckIcp", s.fusion.keyframeCheckIcp);
    rd.get("fusion", "offlineFastNN", s.fusion.offlineFastNN);
    rd.get("fusion", "loopFastMatch", s.fusion.loopFastMatch);
    rd.get("fusion", "loopMaxAngleDeg", s.fusion.loopMaxAngleDeg);
    rd.get("fusion", "loopMaxDistMm", s.fusion.loopMaxDistMm);
    rd.get("fusion", "loopMaxPairs", s.fusion.loopMaxPairs);
    rd.get("fusion", "trackMotionPrior", s.fusion.trackMotionPrior);
    rd.get("fusion", "trackRetryFrames", s.fusion.trackRetryFrames);
    rd.get("fusion", "trackIcpSchedule", s.fusion.trackIcpSchedule);
    rd.get("fusion", "trackIcpFinalDistance", s.fusion.trackIcpFinalDistance);
    rd.get("fusion", "trackFinalIterations", s.fusion.trackFinalIterations);
    rd.get("fusion", "trackMaxPredictGap", s.fusion.trackMaxPredictGap);
    rd.get("fusion", "trackMaxPredictionErrorMm", s.fusion.trackMaxPredictionErrorMm);
    rd.get("fusion", "trackMaxLastStepMm", s.fusion.trackMaxLastStepMm);
    rd.get("fusion", "trackIcpRelocalisation", s.fusion.trackIcpRelocalisation);
    rd.get("fusion", "trackRansacRetries", s.fusion.trackRansacRetries);
    rd.get("fusion", "trackPerFrameSeed", s.fusion.trackPerFrameSeed);
    rd.get("scan", "calibrationFile", s.scan.calibrationFile);
    rd.get("scan", "exposureMode", s.scan.exposureMode);
    rd.get("scan", "scanMode", s.scan.scanMode);
    rd.get("scan", "scanFrameCount", s.scan.scanFrameCount);
    rd.get("scan", "quality", s.scan.quality);
    rd.get("scan", "slamMode", s.scan.slamMode);
    rd.get("scan", "brightness", s.scan.brightness);
    rd.get("scan", "sensitivity", s.scan.sensitivity);
    rd.get("scan", "colorScanning", s.scan.colorScanning);
    rd.get("scan", "renderGpu", s.scan.renderGpu);
    rd.get("scan", "computeDevice", s.scan.computeDevice);
    rd.get("scan", "liveVoxelMm", s.scan.liveVoxelMm);
    rd.get("scan", "finishedVoxelMm", s.scan.finishedVoxelMm);
    rd.get("scan", "liveUpdateEveryFrames", s.scan.liveUpdateEveryFrames);
    rd.get("scan", "liveColor", s.scan.liveColor);
    rd.get("scan", "liveFrames", s.scan.liveFrames);
    rd.get("scan", "liveMaxPoints", s.scan.liveMaxPoints);
    rd.get("scan", "exportDir", s.scan.exportDir);
    rd.get("scan", "exportWatertight", s.scan.exportWatertight);
    rd.get("scan", "exportFactoryLevel", s.scan.exportFactoryLevel);
    rd.get("scan", "exportLevelOffset", s.scan.exportLevelOffset);
    rd.get("scan", "exportResolutionMm", s.scan.exportResolutionMm);
    rd.get("scan", "exportMaxGapMm", s.scan.exportMaxGapMm);
    rd.get("scan", "exportPreset", s.scan.exportPreset);
    rd.get("scan", "exportVoxelMm", s.scan.exportVoxelMm);
    rd.get("scan", "exportTrimBelowMedian", s.scan.exportTrimBelowMedian);
    rd.get("scan", "exportIslandRatio", s.scan.exportIslandRatio);
    rd.get("scan", "exportFillHolesMm", s.scan.exportFillHolesMm);
    rd.get("scan", "exportKeepComponents", s.scan.exportKeepComponents);
    rd.get("scan", "recordRaw", s.scan.recordRaw);
    rd.get("scan", "recordDir", s.scan.recordDir);
    rd.get("scan", "recentProjects", s.scan.recentProjects);
    rd.get("turntable", "enabled", s.turntable.enabled);
    rd.get("turntable", "tolUpMm", s.turntable.tolUpMm);
    rd.get("turntable", "removeAboveMm", s.turntable.removeAboveMm);
    rd.get("turntable", "tolDownMm", s.turntable.tolDownMm);
    rd.get("turntable", "radiusMm", s.turntable.radiusMm);
    rd.get("turntable", "baseTolMm", s.turntable.baseTolMm);
    rd.get("turntable", "initFrames", s.turntable.initFrames);
    rd.get("turntable", "initGain", s.turntable.initGain);
    rd.get("turntable", "initExposureLog2", s.turntable.initExposureLog2);
    rd.get("turntable", "initPlane", s.turntable.initPlane);
    rd.get("view", "orientation", s.view.orientation);
    rd.get("view", "portraitRotation", s.view.portraitRotation);
    rd.get("view", "followCamera", s.view.followCamera);
    rd.get("view", "followDistanceMm", s.view.followDistanceMm);
    rd.get("view", "pointScale", s.view.pointScale);
    rd.get("view", "pointBrightness", s.view.pointBrightness);
    rd.get("view", "colorMode", s.view.colorMode);
    rd.get("process", "noise", s.process.noise);
    rd.get("process", "fusion", s.process.fusion);
    rd.get("process", "floating", s.process.floating);
    rd.get("process", "gaps", s.process.gaps);
    rd.get("process", "simplify", s.process.simplify);
    rd.get("process", "denoise", s.process.denoise);
    rd.get("process", "noiseNeighbours", s.process.noiseNeighbours);
    rd.get("process", "noiseStdRatio", s.process.noiseStdRatio);
    rd.get("process", "floatingPreset", s.process.floatingPreset);
    rd.get("process", "gapsMm", s.process.gapsMm);
    rd.get("process", "simplifyPreset", s.process.simplifyPreset);
    rd.get("process", "denoiseMethod", s.process.denoiseMethod);
    rd.get("process", "denoiseLevel", s.process.denoiseLevel);
    validate(s, r.warnings);
    s.extraJson = doc.dump();
  }
  for (auto& w : r.warnings) log::warn("settings", w);
  return r;
}

ExportPresetValues exportPresetValues(const std::string& name) {
  ExportPresetValues v;  // factory
  if (name == "detailed") {
    // Measured on the maci004 scan (docs/tasks/08-export.md): the Poisson level of the factory (0.5 mm cells for a hand
    // scan below 300 mm) with a dense input, no density trim, a 3 mm max-gap and a 3 % island filter. The fill threshold
    // stays below the size of real data gaps (the black eye of the test plush: 12.5-14 mm boundary).
    // 2026-12-06 (user decision: the default is the scanner's maximum, stated accuracy 0.07 mm, resolution 0.10 mm): no thinning
    // below 0.07 mm and Poisson cells of 0.07 mm (octree depth 10 for a 45 mm object; fox-mesh on a 29 k point frog cloud: 2 s, 280 MB).
    // 2026-12-06 (user: the processed frog surface is rough): Poisson cells of 0.07 mm reproduce the point noise (inter-scan RMS
    // 0.4-0.5 mm); the factory level (table scan, 47 mm frog: level 5 = 0.3 mm) gives a smooth surface with the shape kept
    // (docs/tasks/08-export.md). The points stay at 0.07 mm; only the mesh cell follows the factory level again.
    v.voxelMm = 0.07;
    v.factoryLevel = true;
    v.levelOffset = 1;  // one step finer than the factory level: measured on the frog (level 5 too smooth, 6 keeps the ripples, mild noise)
    v.trimBelowMedian = 0.0;
    v.maxGapMm = 3.0;
    v.islandRatio = 0.03;
    v.fillHolesMm = 6.0;
    v.resolutionMm = 0.3;  // manual cell size when the factory level is switched off
  }
  return v;
}

void applyExportPreset(ScanSettings& sc, const std::string& name) {
  const ExportPresetValues v = exportPresetValues(name);
  sc.exportVoxelMm = v.voxelMm;
  sc.exportTrimBelowMedian = v.trimBelowMedian;
  sc.exportMaxGapMm = v.maxGapMm;
  sc.exportIslandRatio = v.islandRatio;
  sc.exportFillHolesMm = v.fillHolesMm;
  sc.exportKeepComponents = v.keepComponents;
  sc.exportFactoryLevel = v.factoryLevel;
  sc.exportLevelOffset = v.levelOffset;
  sc.exportResolutionMm = v.resolutionMm;
  sc.exportPreset = name == "detailed" ? "detailed" : "factory";
}

std::string matchExportPreset(const ScanSettings& sc) {
  auto eq = [](double a, double b) { return std::fabs(a - b) <= 1e-9 * std::max(1.0, std::fabs(b)); };
  for (const char* name : {"factory", "detailed"}) {
    const ExportPresetValues v = exportPresetValues(name);
    if (eq(sc.exportVoxelMm, v.voxelMm) && eq(sc.exportTrimBelowMedian, v.trimBelowMedian) && eq(sc.exportMaxGapMm, v.maxGapMm) &&
        eq(sc.exportIslandRatio, v.islandRatio) && eq(sc.exportFillHolesMm, v.fillHolesMm) && sc.exportKeepComponents == v.keepComponents && sc.exportFactoryLevel == v.factoryLevel &&
        (v.factoryLevel ? sc.exportLevelOffset == v.levelOffset : eq(sc.exportResolutionMm, v.resolutionMm)))
      return name;
  }
  return "custom";
}

std::string toJson(const Settings& s) { return knownToJson(s).dump(2); }

bool save(const Settings& s, const std::string& path, std::string* error) {
  namespace fs = std::filesystem;
  auto fail = [&](const std::string& m) {
    log::error("settings", m);
    if (error) *error = m;
    return false;
  };
  try {
    json out = json::object();
    if (!s.extraJson.empty()) {
      json prev = json::parse(s.extraJson, nullptr, false);
      if (prev.is_object()) out = std::move(prev);
    }
    json known = knownToJson(s);
    for (auto it = known.begin(); it != known.end(); ++it) {
      if (out.contains(it.key()) && out[it.key()].is_object())
        out[it.key()].update(it.value());  // keeps unknown keys inside known sections
      else
        out[it.key()] = it.value();
    }
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    const std::string tmp = path + ".tmp";
    {
      std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
      if (!f) return fail("cannot write settings file " + tmp);
      f << out.dump(2) << "\n";
      f.flush();
      if (!f) return fail("write error for settings file " + tmp);
    }
    fs::rename(tmp, p);
  } catch (const std::exception& e) {
    return fail(std::string("cannot save settings: ") + e.what());
  }
  return true;
}

SecretsResult loadSecrets(const std::string& path) {
  SecretsResult r;
  bool found = false;
  std::string text = readAll(path, found);
  r.fileFound = found;
  if (!found) return r;
  json doc = json::parse(text, nullptr, false);
  if (doc.is_discarded() || !doc.is_object()) {
    // Message deliberately omits file contents.
    r.warnings.push_back("local config " + path + " is not a valid JSON object; secrets unavailable");
  } else if (doc.contains("vendor") && doc["vendor"].is_object() && doc["vendor"].contains("calibSignKey") &&
             doc["vendor"]["calibSignKey"].is_string()) {
    std::string v = doc["vendor"]["calibSignKey"].get<std::string>();
    if (!v.empty() && v.front() != '<') r.secrets.calibSignKey = std::move(v);
  }
  for (auto& w : r.warnings) log::warn("settings", w);
  return r;
}

}  // namespace jm::settings
