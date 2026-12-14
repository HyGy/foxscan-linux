#include <gtest/gtest.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>
#include <unistd.h>

#include "settings/i18n.h"
#include "settings/log.h"
#include "settings/settings.h"

namespace fs = std::filesystem;
using namespace jm;

namespace {
struct TmpDir {
  fs::path p;
  TmpDir() {
    static std::atomic<int> n{0};
    p = fs::temp_directory_path() / ("jm_settings_test_" + std::to_string(::getpid()) + "_" + std::to_string(n++));
    fs::create_directories(p);
  }
  ~TmpDir() { std::error_code ec; fs::remove_all(p, ec); }
  std::string file(const std::string& n) const { return (p / n).string(); }
};
void put(const std::string& path, const std::string& text) { std::ofstream(path) << text; }
std::string slurp(const std::string& path) { std::ifstream f(path); std::ostringstream s; s << f.rdbuf(); return s.str(); }
}  // namespace

TEST(Settings, Defaults) {
  settings::Settings s;
  EXPECT_EQ(s.decoder.smooth, 5);
  EXPECT_DOUBLE_EQ(s.decoder.distanceMinMm, 250.0);
  EXPECT_DOUBLE_EQ(s.decoder.distanceMaxMm, 400.0);
  EXPECT_EQ(s.capture.exposureA, 20);
  EXPECT_EQ(s.general.language, "en");
  EXPECT_EQ(s.fusion.minFirstFramePoints, 501);
  EXPECT_TRUE(s.fusion.postScanOptimisation);
  EXPECT_TRUE(s.fusion.offlineRefinement);
  EXPECT_FALSE(s.fusion.reanchorWhenLost);
  EXPECT_EQ(s.fusion.reanchorLostFrames, 15);
  EXPECT_EQ(s.fusion.reanchorMinSift, 30);
  EXPECT_EQ(s.fusion.minFirstFrameSift, 0);
  EXPECT_TRUE(s.fusion.loopFastMatch);   // exact speedups on, option deviations off
  EXPECT_TRUE(s.fusion.offlineFastNN);
  EXPECT_FALSE(s.fusion.keyframeCheckIcp);
  EXPECT_EQ(s.fusion.loopMaxPairs, 0);
  EXPECT_EQ(s.fusion.loopMaxAngleDeg, 0.0);
  EXPECT_FALSE(s.fusion.trackMotionPrior);  // tracking robustness deviations off = factory
  EXPECT_EQ(s.fusion.trackRetryFrames, 0);
  EXPECT_TRUE(s.fusion.trackIcpSchedule.empty());
  EXPECT_EQ(s.fusion.trackIcpRelocalisation, 0);
  EXPECT_EQ(s.fusion.trackMaxLastStepMm, 0.0);
  EXPECT_EQ(s.fusion.trackRansacRetries, 0);
  EXPECT_FALSE(s.fusion.trackPerFrameSeed);
  TmpDir t;
  auto r = settings::load(t.file("missing.json"));
  EXPECT_FALSE(r.fileFound);
  EXPECT_TRUE(r.usedDefaults);
  EXPECT_TRUE(r.warnings.empty());
  EXPECT_EQ(r.settings.decoder.smooth, 5);
}

TEST(Settings, RoundTrip) {
  TmpDir t;
  settings::Settings s;
  s.general.language = "hu";
  s.general.logLevel = "debug";
  s.capture.exposureA = 33;
  s.decoder.smooth = 7;
  s.decoder.distanceMaxMm = 450.5;
  s.fusion.minFirstFramePoints = 200;
  s.fusion.offlineRefinement = false;
  s.fusion.reanchorWhenLost = true;
  s.fusion.reanchorLostFrames = 20;
  s.fusion.minFirstFrameSift = 12;
  s.fusion.loopFastMatch = false;
  s.fusion.loopMaxPairs = 20000;
  s.fusion.loopMaxAngleDeg = 60;
  s.fusion.keyframeCheckIcp = true;
  s.fusion.trackMotionPrior = true;
  s.fusion.trackRetryFrames = 3;
  s.fusion.trackIcpSchedule = {10.0, 6.0};
  s.fusion.trackMaxLastStepMm = 1.0;
  s.fusion.trackIcpRelocalisation = 10;
  std::string err;
  ASSERT_TRUE(settings::save(s, t.file("sub/settings.json"), &err)) << err;
  auto r = settings::load(t.file("sub/settings.json"));
  EXPECT_TRUE(r.fileFound);
  EXPECT_FALSE(r.usedDefaults);
  EXPECT_TRUE(r.warnings.empty());
  EXPECT_EQ(r.settings.general.language, "hu");
  EXPECT_EQ(r.settings.general.logLevel, "debug");
  EXPECT_EQ(r.settings.capture.exposureA, 33);
  EXPECT_EQ(r.settings.decoder.smooth, 7);
  EXPECT_DOUBLE_EQ(r.settings.decoder.distanceMaxMm, 450.5);
  EXPECT_EQ(r.settings.fusion.minFirstFramePoints, 200);
  EXPECT_TRUE(r.settings.fusion.reanchorWhenLost);
  EXPECT_EQ(r.settings.fusion.reanchorLostFrames, 20);
  EXPECT_EQ(r.settings.fusion.minFirstFrameSift, 12);
  EXPECT_FALSE(r.settings.fusion.offlineRefinement);
  EXPECT_FALSE(r.settings.fusion.loopFastMatch);
  EXPECT_TRUE(r.settings.fusion.offlineFastNN);
  EXPECT_EQ(r.settings.fusion.loopMaxPairs, 20000);
  EXPECT_EQ(r.settings.fusion.loopMaxAngleDeg, 60.0);
  EXPECT_TRUE(r.settings.fusion.keyframeCheckIcp);
  EXPECT_TRUE(r.settings.fusion.trackMotionPrior);
  EXPECT_EQ(r.settings.fusion.trackRetryFrames, 3);
  EXPECT_EQ(r.settings.fusion.trackIcpSchedule, (std::vector<double>{10.0, 6.0}));
  EXPECT_DOUBLE_EQ(r.settings.fusion.trackMaxLastStepMm, 1.0);
  EXPECT_EQ(r.settings.fusion.trackIcpRelocalisation, 10);
  EXPECT_FALSE(fs::exists(t.file("sub/settings.json.tmp")));
}

TEST(Settings, TurntableDefaultsRoundTripAndValidation) {
  TmpDir t;
  settings::Settings s;
  EXPECT_TRUE(s.turntable.enabled);  // Table Scan quick init is the default flow
  EXPECT_EQ(s.turntable.initFrames, 15);
  EXPECT_EQ(s.turntable.initGain, 60);
  EXPECT_DOUBLE_EQ(s.turntable.initExposureLog2, -7.0);
  EXPECT_EQ(s.turntable.initPlane, "factory");
  EXPECT_DOUBLE_EQ(s.turntable.tolUpMm, -5.0);  // factory Fox ini
  EXPECT_DOUBLE_EQ(s.turntable.tolDownMm, -200.0);
  EXPECT_DOUBLE_EQ(s.turntable.radiusMm, 100.0);
  EXPECT_DOUBLE_EQ(s.turntable.removeAboveMm, 5.0);
  s.turntable.enabled = false;
  s.turntable.initFrames = 20;
  s.turntable.initGain = 80;
  s.turntable.initExposureLog2 = -5.5;
  s.turntable.initPlane = "robust";
  s.turntable.radiusMm = 120;
  ASSERT_TRUE(settings::save(s, t.file("tt.json")));
  auto r = settings::load(t.file("tt.json"));
  EXPECT_TRUE(r.warnings.empty());
  EXPECT_FALSE(r.settings.turntable.enabled);
  EXPECT_EQ(r.settings.turntable.initFrames, 20);
  EXPECT_EQ(r.settings.turntable.initGain, 80);
  EXPECT_DOUBLE_EQ(r.settings.turntable.initExposureLog2, -5.5);
  EXPECT_EQ(r.settings.turntable.initPlane, "robust");
  EXPECT_DOUBLE_EQ(r.settings.turntable.radiusMm, 120);
  put(t.file("bad.json"), R"({"turntable":{"radiusMm":-5,"tolDownMm":4,"initFrames":0,"initGain":300,"initExposureLog2":3,"initPlane":"x"}})");
  auto b = settings::load(t.file("bad.json"));
  EXPECT_EQ(b.warnings.size(), 6u);
  EXPECT_EQ(b.settings.turntable.initFrames, 15);
  EXPECT_EQ(b.settings.turntable.initGain, 60);
  EXPECT_DOUBLE_EQ(b.settings.turntable.initExposureLog2, -7.0);
  EXPECT_EQ(b.settings.turntable.initPlane, "factory");
  EXPECT_DOUBLE_EQ(b.settings.turntable.radiusMm, 100.0);
  EXPECT_DOUBLE_EQ(b.settings.turntable.tolDownMm, -200.0);
}

TEST(Settings, PartialFileKeepsDefaultsAndUnknownKeysArePreserved) {
  TmpDir t;
  put(t.file("s.json"), R"({"decoder":{"smooth":9,"future":1},"other":{"x":[1,2]}})");
  auto r = settings::load(t.file("s.json"));
  EXPECT_TRUE(r.warnings.empty());
  EXPECT_EQ(r.settings.decoder.smooth, 9);
  EXPECT_DOUBLE_EQ(r.settings.decoder.distanceMinMm, 250.0);
  ASSERT_TRUE(settings::save(r.settings, t.file("s.json")));
  std::string out = slurp(t.file("s.json"));
  EXPECT_NE(out.find("\"future\""), std::string::npos);
  EXPECT_NE(out.find("\"other\""), std::string::npos);
  EXPECT_NE(out.find("\"smooth\": 9"), std::string::npos);
}

TEST(Settings, InvalidJsonFallsBackWithWarning) {
  TmpDir t;
  put(t.file("s.json"), "{ this is not json");
  std::vector<log::Record> seen;
  int id = log::addHook([&](const log::Record& rec) { seen.push_back(rec); });
  auto r = settings::load(t.file("s.json"));
  log::removeHook(id);
  EXPECT_TRUE(r.usedDefaults);
  ASSERT_EQ(r.warnings.size(), 1u);
  EXPECT_EQ(r.settings.decoder.smooth, 5);
  bool warned = false;
  for (auto& rec : seen) warned |= rec.level == log::Level::Warn && rec.component == "settings";
  EXPECT_TRUE(warned);
}

TEST(Settings, BadFieldFallsBackIndividually) {
  TmpDir t;
  put(t.file("s.json"), R"({"decoder":{"smooth":"x","distanceMinMm":500,"distanceMaxMm":300},"capture":{"fps":25}})");
  auto r = settings::load(t.file("s.json"));
  EXPECT_FALSE(r.usedDefaults);
  EXPECT_GE(r.warnings.size(), 2u);
  EXPECT_EQ(r.settings.decoder.smooth, 5);
  EXPECT_DOUBLE_EQ(r.settings.decoder.distanceMinMm, 250.0);
  EXPECT_EQ(r.settings.capture.fps, 25);
}

TEST(Settings, TrackOptionsValidation) {
  TmpDir t;
  std::ofstream(t.file("bad.json"))
      << R"({"fusion":{"trackRetryFrames":-1,"trackIcpSchedule":[10,-2],"trackMaxLastStepMm":-1,"trackIcpRelocalisation":99,)"
         R"("trackMotionPrior":true}})";
  auto b = settings::load(t.file("bad.json"));
  EXPECT_EQ(b.warnings.size(), 4u);
  EXPECT_EQ(b.settings.fusion.trackRetryFrames, 0);
  EXPECT_TRUE(b.settings.fusion.trackIcpSchedule.empty());
  EXPECT_EQ(b.settings.fusion.trackMaxLastStepMm, 0.0);
  EXPECT_EQ(b.settings.fusion.trackIcpRelocalisation, 0);
  EXPECT_TRUE(b.settings.fusion.trackMotionPrior);
}

TEST(Settings, ScanSectionRoundTripAndValidation) {
  TmpDir t;
  settings::Settings s;
  EXPECT_EQ(s.scan.exposureMode, "factory");
  EXPECT_EQ(s.scan.scanFrameCount, 1000);
  EXPECT_DOUBLE_EQ(s.scan.finishedVoxelMm, 0.0);  // finished scans show every stored point
  s.scan.scanMode = "hand";
  s.scan.renderGpu = "discrete";
  EXPECT_DOUBLE_EQ(s.scan.exportMaxGapMm, 3.0);  // detailed export is the default
  s.scan.exportMaxGapMm = 3.5;
  s.scan.exportWatertight = true;
  ASSERT_TRUE(settings::save(s, t.file("s.json")));
  auto r = settings::load(t.file("s.json"));
  EXPECT_TRUE(r.warnings.empty());
  EXPECT_EQ(r.settings.scan.scanMode, "hand");
  EXPECT_EQ(r.settings.scan.renderGpu, "discrete");
  EXPECT_TRUE(r.settings.scan.exportWatertight);
  EXPECT_DOUBLE_EQ(r.settings.scan.exportMaxGapMm, 3.5);
  {
    std::ofstream(t.file("bad.json")) << R"({"scan":{"scanMode":"x","scanFrameCount":-3,"renderGpu":"auto"}})";
    auto b = settings::load(t.file("bad.json"));
    EXPECT_EQ(b.warnings.size(), 2u);
    EXPECT_EQ(b.settings.scan.scanMode, "table");
    EXPECT_EQ(b.settings.scan.scanFrameCount, 1000);
  }
}

TEST(Settings, ScanPanelOptionsDefaultsRoundTripAndValidation) {
  TmpDir t;
  settings::Settings s;
  EXPECT_EQ(s.scan.quality, "normal");
  EXPECT_EQ(s.scan.slamMode, "texture");
  EXPECT_EQ(s.scan.brightness, 4);
  EXPECT_EQ(s.scan.sensitivity, 5);
  EXPECT_TRUE(s.scan.colorScanning);  // factory default
  s.scan.colorScanning = false;
  s.scan.quality = "fine";
  s.scan.slamMode = "geometry";
  s.scan.brightness = 7;
  s.scan.sensitivity = 9;
  s.scan.exportFactoryLevel = false;
  ASSERT_TRUE(settings::save(s, t.file("s.json")));
  auto r = settings::load(t.file("s.json"));
  EXPECT_TRUE(r.warnings.empty());
  EXPECT_EQ(r.settings.scan.quality, "fine");
  EXPECT_EQ(r.settings.scan.slamMode, "geometry");
  EXPECT_EQ(r.settings.scan.brightness, 7);
  EXPECT_EQ(r.settings.scan.sensitivity, 9);
  EXPECT_FALSE(r.settings.scan.colorScanning);
  EXPECT_FALSE(r.settings.scan.exportFactoryLevel);
  EXPECT_TRUE(settings::Settings{}.scan.exportFactoryLevel);  // the factory mesh level is the default again (rough 0.07 mm meshes, 2026-12-06)
  put(t.file("bad.json"), R"({"scan":{"quality":"ultra","slamMode":"x","brightness":10,"sensitivity":0}})");
  auto b = settings::load(t.file("bad.json"));
  EXPECT_EQ(b.warnings.size(), 4u);
  EXPECT_EQ(b.settings.scan.quality, "normal");
  EXPECT_EQ(b.settings.scan.slamMode, "texture");
  EXPECT_EQ(b.settings.scan.brightness, 4);
  EXPECT_EQ(b.settings.scan.sensitivity, 5);
}

TEST(Secrets, MergeFromLocalJson) {
  TmpDir t;
  put(t.file("local.json"), R"({"vendor":{"calibSignKey":"test-key-123"}})");
  auto r = settings::loadSecrets(t.file("local.json"));
  EXPECT_TRUE(r.fileFound);
  EXPECT_TRUE(r.secrets.hasCalibSignKey());
  EXPECT_EQ(r.secrets.calibSignKey, "test-key-123");
  // The secret never appears in saved settings.
  settings::Settings s;
  ASSERT_TRUE(settings::save(s, t.file("settings.json")));
  EXPECT_EQ(slurp(t.file("settings.json")).find("test-key-123"), std::string::npos);
}

TEST(Secrets, PlaceholderMissingAndInvalid) {
  TmpDir t;
  put(t.file("ph.json"), R"({"vendor":{"calibSignKey":"<vendor key>"}})");
  EXPECT_FALSE(settings::loadSecrets(t.file("ph.json")).secrets.hasCalibSignKey());
  EXPECT_FALSE(settings::loadSecrets(t.file("none.json")).fileFound);
  put(t.file("bad.json"), "{secret-key-xyz");
  auto r = settings::loadSecrets(t.file("bad.json"));
  EXPECT_FALSE(r.secrets.hasCalibSignKey());
  ASSERT_EQ(r.warnings.size(), 1u);
  EXPECT_EQ(r.warnings[0].find("secret-key-xyz"), std::string::npos);
}

TEST(I18n, FallbackToEnglishAndKey) {
  TmpDir t;
  put(t.file("en.json"), R"({"a":"Hello {0}","b":"only en","n":{"c":"nested"}})");
  put(t.file("hu.json"), R"({"a":"Szia {0}"})");
  i18n::Translator tr;
  EXPECT_TRUE(tr.load(t.p.string(), "hu").empty());
  EXPECT_EQ(tr.tr("a", {"Bob"}), "Szia Bob");
  EXPECT_EQ(tr.tr("b"), "only en");
  EXPECT_EQ(tr.tr("n.c"), "nested");
  EXPECT_EQ(tr.tr("zzz"), "zzz");
  EXPECT_TRUE(tr.has("b"));
  EXPECT_FALSE(tr.has("zzz"));
}

TEST(I18n, MissingLanguageFileStillUsable) {
  TmpDir t;
  put(t.file("en.json"), R"({"a":"A"})");
  i18n::Translator tr;
  EXPECT_EQ(tr.load(t.p.string(), "de").size(), 1u);
  EXPECT_EQ(tr.tr("a"), "A");
}

TEST(I18n, ShippedFilesHaveSameKeys) {
  i18n::Translator en, hu;
  EXPECT_TRUE(en.load(JM_I18N_DIR, "en").empty());
  EXPECT_TRUE(hu.load(JM_I18N_DIR, "hu").empty());
  for (const char* k : {"app.title", "status.ready", "action.cancel", "error.settings.invalid", "settings.language"}) {
    EXPECT_TRUE(en.has(k)) << k;
    EXPECT_NE(hu.tr(k), k) << k;
  }
  EXPECT_EQ(hu.tr("status.ready"), "Kész");
}

TEST(Log, WritesToFileLevelsAndHooks) {
  TmpDir t;
  std::string path = log::setFileSink(t.p.string());
  ASSERT_FALSE(path.empty());
  log::setLevel(log::Level::Info);
  std::atomic<int> hooked{0};
  int id = log::addHook([&](const log::Record&) { ++hooked; });
  log::debug("test", "hidden-debug");
  log::info("test", "visible-info");
  log::error("test", "visible-error");
  std::vector<std::thread> th;
  for (int i = 0; i < 4; ++i) th.emplace_back([i] { for (int j = 0; j < 50; ++j) log::info("thr", "t" + std::to_string(i)); });
  for (auto& x : th) x.join();
  log::removeHook(id);
  log::closeFileSink();
  std::string text = slurp(path);
  EXPECT_EQ(text.find("hidden-debug"), std::string::npos);
  EXPECT_NE(text.find("[INFO] test: visible-info"), std::string::npos);
  EXPECT_NE(text.find("[ERROR] test: visible-error"), std::string::npos);
  EXPECT_EQ(hooked.load(), 202);
  int lines = 0;
  for (char c : text) lines += c == '\n';
  EXPECT_EQ(lines, 202);
}

TEST(Log, ThrowingHookDoesNotBreakCaller) {
  int id = log::addHook([](const log::Record&) { throw std::runtime_error("ui"); });
  log::warn("test", "still works");
  log::removeHook(id);
  SUCCEED();
}

TEST(Log, ParseLevel) {
  log::Level l = log::Level::Info;
  EXPECT_TRUE(log::parseLevel("WARN", l));
  EXPECT_EQ(l, log::Level::Warn);
  EXPECT_FALSE(log::parseLevel("loud", l));
  EXPECT_EQ(l, log::Level::Warn);
}

TEST(Settings, RawRecordingFields) {
  settings::Settings d;
  EXPECT_FALSE(d.scan.recordRaw);
  EXPECT_TRUE(d.scan.recordDir.empty());
  TmpDir t;
  settings::Settings s;
  s.scan.recordRaw = true;
  s.scan.recordDir = "/data/recordings";
  std::string err;
  ASSERT_TRUE(settings::save(s, t.file("s.json"), &err)) << err;
  auto r = settings::load(t.file("s.json"));
  EXPECT_TRUE(r.settings.scan.recordRaw);
  EXPECT_EQ(r.settings.scan.recordDir, "/data/recordings");
  // A relative folder would land in the working directory (maybe the repository): rejected with a warning.
  put(t.file("rel.json"), R"({"scan": {"recordRaw": true, "recordDir": "fixtures/private"}})");
  auto b = settings::load(t.file("rel.json"));
  EXPECT_TRUE(b.settings.scan.recordRaw);
  EXPECT_TRUE(b.settings.scan.recordDir.empty());
  EXPECT_FALSE(b.warnings.empty());
}

TEST(Settings, ViewSectionDefaultsRoundTripAndValidation) {
  settings::Settings d;
  EXPECT_EQ(d.view.orientation, "auto");
  EXPECT_EQ(d.view.portraitRotation, "cw");
  EXPECT_TRUE(d.view.followCamera);
  EXPECT_DOUBLE_EQ(d.view.pointScale, 1.0);
  EXPECT_DOUBLE_EQ(d.view.pointBrightness, 0.85);
  TmpDir t;
  settings::Settings s;
  s.view.orientation = "portrait";
  s.view.portraitRotation = "ccw";
  s.view.followCamera = false;
  s.view.pointScale = 0.5;
  s.view.pointBrightness = 0.4;
  ASSERT_TRUE(settings::save(s, t.file("v.json")));
  auto r = settings::load(t.file("v.json"));
  EXPECT_TRUE(r.warnings.empty());
  EXPECT_EQ(r.settings.view.orientation, "portrait");
  EXPECT_EQ(r.settings.view.portraitRotation, "ccw");
  EXPECT_FALSE(r.settings.view.followCamera);
  EXPECT_DOUBLE_EQ(r.settings.view.pointScale, 0.5);
  EXPECT_DOUBLE_EQ(r.settings.view.pointBrightness, 0.4);
  put(t.file("bad.json"), R"({"view":{"orientation":"sideways","portraitRotation":"up","followDistanceMm":-3,"pointScale":9,"pointBrightness":0}})");
  auto b = settings::load(t.file("bad.json"));
  EXPECT_EQ(b.warnings.size(), 5u);
  EXPECT_DOUBLE_EQ(b.settings.view.pointScale, 1.0);
  EXPECT_DOUBLE_EQ(b.settings.view.pointBrightness, 0.85);
  EXPECT_EQ(b.settings.view.orientation, "auto");
  EXPECT_EQ(b.settings.view.portraitRotation, "cw");
  EXPECT_DOUBLE_EQ(b.settings.view.followDistanceMm, 450.0);
}

TEST(Settings, StudioColorModeAndRecentProjectsRoundTripAndValidation) {
  settings::Settings d;
  EXPECT_EQ(d.view.colorMode, "texture");
  EXPECT_TRUE(d.scan.recentProjects.empty());
  TmpDir t;
  settings::Settings s;
  s.view.colorMode = "scan";
  s.scan.recentProjects = {"/a/one.foxproj", "/b/two.foxproj"};
  ASSERT_TRUE(settings::save(s, t.file("c.json")));
  auto r = settings::load(t.file("c.json"));
  EXPECT_TRUE(r.warnings.empty());
  EXPECT_EQ(r.settings.view.colorMode, "scan");
  EXPECT_EQ(r.settings.scan.recentProjects, s.scan.recentProjects);
  put(t.file("bad.json"), R"({"view":{"colorMode":"rainbow"},"scan":{"recentProjects":"x"}})");
  auto b = settings::load(t.file("bad.json"));
  EXPECT_EQ(b.warnings.size(), 2u);
  EXPECT_EQ(b.settings.view.colorMode, "texture");
  EXPECT_TRUE(b.settings.scan.recentProjects.empty());
}

TEST(Settings, ExportPresetsValuesMatchingAndRoundTrip) {
  TmpDir t;
  settings::Settings s;
  EXPECT_EQ(s.scan.exportPreset, "detailed");  // the detailed export is the default (user decision)
  EXPECT_EQ(settings::matchExportPreset(s.scan), "detailed");
  EXPECT_DOUBLE_EQ(s.scan.exportVoxelMm, 0.07);  // the scanner's maximum (stated accuracy) is the default
  EXPECT_TRUE(s.scan.exportFactoryLevel);  // mesh cell from the factory level (0.07 mm cells reproduced the point noise)
  EXPECT_DOUBLE_EQ(s.scan.exportResolutionMm, 0.3);
  EXPECT_EQ(s.scan.exportLevelOffset, 1);  // one step finer than the factory level
  EXPECT_DOUBLE_EQ(s.scan.exportMaxGapMm, 3.0);
  EXPECT_DOUBLE_EQ(s.scan.exportFillHolesMm, 6.0);
  settings::applyExportPreset(s.scan, "factory");  // the factory-equivalent export stays selectable
  EXPECT_EQ(s.scan.exportPreset, "factory");
  EXPECT_EQ(settings::matchExportPreset(s.scan), "factory");
  EXPECT_DOUBLE_EQ(s.scan.exportVoxelMm, 1.0);
  EXPECT_DOUBLE_EQ(s.scan.exportFillHolesMm, 0.0);
  const settings::ExportPresetValues d = settings::exportPresetValues("detailed");
  EXPECT_DOUBLE_EQ(d.voxelMm, 0.07);
  EXPECT_DOUBLE_EQ(d.resolutionMm, 0.3);
  EXPECT_DOUBLE_EQ(d.trimBelowMedian, 0.0);
  EXPECT_DOUBLE_EQ(d.maxGapMm, 3.0);
  EXPECT_DOUBLE_EQ(d.islandRatio, 0.03);
  EXPECT_DOUBLE_EQ(d.fillHolesMm, 6.0);  // below the 12-14 mm boundary of the real data gap (black eye) of the test scan
  EXPECT_TRUE(d.factoryLevel);
  EXPECT_EQ(d.levelOffset, 1);
  EXPECT_EQ(settings::exportPresetValues("factory").levelOffset, 0);
  EXPECT_DOUBLE_EQ(settings::exportPresetValues("nonsense").voxelMm, 1.0);
  settings::applyExportPreset(s.scan, "detailed");
  EXPECT_EQ(s.scan.exportPreset, "detailed");
  EXPECT_EQ(settings::matchExportPreset(s.scan), "detailed");
  s.scan.exportResolutionMm = 0.2;  // the manual resolution does not count while the factory level is on
  EXPECT_EQ(settings::matchExportPreset(s.scan), "detailed");
  s.scan.exportFactoryLevel = false;  // ... and makes it "custom" when the level is off
  EXPECT_EQ(settings::matchExportPreset(s.scan), "custom");
  s.scan.exportResolutionMm = 0.3;
  s.scan.exportFactoryLevel = true;
  EXPECT_EQ(settings::matchExportPreset(s.scan), "detailed");
  s.scan.exportLevelOffset = 0;  // the level offset counts while the factory level is on
  EXPECT_EQ(settings::matchExportPreset(s.scan), "custom");
  s.scan.exportLevelOffset = 1;
  EXPECT_EQ(settings::matchExportPreset(s.scan), "detailed");
  s.scan.exportFillHolesMm = 9.0;  // an edited field turns the match into "custom"
  EXPECT_EQ(settings::matchExportPreset(s.scan), "custom");
  s.scan.exportKeepComponents = 2;
  EXPECT_EQ(settings::matchExportPreset(s.scan), "custom");
  s.scan.exportPreset = "custom";
  ASSERT_TRUE(settings::save(s, t.file("s.json")));
  auto r = settings::load(t.file("s.json"));
  EXPECT_TRUE(r.warnings.empty());
  EXPECT_EQ(r.settings.scan.exportPreset, "custom");
  EXPECT_DOUBLE_EQ(r.settings.scan.exportVoxelMm, 0.07);
  EXPECT_DOUBLE_EQ(r.settings.scan.exportTrimBelowMedian, 0.0);
  EXPECT_DOUBLE_EQ(r.settings.scan.exportIslandRatio, 0.03);
  EXPECT_DOUBLE_EQ(r.settings.scan.exportFillHolesMm, 9.0);
  EXPECT_EQ(r.settings.scan.exportKeepComponents, 2);
  put(t.file("bad.json"), R"({"scan":{"exportPreset":"x","exportVoxelMm":-1,"exportTrimBelowMedian":-2,"exportIslandRatio":3,"exportFillHolesMm":-5}})");
  auto b = settings::load(t.file("bad.json"));
  EXPECT_EQ(b.warnings.size(), 5u);
  EXPECT_EQ(b.settings.scan.exportPreset, "detailed");  // invalid values fall back to the (detailed) defaults
  EXPECT_DOUBLE_EQ(b.settings.scan.exportVoxelMm, 0.07);
  EXPECT_DOUBLE_EQ(b.settings.scan.exportIslandRatio, 0.03);
}
