// Color Scanning off (camera A only, B synthesised from A): settings, recording marker, replay source, engine in Geometry mode.
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <thread>

#include <opencv2/imgcodecs.hpp>

#include "app/engine.h"
#include "app/frame_source.h"
#include "app/raw_recorder.h"
#include "capture/synth_b.h"

namespace fs = std::filesystem;
using namespace fox::app;
using namespace std::chrono_literals;

namespace {
const std::string kFixtures = JM_FIXTURES_DIR;
const std::string kCalib = kFixtures + "/private/calib_JMM0000000.txt";
const std::string kSeq = kFixtures + "/private/seq_static_frog";

fs::path tmpDir(const std::string& name) {
  fs::path p = fs::path(JM_TEST_TMP_DIR) / name;
  std::error_code ec;
  fs::remove_all(p, ec);
  fs::create_directories(p);
  return p;
}

template <class F>
bool waitFor(F f, std::chrono::milliseconds timeout) {
  const auto end = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < end) {
    if (f()) return true;
    std::this_thread::sleep_for(10ms);
  }
  return f();
}

struct Result {
  int fused = 0, lost = 0, decoded = 0;
  bool colorScanning = true;
  size_t greyColours = 0, colours = 0;
};

// Replays the frog recording in SLAM mode Geometry (FPFH-only) with or without the A-only synthetic B.
Result scanFrog(bool aOnly) {
  Result r;
  ScanEngine e;
  EngineConfig cfg;
  cfg.calibrationFile = kCalib;
  cfg.minFirstFramePoints = 200;  // the frog fixture is below the factory minimum of 501
  cfg.slamGeometry = true;
  cfg.queueCapacity = 64;         // no drops: both runs see the same frames
  std::string err;
  if (!e.init(cfg, &err)) ADD_FAILURE() << err;
  e.setPhase(EnginePhase::Scanning);
  if (!e.start(makeReplaySource(kSeq, 100, false, aOnly)).ok) ADD_FAILURE() << "start";
  EXPECT_TRUE(waitFor([&] { return !e.status().sourceUp && e.status().received >= 40; }, 30000ms));
  EXPECT_TRUE(waitFor([&] { const auto s = e.status(); return s.decoded + s.decodeFailed + s.queueDrops >= s.received; }, 30000ms));
  r.colorScanning = e.colorScanning();
  e.setPhase(EnginePhase::Paused);
  const EngineStatus st = e.status();
  r.fused = st.fusedFrames;
  r.lost = st.lostFrames;
  r.decoded = int(st.decoded);
  for (const auto& sc : e.snapshotScans())
    for (const auto& f : sc.frames)
      for (const auto& c : f.colors) {
        ++r.colours;
        r.greyColours += c == cv::Vec3b(200, 200, 200);
      }
  e.stop();
  return r;
}
}  // namespace

TEST(ColorScanning, EffectiveValueFollowsSlamMode) {
  jm::settings::Settings s;
  EXPECT_TRUE(s.scan.colorScanning);  // factory default
  EXPECT_TRUE(effectiveColorScanning(s));
  s.scan.colorScanning = false;
  s.scan.slamMode = "texture";
  EXPECT_TRUE(effectiveColorScanning(s));  // texture mode forces it on
  s.scan.slamMode = "geometry";
  EXPECT_FALSE(effectiveColorScanning(s));
}

TEST(ColorScanning, RecorderWritesMarkerAndReplayReadsIt) {
  const fs::path root = tmpDir("cs_marker");
  for (bool cs : {true, false}) {
    RawRecorder rec(8, 1);
    std::string err;
    ASSERT_TRUE(rec.start(root.string(), &err, {}, cs)) << err;
    SourcePair p;
    p.a = cv::Mat(48, 64, CV_8UC1, cv::Scalar(100));
    p.b = fox::capture::synthesizeBFromA(p.a);
    ASSERT_TRUE(rec.push(p));
    rec.wait();
    const std::string dir = rec.stats().dir;
    EXPECT_EQ(fox::capture::readRecordingColorScanning(dir), cs);
    EXPECT_EQ(makeReplaySource(dir)->colorScanning(), cs);
  }
  // Old recordings (no meta.json) and unreadable markers are colour recordings.
  const fs::path old = tmpDir("cs_old");
  EXPECT_TRUE(fox::capture::readRecordingColorScanning(old.string()));
  std::ofstream(old / "meta.json") << "not json";
  EXPECT_TRUE(fox::capture::readRecordingColorScanning(old.string()));
  EXPECT_FALSE(makeReplaySource(old.string(), 10, false, true)->colorScanning());  // forced off
}

TEST(ColorScanning, GeometryFusesWithSyntheticB) {
  if (!fs::exists(kCalib) || !fs::exists(kSeq)) GTEST_SKIP() << "private fixtures missing";
  const Result real = scanFrog(false);
  const Result synth = scanFrog(true);
  std::printf("[ColorScanning] real B: fused %d lost %d decoded %d | A-only: fused %d lost %d decoded %d\n", real.fused,
              real.lost, real.decoded, synth.fused, synth.lost, synth.decoded);
  EXPECT_TRUE(real.colorScanning);
  EXPECT_FALSE(synth.colorScanning);
  EXPECT_GT(real.fused, 20);
  EXPECT_GT(synth.fused, 0);  // the first frame is not blocked by any gate
  EXPECT_GE(synth.fused, real.fused * 8 / 10);
  EXPECT_LE(synth.lost, real.lost + 5);
  // A-only: no colours are stored (neutral grey); colour scanning keeps the camera-B colours.
  ASSERT_GT(synth.colours, 0u);
  EXPECT_EQ(synth.greyColours, synth.colours);
  EXPECT_LT(real.greyColours, real.colours);
}
