// Easy Scan panel options: Scan Quality -> factory mesh level, SLAM Mode Geometry -> FusionParams, Sensitivity -> decoder.
#include <gtest/gtest.h>

#include <filesystem>

#include <opencv2/imgcodecs.hpp>

#include "app/export_task.h"
#include "app/frame_source.h"
#include "export/factory_level.h"
#include "calib/calib.h"
#include "depth/oneshot.h"
#include "fusion/fusion.h"
#include "synthetic.h"

namespace fs = std::filesystem;
using namespace fox::app;
using namespace fox::exp;

TEST(ScanQuality, FactoryMeshLevelTable) {
  // Hand scan, Normal (default) and Fine (re/notes/fusion.md section 7.2).
  EXPECT_EQ(factoryMeshLevel(200, true, false), 3);
  EXPECT_EQ(factoryMeshLevel(299.9, true, false), 3);
  EXPECT_EQ(factoryMeshLevel(300.0, true, false), 2);
  EXPECT_EQ(factoryMeshLevel(999.9, true, false), 2);
  EXPECT_EQ(factoryMeshLevel(1200, true, false), 1);
  EXPECT_EQ(factoryMeshLevel(200, true, true), 5);
  EXPECT_EQ(factoryMeshLevel(500, true, true), 4);
  EXPECT_EQ(factoryMeshLevel(1200, true, true), 3);
  // Table scan ignores the quality.
  for (bool fine : {false, true}) {
    EXPECT_EQ(factoryMeshLevel(50, false, fine), 5);
    EXPECT_EQ(factoryMeshLevel(200, false, fine), 4);
    EXPECT_EQ(factoryMeshLevel(400, false, fine), 2);
  }
}

TEST(ScanQuality, LevelParametersAndClamp) {
  EXPECT_DOUBLE_EQ(factoryMeshLevelParams(3).resolutionMm, 0.5);
  EXPECT_DOUBLE_EQ(factoryMeshLevelParams(5).resolutionMm, 0.3);
  EXPECT_DOUBLE_EQ(factoryMeshLevelParams(5).samplesPerNode, 0.2);
  EXPECT_EQ(factoryMeshLevelParams(0).level, 1);
  EXPECT_EQ(factoryMeshLevelParams(99).level, 7);
  // Fine gives a finer mesh than Normal for the same object.
  EXPECT_LT(factoryMeshLevelParams(factoryMeshLevel(200, true, true)).resolutionMm,
            factoryMeshLevelParams(factoryMeshLevel(200, true, false)).resolutionMm);
}

TEST(ScanQuality, BoundingBox) {
  EXPECT_DOUBLE_EQ(boundingBoxMaxLength({}), 0.0);
  EXPECT_DOUBLE_EQ(boundingBoxMaxLength({{0, 0, 0}, {10, 40, 5}, {-2, 3, 30}}), 40.0);
}

TEST(ScanOptions, GeometryModeIsFpfhOnlyPointToPlane) {
  const auto f = fox::fusion::FusionParams::factory();
  EXPECT_EQ(f.matchMode, fox::fusion::MatchMode::SiftThenFpfh);
  EXPECT_EQ(f.icpType, fox::fusion::IcpType::PointToPlanePhotometric);
  const auto g = fox::fusion::FusionParams::factoryGeometry();
  EXPECT_EQ(g.matchMode, fox::fusion::MatchMode::Fpfh);
  EXPECT_EQ(g.icpType, fox::fusion::IcpType::PointToPlane);
  // Everything else is the factory table.
  EXPECT_EQ(g.keyframeInterval, f.keyframeInterval);
  EXPECT_EQ(g.icpIterations, f.icpIterations);
  EXPECT_DOUBLE_EQ(g.ransacDistance, f.ransacDistance);
  EXPECT_EQ(g.minFirstFramePoints, f.minFirstFramePoints);
}

TEST(ScanOptions, GeometryTrackerAnchorsAndTracksSyntheticMotion) {
  using namespace fox::fusion;
  using namespace fox::fusion::test;
  const Scene scene;
  Fusion fu(FusionParams::factoryGeometry(), camLo(), camHi());
  std::vector<Mat4> gt;
  int tracked = 0;
  for (int i = 0; i < 6; ++i) {
    gt.push_back(makePose(0.3 * i, -0.2 * i, 0.4 * i, 1.0 * i, 0.5 * i, -0.2 * i));
    const TrackResult r = fu.track(fu.preprocess(scene.frame(gt.back())));
    if (r.status != FrameStatus::Lost) ++tracked;
  }
  EXPECT_EQ(fu.frames().empty(), false);
  EXPECT_GE(tracked, 5);  // the geometry mode must follow a small motion on a textured height field
  for (size_t i = 0; i < fu.frames().size(); ++i) EXPECT_LT(transError(fu.frames()[i]->pose, gt[i]), 1.5);
}

TEST(ScanOptions, ExportRequestDefaultsKeepTheManualResolution) {
  ExportRequest r;
  EXPECT_FALSE(r.factoryLevel);
  EXPECT_DOUBLE_EQ(r.resolutionMm, 1.7);
  EXPECT_DOUBLE_EQ(r.maxGapMm, 0.0);  // factory behaviour: the maximum-gap filter is off
}

TEST(ScanOptions, ExportRequestDefaultsAreFactoryAndPresetsReachTheRequest) {
  ExportRequest r;
  EXPECT_DOUBLE_EQ(r.voxelMm, 1.0);
  EXPECT_DOUBLE_EQ(r.trimBelowMedian, 0.5);
  EXPECT_DOUBLE_EQ(r.islandAreaRatio, 5e-5);
  EXPECT_DOUBLE_EQ(r.fillHolesMm, 0.0);
  jm::settings::Settings s;
  fox::app::applyExportSettings(r, s.scan);  // default settings = detailed preset (user decision)
  EXPECT_TRUE(r.factoryLevel);  // the mesh cell follows the factory level; the points stay at 0.07 mm
  EXPECT_DOUBLE_EQ(r.resolutionMm, 0.3);
  EXPECT_EQ(r.levelOffset, 1);
  EXPECT_DOUBLE_EQ(r.voxelMm, 0.07);
  EXPECT_DOUBLE_EQ(r.maxGapMm, 3.0);
  jm::settings::applyExportPreset(s.scan, "factory");  // the factory-equivalent preset stays selectable
  fox::app::applyExportSettings(r, s.scan);
  EXPECT_EQ(r.levelOffset, 0);  // the factory preset uses the factory level itself
  EXPECT_DOUBLE_EQ(r.voxelMm, 1.0);
  EXPECT_DOUBLE_EQ(r.maxGapMm, 0.0);
  jm::settings::applyExportPreset(s.scan, "detailed");
  s.scan.quality = "fine";
  fox::app::applyExportSettings(r, s.scan);
  EXPECT_DOUBLE_EQ(r.voxelMm, 0.07);
  EXPECT_DOUBLE_EQ(r.trimBelowMedian, 0.0);
  EXPECT_DOUBLE_EQ(r.maxGapMm, 3.0);
  EXPECT_DOUBLE_EQ(r.islandAreaRatio, 0.03);
  EXPECT_DOUBLE_EQ(r.fillHolesMm, 6.0);
  EXPECT_TRUE(r.fine);
}

namespace {
// Number of decoded points of the first static frames for a given Sensitivity (needs the private fixtures).
size_t decodedPoints(int smooth, bool* ok) {
  *ok = false;
  const std::string dir = std::string(JM_FIXTURES_DIR) + "/private";
  const std::string calib = dir + "/calib_JMM0000000.txt";
  const std::string a = dir + "/seq_static_frog/A_0000.png";
  if (!fs::exists(calib) || !fs::exists(a)) return 0;
  const fox::ParseResult pr = fox::loadCalibrationFile(calib);
  if (!pr.ok) return 0;
  fox::OneShotParams p;
  p.smooth = smooth;
  auto dec = fox::OneShotDecoder::create(pr.calib, p);
  if (!dec) return 0;
  const cv::Mat img = cv::imread(a, cv::IMREAD_GRAYSCALE);
  fox::OneShotResult res;
  if (dec->decode(img, res) != 0) return 0;
  *ok = true;
  return res.points.size();
}
}  // namespace

TEST(ScanOptions, SensitivitySetterChangesTheDecoderAndKeepsTheDefault) {
  const std::string dir = std::string(JM_FIXTURES_DIR) + "/private";
  if (!fs::exists(dir + "/calib_JMM0000000.txt") || !fs::exists(dir + "/seq_static_frog/A_0000.png"))
    GTEST_SKIP() << "private calibration or sequence missing";
  const fox::ParseResult pr = fox::loadCalibrationFile(dir + "/calib_JMM0000000.txt");
  ASSERT_TRUE(pr.ok);
  auto dec = fox::OneShotDecoder::create(pr.calib);
  ASSERT_TRUE(dec);
  EXPECT_EQ(dec->smooth(), 5);  // factory default
  const cv::Mat img = cv::imread(dir + "/seq_static_frog/A_0000.png", cv::IMREAD_GRAYSCALE);
  fox::OneShotResult r5, r5b, r10;
  dec->decode(img, r5);
  dec->setSmooth(10);
  EXPECT_EQ(dec->smooth(), 10);
  dec->decode(img, r10);
  dec->setSmooth(5);
  dec->decode(img, r5b);
  EXPECT_EQ(r5.points.size(), r5b.points.size());  // back to the default = identical result
  bool ok1 = false;
  const size_t viaCreate = decodedPoints(10, &ok1);
  ASSERT_TRUE(ok1);
  EXPECT_EQ(r10.points.size(), viaCreate);  // setSmooth(10) == created with smooth 10
}
