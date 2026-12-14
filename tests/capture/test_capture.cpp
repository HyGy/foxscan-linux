#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "capture/discovery.h"
#include "capture/exposure.h"
#include "capture/jpeg.h"
#include "capture/pairing.h"

using namespace fox::capture;

namespace {
FramePtr frameAt(int64_t ms) {
  auto f = std::make_shared<CamFrame>();
  f->host_ms = ms;
  return f;
}
}  // namespace

TEST(Exposure, FactoryMapping) {
  EXPECT_EQ(dshowLog2ToV4l2Units(kFactoryA.exposureLog2), 20);  // 2^-9 s = 19.5 x 100 us
  EXPECT_EQ(dshowLog2ToV4l2Units(kFactoryB.exposureLog2), 10);  // 2^-10 s = 9.77 x 100 us
  EXPECT_EQ(kFactoryA.gain, 20);
  EXPECT_EQ(kFactoryB.gain, 0);
  EXPECT_EQ(dshowLog2ToV4l2Units(-7), 78);  // camera default 78 = 2^-7 s
}

TEST(Exposure, BrightnessApproximationKeepsFactoryAtDefault) {
  const auto a4 = brightnessSettings(kFactoryA, 4);
  EXPECT_DOUBLE_EQ(a4.exposureLog2, kFactoryA.exposureLog2);
  EXPECT_EQ(a4.gain, kFactoryA.gain);
  EXPECT_EQ(dshowLog2ToV4l2Units(a4.exposureLog2), 20);
  EXPECT_LT(brightnessSettings(kFactoryB, 1).exposureLog2, kFactoryB.exposureLog2);
  EXPECT_GT(dshowLog2ToV4l2Units(brightnessSettings(kFactoryA, 9).exposureLog2), 20);
  EXPECT_DOUBLE_EQ(brightnessSettings(kFactoryA, 99).exposureLog2, brightnessSettings(kFactoryA, 9).exposureLog2);
  EXPECT_DOUBLE_EQ(brightnessSettings(kFactoryA, -3).exposureLog2, brightnessSettings(kFactoryA, 1).exposureLog2);
}

TEST(Exposure, Clamped) {
  EXPECT_EQ(dshowLog2ToV4l2Units(1.0), 5000);    // factory writes 1 (2 s) for other levels: clamps to max
  EXPECT_EQ(dshowLog2ToV4l2Units(-30.0), 1);
}

TEST(Pairing, PairsWithinWindow) {
  std::deque<FramePtr> a{frameAt(1000)}, b{frameAt(1060)};
  FramePair p;
  int d = 0;
  EXPECT_EQ(pairStep(a, b, 60, &p, &d), PairStep::Paired);
  EXPECT_EQ(d, 60);
  EXPECT_EQ(p.a->host_ms, 1000);
  EXPECT_EQ(p.b->host_ms, 1060);
  EXPECT_TRUE(a.empty() && b.empty());
}

TEST(Pairing, NegativeBoundaryPairs) {
  std::deque<FramePtr> a{frameAt(1000)}, b{frameAt(940)};
  FramePair p;
  EXPECT_EQ(pairStep(a, b, 60, &p), PairStep::Paired);
}

TEST(Pairing, BTooOldIsDropped) {
  std::deque<FramePtr> a{frameAt(1000)}, b{frameAt(939), frameAt(1010)};
  FramePair p;
  EXPECT_EQ(pairStep(a, b, 60, &p), PairStep::DroppedB);  // delta = -61
  EXPECT_EQ(a.size(), 1u);
  EXPECT_EQ(b.size(), 1u);
  EXPECT_EQ(pairStep(a, b, 60, &p), PairStep::Paired);
}

TEST(Pairing, ATooOldIsDropped) {
  std::deque<FramePtr> a{frameAt(1000), frameAt(1100)}, b{frameAt(1061)};  // delta = +61
  FramePair p;
  EXPECT_EQ(pairStep(a, b, 60, &p), PairStep::DroppedA);
  EXPECT_EQ(a.size(), 1u);
  EXPECT_EQ(pairStep(a, b, 60, &p), PairStep::Paired);
  EXPECT_EQ(p.a->host_ms, 1100);
}

TEST(Pairing, NeedMoreWhenEmpty) {
  std::deque<FramePtr> a{frameAt(1)}, b;
  FramePair p;
  EXPECT_EQ(pairStep(a, b, 60, &p), PairStep::NeedMore);
  EXPECT_EQ(a.size(), 1u);
}

TEST(Pairing, SteadyStreamWithOffsetAndStartDelay) {
  // A frames every 100 ms; B starts 50 ms later and runs 30 ms behind: every frame pairs.
  std::deque<FramePtr> a, b;
  for (int i = 0; i < 20; ++i) a.push_back(frameAt(1000 + 100 * i));
  for (int i = 0; i < 20; ++i) b.push_back(frameAt(1030 + 100 * i));
  FramePair p;
  int paired = 0;
  while (pairStep(a, b, 60, &p) == PairStep::Paired) ++paired;
  EXPECT_EQ(paired, 20);
}

TEST(Pairing, OneLostFrameResyncs) {
  // B misses its frame #2; A#2 is dropped when B#3 shows up, then pairing continues.
  std::deque<FramePtr> a, b;
  for (int i = 0; i < 5; ++i) a.push_back(frameAt(100 * i));
  for (int i : {0, 1, 3, 4}) b.push_back(frameAt(100 * i + 20));
  FramePair p;
  int paired = 0, droppedA = 0;
  for (;;) {
    const PairStep s = pairStep(a, b, 60, &p);
    if (s == PairStep::NeedMore) break;
    if (s == PairStep::Paired) ++paired;
    if (s == PairStep::DroppedA) ++droppedA;
  }
  EXPECT_EQ(paired, 4);
  EXPECT_EQ(droppedA, 1);
}

TEST(Jpeg, RoundTripFlipAndGray) {
  cv::Mat bgr(48, 64, CV_8UC3, cv::Scalar(10, 10, 10));
  cv::rectangle(bgr, {0, 0, 16, 8}, cv::Scalar(240, 240, 240), cv::FILLED);  // bright top-left corner
  std::vector<uchar> jpg;
  ASSERT_TRUE(cv::imencode(".jpg", bgr, jpg, {cv::IMWRITE_JPEG_QUALITY, 95}));

  cv::Mat gray, color;
  std::string err;
  ASSERT_TRUE(decodeJpeg(jpg.data(), jpg.size(), true, true, gray, &err)) << err;
  ASSERT_EQ(gray.type(), CV_8UC1);
  ASSERT_EQ(gray.size(), cv::Size(64, 48));
  EXPECT_GT(gray.at<uchar>(47, 63), 200);  // rotated 180: the corner moved to bottom-right
  EXPECT_LT(gray.at<uchar>(0, 0), 40);

  ASSERT_TRUE(decodeJpeg(jpg.data(), jpg.size(), false, false, color, &err)) << err;
  ASSERT_EQ(color.type(), CV_8UC3);
  EXPECT_GT(color.at<cv::Vec3b>(0, 0)[1], 200);  // not rotated
}

TEST(Jpeg, CorruptFrameFailsWithoutCrash) {
  cv::Mat out;
  std::string err;
  const uint8_t junk[] = {0xff, 0xd8, 0x00, 0x01, 0x02};
  EXPECT_FALSE(decodeJpeg(junk, sizeof(junk), true, true, out, &err));
  EXPECT_FALSE(err.empty());
  EXPECT_FALSE(decodeJpeg(nullptr, 0, true, true, out, &err));
}

TEST(Discovery, ParsesFakeSysfs) {
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "fox_capture_sysfs_test";
  fs::remove_all(root);
  auto write = [](const fs::path& p, const std::string& s) { std::ofstream(p) << s << "\n"; };
  auto makeCam = [&](const std::string& node, const std::string& pid, const std::string& serial, const char* idx) {
    const fs::path usb = root / "devices" / ("usb_" + pid);
    const fs::path iface = usb / "1-1:1.0";
    fs::create_directories(iface);
    write(usb / "idVendor", "0c45");
    write(usb / "idProduct", pid);
    write(usb / "serial", serial);
    fs::create_directories(root / "class" / node);
    write(root / "class" / node / "index", idx);
    fs::create_directory_symlink(iface, root / "class" / node / "device");
  };
  makeCam("video2", "636a", "JMM0000000", "0");
  makeCam("video3", "636a", "JMM0000000", "1");  // metadata node must be ignored
  makeCam("video4", "636b", "JMM0000000", "0");
  const auto cams = listFoxCameras((root / "class").string());
  ASSERT_EQ(cams.size(), 2u);
  UsbCamera a, b;
  ASSERT_TRUE(pickFoxPair(cams, &a, &b));
  EXPECT_EQ(a.devnode, "/dev/video2");
  EXPECT_TRUE(a.isA);
  EXPECT_EQ(b.devnode, "/dev/video4");
  EXPECT_EQ(a.serial, "JMM0000000");
  fs::remove_all(root);
}

#include "capture/fox_capture.h"
#include "capture/synth_b.h"

TEST(SynthB, MatchesFactoryFormula) {
  // A step edge on a flat background: away from the edge B == A + 1 (addWeighted offset), on the edge it is darker.
  cv::Mat a(60, 80, CV_8UC1, cv::Scalar(100));
  a(cv::Rect(40, 0, 40, 60)).setTo(160);
  const cv::Mat b = synthesizeBFromA(a);
  ASSERT_EQ(b.type(), CV_8UC3);
  ASSERT_EQ(b.size(), a.size());
  cv::Mat blur, edges, want, ch[3];
  cv::GaussianBlur(a, blur, cv::Size(5, 5), 0);
  cv::Canny(blur, edges, 0.0, 30.0, 3, false);
  cv::addWeighted(a, 1.0, edges, -0.3, 1.0, want, -1);
  cv::split(b, ch);
  for (int c = 0; c < 3; ++c) EXPECT_EQ(cv::norm(ch[c], want, cv::NORM_INF), 0.0);
  EXPECT_EQ(a.at<uchar>(30, 10) + 1, b.at<cv::Vec3b>(30, 10)[0]);  // flat area: +1
  EXPECT_LT(cv::countNonZero(edges), a.total());
  EXPECT_GT(cv::countNonZero(edges), 0);  // the step is an edge
}

TEST(SynthB, BadInputGivesEmpty) {
  EXPECT_TRUE(synthesizeBFromA(cv::Mat()).empty());
  EXPECT_TRUE(synthesizeBFromA(cv::Mat(10, 10, CV_8UC3)).empty());
}

TEST(SynthB, SyntheticPairKeepsAFrameSemantics) {
  auto a = std::make_shared<CamFrame>();
  a->image = cv::Mat(48, 64, CV_8UC1, cv::Scalar(90));
  a->host_ms = 1234;
  a->host_mono_us = 5678;
  a->v4l2_ts_us = 91011;
  a->sequence = 7;
  a->frame_index = 9;
  const FramePair p = makeSyntheticPair(a, 42);
  ASSERT_TRUE(p.a && p.b);
  EXPECT_EQ(p.id, 42);
  EXPECT_EQ(p.b->host_ms, 1234);
  EXPECT_EQ(p.b->host_mono_us, 5678);
  EXPECT_EQ(p.b->sequence, 7u);
  EXPECT_EQ(p.b->frame_index, 9u);
  EXPECT_EQ(p.b->image.type(), CV_8UC3);
  EXPECT_EQ(p.a->image.data, a->image.data);  // A is shared, not modified
  FramePtr empty = std::make_shared<CamFrame>();
  EXPECT_EQ(makeSyntheticPair(empty, 1).b, nullptr);
  EXPECT_EQ(makeSyntheticPair(nullptr, 1).b, nullptr);
}

TEST(FoxCaptureMode, ColourScanningIsFactoryDefaultAndAOnlyNeedsNoB) {
  EXPECT_TRUE(FoxCaptureOptions{}.colorScanning);
  // A-only start with an A node that does not exist fails cleanly (no B device is looked up or opened).
  FoxCaptureOptions o;
  o.colorScanning = false;
  o.devnodeA = "/nonexistent/video-A";
  o.devnodeB = "/nonexistent/video-B";
  FoxCapture cap(o);
  const Result r = cap.start();
  EXPECT_FALSE(r.ok);
  EXPECT_FALSE(cap.connected());
  EXPECT_EQ(cap.stats().framesB, 0u);
}
