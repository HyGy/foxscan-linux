#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "app/frame_source.h"
#include "app/raw_recorder.h"

namespace fs = std::filesystem;
using namespace fox::app;
using namespace std::chrono_literals;

namespace {
fs::path tmpDir(const std::string& name) {
  fs::path p = fs::path(JM_TEST_TMP_DIR) / name;
  std::error_code ec;
  fs::remove_all(p, ec);
  fs::create_directories(p);
  return p;
}

SourcePair synthPair(int i, int w = 64, int h = 48) {
  SourcePair p;
  p.a = cv::Mat(h, w, CV_8UC1);
  p.b = cv::Mat(h, w, CV_8UC3);
  cv::RNG rng(1000 + i);
  rng.fill(p.a, cv::RNG::UNIFORM, 0, 256);
  rng.fill(p.b, cv::RNG::UNIFORM, 0, 256);
  p.id = i;
  p.times.aHostMs = 1000 + i * 100;
  p.times.bHostMs = 1010 + i * 100;
  return p;
}

bool same(const cv::Mat& x, const cv::Mat& y) {
  return x.size() == y.size() && x.type() == y.type() && cv::norm(x, y, cv::NORM_INF) == 0;
}

int lines(const fs::path& f) {
  std::ifstream in(f);
  std::string l;
  int n = 0;
  while (std::getline(in, l)) ++n;
  return n;
}
}  // namespace

TEST(RawRecorder, RoundTripThroughReplaySource) {
  const fs::path root = tmpDir("rec_roundtrip");
  const int N = 12;
  RawRecorder rec(32, 1);
  std::string err;
  ASSERT_TRUE(rec.start(root.string(), &err)) << err;
  for (int i = 0; i < N; ++i) ASSERT_TRUE(rec.push(synthPair(i)));
  rec.wait();
  const RecorderStats st = rec.stats();
  EXPECT_EQ(st.written, uint64_t(N));
  EXPECT_EQ(st.dropped, 0u);
  EXPECT_EQ(st.errors, 0u);
  EXPECT_EQ(fs::path(st.dir).parent_path(), root);
  EXPECT_EQ(fs::path(st.dir).filename().string().rfind("rec_", 0), 0u);
  EXPECT_EQ(lines(fs::path(st.dir) / "timestamps.csv"), N + 1);

  auto src = makeReplaySource(st.dir, 1000.0, false);
  std::mutex mu;
  std::vector<SourcePair> got;
  std::atomic<bool> ended{false};
  const auto r = src->start([&](SourcePair&& p) { std::lock_guard<std::mutex> lk(mu); got.push_back(std::move(p)); },
                            [&](bool up, const std::string&) { if (!up) ended = true; });
  ASSERT_TRUE(r.ok) << r.error;
  for (int i = 0; i < 500 && !ended; ++i) std::this_thread::sleep_for(10ms);
  src->stop();
  ASSERT_EQ(got.size(), size_t(N));
  for (int i = 0; i < N; ++i) {
    const SourcePair ref = synthPair(i);
    EXPECT_TRUE(same(got[i].a, ref.a)) << i;
    EXPECT_TRUE(same(got[i].b, ref.b)) << i;
  }
}

TEST(RawRecorder, TwoRecordingsGetDifferentFolders) {
  const fs::path root = tmpDir("rec_twice");
  RawRecorder a, b;
  std::string err;
  ASSERT_TRUE(a.start(root.string(), &err)) << err;
  ASSERT_TRUE(b.start(root.string(), &err)) << err;
  EXPECT_NE(a.stats().dir, b.stats().dir);
}

TEST(RawRecorder, FullQueueDropsAndCounts) {
  const fs::path root = tmpDir("rec_drop");
  RawRecorder rec(2, 6);  // slow compression, tiny queue
  std::string err;
  ASSERT_TRUE(rec.start(root.string(), &err)) << err;
  const int N = 40;
  int accepted = 0;
  for (int i = 0; i < N; ++i) accepted += rec.push(synthPair(i, 1280, 720)) ? 1 : 0;
  EXPECT_LT(accepted, N);
  rec.wait();
  const RecorderStats st = rec.stats();
  EXPECT_EQ(st.dropped, uint64_t(N - accepted));
  EXPECT_EQ(st.written, uint64_t(accepted));
  // No gaps on disk: the replay would stop at the first missing index.
  for (int i = 0; i < accepted; ++i) {
    char n[32];
    std::snprintf(n, sizeof n, "A_%04d.png", i);
    EXPECT_TRUE(fs::exists(fs::path(st.dir) / n)) << n;
  }
  char n[32];
  std::snprintf(n, sizeof n, "A_%04d.png", accepted);
  EXPECT_FALSE(fs::exists(fs::path(st.dir) / n));
  EXPECT_FALSE(rec.push(synthPair(0)));  // closed: refused, no crash
}

TEST(RawRecorder, UnwritableRootIsReportedNotThrown) {
  const fs::path root = tmpDir("rec_bad");
  std::ofstream(root / "file") << "x";
  RawRecorder rec;
  std::string err;
  EXPECT_FALSE(rec.start((root / "file" / "sub").string(), &err));
  EXPECT_FALSE(err.empty());
  EXPECT_FALSE(rec.push(synthPair(0)));
}

TEST(RawRecorder, WriteErrorsAreCountedAndReported) {
  const fs::path root = tmpDir("rec_vanish");
  RawRecorder rec(8, 1);
  std::mutex mu;
  std::vector<std::string> errors;
  std::string err;
  ASSERT_TRUE(rec.start(root.string(), &err, [&](const std::string& e) { std::lock_guard<std::mutex> lk(mu); errors.push_back(e); }));
  const std::string dir = rec.stats().dir;
  std::error_code ec;
  fs::remove_all(dir, ec);  // the disk "disappears" under the writer
  for (int i = 0; i < 3; ++i) rec.push(synthPair(i));
  rec.wait();
  const RecorderStats st = rec.stats();
  EXPECT_EQ(st.written, 0u);
  EXPECT_EQ(st.errors, 3u);
  std::lock_guard<std::mutex> lk(mu);
  EXPECT_GE(errors.size(), 1u);  // rate limited: at least the first one
}

TEST(RawRecorder, DefaultDirIsOutsideTheRepository) {
  EXPECT_EQ(effectiveRecordDir("/x/y"), "/x/y");
  EXPECT_EQ(effectiveRecordDir(""), defaultRecordDir());
  const std::string d = defaultRecordDir();  // the legacy folder is kept when only that one exists
  EXPECT_TRUE(d.find("foxscan-linux/recordings") != std::string::npos || d.find("jmstudio-linux/recordings") != std::string::npos);
}

// 10 pairs/s of 1280x720 (white noise = worst case for PNG) must be written without drops; push() must stay cheap.
TEST(RawRecorder, SustainsTenPairsPerSecondFullSize) {
  const fs::path root = tmpDir("rec_rate");
  RawRecorder rec(16, 1);
  std::string err;
  ASSERT_TRUE(rec.start(root.string(), &err)) << err;
  const int N = 20;
  std::vector<SourcePair> pairs;
  for (int i = 0; i < N; ++i) pairs.push_back(synthPair(i, 1280, 720));
  double maxPushMs = 0;
  auto next = std::chrono::steady_clock::now();
  const auto t0 = next;
  for (int i = 0; i < N; ++i) {
    const auto p0 = std::chrono::steady_clock::now();
    EXPECT_TRUE(rec.push(pairs[i]));
    maxPushMs = std::max(maxPushMs, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count());
    next += 100ms;
    std::this_thread::sleep_until(next);
  }
  rec.wait();
  const double totalS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const RecorderStats st = rec.stats();
  std::printf("[ rate ] %d noise pairs 1280x720: written %llu, dropped %llu, max push %.3f ms, total %.2f s (%.0f ms/pair incl. waiting)\n",
              N, (unsigned long long)st.written, (unsigned long long)st.dropped, maxPushMs, totalS, totalS * 1000 / N);
  EXPECT_EQ(st.written, uint64_t(N));
  EXPECT_EQ(st.dropped, 0u);
  EXPECT_LT(maxPushMs, 5.0);
}
