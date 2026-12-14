#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "rscan/rscan.h"

namespace fs = std::filesystem;
using namespace fox::rscan;

namespace {

// Minimal protobuf-wire encoder for building synthetic files.
using Bytes = std::vector<uint8_t>;
void varint(Bytes& b, uint64_t v) {
  while (v >= 0x80) {
    b.push_back(static_cast<uint8_t>(v | 0x80));
    v >>= 7;
  }
  b.push_back(static_cast<uint8_t>(v));
}
void tag(Bytes& b, int f, int wt) { varint(b, (static_cast<uint64_t>(f) << 3) | wt); }
void f32(Bytes& b, int f, float v) {
  tag(b, f, 5);
  uint8_t x[4];
  std::memcpy(x, &v, 4);
  b.insert(b.end(), x, x + 4);
}
void u32(Bytes& b, int f, uint32_t v) {
  tag(b, f, 5);
  uint8_t x[4];
  std::memcpy(x, &v, 4);
  b.insert(b.end(), x, x + 4);
}
void msg(Bytes& b, int f, const Bytes& m) {
  tag(b, f, 2);
  varint(b, m.size());
  b.insert(b.end(), m.begin(), m.end());
}
void str(Bytes& b, int f, const std::string& s) { msg(b, f, Bytes(s.begin(), s.end())); }

Bytes pose(const double r[9], const double t[3]) {
  Bytes b;
  for (int i = 0; i < 9; ++i) f32(b, i + 1, static_cast<float>(r[i]));
  for (int i = 0; i < 3; ++i) f32(b, i + 10, static_cast<float>(t[i]));
  return b;
}

Bytes record(int n, uint32_t counter, bool image, double tx, size_t points) {
  const double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, t[3] = {tx, 0, 0};
  const double I[3] = {0, 0, 0};
  Bytes meta;
  str(meta, 1, "Frame_1_" + std::to_string(n));
  tag(meta, 2, 0);
  varint(meta, image ? 1 : 0);
  msg(meta, 4, pose(R, t));
  msg(meta, 5, pose(R, I));
  Bytes cloud, pts, nrm, col, cnt;
  for (size_t i = 0; i < points; ++i) {
    Bytes p, q, c;
    f32(p, 1, static_cast<float>(i) + static_cast<float>(tx));
    f32(p, 2, 2.f);
    f32(p, 3, 300.f);
    f32(q, 1, 0.f);
    f32(q, 2, 0.f);
    f32(q, 3, -1.f);
    for (int k = 1; k <= 3; ++k) {
      tag(c, k, 0);
      varint(c, 100 + k);
    }
    msg(pts, 1, p);
    msg(nrm, 1, q);
    msg(col, 1, c);
  }
  u32(cnt, 1, static_cast<uint32_t>(points));
  msg(cloud, 1, cnt);
  msg(cloud, 2, pts);
  msg(cloud, 3, nrm);
  msg(cloud, 6, col);
  Bytes rec;
  msg(rec, 1, meta);
  msg(rec, 2, cloud);
  if (image) {
    Bytes img;
    u32(img, 1, 3);
    u32(img, 2, 8);
    u32(img, 3, 4);
    Bytes px(8 * 4 * 3);
    for (size_t i = 0; i < px.size(); ++i) px[i] = static_cast<uint8_t>(i);
    msg(img, 4, px);
    msg(rec, 3, img);
  }
  u32(rec, 6, counter);
  return rec;
}

std::string writeSynthetic(const std::string& name, uint32_t items, bool truncate = false) {
  const fs::path dir = fs::path(JM_TEST_TMP_DIR);
  fs::create_directories(dir);
  Bytes hdr;
  str(hdr, 1, "rscan_1_8");
  tag(hdr, 2, 0);
  varint(hdr, 0);
  str(hdr, 4, "Handscan1");
  tag(hdr, 5, 0);
  varint(hdr, 1);
  u32(hdr, 6, items);
  Bytes props, kv;
  str(kv, 1, "HasSlamed");
  str(kv, 2, "1");
  msg(props, 1, kv);
  msg(hdr, 7, props);
  Bytes file(8, 0);
  file[0] = 8;
  const uint32_t hl = static_cast<uint32_t>(hdr.size());
  file.insert(file.end(), reinterpret_cast<const uint8_t*>(&hl), reinterpret_cast<const uint8_t*>(&hl) + 4);
  file.insert(file.end(), hdr.begin(), hdr.end());
  for (int i = 0; i < 3; ++i) {
    const Bytes r = record(i, 10 + i + (i == 2 ? 1 : 0), i == 1, i * 2.0, 5);
    const uint32_t l = static_cast<uint32_t>(r.size());
    file.insert(file.end(), reinterpret_cast<const uint8_t*>(&l), reinterpret_cast<const uint8_t*>(&l) + 4);
    file.insert(file.end(), r.begin(), r.end());
  }
  file.resize(file.size() + 100, 0);  // zero padding
  if (truncate) file.resize(file.size() - 130);
  const std::string path = (dir / name).string();
  std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
  return path;
}

}  // namespace

TEST(RScanSynthetic, ReadsHeaderFramesPosesAndImage) {
  RScan s;
  std::string err;
  ASSERT_TRUE(s.open(writeSynthetic("ok.rscan", 3), &err)) << err;
  EXPECT_EQ(s.header().version, "rscan_1_8");
  EXPECT_EQ(s.header().name, "Handscan1");
  EXPECT_EQ(s.header().items, 3u);
  ASSERT_EQ(s.header().properties.size(), 1u);
  EXPECT_EQ(s.header().properties[0].first, "HasSlamed");
  ASSERT_EQ(s.size(), 3u);
  Frame f;
  ASSERT_TRUE(s.readFrame(1, f, true, &err)) << err;
  EXPECT_EQ(f.name, "Frame_1_1");
  EXPECT_EQ(f.counter, 11u);
  EXPECT_TRUE(f.hasImage);
  EXPECT_EQ(f.imageFlag, 1u);
  EXPECT_NEAR(f.pose(0, 3), 2.0, 1e-6);
  ASSERT_EQ(f.points.size(), 5u);
  EXPECT_EQ(f.colors[0], (Eigen::Matrix<uint8_t, 3, 1>(101, 102, 103)));
  EXPECT_FLOAT_EQ(f.normals[0].z(), -1.f);
  ASSERT_FALSE(f.image.empty());
  EXPECT_EQ(f.image.cols, 8);
  EXPECT_EQ(f.image.rows, 4);
  EXPECT_EQ(f.image.at<cv::Vec3b>(0, 1)[0], 3);
  ASSERT_TRUE(s.readFrame(0, f, true, &err)) << err;
  EXPECT_FALSE(f.hasImage);
  const auto cam = pointsInCameraFrame(f);
  EXPECT_NEAR(cam[2].x(), 2.f, 1e-5);  // identity rotation, t = 0
}

TEST(RScanSynthetic, SummaryAndExports) {
  RScan s;
  std::string err;
  ASSERT_TRUE(s.open(writeSynthetic("sum.rscan", 3), &err)) << err;
  Summary sum;
  ASSERT_TRUE(summarize(s, sum, &err)) << err;
  EXPECT_EQ(sum.frames, 3u);
  EXPECT_EQ(sum.imageFrames, 1u);
  EXPECT_EQ(sum.counterGaps, 1u);  // counters 10, 11, 13
  ASSERT_EQ(sum.gapAfter.size(), 1u);
  EXPECT_EQ(sum.gapAfter[0], 1u);
  EXPECT_NEAR(sum.trajectoryLength, 4.0, 1e-6);
  const std::string ply = (fs::path(JM_TEST_TMP_DIR) / "m.ply").string();
  ASSERT_TRUE(writeMergedPly(s, ply, 1, &err)) << err;
  std::ifstream in(ply, std::ios::binary);
  std::string all((std::istreambuf_iterator<char>(in)), {});
  EXPECT_NE(all.find("element vertex 000000000015"), std::string::npos);
  const size_t hdrEnd = all.find("end_header\n") + 11;
  EXPECT_EQ(all.size() - hdrEnd, 15u * 27u);
  const std::string dir = (fs::path(JM_TEST_TMP_DIR) / "imgs").string();
  EXPECT_EQ(writeImages(s, dir, &err), 1u);
  EXPECT_FALSE(cv::imread(dir + "/B_0001.png").empty());
  const std::string csv = (fs::path(JM_TEST_TMP_DIR) / "p.csv").string();
  ASSERT_TRUE(writePosesCsv(s, csv, &err));
  EXPECT_GT(fs::file_size(csv), 50u);
}

TEST(RScanSynthetic, RejectsBadInput) {
  RScan s;
  std::string err;
  EXPECT_FALSE(s.open(writeSynthetic("count.rscan", 4), &err));  // header count mismatch
  EXPECT_NE(err.find("items"), std::string::npos);
  EXPECT_FALSE(s.open(writeSynthetic("trunc.rscan", 3, true), &err));
  EXPECT_FALSE(s.open((fs::path(JM_TEST_TMP_DIR) / "missing.rscan").string(), &err));
  const std::string junk = (fs::path(JM_TEST_TMP_DIR) / "junk.rscan").string();
  std::ofstream(junk, std::ios::binary) << std::string(64, 'x');
  EXPECT_FALSE(s.open(junk, &err));
}

namespace {
std::string findRscan(const std::string& sub) {
  std::error_code ec;
  const fs::path dir = fs::path(JM_ORIG_DATA_DIR) / sub / "Scans";
  for (const auto& e : fs::directory_iterator(dir, ec))
    if (e.path().extension() == ".rscan") return e.path().string();
  return {};
}

void checkRealScan(const std::string& sub, uint32_t items, size_t images) {
  const std::string path = findRscan(sub);
  if (path.empty()) GTEST_SKIP() << "private factory data not present: " << sub;
  RScan s;
  std::string err;
  ASSERT_TRUE(s.open(path, &err)) << err;
  EXPECT_EQ(s.header().items, items);
  ASSERT_EQ(s.size(), items);
  Summary sum;
  ASSERT_TRUE(summarize(s, sum, &err)) << err;
  EXPECT_EQ(sum.imageFrames, images);
  Frame f;
  size_t withImage = 0;
  for (size_t i = 0; i < s.size(); i += 7) {
    ASSERT_TRUE(s.readFrame(i, f, true, &err)) << err;
    EXPECT_EQ(f.hasImage, f.counter % 5 == 0) << "frame " << i;
    EXPECT_EQ(f.imageFlag != 0, f.hasImage);
    withImage += f.hasImage;
    // Stored points are world coordinates: in the camera-A frame they lie 150..600 mm in front of the camera.
    const auto cam = pointsInCameraFrame(f);
    ASSERT_FALSE(cam.empty());
    double z = 0;
    for (const auto& p : cam) z += p.z();
    z /= static_cast<double>(cam.size());
    EXPECT_GT(z, 200.0) << "frame " << i;
    EXPECT_LT(z, 450.0) << "frame " << i;
    if (f.hasImage) {
      EXPECT_EQ(f.image.cols, 1280);
      EXPECT_EQ(f.image.rows, 720);
      EXPECT_EQ(f.image.type(), CV_8UC3);
    }
    const Eigen::Matrix3d R = f.pose.topLeftCorner<3, 3>();
    EXPECT_NEAR((R.transpose() * R - Eigen::Matrix3d::Identity()).norm(), 0.0, 1e-5);
  }
  EXPECT_GT(withImage, 0u);
}
}  // namespace

TEST(RScanReal, TextureRecording) { checkRealScan("maciwindowsscan_originaljmsudio", 190, 38); }
TEST(RScanReal, GeometryRecording) { checkRealScan("maciwindowsscan_originaljmsudio_geometry_mode", 225, 46); }
