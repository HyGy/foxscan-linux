// fox_depth tests. Golden tests compare against tools/gen_depth_golden.py output (fixtures/private/depth, or the
// directory in FOX_DEPTH_GOLDEN); they SKIP when the private fixtures are absent.
#include <gtest/gtest.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <nlohmann/json.hpp>
#include <map>
#include <numeric>
#include <sstream>

#include "depth/oneshot.h"

namespace {

const std::string kFixtures = JM_FIXTURES_DIR;
const std::string kRoot = kFixtures + "/..";

std::string goldenDir() {
  const char* e = std::getenv("FOX_DEPTH_GOLDEN");
  return e && *e ? std::string(e) : kFixtures + "/private/depth";
}

// Records a measured difference in the test XML (ctest --output-junit / --gtest_output) for the task report.
void record(const std::string& name, double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.3g", v);
  ::testing::Test::RecordProperty(name, buf);
}

nlohmann::json readJson(const std::string& p) {
  std::ifstream f(p);
  return nlohmann::json::parse(f);
}

cv::Mat readF32(const std::string& p, cv::Size size) {
  std::ifstream f(p, std::ios::binary);
  cv::Mat m(size, CV_32F);
  f.read(reinterpret_cast<char*>(m.data), static_cast<std::streamsize>(m.total() * sizeof(float)));
  return f ? m : cv::Mat();
}

// Small synthetic calibration with a valid layout (same as tests/calib), no private data needed.
std::string syntheticCalib() {
  std::ostringstream o;
  o << "1280 720\n9.8 5.2\n8 6\n1 0\n";
  o << "2700 2700 640 360 -0.5 0.4 0 0 -0.8 0 0 0 0 0 0\n";
  o << "2700 2700 640 360 -0.5 0.4 0 0 0.1 0 0 0 30 0 0\n";
  o << "2000 2500 740 300 -0.1 1.4 0 0 -7.9 0 -0.2 0 56 0 -4\n";
  o << "2\n3 0.01 13.0\n4 0.01 18.0\n";
  o << "6\n";
  const int cyc[6] = {2, 1, 3, 2, 4, 1};
  for (int c = 0; c < 6; ++c)
    for (int r = 0; r < 6; ++r) o << cyc[(r + c) % 6] << (r < 5 ? " " : "\n");
  return o.str();
}

struct Fixture {
  fox::Calibration calib;
  nlohmann::json manifest;
  bool ok = false;
  std::string why;
};

const Fixture& fixture() {
  static Fixture fx = [] {
    Fixture f;
    const std::string man = goldenDir() + "/manifest.json";
    if (!std::ifstream(man).good()) {
      f.why = "no golden data at " + goldenDir() + " (run tools/gen_depth_golden.py; needs fixtures/private)";
      return f;
    }
    f.manifest = readJson(man);
    const auto pr = fox::loadCalibrationFile(kRoot + "/" + f.manifest["calib"].get<std::string>());
    if (!pr.ok) {
      f.why = "calibration: " + pr.error;
      return f;
    }
    f.calib = pr.calib;
    f.ok = true;
    return f;
  }();
  return fx;
}

#define REQUIRE_FIXTURES()                         \
  const Fixture& FX = fixture();                   \
  if (!FX.ok) GTEST_SKIP() << FX.why;

cv::Mat loadInput(const nlohmann::json& fr, const char* key, int flags) {
  if (fr[key].is_null()) return {};
  cv::Mat m = cv::imread(kRoot + "/" + fr[key].get<std::string>(), flags);
  if (!m.empty() && fr["flip"].get<bool>()) cv::flip(m, m, -1);
  return m;
}

}  // namespace

TEST(DepthMasks, StegerMasks) {
  const auto m0 = fox::OneShotDecoder::stegerMask(0, 2.0);
  const auto m1 = fox::OneShotDecoder::stegerMask(1, 2.0);
  const auto m2 = fox::OneShotDecoder::stegerMask(2, 2.0);
  ASSERT_EQ(m0.size(), 15u);
  ASSERT_EQ(m1.size(), 15u);
  ASSERT_EQ(m2.size(), 17u);
  EXPECT_NEAR(std::accumulate(m0.begin(), m0.end(), 0.0), 1.0, 1e-6);
  EXPECT_NEAR(std::accumulate(m2.begin(), m2.end(), 0.0), 0.0, 1e-6);
  for (size_t i = 0; i < m0.size(); ++i) EXPECT_FLOAT_EQ(m0[i], m0[m0.size() - 1 - i]);
  for (size_t i = 0; i < m1.size(); ++i) EXPECT_FLOAT_EQ(m1[i], -m1[m1.size() - 1 - i]);
  // Correlation with a ramp: the first-derivative mask must give the slope (sign: index 0 is the -x side).
  double slope = 0;
  for (size_t i = 0; i < m1.size(); ++i) slope += m1[i] * (static_cast<double>(i) - 7.0);
  EXPECT_NEAR(slope, 1.0, 1e-3);
}

TEST(DepthStatus, SyntheticCalibration) {
  const auto pr = fox::parseCalibration(syntheticCalib());
  ASSERT_TRUE(pr.ok) << pr.error;
  std::string err;
  const auto dec = fox::OneShotDecoder::create(pr.calib, {}, &err);
  ASSERT_TRUE(dec) << err;
  fox::OneShotResult r;
  EXPECT_EQ(dec->decode(cv::Mat(), r), 4);
  EXPECT_EQ(dec->decode(cv::Mat(10, 10, CV_8UC1, cv::Scalar(0)), r), 3);
  EXPECT_EQ(dec->decode(cv::Mat(720, 1280, CV_8UC3, cv::Scalar(0)), r), 4);
  EXPECT_EQ(dec->process(cv::Mat(720, 1280, CV_8UC1, cv::Scalar(90)), cv::Mat(), r), 2);
  EXPECT_TRUE(r.features.empty());
  EXPECT_TRUE(r.points.empty());
  EXPECT_EQ(r.depthLo.size(), cv::Size(160, 90));
  EXPECT_EQ(r.depthHi.size(), cv::Size(320, 180));
  EXPECT_EQ(cv::countNonZero(r.depthLo), 0);
  // Vertical bright stripes: features are found, but no code can be decoded from a uniform pattern.
  cv::Mat img(720, 1280, CV_8UC1, cv::Scalar(20));
  for (int x = 0; x < 1280; x += 13) cv::line(img, {x, 0}, {x, 719}, cv::Scalar(200), 2);
  dec->decode(img, r);
  EXPECT_GT(r.features.size(), 0u);
}

TEST(DepthStatus, RejectsBadCalibration) {
  fox::Calibration c;
  std::string err;
  EXPECT_FALSE(fox::OneShotDecoder::create(c, {}, &err));
  EXPECT_FALSE(err.empty());
}

// The decode stages on the prototype's own rectified image must reproduce the prototype exactly.
TEST(DepthGolden, DecodeRectifiedMatchesPrototype) {
  REQUIRE_FIXTURES();
  const auto dec = fox::OneShotDecoder::create(FX.calib);
  ASSERT_TRUE(dec);
  for (const auto& fr : FX.manifest["frames"]) {
    const std::string key = fr["key"], dir = goldenDir() + "/" + key;
    SCOPED_TRACE(key);
    const nlohmann::json g = readJson(dir + "/golden.json");
    const cv::Mat rect = cv::imread(dir + "/rect.png", cv::IMREAD_GRAYSCALE);
    ASSERT_FALSE(rect.empty());
    fox::OneShotResult r;
    dec->decodeRectified(rect, r);
    const int N = g["n_features"];
    ASSERT_EQ(static_cast<int>(r.features.size()), N);
    EXPECT_EQ(r.chains, g["chains"].get<int>());
    int geom = 0, bits = 0, labels = 0, links = 0, comps = 0;
    for (int i = 0; i < N; ++i) {
      const auto& f = r.features[i];
      geom += f.x != g["x"][i] || f.y != g["y"][i] || f.line != g["line"][i];
      bits += f.bit != g["bit"][i];
      labels += f.label != g["label"][i];
      links += f.next != g["next"][i] || f.prev != g["prev"][i] || f.adj != g["adj"][i];
      comps += f.group != g["group"][i];
    }
    EXPECT_EQ(geom, 0);
    EXPECT_EQ(bits, 0);
    EXPECT_EQ(labels, 0);
    EXPECT_EQ(links, 0);
    EXPECT_EQ(comps, 0);
    EXPECT_EQ(r.componentSizes, g["component_sizes"].get<std::vector<int>>());
    int gridDiff = 0;
    for (int L = 0; L < r.grid.rows; ++L)
      for (int s = 0; s < r.grid.cols; ++s) gridDiff += r.grid.at<int>(L, s) != g["grid"][L][s].get<int>();
    EXPECT_EQ(gridDiff, 0);
    // Points: same cells; coordinates differ only through the C++ vs numpy stripe-table fit (< 1e-3 px).
    const auto& gp = g["points"];
    ASSERT_EQ(r.points.size(), gp.size());
    double maxD = 0;
    for (size_t k = 0; k < gp.size(); ++k) {
      ASSERT_EQ(r.points[k].line, gp[k][0].get<int>());
      ASSERT_EQ(r.points[k].stripe, gp[k][1].get<int>());
      ASSERT_EQ(r.points[k].feature, gp[k][2].get<int>());
      const cv::Point3d q(gp[k][3].get<double>(), gp[k][4].get<double>(), gp[k][5].get<double>());
      maxD = std::max(maxD, cv::norm(r.points[k].p - q));
    }
    EXPECT_LT(maxD, 1e-2) << "max point distance (mm)";
    record(key + "_max_point_diff_mm", maxD);
    // Mesh (Python version of the factory functions in the generator).
    const auto& gm = g["mesh"];
    ASSERT_EQ(r.mesh.vertices.size(), gm["vertices"].size());
    ASSERT_EQ(r.mesh.triangles.size(), gm["triangles"].size());
    double maxV = 0, maxN = 0, maxT = 0;
    for (size_t k = 0; k < r.mesh.vertices.size(); ++k) {
      for (int c = 0; c < 3; ++c) {
        maxV = std::max(maxV, std::abs((&r.mesh.vertices[k].x)[c] - gm["vertices"][k][c].get<double>()));
        maxN = std::max(maxN, std::abs((&r.mesh.normals[k].x)[c] - gm["normals"][k][c].get<double>()));
      }
      for (int c = 0; c < 2; ++c)
        maxT = std::max(maxT, std::abs((&r.mesh.texcoords[k].x)[c] - gm["texcoords"][k][c].get<double>()));
      EXPECT_NEAR(cv::norm(r.mesh.normals[k]), 1.0, 1e-5);
    }
    for (size_t k = 0; k < r.mesh.triangles.size(); ++k)
      for (int c = 0; c < 3; ++c) ASSERT_EQ(r.mesh.triangles[k][c], gm["triangles"][k][c].get<int>());
    record(key + "_max_vertex_diff_mm", maxV);
    record(key + "_max_normal_diff", maxN);
    record(key + "_max_texcoord_diff", maxT);
    EXPECT_LT(maxV, 1e-2);
    EXPECT_LT(maxN, 1e-3);
    EXPECT_LT(maxT, 1e-4);
    EXPECT_EQ(r.status, r.mesh.triangles.empty() ? 2 : 0);
  }
}

TEST(DepthGolden, IntuitiveHorizontalOption) {
  REQUIRE_FIXTURES();
  fox::OneShotParams p;
  p.horizontal = fox::OneShotParams::Horizontal::Intuitive;
  const auto dec = fox::OneShotDecoder::create(FX.calib, p);
  ASSERT_TRUE(dec);
  for (const auto& fr : FX.manifest["frames"]) {
    const std::string key = fr["key"], dir = goldenDir() + "/" + key;
    SCOPED_TRACE(key);
    const nlohmann::json g = readJson(dir + "/golden.json");
    fox::OneShotResult r;
    dec->decodeRectified(cv::imread(dir + "/rect.png", cv::IMREAD_GRAYSCALE), r);
    const auto& lab = g["intuitive"]["label"];
    ASSERT_EQ(r.features.size(), lab.size());
    int diff = 0;
    for (size_t i = 0; i < lab.size(); ++i) diff += r.features[i].label != lab[i].get<int>();
    EXPECT_EQ(diff, 0);
    EXPECT_EQ(static_cast<int>(r.points.size()), g["intuitive"]["n_points"].get<int>());
  }
}

// Full pipeline from the raw frame: the C++ (OpenCV 4.14) remap may differ from the prototype's cv2 remap in a few
// pixels; the decoded result must stay essentially the same.
TEST(DepthGolden, ProcessFromRawFrame) {
  REQUIRE_FIXTURES();
  fox::OneShotParams p;
  p.remap = fox::OneShotParams::Remap::OpenCV;  // the goldens come from the prototype (cv2.remap)
  p.keepRectified = true;
  const auto dec = fox::OneShotDecoder::create(FX.calib, p);
  ASSERT_TRUE(dec);
  for (const auto& fr : FX.manifest["frames"]) {
    const std::string key = fr["key"], dir = goldenDir() + "/" + key;
    SCOPED_TRACE(key);
    const nlohmann::json g = readJson(dir + "/golden.json");
    const cv::Mat a = loadInput(fr, "a", cv::IMREAD_GRAYSCALE), b = loadInput(fr, "b", cv::IMREAD_COLOR);
    ASSERT_FALSE(a.empty());
    fox::OneShotResult r;
    dec->process(a, b, r);
    const cv::Mat rect = cv::imread(dir + "/rect.png", cv::IMREAD_GRAYSCALE);
    const int rectDiff = cv::countNonZero(r.rectified != rect);
    EXPECT_LE(rectDiff, 100) << "rectified pixels differing from cv2.remap";
    record(key + "_rect_diff_px", rectDiff);
    const int N = g["n_features"], P = static_cast<int>(g["points"].size());
    EXPECT_NEAR(static_cast<double>(r.features.size()), N, 0.005 * N);
    EXPECT_NEAR(static_cast<double>(r.points.size()), P, 0.02 * P + 1);
    // Common cells must agree in 3-D.
    std::map<std::pair<int, int>, cv::Point3d> ref;
    for (const auto& q : g["points"])
      ref[{q[0].get<int>(), q[1].get<int>()}] = cv::Point3d(q[3].get<double>(), q[4].get<double>(), q[5].get<double>());
    int common = 0;
    double maxD = 0;
    for (const auto& q : r.points) {
      const auto it = ref.find({q.line, q.stripe});
      if (it == ref.end()) continue;
      ++common;
      maxD = std::max(maxD, cv::norm(q.p - it->second));
    }
    record(key + "_raw_features_diff", static_cast<double>(r.features.size()) - N);
    record(key + "_raw_points_diff", static_cast<double>(r.points.size()) - P);
    record(key + "_raw_common_cells", common);
    record(key + "_raw_max_common_diff_mm", maxD);
    EXPECT_GE(common, 0.97 * P);
    EXPECT_LT(maxD, 0.5) << "max distance of common cells (mm)";
    // RGB-D outputs against the generator's Python version of the factory rasteriser and colour remap.
    for (const char* nm : {"lo", "hi"}) {
      const bool lo = std::string(nm) == "lo";
      const cv::Mat& d = lo ? r.depthLo : r.depthHi;
      const cv::Mat gd = readF32(dir + "/depth_" + nm + ".f32", lo ? dec->sizeLo() : dec->sizeHi());
      ASSERT_FALSE(gd.empty());
      const int both = cv::countNonZero((d > 0) & (gd > 0)), any = cv::countNonZero((d > 0) | (gd > 0));
      EXPECT_GE(both, 0.97 * any) << nm;
      cv::Mat diff;
      cv::absdiff(d, gd, diff);
      double mx = 0;
      cv::minMaxLoc(diff, nullptr, &mx, nullptr, nullptr, (d > 0) & (gd > 0));
      EXPECT_LT(mx, 1.0) << nm << " max depth difference (mm) on common pixels";
      record(key + "_depth_" + nm + "_pixels_cpp_py_both", both);
      record(key + "_depth_" + nm + "_pixels_cpp_or_py", any);
      record(key + "_depth_" + nm + "_max_diff_mm", mx);
      if (fr["b"].is_null()) continue;
      const cv::Mat gc = cv::imread(dir + "/color_" + nm + ".png", cv::IMREAD_COLOR);
      const cv::Mat& c = lo ? r.colorLo : r.colorHi;
      ASSERT_EQ(c.size(), gc.size());
      cv::Mat cd;
      cv::absdiff(c, gc, cd);
      double cmax = 0;
      cv::minMaxLoc(cd.reshape(1), nullptr, &cmax);
      EXPECT_LE(cmax, 2.0) << nm << " colour";
      record(key + "_color_" + nm + "_max_diff", cmax);
      record(key + "_color_" + nm + "_diff_px", cv::countNonZero(cd.reshape(1)));
    }
  }
}

// The exact decode on the prototype input is covered above; this checks the factory-remap option on its own.
TEST(DepthGolden, FactoryRemapOption) {
  REQUIRE_FIXTURES();
  fox::OneShotParams p;
  p.remap = fox::OneShotParams::Remap::Factory;
  p.keepRectified = true;
  const auto dec = fox::OneShotDecoder::create(FX.calib, p);
  ASSERT_TRUE(dec);
  for (const auto& fr : FX.manifest["frames"]) {
    const std::string key = fr["key"], dir = goldenDir() + "/" + key;
    SCOPED_TRACE(key);
    fox::OneShotResult r;
    dec->decode(loadInput(fr, "a", cv::IMREAD_GRAYSCALE), r);
    const cv::Mat gf = cv::imread(dir + "/rect_factory.png", cv::IMREAD_GRAYSCALE);
    cv::Mat d;
    cv::absdiff(r.rectified, gf, d);
    double mx = 0;
    cv::minMaxLoc(d, nullptr, &mx);
    EXPECT_LE(mx, 1.0);
    EXPECT_LE(cv::countNonZero(d), 100);
    record(key + "_factory_rect_diff_px", cv::countNonZero(d));
    record(key + "_factory_points", static_cast<double>(r.points.size()));
    EXPECT_GT(r.points.size(), 300u);
  }
}

// Task 11: the factory behaviour is the default (camera-A remap included, switched after the measurement).
TEST(DepthParams, FactoryDefaults) {
  const fox::OneShotParams p;
  EXPECT_EQ(p.remap, fox::OneShotParams::Remap::Factory);
  EXPECT_EQ(p.horizontal, fox::OneShotParams::Horizontal::Vendor);
  EXPECT_EQ(p.minComponent, 300);
  EXPECT_EQ(p.smooth, 5);
  EXPECT_DOUBLE_EQ(p.zMin, 250.0);
  EXPECT_DOUBLE_EQ(p.zMax, 400.0);
}

namespace {

// Share of accepted points whose symbol bit equals the code bit of the decoded stripe (label check: ~0.85-0.9 for
// correct labels, ~0.5 for labels shifted by a stripe).
double codeAgreement(const fox::OneShotResult& r, const fox::DecoderTables& t, int shift = 0) {
  int n = 0, ok = 0;
  for (const fox::OneShotPoint& p : r.points) {
    const int s = p.stripe + shift;
    if (s < 0 || s >= t.bits.cols) continue;
    ++n;
    ok += r.features[p.feature].bit == t.bits.at<uint8_t>(t.rowType[p.line], s);
  }
  return n ? double(ok) / n : 0.0;
}

}  // namespace

// Task 11 measurement on the recorded static frog sequence (fixtures/private/seq_static_frog, frames already
// flipped; SKIP when absent): the factory and the OpenCV remap give the same coverage and correct labels, and a lower
// component threshold (option) adds correctly labelled points.
TEST(DepthCoverage, StaticFrogSequence) {
  const std::string dir = kFixtures + "/private/seq_static_frog";
  const auto pr = fox::loadCalibrationFile(kFixtures + "/private/calib_JMM0000000.txt");
  if (!pr.ok || !std::ifstream(dir + "/A_0000.png").good()) GTEST_SKIP() << "needs fixtures/private/seq_static_frog";
  fox::OneShotParams pf, po, p50;
  po.remap = fox::OneShotParams::Remap::OpenCV;
  p50.minComponent = 50;
  const auto df = fox::OneShotDecoder::create(pr.calib, pf), dop = fox::OneShotDecoder::create(pr.calib, po),
             d50 = fox::OneShotDecoder::create(pr.calib, p50);
  ASSERT_TRUE(df && dop && d50);
  double nf = 0, no = 0, n50 = 0;
  int frames = 0;
  for (int i = 0; i < 40; i += 4) {
    char name[32];
    std::snprintf(name, sizeof name, "/A_%04d.png", i);
    const cv::Mat a = cv::imread(dir + name, cv::IMREAD_GRAYSCALE);
    ASSERT_FALSE(a.empty()) << name;
    fox::OneShotResult rf, ro, r50;
    ASSERT_EQ(df->decode(a, rf), 0);
    ASSERT_EQ(dop->decode(a, ro), 0);
    ASSERT_EQ(d50->decode(a, r50), 0);
    EXPECT_GT(codeAgreement(rf, df->tables()), 0.85) << name;
    EXPECT_GT(codeAgreement(ro, dop->tables()), 0.85) << name;
    EXPECT_GT(codeAgreement(r50, d50->tables()), 0.85) << name;
    for (int s : {-2, -1, 1, 2}) EXPECT_LT(codeAgreement(rf, df->tables(), s), 0.7) << name << " shift " << s;
    EXPECT_GE(r50.points.size(), rf.points.size()) << name;
    nf += static_cast<double>(rf.points.size());
    no += static_cast<double>(ro.points.size());
    n50 += static_cast<double>(r50.points.size());
    ++frames;
  }
  nf /= frames, no /= frames, n50 /= frames;
  record("frog_points_factory_remap", nf);
  record("frog_points_opencv_remap", no);
  record("frog_points_component50", n50);
  EXPECT_NEAR(nf, no, 0.03 * no);
  EXPECT_GT(n50, nf + 50);
}
