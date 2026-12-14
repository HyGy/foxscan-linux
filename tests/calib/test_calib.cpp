#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>

#include "calib/calib.h"

namespace {
const std::string kPriv = std::string(JM_FIXTURES_DIR) + "/private";
const std::string kCalib = kPriv + "/calib_JMM0000000.txt";
const std::string kGolden = kPriv + "/calib";

bool haveFixtures() { return std::ifstream(kCalib).good() && std::ifstream(kGolden + "/golden.json").good(); }

nlohmann::json loadGolden() {
  std::ifstream f(kGolden + "/golden.json");
  return nlohmann::json::parse(f);
}

template <int R, int C>
double maxDiff(const cv::Matx<double, R, C>& m, const nlohmann::json& j) {
  double d = 0;
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c) d = std::max(d, std::abs(m(r, c) - j[r][c].get<double>()));
  return d;
}

std::string readAll(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// Small synthetic calibration (valid layout) for malformed-input tests; no private data needed.
std::string synthetic() {
  std::ostringstream o;
  o << "1280 720\n9.8 5.2\n8 6\n1 0\n";
  o << "2700 2700 640 360 -0.5 0.4 0 0 -0.8 0 0 0 0 0 0\n";
  o << "2700 2700 640 360 -0.5 0.4 0 0 0.1 0 0 0 30 0 0\n";
  o << "2000 2500 740 300 -0.1 1.4 0 0 -7.9 0 -0.2 0 56 0 -4\n";
  o << "2\n3 0.01 13.0\n4 0.01 18.0\n";
  o << "6\n";
  const int cyc[6] = {2, 1, 3, 2, 4, 1};
  for (int c = 0; c < 6; ++c) {
    for (int r = 0; r < 6; ++r) o << cyc[(r + c) % 6] << (r < 5 ? " " : "\n");
  }
  o << "\n***DevID:TEST1***CalibrateDate:2026-01-01_00-00-00***Type:Factory-11***SoftVersion:1\n";
  return o.str();
}

std::string replaceLine(const std::string& text, int line, const std::string& with) {
  std::istringstream is(text);
  std::ostringstream o;
  std::string l;
  for (int n = 1; std::getline(is, l); ++n) o << (n == line ? with : l) << "\n";
  return o.str();
}
}  // namespace

TEST(CalibParse, SyntheticOk) {
  auto r = fox::parseCalibration(synthetic());
  ASSERT_TRUE(r.ok) << r.error;
  EXPECT_EQ(r.calib.width, 1280);
  EXPECT_EQ(r.calib.lines.size(), 2u);
  EXPECT_EQ(r.calib.codes.size(), 6u);
  EXPECT_EQ(r.calib.type, 2);
  EXPECT_EQ(r.calib.devId, "TEST1");
  EXPECT_EQ(r.calib.calibType, "Factory-11");
  EXPECT_EQ(r.calib.calibDate, "2026-01-01_00-00-00");
}

TEST(CalibParse, SyntheticWithoutFooterAndFourRowCode) {
  std::string s = synthetic();
  s = s.substr(0, s.find("\n***"));
  auto r = fox::parseCalibration(s);
  ASSERT_TRUE(r.ok) << r.error;
  EXPECT_TRUE(r.calib.footer.empty());
  // A code row with 4 ints makes it a type-1 (4-row) table.
  auto r2 = fox::parseCalibration(replaceLine(s, 12, "2 1 3 2"));
  ASSERT_TRUE(r2.ok) << r2.error;
  EXPECT_EQ(r2.calib.type, 1);
}

TEST(CalibParse, MalformedInputsFailCleanly) {
  const std::string good = synthetic();
  EXPECT_FALSE(fox::parseCalibration("").ok);
  EXPECT_FALSE(fox::parseCalibration("\n\n  \n").ok);
  EXPECT_FALSE(fox::parseCalibration("not a calibration file").ok);
  EXPECT_FALSE(fox::parseCalibration(std::string("\0\xff\xfe garbage", 12)).ok);
  EXPECT_FALSE(fox::parseCalibration(replaceLine(good, 1, "0 720")).ok);
  EXPECT_FALSE(fox::parseCalibration(replaceLine(good, 1, "1280")).ok);
  EXPECT_FALSE(fox::parseCalibration(replaceLine(good, 1, "1280 abc")).ok);
  EXPECT_FALSE(fox::parseCalibration(replaceLine(good, 1, "99999 720")).ok);
  EXPECT_FALSE(fox::parseCalibration(replaceLine(good, 2, "-1 5")).ok);
  EXPECT_FALSE(fox::parseCalibration(replaceLine(good, 3, "0 6")).ok);
  EXPECT_FALSE(fox::parseCalibration(replaceLine(good, 5, "2700 2700 640 360")).ok);  // short camera row
  EXPECT_FALSE(fox::parseCalibration(replaceLine(good, 5, "2700 2700 640 360 -0.5 0.4 0 0 nan 0 0 0 0 0 0")).ok);
  EXPECT_FALSE(fox::parseCalibration(replaceLine(good, 5, "0 2700 640 360 -0.5 0.4 0 0 -0.8 0 0 0 0 0 0")).ok);
  EXPECT_FALSE(fox::parseCalibration(replaceLine(good, 8, "-3")).ok);
  EXPECT_FALSE(fox::parseCalibration(replaceLine(good, 8, "3")).ok);  // announces more lines than present
  EXPECT_FALSE(fox::parseCalibration(replaceLine(good, 9, "3 0.01")).ok);
  EXPECT_FALSE(fox::parseCalibration(replaceLine(good, 9, "x 0.01 1")).ok);
  EXPECT_FALSE(fox::parseCalibration(replaceLine(good, 11, "0")).ok);
  EXPECT_FALSE(fox::parseCalibration(replaceLine(good, 11, "7")).ok);  // truncated code table
  EXPECT_FALSE(fox::parseCalibration(replaceLine(good, 12, "2 1 3 q 4 1")).ok);
  EXPECT_FALSE(fox::parseCalibration(replaceLine(good, 12, "2 1")).ok);  // row shorter than the cycle
  EXPECT_FALSE(fox::parseCalibration(replaceLine(good, 4, "1 -50")).ok);  // offset outside the code table
  // Truncation at every byte never crashes; before the last code row it must fail (a partly cut last row is
  // still a valid 4-value row, like in the factory reader).
  const size_t lastRow = good.rfind('\n', good.find("\n\n***") - 1) + 1;
  for (size_t cut = 0; cut < good.size(); ++cut) {
    auto r = fox::parseCalibration(good.substr(0, cut));
    if (cut < lastRow) {
      EXPECT_FALSE(r.ok) << "cut=" << cut;
    }
  }
  auto missing = fox::loadCalibrationFile("/nonexistent/calib.txt");
  EXPECT_FALSE(missing.ok);
  EXPECT_NE(missing.error.find("cannot open"), std::string::npos);
}

TEST(CalibParse, ErrorMentionsLine) {
  auto r = fox::parseCalibration(replaceLine(synthetic(), 5, "1 2 3"));
  ASSERT_FALSE(r.ok);
  EXPECT_NE(r.error.find("line 5"), std::string::npos) << r.error;
}

TEST(CalibTables, SyntheticBuilds) {
  auto r = fox::parseCalibration(synthetic());
  ASSERT_TRUE(r.ok);
  // 6 code columns, offset 0 (colOffset "0" on line 4), 6 stripes -> tables must build.
  auto t = fox::buildDecoderTables(r.calib);
  ASSERT_TRUE(t.ok) << t.error;
  EXPECT_EQ(t.tables.map1.size(), cv::Size(1280, 720));
  EXPECT_EQ(t.tables.rowType.size(), 8u);
  EXPECT_EQ(t.tables.stripeTable.rows, 6);
}

TEST(CalibReal, ParsesFactoryFile) {
  if (!haveFixtures()) GTEST_SKIP() << "private fixtures absent (fixtures/private/calib*)";
  auto r = fox::loadCalibrationFile(kCalib);
  ASSERT_TRUE(r.ok) << r.error;
  auto g = loadGolden();
  const auto& c = r.calib;
  EXPECT_EQ(c.width, g["width"]);
  EXPECT_EQ(c.height, g["height"]);
  EXPECT_EQ(c.nRows, g["n_rows"]);
  EXPECT_EQ(c.nStripes, g["n_stripes"]);
  EXPECT_EQ(c.rowPhase, g["row_phase"]);
  EXPECT_EQ(c.colOffset, g["col_offset"]);
  EXPECT_EQ(c.type, g["type"]);
  EXPECT_NEAR(c.stripePitch, g["stripe_pitch"].get<double>(), 1e-6);
  EXPECT_NEAR(c.rowPitch, g["row_pitch"].get<double>(), 1e-6);
  EXPECT_EQ(c.footer, g["footer"].get<std::string>());
  EXPECT_EQ(c.devId, "JMM0000000");
  EXPECT_EQ(c.calibType, "Factory-11");
  ASSERT_EQ(c.lines.size(), g["lines"].size());
  for (size_t i = 0; i < c.lines.size(); ++i) {
    EXPECT_EQ(c.lines[i].idx, g["lines"][i][0].get<int>());
    EXPECT_NEAR(c.lines[i].a, g["lines"][i][1].get<double>(), 1e-9);
    EXPECT_NEAR(c.lines[i].b, g["lines"][i][2].get<double>(), 1e-9);
  }
  ASSERT_EQ(c.codes.size(), g["codes"].size());
  for (size_t i = 0; i < c.codes.size(); ++i) EXPECT_EQ(c.codes[i], g["codes"][i].get<std::vector<int>>());
  const fox::CameraParams* cams[3] = {&c.camA, &c.camB, &c.proj};
  const char* names[3] = {"camA", "camB", "proj"};
  for (int k = 0; k < 3; ++k) {
    EXPECT_LT(maxDiff(cams[k]->K, g[names[k]]["K"]), 1e-9) << names[k];
    EXPECT_LT(maxDiff(cams[k]->R, g[names[k]]["R"]), 1e-12) << names[k];
    for (int i = 0; i < 5; ++i) EXPECT_NEAR(cams[k]->dist[i], g[names[k]]["dist"][i].get<double>(), 1e-9);
    for (int i = 0; i < 3; ++i) EXPECT_NEAR(cams[k]->t[i], g[names[k]]["t"][i].get<double>(), 1e-9);
  }
}

TEST(CalibReal, RectificationMatchesPython) {
  if (!haveFixtures()) GTEST_SKIP() << "private fixtures absent (fixtures/private/calib*)";
  auto r = fox::loadCalibrationFile(kCalib);
  ASSERT_TRUE(r.ok) << r.error;
  auto g = loadGolden();
  auto t = fox::buildDecoderTables(r.calib);
  ASSERT_TRUE(t.ok) << t.error;
  const auto& rc = t.tables.rect;
  EXPECT_LT(maxDiff(rc.R1, g["R1"]), 1e-6);
  EXPECT_LT(maxDiff(rc.R2, g["R2"]), 1e-6);
  EXPECT_LT(maxDiff(rc.P1, g["P1"]), 1e-6);
  EXPECT_LT(maxDiff(rc.P2, g["P2"]), 1e-6);
  EXPECT_LT(maxDiff(rc.Q, g["Q"]), 1e-6);
  // The factory (3.4) focal rule: ~2477.84, not the OpenCV 4 value ~2620.9.
  EXPECT_NEAR(rc.P1(0, 0), 2477.84, 0.01);
  auto modern = fox::buildDecoderTables(r.calib, false);
  ASSERT_TRUE(modern.ok);
  EXPECT_LT(maxDiff(modern.tables.rect.P1, g["modern_P1"]), 1e-6);
  EXPECT_GT(std::abs(modern.tables.rect.P1(0, 0) - rc.P1(0, 0)), 100.0);
}

TEST(CalibReal, MapsStripeTableAndCodesMatchPython) {
  if (!haveFixtures()) GTEST_SKIP() << "private fixtures absent (fixtures/private/calib*)";
  auto r = fox::loadCalibrationFile(kCalib);
  ASSERT_TRUE(r.ok) << r.error;
  auto g = loadGolden();
  auto t = fox::buildDecoderTables(r.calib);
  ASSERT_TRUE(t.ok) << t.error;
  const auto& tb = t.tables;

  const std::string m1 = readAll(kGolden + "/map1.f32"), m2 = readAll(kGolden + "/map2.f32");
  ASSERT_EQ(m1.size(), 1280u * 720 * 4);
  ASSERT_EQ(tb.map1.size(), cv::Size(1280, 720));
  ASSERT_TRUE(tb.map1.isContinuous() && tb.map2.isContinuous());
  const float* g1 = reinterpret_cast<const float*>(m1.data());
  const float* g2 = reinterpret_cast<const float*>(m2.data());
  double d = 0;
  for (size_t i = 0; i < 1280u * 720; ++i)
    d = std::max({d, double(std::abs(tb.map1.ptr<float>()[i] - g1[i])), double(std::abs(tb.map2.ptr<float>()[i] - g2[i]))});
  EXPECT_LT(d, 1e-3) << "max map difference (px)";

  const std::string st = readAll(kGolden + "/stripe_table.f64");
  ASSERT_EQ(st.size(), 130u * 720 * 8);
  ASSERT_EQ(tb.stripeTable.rows, 130);
  ASSERT_EQ(tb.stripeTable.cols, 720);
  const double* gs = reinterpret_cast<const double*>(st.data());
  double ds = 0;
  for (int s = 0; s < 130; ++s)
    for (int y = 0; y < 720; ++y) ds = std::max(ds, std::abs(tb.stripeTable.at<double>(s, y) - gs[s * 720 + y]));
  EXPECT_LT(ds, 1e-3) << "max stripe table difference (rectified px)";
  RecordProperty("max_map_diff", std::to_string(d));
  RecordProperty("max_stripe_diff", std::to_string(ds));

  EXPECT_EQ(tb.ncyc, 6);
  ASSERT_EQ(tb.bits.rows, 6);
  ASSERT_EQ(tb.bits.cols, 130);
  for (int r6 = 0; r6 < 6; ++r6)
    for (int s = 0; s < 130; ++s) EXPECT_EQ(tb.bits.at<uchar>(r6, s), g["bits"][r6][s].get<int>());
  ASSERT_EQ(tb.lists.size(), 6u);
  for (int r6 = 0; r6 < 6; ++r6)
    for (int c3 = 0; c3 < 8; ++c3) EXPECT_EQ(tb.lists[r6][c3], g["lists"][r6][c3].get<std::vector<int>>());
  EXPECT_EQ(tb.rowType, g["rowtype"].get<std::vector<int>>());
}
