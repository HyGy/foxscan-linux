#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <fstream>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "core/version.h"

namespace {
// Device-specific data lives in the git-ignored fixtures/private; tests skip when it is absent.
const std::string kFixtures = std::string(JM_FIXTURES_DIR) + "/private";
}

TEST(Deps, Versions) {
  EXPECT_EQ(jm::opencvVersion(), "4.14.0");
  EXPECT_EQ(jm::eigenVersion().substr(0, 2), "3.");
}

TEST(Deps, EigenSolve) {
  Eigen::Matrix3d a;
  a << 2, 0, 0, 0, 3, 0, 0, 0, 4;
  Eigen::Vector3d x = a.colPivHouseholderQr().solve(Eigen::Vector3d(2, 6, 12));
  EXPECT_NEAR((x - Eigen::Vector3d(1, 2, 3)).norm(), 0.0, 1e-12);
}

TEST(Deps, FixtureFramesDecodeAsGray1280x720) {
  if (!std::ifstream(kFixtures + "/frog25cm/A_yuyv_03.png").good())
    GTEST_SKIP() << "private fixtures absent (fixtures/private/frog25cm)";
  for (const char* name : {"A_yuyv_03", "A_mjpeg_03", "B_mjpeg_03"}) {
    cv::Mat img = cv::imread(kFixtures + "/frog25cm/" + name + ".png", cv::IMREAD_UNCHANGED);
    ASSERT_FALSE(img.empty()) << name;
    EXPECT_EQ(img.cols, 1280) << name;
    EXPECT_EQ(img.rows, 720) << name;
    EXPECT_GT(cv::mean(img)[0], 1.0) << name;
  }
}

TEST(Deps, Calib3dProjectPoints) {
  // Principal-point projection of a point on the optical axis (exercises calib3d + imgproc linkage).
  cv::Matx33d k(1000, 0, 640, 0, 1000, 360, 0, 0, 1);
  std::vector<cv::Point3d> obj{{0, 0, 500}};
  std::vector<cv::Point2d> img;
  cv::projectPoints(obj, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0), k, cv::noArray(), img);
  ASSERT_EQ(img.size(), 1u);
  EXPECT_NEAR(img[0].x, 640.0, 1e-9);
  EXPECT_NEAR(img[0].y, 360.0, 1e-9);
}

TEST(Deps, CalibFixtureReadable) {
  std::ifstream f(kFixtures + "/calib_JMM0000000.txt");
  if (!f.good()) GTEST_SKIP() << "private fixtures absent (fixtures/private/calib_JMM0000000.txt)";
  int w = 0, h = 0;
  f >> w >> h;
  EXPECT_EQ(w, 1280);
  EXPECT_EQ(h, 720);
}
