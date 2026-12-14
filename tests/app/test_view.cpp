// Display orientation, thumbnail rotation/crop and follow-camera maths (pure logic, no GUI).
#include <gtest/gtest.h>

#include <cmath>

#include <Eigen/Geometry>

#include "app/view_orient.h"
#include "settings/i18n.h"

using namespace fox::app;
using Eigen::Matrix4d;
using Eigen::Vector3d;

TEST(ViewOrient, SelectionFollowsScanModeInAuto) {
  EXPECT_EQ(selectOrientation("auto", true), DisplayOrientation::Portrait);
  EXPECT_EQ(selectOrientation("auto", false), DisplayOrientation::Landscape);
  EXPECT_EQ(selectOrientation("garbage", true), DisplayOrientation::Portrait);  // unknown = auto
  EXPECT_EQ(selectOrientation("landscape", true), DisplayOrientation::Landscape);
  EXPECT_EQ(selectOrientation("portrait", false), DisplayOrientation::Portrait);
  EXPECT_EQ(parsePortraitRotation("ccw"), PortraitRotation::Ccw);
  EXPECT_EQ(parsePortraitRotation("cw"), PortraitRotation::Cw);
  EXPECT_EQ(parsePortraitRotation("x"), PortraitRotation::Cw);
}

namespace {
// 16 x 9 test image with a distinct value in each corner.
cv::Mat testImage() {
  cv::Mat m(9, 16, CV_8UC3, cv::Scalar(0, 0, 0));
  m.at<cv::Vec3b>(0, 0) = {1, 1, 1};     // top-left
  m.at<cv::Vec3b>(0, 15) = {2, 2, 2};    // top-right
  m.at<cv::Vec3b>(8, 0) = {3, 3, 3};     // bottom-left
  m.at<cv::Vec3b>(8, 15) = {4, 4, 4};    // bottom-right
  return m;
}
}  // namespace

TEST(ViewOrient, LandscapeKeepsImageAndEmptyIsSafe) {
  const cv::Mat m = testImage();
  const cv::Mat o = thumbnailForDisplay(m, DisplayOrientation::Landscape, PortraitRotation::Cw);
  EXPECT_EQ(o.size(), m.size());
  EXPECT_TRUE(thumbnailForDisplay(cv::Mat(), DisplayOrientation::Portrait, PortraitRotation::Cw).empty());
}

TEST(ViewOrient, PortraitRotationDirectionAndCrop) {
  const cv::Mat m = testImage();
  // Without the crop: rotate cw gives 9 x 16 with the old left edge on top (old top-left goes to the top-right).
  cv::Mat cw;
  cv::rotate(m, cw, cv::ROTATE_90_CLOCKWISE);
  EXPECT_EQ(cw.at<cv::Vec3b>(0, 8)[0], 1);
  const cv::Mat t = thumbnailForDisplay(m, DisplayOrientation::Portrait, PortraitRotation::Cw);
  EXPECT_EQ(t.rows, 16);
  EXPECT_EQ(t.cols, int(std::lround(16 * kPortraitThumbAspect)));
  EXPECT_LE(t.cols, 9);
  EXPECT_NEAR(double(t.cols) / t.rows, kPortraitThumbAspect, 0.05);
  const cv::Mat ccw = thumbnailForDisplay(m, DisplayOrientation::Portrait, PortraitRotation::Ccw);
  EXPECT_EQ(ccw.size(), t.size());
}

TEST(ViewOrient, CropToAspectCentresAndNeverEnlarges) {
  cv::Mat m(100, 200, CV_8UC1, cv::Scalar(0));
  m.at<uchar>(50, 100) = 9;
  const cv::Mat c = cropToAspect(m, 1.0);
  EXPECT_EQ(c.cols, 100);
  EXPECT_EQ(c.rows, 100);
  EXPECT_EQ(c.at<uchar>(50, 50), 9);
  cv::Mat tall(200, 100, CV_8UC1, cv::Scalar(0));
  const cv::Mat c2 = cropToAspect(tall, 1.0);
  EXPECT_EQ(c2.cols, 100);
  EXPECT_EQ(c2.rows, 100);
  EXPECT_EQ(cropToAspect(m, 2.0).size(), m.size());
}

TEST(ViewOrient, UpVectors) {
  EXPECT_EQ(upInCameraFrame(DisplayOrientation::Landscape, PortraitRotation::Cw), Vector3d(0, -1, 0));
  EXPECT_EQ(upInCameraFrame(DisplayOrientation::Portrait, PortraitRotation::Cw), Vector3d(-1, 0, 0));
  EXPECT_EQ(upInCameraFrame(DisplayOrientation::Portrait, PortraitRotation::Ccw), Vector3d(1, 0, 0));
}

TEST(ViewFollow, IdentityPoseLooksAlongZFromBehind) {
  const ViewParams v = followTarget(Matrix4d::Identity(), Vector3d(0, 0, 300), 450, DisplayOrientation::Landscape, PortraitRotation::Cw);
  EXPECT_NEAR((v.eye - Vector3d(0, 0, -150)).norm(), 0, 1e-9);
  EXPECT_NEAR((v.center - Vector3d(0, 0, 300)).norm(), 0, 1e-9);
  EXPECT_NEAR((v.up - Vector3d(0, -1, 0)).norm(), 0, 1e-9);
}

TEST(ViewFollow, PoseRotationAndTranslationAreApplied) {
  Matrix4d P = Matrix4d::Identity();
  // 90 deg about y: camera z axis -> world +x; translated to (10, 20, 30).
  P.topLeftCorner<3, 3>() = Eigen::AngleAxisd(M_PI / 2, Vector3d::UnitY()).toRotationMatrix();
  P.topRightCorner<3, 1>() = Vector3d(10, 20, 30);
  const Vector3d centre = P.topLeftCorner<3, 3>() * Vector3d(0, 0, 300) + Vector3d(10, 20, 30);
  const ViewParams v = followTarget(P, centre, 400, DisplayOrientation::Portrait, PortraitRotation::Cw);
  const Vector3d fwd = (v.center - v.eye).normalized();
  EXPECT_NEAR((fwd - Vector3d(1, 0, 0)).norm(), 0, 1e-9);
  EXPECT_NEAR((v.center - v.eye).norm(), 400, 1e-9);
  // portrait cw: camera up = -x -> world: R * (-1,0,0) = (0,0,1)
  EXPECT_NEAR((v.up - Vector3d(0, 0, 1)).norm(), 0, 1e-9);
  EXPECT_NEAR(fwd.dot(v.up), 0, 1e-9);
}

TEST(ViewFollow, SmoothingLimits) {
  const ViewParams a = followTarget(Matrix4d::Identity(), Vector3d(0, 0, 300), 450, DisplayOrientation::Landscape, PortraitRotation::Cw);
  Matrix4d P = Matrix4d::Identity();
  P.topLeftCorner<3, 3>() = Eigen::AngleAxisd(0.6, Vector3d::UnitY()).toRotationMatrix();
  P.topRightCorner<3, 1>() = Vector3d(40, 0, 20);
  const ViewParams b = followTarget(P, Vector3d(60, 5, 330), 450, DisplayOrientation::Landscape, PortraitRotation::Cw);
  // dt = 0: unchanged; tau = 0: target
  EXPECT_NEAR((smoothView(a, b, 0, 0.3).eye - a.eye).norm(), 0, 1e-12);
  EXPECT_NEAR((smoothView(a, b, 0.1, 0).eye - b.eye).norm(), 0, 1e-9);
  // one time constant: 63 % of the way for the centre
  const ViewParams m = smoothView(a, b, 0.3, 0.3);
  const double f = 1 - std::exp(-1.0);
  EXPECT_NEAR((m.center - (a.center + (b.center - a.center) * f)).norm(), 0, 1e-9);
  EXPECT_NEAR((m.center - m.eye).norm(), 450, 1e-9);  // distance kept
  EXPECT_NEAR(m.up.norm(), 1, 1e-9);
  EXPECT_NEAR((m.center - m.eye).normalized().dot(m.up), 0, 1e-9);
  // converges monotonically without overshoot, repeated small steps reach the target
  ViewParams c = a;
  double prev = (c.center - b.center).norm();
  for (int i = 0; i < 200; ++i) {
    c = smoothView(c, b, 0.05, 0.25);
    const double d = (c.center - b.center).norm();
    EXPECT_LE(d, prev + 1e-12);
    prev = d;
  }
  EXPECT_NEAR((c.eye - b.eye).norm(), 0, 1e-3);
  EXPECT_NEAR((c.up - b.up).norm(), 0, 1e-6);
  // splitting a step does not change the result much (frame-rate independence)
  const ViewParams one = smoothView(a, b, 0.2, 0.25);
  const ViewParams two = smoothView(smoothView(a, b, 0.1, 0.25), b, 0.1, 0.25);
  EXPECT_NEAR((one.center - two.center).norm(), 0, 1e-9);
}

TEST(ViewFollow, MeanPoint) {
  EXPECT_EQ(meanPoint({}), Vector3d::Zero());
  EXPECT_NEAR((meanPoint({{0, 0, 0}, {2, 4, 6}}) - Vector3d(1, 2, 3)).norm(), 0, 1e-9);
}

// Both camera panels (A depth 384x216, B texture 288x162) go through the same transform: same size and rotation.
TEST(ViewOrient, DepthAndTexturePanelsGetTheSamePortraitTransform) {
  cv::Mat a(216, 384, CV_8UC3, cv::Scalar(0)), b(162, 288, CV_8UC3, cv::Scalar(0));
  a.at<cv::Vec3b>(0, 0) = {7, 7, 7};
  b.at<cv::Vec3b>(0, 0) = {7, 7, 7};
  for (auto rot : {PortraitRotation::Cw, PortraitRotation::Ccw}) {
    const cv::Mat ta = thumbnailForDisplay(a, DisplayOrientation::Portrait, rot);
    const cv::Mat tb = thumbnailForDisplay(b, DisplayOrientation::Portrait, rot);
    EXPECT_GT(ta.rows, ta.cols);
    EXPECT_GT(tb.rows, tb.cols);
    EXPECT_NEAR(double(ta.cols) / ta.rows, double(tb.cols) / tb.rows, 0.01);
  }
}

TEST(ViewOrient, CameraBPanelIsCalledTextureNotColour) {
  jm::i18n::Translator en, hu;
  ASSERT_TRUE(en.load(JM_I18N_DIR, "en").empty());
  ASSERT_TRUE(hu.load(JM_I18N_DIR, "hu").empty());
  EXPECT_NE(en.tr("app.panel.cameraB").find("exture"), std::string::npos);
  EXPECT_EQ(en.tr("app.panel.cameraB").find("olour"), std::string::npos);
  EXPECT_NE(hu.tr("app.panel.cameraB").find("textúra"), std::string::npos);
  EXPECT_EQ(hu.tr("app.panel.cameraB").find("szín"), std::string::npos);
}
