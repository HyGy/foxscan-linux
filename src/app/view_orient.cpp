#include "app/view_orient.h"

#include <algorithm>
#include <cmath>

#include <Eigen/Geometry>
#include <opencv2/core.hpp>

namespace fox::app {

DisplayOrientation selectOrientation(const std::string& setting, bool handMode) {
  if (setting == "landscape") return DisplayOrientation::Landscape;
  if (setting == "portrait") return DisplayOrientation::Portrait;
  return handMode ? DisplayOrientation::Portrait : DisplayOrientation::Landscape;
}

PortraitRotation parsePortraitRotation(const std::string& s) { return s == "ccw" ? PortraitRotation::Ccw : PortraitRotation::Cw; }

cv::Mat cropToAspect(const cv::Mat& img, double aspect) {
  if (img.empty() || aspect <= 0) return img;
  int w = img.cols, h = img.rows;
  const double cur = double(w) / h;
  if (cur > aspect) w = std::max(1, int(std::lround(h * aspect)));
  else if (cur < aspect) h = std::max(1, int(std::lround(w / aspect)));
  if (w == img.cols && h == img.rows) return img;
  return img(cv::Rect((img.cols - w) / 2, (img.rows - h) / 2, w, h)).clone();
}

cv::Mat thumbnailForDisplay(const cv::Mat& img, DisplayOrientation o, PortraitRotation r) {
  if (img.empty() || o == DisplayOrientation::Landscape) return img;
  cv::Mat rot;
  cv::rotate(img, rot, r == PortraitRotation::Cw ? cv::ROTATE_90_CLOCKWISE : cv::ROTATE_90_COUNTERCLOCKWISE);
  return cropToAspect(rot, kPortraitThumbAspect);
}

Eigen::Vector3d upInCameraFrame(DisplayOrientation o, PortraitRotation r) {
  if (o == DisplayOrientation::Landscape) return {0, -1, 0};
  // Rotating the image cw moves its left edge to the top (up = -x); ccw moves the right edge to the top (up = +x).
  return r == PortraitRotation::Cw ? Eigen::Vector3d(-1, 0, 0) : Eigen::Vector3d(1, 0, 0);
}

ViewParams followTarget(const Eigen::Matrix4d& pose, const Eigen::Vector3d& centre, double distance, DisplayOrientation o,
                        PortraitRotation r) {
  const Eigen::Matrix3d R = pose.topLeftCorner<3, 3>();
  ViewParams v;
  v.center = centre;
  v.eye = centre - (R * Eigen::Vector3d::UnitZ()).normalized() * distance;
  v.up = (R * upInCameraFrame(o, r)).normalized();
  return v;
}

namespace {
// Orientation of a camera looking along f with the given up vector: columns = (right, up, -forward).
Eigen::Quaterniond lookRotation(const Eigen::Vector3d& f, const Eigen::Vector3d& upHint) {
  const Eigen::Vector3d fwd = f.normalized();
  Eigen::Vector3d right = fwd.cross(upHint);
  if (right.squaredNorm() < 1e-12) right = fwd.unitOrthogonal();
  right.normalize();
  const Eigen::Vector3d up = right.cross(fwd);
  Eigen::Matrix3d m;
  m.col(0) = right;
  m.col(1) = up;
  m.col(2) = -fwd;
  return Eigen::Quaterniond(m).normalized();
}
}  // namespace

ViewParams smoothView(const ViewParams& cur, const ViewParams& target, double dt, double tau) {
  if (dt <= 0) return cur;
  const double a = tau <= 0 ? 1.0 : 1.0 - std::exp(-dt / tau);
  const double dc = (cur.center - cur.eye).norm(), dtg = (target.center - target.eye).norm();
  const Eigen::Quaterniond qc = lookRotation(cur.center - cur.eye, cur.up);
  const Eigen::Quaterniond qt = lookRotation(target.center - target.eye, target.up);
  const Eigen::Quaterniond q = qc.slerp(a, qt);
  const Eigen::Matrix3d m = q.toRotationMatrix();
  ViewParams out;
  out.center = cur.center + (target.center - cur.center) * a;
  const double dist = dc + (dtg - dc) * a;
  out.eye = out.center + m.col(2) * dist;  // col(2) = -forward
  out.up = m.col(1);
  return out;
}

Eigen::Vector3d meanPoint(const std::vector<Eigen::Vector3f>& pts) {
  Eigen::Vector3d s = Eigen::Vector3d::Zero();
  if (pts.empty()) return s;
  for (const auto& p : pts) s += p.cast<double>();
  return s / double(pts.size());
}

}  // namespace fox::app
