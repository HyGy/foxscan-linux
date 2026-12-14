// Synthetic RGB-D data for the fusion tests: a textured height field ray-cast from known camera poses, and a
// z-buffer rasteriser for warping real one-shot meshes with a known rigid motion.
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "fusion/frame.h"

namespace fox::fusion::test {

// Cameras of the Fox RGB-D outputs (K_B/8 and K_B/4 of a typical calibration, fx ~ 2700 at 1280x720).
inline Camera camLo() { return {160, 90, 337.5, 337.5, 79.5, 44.5}; }
inline Camera camHi() { return {320, 180, 675.0, 675.0, 159.5, 89.5}; }

// Height field z = z0 + h(x, y) (world mm, the first camera looks along +z) with a blob texture.
class Scene {
 public:
  explicit Scene(unsigned seed = 7, double z0 = 300, double extent = 320, bool flat = false)
      : z0_(z0), extent_(extent), flat_(flat) {
    // Blob texture pre-rendered on a 0.25 mm grid over [-extent, extent]^2.
    const int n = static_cast<int>(2 * extent / kCell) + 1;
    tex_ = cv::Mat(n, n, CV_32F, cv::Scalar(120));
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> pos(-extent, extent), sig(1.5, 5.0), amp(-90, 90);
    const int count = static_cast<int>(extent * extent / 60);
    for (int i = 0; i < count; ++i) {
      const double bx = pos(rng), by = pos(rng), s = sig(rng), a = amp(rng);
      const int r = static_cast<int>(4 * s / kCell);
      const int cx = static_cast<int>((bx + extent) / kCell), cy = static_cast<int>((by + extent) / kCell);
      for (int y = std::max(0, cy - r); y <= std::min(n - 1, cy + r); ++y)
        for (int x = std::max(0, cx - r); x <= std::min(n - 1, cx + r); ++x) {
          const double dx = x * kCell - extent - bx, dy = y * kCell - extent - by;
          tex_.at<float>(y, x) += static_cast<float>(a * std::exp(-0.5 * (dx * dx + dy * dy) / (s * s)));
        }
    }
  }
  double height(double x, double y) const {
    if (flat_) return z0_;
    return z0_ + 8 * std::sin(x / 13) * std::cos(y / 17) + 5 * std::sin((x + y) / 23);
  }
  double texture(double x, double y) const {
    const double gx = (x + extent_) / kCell, gy = (y + extent_) / kCell;
    const int ix = static_cast<int>(std::floor(gx)), iy = static_cast<int>(std::floor(gy));
    if (ix < 0 || iy < 0 || ix + 1 >= tex_.cols || iy + 1 >= tex_.rows) return 120;
    const double ax = gx - ix, ay = gy - iy;
    const double v = (1 - ay) * ((1 - ax) * tex_.at<float>(iy, ix) + ax * tex_.at<float>(iy, ix + 1)) +
                     ay * ((1 - ax) * tex_.at<float>(iy + 1, ix) + ax * tex_.at<float>(iy + 1, ix + 1));
    return std::clamp(v, 0.0, 255.0);
  }

  // Renders depth (camera z, mm) and BGR colour for a camera with pose cam -> world. Pixels whose hit is outside
  // `valid` (|x|, |y| < limit) get depth 0.
  void render(const Mat4& pose, const Camera& c, cv::Mat& depth, cv::Mat& color, double limit = 1e9) const {
    depth.create(c.height, c.width, CV_32F);
    color.create(c.height, c.width, CV_8UC3);
    const Eigen::Matrix3d R = pose.topLeftCorner<3, 3>();
    const Eigen::Vector3d o = pose.topRightCorner<3, 1>();
    for (int v = 0; v < c.height; ++v)
      for (int u = 0; u < c.width; ++u) {
        const Eigen::Vector3d d = R * Eigen::Vector3d((u - c.cx) / c.fx, (v - c.cy) / c.fy, 1.0);
        auto f = [&](double s) {
          const Eigen::Vector3d p = o + s * d;
          return p.z() - height(p.x(), p.y());
        };
        double lo = 100, hi = 600;
        float z = 0;
        uint8_t g = 0;
        if (f(lo) < 0 && f(hi) > 0) {
          for (int k = 0; k < 50; ++k) {
            const double m = 0.5 * (lo + hi);
            (f(m) < 0 ? lo : hi) = m;
          }
          const double s = 0.5 * (lo + hi);
          const Eigen::Vector3d p = o + s * d;
          if (std::abs(p.x()) < limit && std::abs(p.y()) < limit) {
            z = static_cast<float>(s);
            g = static_cast<uint8_t>(texture(p.x(), p.y()));
          }
        }
        depth.at<float>(v, u) = z;
        color.at<cv::Vec3b>(v, u) = cv::Vec3b(g, g, g);
      }
  }

  FrameInput frame(const Mat4& pose, double limit = 1e9) const {
    FrameInput in;
    render(pose, camLo(), in.depthLo, in.colorLo, limit);
    render(pose, camHi(), in.depthHi, in.colorHi, limit);
    return in;
  }

 private:
  static constexpr double kCell = 0.25;
  cv::Mat tex_;
  double z0_, extent_;
  bool flat_;
};

inline Mat4 makePose(double rx, double ry, double rz, double tx, double ty, double tz) {
  constexpr double d = M_PI / 180.0;
  Mat4 T = Mat4::Identity();
  T.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(rz * d, Eigen::Vector3d::UnitZ()) *
                             Eigen::AngleAxisd(ry * d, Eigen::Vector3d::UnitY()) *
                             Eigen::AngleAxisd(rx * d, Eigen::Vector3d::UnitX()))
                                .toRotationMatrix();
  T.topRightCorner<3, 1>() = Eigen::Vector3d(tx, ty, tz);
  return T;
}

inline double transError(const Mat4& a, const Mat4& b) {
  return (a.topRightCorner<3, 1>() - b.topRightCorner<3, 1>()).norm();
}
inline double rotErrorDeg(const Mat4& a, const Mat4& b) {
  const Eigen::Matrix3d R = a.topLeftCorner<3, 3>().transpose() * b.topLeftCorner<3, 3>();
  return Eigen::AngleAxisd(R).angle() * 180.0 / M_PI;
}

// Z-buffer rasterisation of a triangle mesh given in the camera frame (mm) into a depth image (0 = empty).
inline cv::Mat rasterise(const std::vector<Eigen::Vector3d>& v, const std::vector<cv::Vec3i>& tris, const Camera& c) {
  cv::Mat depth(c.height, c.width, CV_32F, cv::Scalar(0));
  std::vector<Eigen::Vector2d> px(v.size());
  for (size_t i = 0; i < v.size(); ++i)
    px[i] = {c.fx * v[i].x() / v[i].z() + c.cx, c.fy * v[i].y() / v[i].z() + c.cy};
  for (const cv::Vec3i& t : tris) {
    const Eigen::Vector2d &a = px[t[0]], &b = px[t[1]], &d = px[t[2]];
    const double area = (b.x() - a.x()) * (d.y() - a.y()) - (b.y() - a.y()) * (d.x() - a.x());
    if (std::abs(area) < 1e-12) continue;
    const int x0 = std::max(0, static_cast<int>(std::floor(std::min({a.x(), b.x(), d.x()}))));
    const int x1 = std::min(c.width - 1, static_cast<int>(std::ceil(std::max({a.x(), b.x(), d.x()}))));
    const int y0 = std::max(0, static_cast<int>(std::floor(std::min({a.y(), b.y(), d.y()}))));
    const int y1 = std::min(c.height - 1, static_cast<int>(std::ceil(std::max({a.y(), b.y(), d.y()}))));
    for (int y = y0; y <= y1; ++y)
      for (int x = x0; x <= x1; ++x) {
        const double w1 = ((x - a.x()) * (d.y() - a.y()) - (y - a.y()) * (d.x() - a.x())) / area;
        const double w2 = ((b.x() - a.x()) * (y - a.y()) - (b.y() - a.y()) * (x - a.x())) / area;
        const double w0 = 1 - w1 - w2;
        if (w0 < 0 || w1 < 0 || w2 < 0) continue;
        // Perspective-correct depth: interpolate 1/z.
        const double iz = w0 / v[t[0]].z() + w1 / v[t[1]].z() + w2 / v[t[2]].z();
        const float z = static_cast<float>(1.0 / iz);
        float& dst = depth.at<float>(y, x);
        if (dst == 0 || z < dst) dst = z;
      }
  }
  return depth;
}

// Colour seen by a camera with pose `rel` (new camera -> original camera) given the original image: pixels with
// depth are reprojected exactly, the others through the plane at the median depth.
inline cv::Mat warpColor(const cv::Mat& src, const cv::Mat& depthNew, const Mat4& rel, const Camera& c) {
  std::vector<float> zs;
  for (int y = 0; y < depthNew.rows; ++y)
    for (int x = 0; x < depthNew.cols; ++x)
      if (depthNew.at<float>(y, x) > 0) zs.push_back(depthNew.at<float>(y, x));
  float zMed = 300;
  if (!zs.empty()) {
    std::nth_element(zs.begin(), zs.begin() + zs.size() / 2, zs.end());
    zMed = zs[zs.size() / 2];
  }
  cv::Mat mx(depthNew.size(), CV_32F), my(depthNew.size(), CV_32F);
  const Eigen::Matrix3d R = rel.topLeftCorner<3, 3>();
  const Eigen::Vector3d t = rel.topRightCorner<3, 1>();
  for (int y = 0; y < depthNew.rows; ++y)
    for (int x = 0; x < depthNew.cols; ++x) {
      float z = depthNew.at<float>(y, x);
      if (z <= 0) z = zMed;
      const Eigen::Vector3d p = R * Eigen::Vector3d((x - c.cx) / c.fx * z, (y - c.cy) / c.fy * z, z) + t;
      mx.at<float>(y, x) = static_cast<float>(c.fx * p.x() / p.z() + c.cx);
      my.at<float>(y, x) = static_cast<float>(c.fy * p.y() / p.z() + c.cy);
    }
  cv::Mat out;
  cv::remap(src, out, mx, my, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
  return out;
}

}  // namespace fox::fusion::test
