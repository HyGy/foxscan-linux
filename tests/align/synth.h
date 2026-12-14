// Synthetic scan generator for the alignment tests/bench: an asymmetric star-shaped blob (radius ~100 mm) seen from
// several directions with back-face culling, a random rigid pose per view, normal-direction noise and outliers.
#pragma once
#include <cmath>
#include <random>
#include <vector>

#include <Eigen/Geometry>

#include "align/align.h"

namespace fox::align::testing {

inline double bump(const Eigen::Vector3d& d, const Eigen::Vector3d& c, double amp, double sigma) {
  const double a = std::acos(std::clamp(d.dot(c.normalized()), -1.0, 1.0));
  return amp * std::exp(-a * a / (2 * sigma * sigma));
}

// Irregular (no near-symmetry): low-order waves plus a few protrusions and a dent, so that partial views are not
// interchangeable (a plain near-sphere makes opposite caps look identical to any registration).
inline double blobRadius(const Eigen::Vector3d& d) {
  const double th = std::acos(std::clamp(d.z(), -1.0, 1.0)), ph = std::atan2(d.y(), d.x());
  double k = 1 + 0.2 * std::sin(3 * th) * std::cos(2 * ph) + 0.12 * std::cos(5 * ph + th) + 0.1 * d.x();
  k += bump(d, {1, 0.3, 0.2}, 0.5, 0.35) + bump(d, {-0.5, 0.8, 0.1}, 0.4, 0.3) + bump(d, {0.2, -0.9, 0.4}, -0.3, 0.3) +
       bump(d, {-0.3, -0.4, -0.85}, 0.45, 0.4) + bump(d, {-1, -0.2, 0.5}, 0.35, 0.25);
  return 100.0 * k;
}

inline double blobF(const Eigen::Vector3d& p) {
  const double l = p.norm();
  return l / blobRadius(p / l) - 1.0;
}

struct Model {
  std::vector<Eigen::Vector3d> pts, nrm;
};

// ~n points on the blob (Fibonacci sphere), normals from the implicit gradient.
inline Model makeModel(int n) {
  Model m;
  const double ga = M_PI * (3 - std::sqrt(5.0));
  for (int i = 0; i < n; ++i) {
    const double z = 1 - 2.0 * (i + 0.5) / n, r = std::sqrt(1 - z * z), a = ga * i;
    const Eigen::Vector3d d(r * std::cos(a), r * std::sin(a), z);
    const Eigen::Vector3d p = d * blobRadius(d);
    Eigen::Vector3d g;
    const double h = 1e-3;
    for (int k = 0; k < 3; ++k) {
      Eigen::Vector3d e = Eigen::Vector3d::Zero();
      e[k] = h;
      g[k] = blobF(p + e) - blobF(p - e);
    }
    m.pts.push_back(p);
    m.nrm.push_back(g.normalized());
  }
  return m;
}

struct ViewSpec {
  Eigen::Vector3d dir;  // viewing direction (from the object towards the camera), unit
  double cosMin = 0.2;  // visible if n . dir > cosMin
};

struct View {
  PointSet scan;
  Mat4 pose;  // model -> scan coordinates (ground truth)
};

inline Mat4 randomPose(std::mt19937& rng, double maxTrans = 100) {
  std::uniform_real_distribution<double> u(-1, 1);
  Eigen::Vector3d ax(u(rng), u(rng), u(rng));
  ax.normalize();
  Mat4 T = Mat4::Identity();
  T.topLeftCorner<3, 3>() = Eigen::AngleAxisd(M_PI * u(rng), ax).toRotationMatrix();
  T.topRightCorner<3, 1>() = Eigen::Vector3d(u(rng), u(rng), u(rng)) * maxTrans;
  return T;
}

inline View makeView(const Model& m, const ViewSpec& v, std::mt19937& rng, double noiseMm, double outlierFrac,
                     bool randomisePose = true) {
  View out;
  out.pose = randomisePose ? randomPose(rng) : Mat4::Identity();
  const Eigen::Matrix3d R = out.pose.topLeftCorner<3, 3>();
  const Eigen::Vector3d t = out.pose.topRightCorner<3, 1>();
  std::normal_distribution<double> g(0, noiseMm);
  std::uniform_real_distribution<double> u(-130, 130);
  for (size_t i = 0; i < m.pts.size(); ++i) {
    if (m.nrm[i].dot(v.dir) <= v.cosMin) continue;
    const Eigen::Vector3d p = m.pts[i] + m.nrm[i] * g(rng);
    out.scan.points.emplace_back((R * p + t).cast<float>());
    out.scan.normals.emplace_back((R * m.nrm[i]).cast<float>());
  }
  const size_t nOut = static_cast<size_t>(outlierFrac * out.scan.points.size());
  for (size_t i = 0; i < nOut; ++i) {
    const Eigen::Vector3d p(u(rng), u(rng), u(rng));
    out.scan.points.emplace_back((R * p + t).cast<float>());
    out.scan.normals.emplace_back((R * Eigen::Vector3d(u(rng), u(rng), u(rng)).normalized()).cast<float>());
  }
  return out;
}

inline Eigen::Vector3d dirAt(double azimuthDeg, double elevDeg = 0) {
  const double a = azimuthDeg * M_PI / 180, e = elevDeg * M_PI / 180;
  return {std::cos(e) * std::cos(a), std::cos(e) * std::sin(a), std::sin(e)};
}

// Accuracy of an estimated scan->reference transform against ground truth: gt = pose_ref * pose_i^-1.
// Returns rotation error (deg) and the RMS displacement (mm) of the model points.
struct Err {
  double rotDeg = 0, rmsMm = 0;
};
inline Err poseError(const Mat4& est, const Mat4& poseRef, const Mat4& poseI, const Model& m) {
  const Mat4 gt = poseRef * poseI.inverse();
  const Mat4 d = gt.inverse() * est;  // identity when exact
  Err e;
  const double c = std::clamp((d.topLeftCorner<3, 3>().trace() - 1) / 2, -1.0, 1.0);
  e.rotDeg = std::acos(c) * 180 / M_PI;
  double ss = 0;
  // evaluate where the scan sits in the reference frame
  for (const auto& p : m.pts) {
    const Eigen::Vector3d q = (poseI.topLeftCorner<3, 3>() * p + poseI.topRightCorner<3, 1>());
    const Eigen::Vector3d a = est.topLeftCorner<3, 3>() * q + est.topRightCorner<3, 1>();
    const Eigen::Vector3d b = gt.topLeftCorner<3, 3>() * q + gt.topRightCorner<3, 1>();
    ss += (a - b).squaredNorm();
  }
  e.rmsMm = std::sqrt(ss / m.pts.size());
  return e;
}

}  // namespace fox::align::testing
