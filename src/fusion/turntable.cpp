#include "fusion/turntable.h"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace fox::fusion {

TurntableConstraint TurntableConstraint::fromPlane(const BasePlane& plane, const TurntableParams& p) {
  TurntableConstraint c;
  c.origin = plane.origin;
  c.normal = plane.normal.normalized();
  c.tolUp = p.tolUpMm;
  c.tolDown = p.tolDownMm;
  c.radius = p.radiusMm;
  return c;
}

void TurntableConstraint::heightRadial(const Eigen::Vector3d& p, double& h, double& radial) const {
  const Eigen::Vector3d d = p - origin;
  h = d.dot(normal);
  radial = std::sqrt(std::max(0.0, d.squaredNorm() - h * h));  // = |sin(acos(h/|d|)) |d|| of the factory
}

bool TurntableConstraint::reject(const Eigen::Vector3f& p) const {
  if (!p.allFinite()) return true;
  double h, radial;
  heightRadial(p.cast<double>(), h, radial);
  const bool outsideSlab = h >= tolUp || h <= tolDown;
  return !(outsideSlab && radial <= radius);
}

TurntableConstraint TurntableConstraint::transformed(const Mat4& T) const {
  TurntableConstraint c = *this;
  c.origin = T.topLeftCorner<3, 3>() * origin + T.topRightCorner<3, 1>();
  c.normal = T.topLeftCorner<3, 3>() * normal;
  return c;
}

int applyConstraintToMaps(const TurntableConstraint& c, const cv::Mat& vmap, cv::Mat& nmap, cv::Mat& depth) {
  int removed = 0;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (int y = 0; y < depth.rows; ++y) {
    float* d = depth.ptr<float>(y);
    const cv::Vec3f* v = vmap.ptr<cv::Vec3f>(y);
    cv::Vec3f* n = nmap.ptr<cv::Vec3f>(y);
    for (int x = 0; x < depth.cols; ++x) {
      if (!(d[x] > 0)) continue;
      if (c.reject(Eigen::Vector3f(v[x][0], v[x][1], v[x][2]))) {
        n[x] = cv::Vec3f(nan, nan, nan);
        d[x] = 0;
        ++removed;
      }
    }
  }
  return removed;
}

std::vector<uint8_t> keepMask(const TurntableConstraint& c, const std::vector<Eigen::Vector3f>& points) {
  std::vector<uint8_t> keep(points.size());
  for (size_t i = 0; i < points.size(); ++i) keep[i] = c.reject(points[i]) ? 0 : 1;
  return keep;
}

size_t deleteExcess(const TurntableConstraint& c, Cloud& cloud) {
  const size_t before = cloud.size();
  const auto keep = keepMask(c, cloud.points);
  compactByMask(cloud.points, keep);
  compactByMask(cloud.normals, keep);
  compactByMask(cloud.colors, keep);
  return before - cloud.size();
}

size_t deleteExcess(const TurntableConstraint& c, std::vector<Eigen::Vector3f>& points) {
  const size_t before = points.size();
  compactByMask(points, keepMask(c, points));
  return before - points.size();
}

TurntableConstraint constraintInWorld(const TurntableConstraint& constraintB, const Mat4& poseB) {
  return constraintB.transformed(poseB);
}

// ---------------------------------------------------------------- base-plane detection

const char* basePlaneStatusName(BasePlaneStatus s) {
  switch (s) {
    case BasePlaneStatus::Ok: return "ok";
    case BasePlaneStatus::TooFewPoints: return "too_few_points";
    case BasePlaneStatus::NoPlane: return "no_plane";
    case BasePlaneStatus::TooFewInliers: return "too_few_inliers";
    case BasePlaneStatus::LineDegenerate: return "line_degenerate";
    case BasePlaneStatus::EdgeOn: return "edge_on";
    case BasePlaneStatus::ObjectBelow: return "object_below";
  }
  return "unknown";
}

namespace {

struct PlaneFit {
  Eigen::Vector3d centroid = Eigen::Vector3d::Zero(), normal = Eigen::Vector3d::UnitZ();
  double lineRatio = 0;
  bool ok = false;
};

PlaneFit pcaFit(const std::vector<Eigen::Vector3d>& pts, const std::vector<int>& idx) {
  PlaneFit f;
  if (idx.size() < 3) return f;
  Eigen::Vector3d m = Eigen::Vector3d::Zero();
  for (int i : idx) m += pts[i];
  m /= static_cast<double>(idx.size());
  Eigen::Matrix3d C = Eigen::Matrix3d::Zero();
  for (int i : idx) {
    const Eigen::Vector3d d = pts[i] - m;
    C += d * d.transpose();
  }
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(C);  // eigenvalues ascending
  const Eigen::Vector3d ev = es.eigenvalues();
  f.centroid = m;
  f.normal = es.eigenvectors().col(0).normalized();
  f.lineRatio = ev[2] > 0 ? ev[1] / ev[2] : 0;
  f.ok = true;
  return f;
}

}  // namespace

BasePlaneResult fitBasePlane(const std::vector<Eigen::Vector3f>& points, const BasePlaneParams& p) {
  BasePlaneResult r;
  // Subsample finite points.
  std::vector<Eigen::Vector3d> pts;
  const size_t stride = std::max<size_t>(1, points.size() / std::max(1, p.maxPoints));
  for (size_t i = 0; i < points.size(); i += stride)
    if (points[i].allFinite()) pts.push_back(points[i].cast<double>());
  r.total = static_cast<int>(pts.size());
  if (pts.size() < 3 || r.total < p.minInliers) return r;

  // RANSAC.
  std::mt19937 rng(p.seed);
  std::uniform_int_distribution<int> pick(0, r.total - 1);
  int best = 0;
  Eigen::Vector3d bestN = Eigen::Vector3d::Zero(), bestO = Eigen::Vector3d::Zero();
  for (int it = 0; it < p.iterations; ++it) {
    const int a = pick(rng), b = pick(rng), c = pick(rng);
    if (a == b || b == c || a == c) continue;
    Eigen::Vector3d n = (pts[b] - pts[a]).cross(pts[c] - pts[a]);
    const double len = n.norm();
    if (len < 1e-6) continue;
    n /= len;
    int count = 0;
    for (const auto& q : pts)
      if (std::abs((q - pts[a]).dot(n)) < p.inlierTolMm) ++count;
    if (count > best) {
      best = count;
      bestN = n;
      bestO = pts[a];
    }
  }
  if (best < 3) {
    r.status = BasePlaneStatus::NoPlane;
    return r;
  }

  // PCA refits of the inliers.
  PlaneFit fit;
  Eigen::Vector3d n = bestN, o = bestO;
  std::vector<int> idx;
  for (int round = 0; round < 4; ++round) {
    idx.clear();
    for (int i = 0; i < r.total; ++i)
      if (std::abs((pts[i] - o).dot(n)) < p.inlierTolMm) idx.push_back(i);
    fit = pcaFit(pts, idx);
    if (!fit.ok) {
      r.status = BasePlaneStatus::NoPlane;
      return r;
    }
    n = fit.normal;
    o = fit.centroid;
  }
  r.inliers = static_cast<int>(idx.size());
  r.lineRatio = fit.lineRatio;
  if (n.z() > 0) n = -n;  // factory orientation: n.z <= 0 (camera side)
  r.plane.origin = o;
  r.plane.normal = n;
  double sq = 0;
  for (int i : idx) sq += std::pow((pts[i] - o).dot(n), 2);
  r.rmsMm = std::sqrt(sq / idx.size());

  if (r.inliers < p.minInliers || r.inliers < p.minInlierFraction * r.total) {
    r.status = BasePlaneStatus::TooFewInliers;
    return r;
  }
  if (r.lineRatio < p.minLineRatio) {
    r.status = BasePlaneStatus::LineDegenerate;
    return r;
  }
  if (std::abs(n.z()) < p.minViewCos) {
    r.status = BasePlaneStatus::EdgeOn;
    return r;
  }
  int above = 0, other = 0;
  for (const auto& q : pts) {
    const double h = (q - o).dot(n);
    if (std::abs(h) < p.inlierTolMm) continue;
    ++other;
    if (h > 0) ++above;
  }
  r.aboveFraction = other > 0 ? static_cast<double>(above) / other : 1.0;
  if (r.aboveFraction < p.minAboveFraction) {
    r.status = BasePlaneStatus::ObjectBelow;
    return r;
  }
  r.status = BasePlaneStatus::Ok;
  return r;
}

BasePlaneResult fitBasePlaneFactory(const std::vector<Eigen::Vector3f>& points, double inlierTolMm) {
  BasePlaneResult r;
  size_t finite = 0;
  for (const auto& q : points) finite += q.allFinite() ? 1 : 0;
  const size_t stride = finite > 15000 ? static_cast<size_t>(static_cast<double>(finite) / 15000.0 + 0.5) : 1;
  std::vector<Eigen::Vector3d> pts;
  size_t k = 0;
  for (const auto& q : points) {
    if (!q.allFinite()) continue;
    if (k++ % stride == 0) pts.push_back(q.cast<double>());
  }
  r.total = static_cast<int>(pts.size());
  if (pts.size() < 10) return r;  // status TooFewPoints
  std::vector<int> idx(pts.size());
  for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int>(i);
  const PlaneFit fit = pcaFit(pts, idx);
  r.lineRatio = fit.lineRatio;
  if (!fit.ok || fit.lineRatio < 0.01) {
    r.status = BasePlaneStatus::LineDegenerate;
    return r;
  }
  Eigen::Vector3d n = fit.normal;
  if (n.z() > 0) n = -n;
  r.plane.origin = fit.centroid;
  r.plane.normal = n;
  double sq = 0;
  int above = 0, other = 0;
  for (const auto& q : pts) {
    const double h = (q - fit.centroid).dot(n);
    if (std::abs(h) < inlierTolMm) {
      ++r.inliers;
      sq += h * h;
    } else {
      ++other;
      if (h > 0) ++above;
    }
  }
  r.rmsMm = r.inliers > 0 ? std::sqrt(sq / r.inliers) : 0;
  r.aboveFraction = other > 0 ? static_cast<double>(above) / other : 1.0;
  r.status = BasePlaneStatus::Ok;
  return r;
}

}  // namespace fox::fusion
