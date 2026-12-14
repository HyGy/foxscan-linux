#include "app/plane_tool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>

#include <Eigen/Eigenvalues>

namespace fox::app::edit {

namespace {

struct Fit3 {
  Eigen::Vector3d centroid = Eigen::Vector3d::Zero(), normal = Eigen::Vector3d::UnitZ();
  bool ok = false;
};

Fit3 pca(const std::vector<Eigen::Vector3d>& pts, const std::vector<int>& idx) {
  Fit3 f;
  if (idx.size() < 3) return f;
  Eigen::Vector3d m = Eigen::Vector3d::Zero();
  for (int i : idx) m += pts[size_t(i)];
  m /= double(idx.size());
  Eigen::Matrix3d C = Eigen::Matrix3d::Zero();
  for (int i : idx) {
    const Eigen::Vector3d d = pts[size_t(i)] - m;
    C += d * d.transpose();
  }
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(C);
  f.centroid = m;
  f.normal = es.eigenvectors().col(0).normalized();
  f.ok = true;
  return f;
}

// In-plane principal axes and sizes of the inliers (indices into pts); `extent` = 2 sqrt(3 lambda) (width of a uniform strip).
void inPlaneShape(const std::vector<Eigen::Vector3d>& pts, const std::vector<int>& idx, const Eigen::Vector3d& o, const Eigen::Vector3d& n,
                  double* extU, double* extV) {
  const Eigen::Vector3d u0 = n.cross(std::abs(n.x()) < 0.9 ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY()).normalized();
  const Eigen::Vector3d v0 = n.cross(u0).normalized();
  Eigen::Vector2d m = Eigen::Vector2d::Zero();
  for (int i : idx) m += Eigen::Vector2d((pts[size_t(i)] - o).dot(u0), (pts[size_t(i)] - o).dot(v0));
  m /= double(std::max<size_t>(1, idx.size()));
  Eigen::Matrix2d C = Eigen::Matrix2d::Zero();
  for (int i : idx) {
    const Eigen::Vector2d d = Eigen::Vector2d((pts[size_t(i)] - o).dot(u0), (pts[size_t(i)] - o).dot(v0)) - m;
    C += d * d.transpose();
  }
  C /= double(std::max<size_t>(1, idx.size()));
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(C);
  *extU = 2.0 * std::sqrt(3.0 * std::max(0.0, es.eigenvalues()[1]));
  *extV = 2.0 * std::sqrt(3.0 * std::max(0.0, es.eigenvalues()[0]));
}

// Positive = kept side. Orients `n` towards the cameras, else towards the side with most points.
Eigen::Vector3d orientNormal(const Eigen::Vector3d& o, Eigen::Vector3d n, const std::vector<Eigen::Vector3f>& cameras,
                             const std::vector<Eigen::Vector3d>* points, double tol) {
  if (!cameras.empty()) {
    double s = 0;
    for (const auto& c : cameras) s += (c.cast<double>() - o).dot(n);
    if (s < 0) n = -n;
    return n;
  }
  if (points) {
    size_t above = 0, other = 0;
    for (const auto& q : *points) {
      const double h = (q - o).dot(n);
      if (std::abs(h) < tol) continue;
      ++other;
      if (h > 0) ++above;
    }
    if (above * 2 < other) n = -n;
  }
  return n;
}

}  // namespace

void fillPlaneRect(PlaneFit& f, const std::vector<Eigen::Vector3f>& points, double tolMm) {
  const Eigen::Vector3d n = f.normal.normalized();
  const Eigen::Vector3d u = n.cross(std::abs(n.x()) < 0.9 ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY()).normalized();
  const Eigen::Vector3d v = n.cross(u).normalized();
  const size_t stride = std::max<size_t>(1, points.size() / 60000);
  // principal in-plane axes of the inliers
  std::vector<Eigen::Vector2d> q;
  double sq = 0;
  size_t total = 0;
  for (size_t i = 0; i < points.size(); i += stride) {
    if (!points[i].allFinite()) continue;
    ++total;
    const Eigen::Vector3d d = points[i].cast<double>() - f.origin;
    const double h = d.dot(n);
    if (std::abs(h) >= tolMm) continue;
    q.emplace_back(d.dot(u), d.dot(v));
    sq += h * h;
  }
  f.total = int(total);
  f.inliers = int(q.size());
  f.rmsMm = q.empty() ? 0 : std::sqrt(sq / double(q.size()));
  f.axisU = u;
  f.axisV = v;
  if (q.size() < 3) {
    f.centre = f.origin;
    f.halfU = f.halfV = 50;
    return;
  }
  Eigen::Vector2d m = Eigen::Vector2d::Zero();
  for (const auto& e : q) m += e;
  m /= double(q.size());
  Eigen::Matrix2d C = Eigen::Matrix2d::Zero();
  for (const auto& e : q) C += (e - m) * (e - m).transpose();
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(C);
  const Eigen::Vector2d a0 = es.eigenvectors().col(1), a1 = es.eigenvectors().col(0);
  const Eigen::Vector3d U = (u * a0.x() + v * a0.y()).normalized(), V = n.cross(U).normalized();
  double u0 = 1e300, u1 = -1e300, v0 = 1e300, v1 = -1e300;
  for (const auto& e : q) {
    const double pu = e.dot(a0), pv = e.dot(a1);
    u0 = std::min(u0, pu);
    u1 = std::max(u1, pu);
    v0 = std::min(v0, pv);
    v1 = std::max(v1, pv);
  }
  // plane coordinates (u, v) -> world: origin + u*U0 + v*V0 with the in-plane basis rotated to the principal axes
  const Eigen::Vector3d c2 = f.origin + u * (a0.x() * 0.5 * (u0 + u1) + a1.x() * 0.5 * (v0 + v1)) + v * (a0.y() * 0.5 * (u0 + u1) + a1.y() * 0.5 * (v0 + v1));
  f.axisU = U;
  f.axisV = V;
  f.centre = c2;
  f.halfU = 0.5 * (u1 - u0) * 1.03;
  f.halfV = 0.5 * (v1 - v0) * 1.03;
}

PlaneFit flippedPlane(const PlaneFit& f) {
  PlaneFit r = f;
  r.normal = -f.normal;
  r.axisV = -f.axisV;  // keep U x V = normal
  r.aboveFraction = 1.0 - f.aboveFraction;
  return r;
}

PlaneFit planeFromPoints(const Eigen::Vector3d& a, const Eigen::Vector3d& b, const Eigen::Vector3d& c, const std::vector<Eigen::Vector3f>& points,
                         const std::vector<Eigen::Vector3f>& cameras, double tolMm, bool flip) {
  PlaneFit f;
  Eigen::Vector3d n = (b - a).cross(c - a);
  const double len = n.norm();
  const double longest = std::max({(b - a).norm(), (c - a).norm(), (c - b).norm()});
  if (!(len > 1e-9) || len < 0.05 * longest * longest) {  // collinear or a needle (smallest angle < ~3 degrees)
    f.status = fox::fusion::BasePlaneStatus::LineDegenerate;
    return f;
  }
  n /= len;
  f.origin = (a + b + c) / 3.0;
  std::vector<Eigen::Vector3d> sample;
  if (cameras.empty()) {
    const size_t stride = std::max<size_t>(1, points.size() / 30000);
    for (size_t i = 0; i < points.size(); i += stride)
      if (points[i].allFinite()) sample.push_back(points[i].cast<double>());
  }
  n = orientNormal(f.origin, n, cameras, cameras.empty() ? &sample : nullptr, tolMm);
  if (flip) n = -n;
  f.normal = n;
  fillPlaneRect(f, points, tolMm);
  // fraction of the other points on the kept side
  const size_t stride = std::max<size_t>(1, points.size() / 60000);
  size_t above = 0, other = 0;
  for (size_t i = 0; i < points.size(); i += stride) {
    if (!points[i].allFinite()) continue;
    const double h = (points[i].cast<double>() - f.origin).dot(n);
    if (std::abs(h) < tolMm) continue;
    ++other;
    if (h > 0) ++above;
  }
  f.aboveFraction = other ? double(above) / double(other) : 1.0;
  // make sure the picked points are inside the drawn rectangle
  for (const Eigen::Vector3d& p : {a, b, c}) {
    const Eigen::Vector3d d = p - f.centre;
    f.halfU = std::max(f.halfU, std::abs(d.dot(f.axisU)) * 1.1);
    f.halfV = std::max(f.halfV, std::abs(d.dot(f.axisV)) * 1.1);
  }
  f.ok = true;
  f.status = fox::fusion::BasePlaneStatus::Ok;
  return f;
}

PlaneSearchResult findPlaneCandidates(const std::vector<Eigen::Vector3f>& points, const std::vector<Eigen::Vector3f>& cameras,
                                      const PlaneSearchParams& p) {
  const auto t0 = std::chrono::steady_clock::now();
  PlaneSearchResult res;
  std::vector<Eigen::Vector3d> pts;
  const size_t stride = std::max<size_t>(1, points.size() / size_t(std::max(1, p.maxPoints)));
  for (size_t i = 0; i < points.size(); i += stride)
    if (points[i].allFinite()) pts.push_back(points[i].cast<double>());
  res.sampled = int(pts.size());
  const int total = int(pts.size());
  const int minInliers = std::max(30, int(p.minInlierFraction * total));
  if (total < minInliers) return res;

  std::vector<int> remaining(pts.size());
  for (size_t i = 0; i < remaining.size(); ++i) remaining[i] = int(i);
  std::mt19937 rng(p.seed);

  for (int cand = 0; cand < p.maxCandidates; ++cand) {
    const int n = int(remaining.size());
    if (n < minInliers) break;
    std::uniform_int_distribution<int> pick(0, n - 1);
    int best = 0;
    Eigen::Vector3d bestN = Eigen::Vector3d::Zero(), bestO = Eigen::Vector3d::Zero();
    for (int it = 0; it < p.iterations; ++it) {
      const int a = remaining[size_t(pick(rng))], b = remaining[size_t(pick(rng))], c = remaining[size_t(pick(rng))];
      if (a == b || b == c || a == c) continue;
      Eigen::Vector3d nn = (pts[size_t(b)] - pts[size_t(a)]).cross(pts[size_t(c)] - pts[size_t(a)]);
      const double len = nn.norm();
      if (len < 1e-6) continue;
      nn /= len;
      int count = 0;
      for (int i : remaining)
        if (std::abs((pts[size_t(i)] - pts[size_t(a)]).dot(nn)) < p.inlierTolMm) ++count;
      if (count > best) {
        best = count;
        bestN = nn;
        bestO = pts[size_t(a)];
      }
    }
    if (best < minInliers) break;
    // least-squares refits of the inliers
    Eigen::Vector3d nn = bestN, oo = bestO;
    std::vector<int> idx;
    for (int round = 0; round < 4; ++round) {
      idx.clear();
      for (int i : remaining)
        if (std::abs((pts[size_t(i)] - oo).dot(nn)) < p.inlierTolMm) idx.push_back(i);
      const Fit3 f = pca(pts, idx);
      if (!f.ok) break;
      nn = f.normal;
      oo = f.centroid;
    }
    if (int(idx.size()) < minInliers) break;
    PlaneCandidate pc;
    double eu = 0, ev = 0;
    inPlaneShape(pts, idx, oo, nn, &eu, &ev);
    pc.extentU = eu;
    pc.extentV = ev;
    pc.fit.origin = oo;
    pc.fit.normal = orientNormal(oo, nn, cameras, &pts, p.inlierTolMm);
    double sq = 0;
    for (int i : idx) sq += std::pow((pts[size_t(i)] - oo).dot(pc.fit.normal), 2);
    pc.thicknessMm = std::sqrt(sq / double(idx.size()));
    // remove the inliers from the remaining set whether or not the plane is large enough (a thin strip is not searched again)
    std::vector<int> next;
    next.reserve(remaining.size());
    size_t k = 0;
    std::sort(idx.begin(), idx.end());
    for (int i : remaining) {
      while (k < idx.size() && idx[k] < i) ++k;
      if (k < idx.size() && idx[k] == i) continue;
      next.push_back(i);
    }
    remaining.swap(next);
    if (std::min(eu, ev) < p.minExtentMm) {  // a line-like or small patch: not a candidate
      --cand;
      if (remaining.size() < size_t(minInliers)) break;
      continue;
    }
    // statistics against ALL points
    size_t above = 0, other = 0;
    for (const auto& q : pts) {
      const double h = (q - oo).dot(pc.fit.normal);
      if (std::abs(h) < p.inlierTolMm) continue;
      ++other;
      if (h > 0) ++above;
    }
    pc.aboveFraction = other ? double(above) / double(other) : 1.0;
    pc.fit.aboveFraction = pc.aboveFraction;
    if (!cameras.empty()) {
      double s = 0;
      for (const auto& c : cameras) s += (c.cast<double>() - oo).dot(pc.fit.normal);
      pc.cameraDistMm = s / double(cameras.size());
    }
    pc.fit.ok = true;
    pc.fit.status = fox::fusion::BasePlaneStatus::Ok;
    fillPlaneRect(pc.fit, points, p.inlierTolMm);
    pc.fit.aboveFraction = pc.aboveFraction;
    {  // density of the inlier slab against the slabs on both sides (per mm): a sheet is a peak, a slice of a smooth surface is not
      size_t inSlab = 0, front = 0, back = 0;
      for (const auto& q : pts) {
        const double h = (q - oo).dot(pc.fit.normal);
        if (std::abs(h) < p.inlierTolMm) ++inSlab;
        else if (h >= p.inlierTolMm && h < 3 * p.inlierTolMm) ++front;
        else if (h <= -p.inlierTolMm && h > -3 * p.inlierTolMm) ++back;
      }
      pc.peakRatio = double(inSlab) / double(std::max<size_t>(1, std::max(front, back)));
    }
    pc.eligible = pc.aboveFraction >= p.minAboveFraction && pc.peakRatio >= p.minPeakRatio && (cameras.empty() || pc.cameraDistMm > 0);
    res.candidates.push_back(pc);
  }

  // The background: the eligible candidate farthest from the cameras among those with a comparable size.
  int bestEligibleInliers = 0;
  for (const auto& c : res.candidates)
    if (c.eligible) bestEligibleInliers = std::max(bestEligibleInliers, c.fit.inliers);
  for (size_t i = 0; i < res.candidates.size(); ++i) {
    const PlaneCandidate& c = res.candidates[i];
    if (!c.eligible || double(c.fit.inliers) < p.nearBestFraction * bestEligibleInliers) continue;
    if (res.chosen < 0) {
      res.chosen = int(i);
      continue;
    }
    const PlaneCandidate& b = res.candidates[size_t(res.chosen)];
    const double dc = cameras.empty() ? -c.fit.origin.dot(c.fit.normal) : c.cameraDistMm;
    const double db = cameras.empty() ? -b.fit.origin.dot(b.fit.normal) : b.cameraDistMm;
    if (dc > db) res.chosen = int(i);
  }
  if (res.chosen >= 0) {
    res.bestGuess = res.chosen;
  } else if (!res.candidates.empty()) {  // none is a background: report the candidate with the most points in front of it
    size_t bi = 0;
    for (size_t i = 1; i < res.candidates.size(); ++i)
      if (res.candidates[i].aboveFraction > res.candidates[bi].aboveFraction) bi = i;
    res.bestGuess = int(bi);
  }
  res.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

Eigen::Matrix4d orientToPlane(const Eigen::Vector3d& origin, const Eigen::Vector3d& normal, const Eigen::Vector3d& xyOrigin) {
  const Eigen::Vector3d z = normal.normalized();
  Eigen::Vector3d x = Eigen::Vector3d::UnitX() - z * z.x();
  if (x.norm() < 1e-6) x = Eigen::Vector3d::UnitY() - z * z.y();
  x.normalize();
  const Eigen::Vector3d y = z.cross(x);
  Eigen::Matrix3d R;
  R.row(0) = x.transpose();
  R.row(1) = y.transpose();
  R.row(2) = z.transpose();
  // xyOrigin is moved onto the plane first (so a point slightly off the plane still gives z = 0 for the plane)
  const Eigen::Vector3d o = xyOrigin - z * (xyOrigin - origin).dot(z);
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  T.topLeftCorner<3, 3>() = R;
  T.topRightCorner<3, 1>() = -R * o;
  return T;
}

}  // namespace fox::app::edit
