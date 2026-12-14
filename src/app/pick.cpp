#include "app/pick.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace fox::app::pick {

bool pixelRay(const edit::ScreenView& view, double px, double py, Ray* out) {
  const double nx = 2.0 * px / std::max(1, view.width) - 1.0;
  const double ny = 1.0 - 2.0 * py / std::max(1, view.height);
  Eigen::FullPivLU<Eigen::Matrix4d> lu(view.viewProj);
  if (!lu.isInvertible()) return false;
  const Eigen::Matrix4d inv = lu.inverse();
  Eigen::Vector4d n = inv * Eigen::Vector4d(nx, ny, -1.0, 1.0);
  Eigen::Vector4d f = inv * Eigen::Vector4d(nx, ny, 1.0, 1.0);
  if (std::abs(n.w()) < 1e-300 || std::abs(f.w()) < 1e-300) return false;
  const Eigen::Vector3d o = n.head<3>() / n.w(), e = f.head<3>() / f.w();
  Eigen::Vector3d d = e - o;
  if (d.norm() < 1e-12) return false;
  out->origin = o;
  out->dir = d.normalized();
  return true;
}

bool rayTriangle(const Ray& r, const Eigen::Vector3d& a, const Eigen::Vector3d& b, const Eigen::Vector3d& c, double* t, double* u, double* v) {
  const Eigen::Vector3d e1 = b - a, e2 = c - a;
  const Eigen::Vector3d p = r.dir.cross(e2);
  const double det = e1.dot(p);
  if (std::abs(det) < 1e-14) return false;
  const double inv = 1.0 / det;
  const Eigen::Vector3d s = r.origin - a;
  const double uu = s.dot(p) * inv;
  if (uu < 0.0 || uu > 1.0) return false;
  const Eigen::Vector3d q = s.cross(e1);
  const double vv = r.dir.dot(q) * inv;
  if (vv < 0.0 || uu + vv > 1.0) return false;
  const double tt = e2.dot(q) * inv;
  if (tt <= 0.0) return false;
  *t = tt;
  if (u) *u = uu;
  if (v) *v = vv;
  return true;
}

namespace {
constexpr int kLeafSize = 8;

// Slab test; returns the entry distance in *tmin.
bool hitBox(const Ray& r, const Eigen::Vector3f& lo, const Eigen::Vector3f& hi, double limit, double* tmin) {
  double t0 = 0.0, t1 = limit;
  for (int k = 0; k < 3; ++k) {
    const double o = r.origin[k], d = r.dir[k];
    if (std::abs(d) < 1e-15) {
      if (o < lo[k] || o > hi[k]) return false;
      continue;
    }
    double a = (lo[k] - o) / d, b = (hi[k] - o) / d;
    if (a > b) std::swap(a, b);
    t0 = std::max(t0, a);
    t1 = std::min(t1, b);
    if (t0 > t1) return false;
  }
  *tmin = t0;
  return true;
}
}  // namespace

int MeshBvh::buildNode(int begin, int end, const std::vector<Eigen::Vector3f>& centroid) {
  const int idx = static_cast<int>(nodes_.size());
  nodes_.emplace_back();
  Eigen::Vector3f lo(std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()), hi = -lo;
  for (int i = begin; i < end; ++i) {
    const auto& t = mesh_->triangles[order_[i]];
    for (int k = 0; k < 3; ++k) {
      lo = lo.cwiseMin(mesh_->vertices[t[k]]);
      hi = hi.cwiseMax(mesh_->vertices[t[k]]);
    }
  }
  nodes_[idx].lo = lo;
  nodes_[idx].hi = hi;
  if (end - begin <= kLeafSize) {
    nodes_[idx].first = begin;
    nodes_[idx].count = end - begin;
    return idx;
  }
  Eigen::Vector3f clo(std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()), chi = -clo;
  for (int i = begin; i < end; ++i) {
    clo = clo.cwiseMin(centroid[order_[i]]);
    chi = chi.cwiseMax(centroid[order_[i]]);
  }
  int axis = 0;
  (chi - clo).maxCoeff(&axis);
  const int mid = begin + (end - begin) / 2;
  std::nth_element(order_.begin() + begin, order_.begin() + mid, order_.begin() + end,
                   [&](int x, int y) { return centroid[x][axis] < centroid[y][axis]; });
  const int l = buildNode(begin, mid, centroid);
  const int r = buildNode(mid, end, centroid);
  nodes_[idx].left = l;
  nodes_[idx].right = r;
  return idx;
}

void MeshBvh::build(const fox::exp::TriMesh& mesh) {
  mesh_ = &mesh;
  nodes_.clear();
  order_.clear();
  const size_t n = mesh.triangles.size();
  if (n == 0) return;
  order_.resize(n);
  std::vector<Eigen::Vector3f> centroid(n);
  for (size_t i = 0; i < n; ++i) {
    order_[i] = static_cast<int>(i);
    const auto& t = mesh.triangles[i];
    centroid[i] = (mesh.vertices[t[0]] + mesh.vertices[t[1]] + mesh.vertices[t[2]]) / 3.f;
  }
  nodes_.reserve(2 * n / kLeafSize + 4);
  buildNode(0, static_cast<int>(n), centroid);
}

bool MeshBvh::intersect(const Ray& r, MeshHit* hit) const {
  if (nodes_.empty()) return false;
  double best = std::numeric_limits<double>::max();
  int bestTri = -1;
  int stack[128];
  int sp = 0;
  stack[sp++] = 0;
  while (sp > 0) {
    const Node& nd = nodes_[stack[--sp]];
    double tb = 0;
    if (!hitBox(r, nd.lo, nd.hi, best, &tb)) continue;
    if (nd.left < 0) {
      for (int i = nd.first; i < nd.first + nd.count; ++i) {
        const auto& t = mesh_->triangles[order_[i]];
        double tt;
        if (rayTriangle(r, mesh_->vertices[t[0]].cast<double>(), mesh_->vertices[t[1]].cast<double>(), mesh_->vertices[t[2]].cast<double>(), &tt) &&
            tt < best) {
          best = tt;
          bestTri = order_[i];
        }
      }
    } else if (sp < 126) {
      // visit the nearer child first (pushed last)
      double ta = 0, tc = 0;
      const bool ha = hitBox(r, nodes_[nd.left].lo, nodes_[nd.left].hi, best, &ta);
      const bool hc = hitBox(r, nodes_[nd.right].lo, nodes_[nd.right].hi, best, &tc);
      if (ha && hc) {
        if (ta <= tc) {
          stack[sp++] = nd.right;
          stack[sp++] = nd.left;
        } else {
          stack[sp++] = nd.left;
          stack[sp++] = nd.right;
        }
      } else if (ha) {
        stack[sp++] = nd.left;
      } else if (hc) {
        stack[sp++] = nd.right;
      }
    }
  }
  if (bestTri < 0) return false;
  hit->t = best;
  hit->triangle = bestTri;
  hit->point = r.origin + r.dir * best;
  return true;
}

bool pickPoint(const std::vector<Eigen::Vector3f>& points, const edit::ScreenView& view, double px, double py, double radiusPx, PointHit* hit,
               double depthTolMm) {
  bool found = false;
  PointHit best;
  const double r2 = radiusPx * radiusPx;
  for (size_t i = 0; i < points.size(); ++i) {
    double sx, sy, depth;
    const Eigen::Vector3d p = points[i].cast<double>();
    if (!view.project(p, sx, sy, depth)) continue;
    const double dx = sx - px, dy = sy - py;
    const double d2 = dx * dx + dy * dy;
    if (d2 > r2) continue;
    const double pd = std::sqrt(d2);
    const bool better = !found || depth < best.depth - depthTolMm || (depth <= best.depth + depthTolMm && pd < best.pixelDist);
    if (better) {
      best = PointHit{i, depth, pd, p};
      found = true;
    }
  }
  if (found) *hit = best;
  return found;
}

}  // namespace fox::app::pick
