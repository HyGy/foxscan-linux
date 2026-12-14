#include "app/edit_ops.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <iterator>
#include <limits>
#include <cmath>
#include <numeric>
#include <thread>
#include <unordered_map>

namespace fox::app::edit {

// ---------------------------------------------------------------- polygon / projection

void Polygon::finish() {
  if (v.empty()) {
    minX = minY = maxX = maxY = 0;
    return;
  }
  minX = maxX = v[0].x();
  minY = maxY = v[0].y();
  for (const auto& p : v) {
    minX = std::min(minX, p.x());
    maxX = std::max(maxX, p.x());
    minY = std::min(minY, p.y());
    maxY = std::max(maxY, p.y());
  }
}

bool pointInPolygon(const std::vector<Eigen::Vector2d>& poly, double x, double y) {
  bool in = false;
  const size_t n = poly.size();
  for (size_t i = 0, j = n - 1; i < n; j = i++) {
    const double xi = poly[i].x(), yi = poly[i].y(), xj = poly[j].x(), yj = poly[j].y();
    if ((yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) in = !in;
  }
  return in;
}

bool Polygon::contains(double x, double y) const { return valid() && inBox(x, y) && pointInPolygon(v, x, y); }

Polygon Polygon::rectangle(double x0, double y0, double x1, double y1) {
  Polygon p;
  p.v = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
  p.finish();
  return p;
}

bool ScreenView::project(const Eigen::Vector3d& p, double& sx, double& sy, double& depth) const {
  const Eigen::Vector4d c = viewProj * Eigen::Vector4d(p.x(), p.y(), p.z(), 1.0);
  if (!(c.w() > 1e-9)) return false;
  const double iw = 1.0 / c.w();
  const double z = c.z() * iw;
  if (z < -1.0 || z > 1.0) return false;
  sx = (c.x() * iw * 0.5 + 0.5) * width;
  sy = (0.5 - c.y() * iw * 0.5) * height;
  depth = c.w();
  return true;
}

// ---------------------------------------------------------------- selection

size_t Selection::count() const {
  size_t n = 0;
  for (const auto& kv : frames) n += kv.second.size();
  return n;
}

void selectionAdd(Selection& a, const Selection& b) {
  for (const auto& kv : b.frames) {
    auto& dst = a.frames[kv.first];
    std::vector<uint32_t> out;
    out.reserve(dst.size() + kv.second.size());
    std::set_union(dst.begin(), dst.end(), kv.second.begin(), kv.second.end(), std::back_inserter(out));
    dst = std::move(out);
  }
}

void selectionSubtract(Selection& a, const Selection& b) {
  if (&a == &b) {
    a.frames.clear();
    return;
  }
  for (const auto& kv : b.frames) {
    auto it = a.frames.find(kv.first);
    if (it == a.frames.end()) continue;
    std::vector<uint32_t> out;
    std::set_difference(it->second.begin(), it->second.end(), kv.second.begin(), kv.second.end(), std::back_inserter(out));
    if (out.empty()) a.frames.erase(it);
    else it->second = std::move(out);
  }
}

void parallelFor(size_t n, const std::function<void(size_t)>& fn, unsigned threads) {
  if (n == 0) return;
  unsigned t = threads ? threads : std::max(1u, std::thread::hardware_concurrency());
  t = static_cast<unsigned>(std::min<size_t>(t, n));
  if (t <= 1) {
    for (size_t i = 0; i < n; ++i) fn(i);
    return;
  }
  std::atomic<size_t> next{0};
  auto work = [&] {
    for (size_t i = next.fetch_add(1); i < n; i = next.fetch_add(1)) fn(i);
  };
  std::vector<std::thread> pool;
  pool.reserve(t - 1);
  for (unsigned k = 1; k < t; ++k) pool.emplace_back(work);
  work();
  for (auto& th : pool) th.join();
}

namespace {
void minAtomic(std::atomic<float>& a, float v) {
  float cur = a.load(std::memory_order_relaxed);
  while (v < cur && !a.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
  }
}
}  // namespace

Selection selectInPolygon(const std::vector<FrameView>& frames, const SelectParams& p, SelectStats* stats) {
  const auto t0 = std::chrono::steady_clock::now();
  Selection out;
  if (!p.polygon.valid() || p.view.width <= 0 || p.view.height <= 0) return out;
  const int cell = std::max(1, p.zCell);
  const int gw = (p.view.width + cell - 1) / cell, gh = (p.view.height + cell - 1) / cell;
  std::vector<std::atomic<float>> zbuf;
  if (p.frontOnly) {
    zbuf = std::vector<std::atomic<float>>(static_cast<size_t>(gw) * gh);
    for (auto& z : zbuf) z.store(std::numeric_limits<float>::infinity(), std::memory_order_relaxed);
    parallelFor(frames.size(), [&](size_t fi) {
      const FrameView& f = frames[fi];
      if (!f.points) return;
      for (const auto& q : *f.points) {
        double sx, sy, d;
        if (!p.view.project(f.toWorld.topLeftCorner<3, 3>() * q.cast<double>() + f.toWorld.topRightCorner<3, 1>(), sx, sy, d)) continue;
        const int cx = static_cast<int>(sx) / cell, cy = static_cast<int>(sy) / cell;
        if (sx < 0 || sy < 0 || cx >= gw || cy >= gh) continue;
        minAtomic(zbuf[static_cast<size_t>(cy) * gw + cx], static_cast<float>(d));
      }
    });
  }
  if (p.frontOnly) {  // a sparse cloud leaves holes in the buffer: every cell takes the nearest depth of its 3x3 neighbourhood
    std::vector<float> filtered(zbuf.size());
    parallelFor(static_cast<size_t>(gh), [&](size_t cy) {
      for (int cx = 0; cx < gw; ++cx) {
        float m = std::numeric_limits<float>::infinity();
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            const int x = cx + dx, y = static_cast<int>(cy) + dy;
            if (x < 0 || y < 0 || x >= gw || y >= gh) continue;
            m = std::min(m, zbuf[static_cast<size_t>(y) * gw + x].load(std::memory_order_relaxed));
          }
        filtered[cy * gw + cx] = m;
      }
    });
    for (size_t i = 0; i < zbuf.size(); ++i) zbuf[i].store(filtered[i], std::memory_order_relaxed);
  }
  std::vector<std::vector<uint32_t>> per(frames.size());
  std::atomic<size_t> tested{0};
  // Tolerance in clip-w units: for a perspective view the clip w is the view distance, so millimetres compare directly.
  const float tol = static_cast<float>(p.frontTolMm);
  parallelFor(frames.size(), [&](size_t fi) {
    const FrameView& f = frames[fi];
    if (!f.points) return;
    const Eigen::Matrix4d M = p.view.viewProj * f.toWorld;  // once per frame: one 4x4 product per point
    auto& sel = per[fi];
    const auto& pts = *f.points;
    for (size_t i = 0; i < pts.size(); ++i) {
      const Eigen::Vector4d c = M * Eigen::Vector4d(pts[i].x(), pts[i].y(), pts[i].z(), 1.0);
      if (!(c.w() > 1e-9)) continue;
      const double iw = 1.0 / c.w();
      const double z = c.z() * iw;
      if (z < -1.0 || z > 1.0) continue;
      const double sx = (c.x() * iw * 0.5 + 0.5) * p.view.width, sy = (0.5 - c.y() * iw * 0.5) * p.view.height;
      if (!p.polygon.inBox(sx, sy) || !pointInPolygon(p.polygon.v, sx, sy)) continue;
      if (p.frontOnly) {
        const int cx = static_cast<int>(sx) / cell, cy = static_cast<int>(sy) / cell;
        if (sx < 0 || sy < 0 || cx >= gw || cy >= gh) continue;
        if (static_cast<float>(c.w()) > zbuf[static_cast<size_t>(cy) * gw + cx].load(std::memory_order_relaxed) + tol) continue;
      }
      sel.push_back(static_cast<uint32_t>(i));
    }
    tested += pts.size();
  });
  size_t total = 0;
  for (size_t fi = 0; fi < frames.size(); ++fi) {
    if (per[fi].empty()) continue;
    total += per[fi].size();
    out.frames[frames[fi].key] = std::move(per[fi]);
  }
  if (stats) {
    stats->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    stats->tested = tested.load();
    stats->selected = total;
  }
  return out;
}

// ---------------------------------------------------------------- diffs

size_t FrameDiff::bytes() const {
  return sizeof(*this) + index.size() * sizeof(uint32_t) + points.size() * sizeof(Eigen::Vector3f) + normals.size() * sizeof(Eigen::Vector3f) +
         colors.size() * sizeof(cv::Vec3b);
}

size_t EditEntry::bytes() const {
  size_t n = sizeof(*this);
  for (const auto& d : diffs) n += d.bytes();
  n += (transformsBefore.size() + transformsAfter.size()) * sizeof(std::pair<int, Eigen::Matrix4d>);
  if (isScanDelete) {
    for (const auto& f : scan.data.frames)
      n += sizeof(f) + f.points.size() * sizeof(Eigen::Vector3f) + f.normals.size() * sizeof(Eigen::Vector3f) + f.colors.size() * sizeof(cv::Vec3b);
  }
  return n;
}

namespace {
template <class T>
void removeAt(std::vector<T>* v, size_t n, const std::vector<uint32_t>& idx, std::vector<T>* removed) {
  if (!v || v->size() != n) return;
  removed->reserve(idx.size());
  size_t o = 0, k = 0;
  for (size_t i = 0; i < n; ++i) {
    if (k < idx.size() && idx[k] == i) {
      removed->push_back(std::move((*v)[i]));
      ++k;
    } else {
      if (o != i) (*v)[o] = std::move((*v)[i]);
      ++o;
    }
  }
  v->resize(o);
}

template <class T>
void insertAt(std::vector<T>* v, size_t nNow, const std::vector<uint32_t>& idx, const std::vector<T>& data) {
  if (!v || v->size() != nNow || data.size() != idx.size()) return;
  const size_t total = nNow + idx.size();
  std::vector<T> out;
  out.reserve(total);
  size_t src = 0, k = 0;
  for (size_t i = 0; i < total; ++i) {
    if (k < idx.size() && idx[k] == i) out.push_back(data[k++]);
    else out.push_back(std::move((*v)[src++]));
  }
  *v = std::move(out);
}
}  // namespace

FrameDiff removeIndices(const FrameRef& f, const FrameKey& key, const std::vector<uint32_t>& sortedIdx) {
  FrameDiff d;
  d.key = key;
  if (!f.points) return d;
  const size_t n = f.points->size();
  for (uint32_t i : sortedIdx)
    if (i < n && (d.index.empty() || d.index.back() < i)) d.index.push_back(i);
  if (d.index.empty()) return d;
  removeAt(f.points, n, d.index, &d.points);
  removeAt(f.normals, n, d.index, &d.normals);
  removeAt(f.colors, n, d.index, &d.colors);
  return d;
}

void restoreIndices(const FrameRef& f, const FrameDiff& d) {
  if (!f.points || d.index.empty()) return;
  const size_t nNow = f.points->size();
  insertAt(f.points, nNow, d.index, d.points);
  insertAt(f.normals, nNow, d.index, d.normals);
  insertAt(f.colors, nNow, d.index, d.colors);
}

std::vector<uint32_t> indicesFromKeepMask(const std::vector<uint8_t>& keep) {
  std::vector<uint32_t> r;
  for (size_t i = 0; i < keep.size(); ++i)
    if (!keep[i]) r.push_back(static_cast<uint32_t>(i));
  return r;
}

std::vector<uint32_t> indicesFromMask(const std::vector<uint8_t>& mask) {
  std::vector<uint32_t> r;
  for (size_t i = 0; i < mask.size(); ++i)
    if (mask[i]) r.push_back(static_cast<uint32_t>(i));
  return r;
}

// ---------------------------------------------------------------- history

void EditHistory::setBudget(size_t bytes) {
  budget_ = bytes;
  trim();
}

size_t EditHistory::bytes() const {
  size_t n = 0;
  for (const auto& e : undo_) n += e.bytes();
  for (const auto& e : redo_) n += e.bytes();
  return n;
}

void EditHistory::trim() {
  size_t n = bytes();
  while (n > budget_ && undo_.size() > 1) {  // the newest edit is always kept
    n -= undo_.front().bytes();
    undo_.erase(undo_.begin());
    ++dropped_;
  }
}

void EditHistory::push(EditEntry e) {
  redo_.clear();
  undo_.push_back(std::move(e));
  trim();
}

void EditHistory::moveUndoToRedo() {
  if (undo_.empty()) return;
  redo_.push_back(std::move(undo_.back()));
  undo_.pop_back();
}

void EditHistory::moveRedoToUndo() {
  if (redo_.empty()) return;
  undo_.push_back(std::move(redo_.back()));
  redo_.pop_back();
  trim();
}

void EditHistory::clear() {
  undo_.clear();
  redo_.clear();
}

std::vector<std::string> EditHistory::undoLabels() const {
  std::vector<std::string> r;
  for (auto it = undo_.rbegin(); it != undo_.rend(); ++it) r.push_back(it->labelKey);
  return r;
}

std::vector<std::string> EditHistory::redoLabels() const {
  std::vector<std::string> r;
  for (auto it = redo_.rbegin(); it != redo_.rend(); ++it) r.push_back(it->labelKey);
  return r;
}

// ---------------------------------------------------------------- base plane

PlaneFit fitDominantPlane(const std::vector<Eigen::Vector3f>& points, double inlierTolMm) {
  fox::fusion::BasePlaneParams bp;
  bp.inlierTolMm = inlierTolMm;
  bp.maxPoints = 30000;
  bp.iterations = 800;
  bp.minInlierFraction = 0.05;
  bp.minViewCos = 0;         // no camera-side rule for hand scans
  bp.minAboveFraction = 0;
  const fox::fusion::BasePlaneResult r = fox::fusion::fitBasePlane(points, bp);
  PlaneFit f;
  f.status = r.status;
  f.ok = r.ok();
  f.inliers = r.inliers;
  f.total = r.total;
  f.rmsMm = r.rmsMm;
  f.origin = r.plane.origin;
  f.normal = r.plane.normal;
  if (!f.ok) return f;
  // Orient towards the side with most of the other points (the object stands on the plane).
  const size_t stride = std::max<size_t>(1, points.size() / 30000);
  size_t above = 0, other = 0;
  for (size_t i = 0; i < points.size(); i += stride) {
    if (!points[i].allFinite()) continue;
    const double h = (points[i].cast<double>() - f.origin).dot(f.normal);
    if (std::abs(h) < inlierTolMm) continue;
    ++other;
    if (h > 0) ++above;
  }
  if (other > 0 && above * 2 < other) {
    f.normal = -f.normal;
    above = other - above;
  }
  f.aboveFraction = other > 0 ? double(above) / double(other) : 1.0;
  // extent of the inliers within the plane
  Eigen::Vector3d u = f.normal.cross(std::abs(f.normal.x()) < 0.9 ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY()).normalized();
  const Eigen::Vector3d v = f.normal.cross(u).normalized();
  double u0 = 1e300, u1 = -1e300, v0 = 1e300, v1 = -1e300;
  for (size_t i = 0; i < points.size(); i += stride) {
    if (!points[i].allFinite()) continue;
    const Eigen::Vector3d d = points[i].cast<double>() - f.origin;
    if (std::abs(d.dot(f.normal)) >= inlierTolMm) continue;
    u0 = std::min(u0, d.dot(u));
    u1 = std::max(u1, d.dot(u));
    v0 = std::min(v0, d.dot(v));
    v1 = std::max(v1, d.dot(v));
  }
  if (u1 >= u0 && v1 >= v0) {
    f.axisU = u;
    f.axisV = v;
    f.centre = f.origin + u * (0.5 * (u0 + u1)) + v * (0.5 * (v0 + v1));
    f.halfU = 0.5 * (u1 - u0) * 1.05;
    f.halfV = 0.5 * (v1 - v0) * 1.05;
  } else {
    f.centre = f.origin;
    f.halfU = f.halfV = 50;
  }
  return f;
}

std::vector<uint8_t> planeKeepMask(const PlaneRemoveParams& p, const std::vector<Eigen::Vector3f>& worldPoints) {
  std::vector<uint8_t> keep(worldPoints.size(), 1);
  const Eigen::Vector3d n = p.normal.normalized();
  for (size_t i = 0; i < worldPoints.size(); ++i) {
    if (!worldPoints[i].allFinite()) {
      keep[i] = 0;
      continue;
    }
    const double h = (worldPoints[i].cast<double>() - p.origin).dot(n);
    if (h < p.tolAboveMm && h > p.tolBelowMm) keep[i] = 0;  // factory slab rule (TolDown < h < TolUp is rejected)
  }
  return keep;
}

Clusters voxelClusters(const std::vector<Eigen::Vector3f>& points, const std::vector<uint8_t>& alive, double voxelMm) {
  Clusters c;
  c.label.assign(points.size(), -1);
  const double inv = 1.0 / std::max(0.1, voxelMm);
  auto key = [](int x, int y, int z) {
    return (static_cast<uint64_t>(x + (1 << 20)) << 42) | (static_cast<uint64_t>(y + (1 << 20)) << 21) | static_cast<uint64_t>(z + (1 << 20));
  };
  std::unordered_map<uint64_t, int> voxel;  // voxel -> component slot (union-find index)
  std::vector<int> parent;
  std::vector<std::array<int, 3>> coord;
  std::vector<int> pointVoxel(points.size(), -1);
  for (size_t i = 0; i < points.size(); ++i) {
    if (!alive[i] || !points[i].allFinite()) continue;
    const int x = static_cast<int>(std::floor(points[i].x() * inv)), y = static_cast<int>(std::floor(points[i].y() * inv)),
              z = static_cast<int>(std::floor(points[i].z() * inv));
    auto it = voxel.find(key(x, y, z));
    if (it == voxel.end()) {
      it = voxel.emplace(key(x, y, z), static_cast<int>(parent.size())).first;
      parent.push_back(static_cast<int>(parent.size()));
      coord.push_back({x, y, z});
    }
    pointVoxel[i] = it->second;
  }
  auto find = [&](int a) {
    while (parent[a] != a) {
      parent[a] = parent[parent[a]];
      a = parent[a];
    }
    return a;
  };
  for (size_t v = 0; v < coord.size(); ++v) {
    for (int dx = -1; dx <= 1; ++dx)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dz = -1; dz <= 1; ++dz) {
          if (!dx && !dy && !dz) continue;
          auto it = voxel.find(key(coord[v][0] + dx, coord[v][1] + dy, coord[v][2] + dz));
          if (it == voxel.end()) continue;
          const int a = find(static_cast<int>(v)), b = find(it->second);
          if (a != b) parent[a] = b;
        }
  }
  std::unordered_map<int, int> compId;
  for (size_t i = 0; i < points.size(); ++i) {
    if (pointVoxel[i] < 0) continue;
    const int root = find(pointVoxel[i]);
    auto it = compId.find(root);
    if (it == compId.end()) {
      it = compId.emplace(root, static_cast<int>(c.size.size())).first;
      c.size.push_back(0);
    }
    c.label[i] = it->second;
    ++c.size[it->second];
  }
  return c;
}

int clusterOnPlane(const Clusters& c, const std::vector<Eigen::Vector3f>& points, const PlaneRemoveParams& p) {
  if (c.size.empty()) return -1;
  const Eigen::Vector3d n = p.normal.normalized();
  std::vector<double> lowest(c.size.size(), 1e300);
  for (size_t i = 0; i < points.size(); ++i) {
    if (c.label[i] < 0) continue;
    const double h = (points[i].cast<double>() - p.origin).dot(n);
    lowest[c.label[i]] = std::min(lowest[c.label[i]], h);
  }
  const double reach = p.tolAboveMm + 3.0 * p.clusterVoxelMm;
  int best = -1;
  for (size_t k = 0; k < c.size.size(); ++k)
    if (lowest[k] <= reach && (best < 0 || c.size[k] > c.size[best])) best = static_cast<int>(k);
  if (best >= 0) return best;
  return static_cast<int>(std::max_element(c.size.begin(), c.size.end()) - c.size.begin());
}

}  // namespace fox::app::edit
