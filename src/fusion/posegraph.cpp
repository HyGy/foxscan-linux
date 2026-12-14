#include "fusion/posegraph.h"

#include <open3d/geometry/KDTreeFlann.h>
#include <opencv2/core/utility.hpp>

#include <open3d/pipelines/registration/GlobalOptimization.h>
#include <open3d/pipelines/registration/GlobalOptimizationConvergenceCriteria.h>
#include <open3d/pipelines/registration/GlobalOptimizationMethod.h>
#include <open3d/pipelines/registration/PoseGraph.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdint>
#include <limits>
#include <map>

#include "fusion/icp.h"

namespace fox::fusion {

namespace reg = open3d::pipelines::registration;

namespace {

void runLm(reg::PoseGraph& g, int maxIterations, double distance, double preference, double prune) {
  const reg::GlobalOptimizationConvergenceCriteria criteria(maxIterations);
  const reg::GlobalOptimizationOption option(distance, prune, preference, 0);
  reg::GlobalOptimizationLevenbergMarquardt().OptimizePoseGraph(g, criteria, option);
}

}  // namespace

PoseGraphReport optimizePoseGraph(std::vector<Mat4>& poses, const std::vector<PoseEdge>& edges,
                                  const PoseGraphOptions& opt) {
  const auto t0 = std::chrono::steady_clock::now();
  PoseGraphReport rep;
  rep.nodes = static_cast<int>(poses.size());
  const int n = rep.nodes;
  reg::PoseGraph g;
  for (const Mat4& p : poses) g.nodes_.emplace_back(p);
  for (const PoseEdge& e : edges) {
    if (e.src < 0 || e.dst < 0 || e.src >= n || e.dst >= n || e.src == e.dst) continue;
    g.edges_.emplace_back(e.src, e.dst, e.T, e.information, e.uncertain, 1.0);
  }
  rep.edges = static_cast<int>(g.edges_.size());
  if (n < 2 || g.edges_.empty()) {
    rep.keptEdges = rep.edges;
    return rep;
  }
  const Mat4 anchor = poses[0];
  runLm(g, opt.maxIterations, opt.maxCorrespondenceDistance, opt.preference, opt.pruneThreshold);
  // FUN_180098f30: keep the edges whose line-process weight is > 0.25 (Open3D stores it in confidence_).
  reg::PoseGraph pruned;
  pruned.nodes_ = g.nodes_;
  for (const auto& e : g.edges_)
    if (!e.uncertain_ || e.confidence_ > opt.pruneThreshold) {
      pruned.edges_.push_back(e);
      pruned.edges_.back().confidence_ = 1.0;
    }
  rep.keptEdges = static_cast<int>(pruned.edges_.size());
  runLm(pruned, opt.maxIterations, opt.maxCorrespondenceDistance * 1000.0, opt.preference, opt.pruneThreshold);
  // Gauge: the factory keeps node 0 fixed; the residuals are invariant under a common left transform, so
  // re-anchoring the Open3D solution gives the same poses.
  const Mat4 C = anchor * pruned.nodes_[0].pose_.inverse();
  for (int i = 0; i < n; ++i) poses[i] = C * pruned.nodes_[i].pose_;
  rep.ran = true;
  rep.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return rep;
}

PoseGraphReport optimizeGroupedPoseGraph(std::vector<Mat4>& poses, const std::vector<int>& group,
                                         const std::vector<PoseEdge>& edges, const PoseGraphOptions& opt) {
  const int n = static_cast<int>(poses.size());
  if (n < 2 || static_cast<int>(group.size()) != n || edges.empty()) return {};
  // Sorted unique group ids -> group ordinal; representative = first member in node order.
  std::map<int, int> ordinal;
  for (int i = 0; i < n; ++i)
    if (group[i] >= 0) ordinal.emplace(group[i], 0);
  int k = 0;
  for (auto& [id, ord] : ordinal) ord = k++;
  std::vector<std::vector<int>> members(ordinal.size());
  for (int i = 0; i < n; ++i)
    if (group[i] >= 0) members[ordinal[group[i]]].push_back(i);
  std::vector<int> gOf(n, -1);
  for (int i = 0; i < n; ++i)
    if (group[i] >= 0) gOf[i] = ordinal[group[i]];
  std::vector<Mat4> rep(members.size());
  for (size_t g = 0; g < members.size(); ++g) rep[g] = poses[members[g].front()];
  std::vector<PoseEdge> ge;
  for (const PoseEdge& e : edges) {
    if (e.src < 0 || e.dst < 0 || e.src >= n || e.dst >= n) continue;
    const int gs = gOf[e.src], gd = gOf[e.dst];
    if (gs < 0 || gd < 0 || gs == gd) continue;
    PoseEdge x = e;
    x.src = gs;
    x.dst = gd;
    x.T = rep[gd].inverse() * poses[e.dst] * e.T * poses[e.src].inverse() * rep[gs];
    ge.push_back(x);
  }
  std::vector<Mat4> repNew = rep;
  PoseGraphReport r = optimizePoseGraph(repNew, ge, opt);
  if (!r.ran) return r;
  for (size_t g = 0; g < members.size(); ++g) {
    const Mat4 C = repNew[g] * rep[g].inverse();
    for (int i : members[g]) poses[i] = C * poses[i];
  }
  return r;
}

void Cloud::append(const Cloud& o) {
  colors.insert(colors.end(), o.colors.begin(), o.colors.end());
  points.insert(points.end(), o.points.begin(), o.points.end());
  normals.insert(normals.end(), o.normals.begin(), o.normals.end());
}

Cloud frameToCloud(const Frame& f, const Mat4& pose) {
  Cloud c;
  const Eigen::Matrix3f R = pose.topLeftCorner<3, 3>().cast<float>();
  const Eigen::Vector3f t = pose.topRightCorner<3, 1>().cast<float>();
  const bool hasColor = !f.in.colorLo.empty() && f.in.colorLo.size() == f.nmap.size();
  for (int y = 0; y < f.nmap.rows; ++y) {
    const cv::Vec3f* n = f.nmap.ptr<cv::Vec3f>(y);
    const cv::Vec3f* v = f.vmap.ptr<cv::Vec3f>(y);
    for (int x = 0; x < f.nmap.cols; ++x) {
      if (std::isnan(n[x][0])) continue;
      c.points.push_back(R * Eigen::Vector3f(v[x][0], v[x][1], v[x][2]) + t);
      c.normals.push_back(R * Eigen::Vector3f(n[x][0], n[x][1], n[x][2]));
      c.colors.push_back(hasColor ? f.in.colorLo.at<cv::Vec3b>(y, x) : cv::Vec3b(0, 0, 0));
    }
  }
  return c;
}

Cloud voxelFilter(const Cloud& in, double size, bool factoryCentre) {
  Cloud out;
  if (in.size() == 0 || !(size > 0)) return in;
  // Bounding box as the factory computes it: the maxima start at FLT_MIN (not -FLT_MAX), which only enlarges the
  // key range when every coordinate is negative; the minima start at FLT_MAX.
  Eigen::Vector3f mn = Eigen::Vector3f::Constant(std::numeric_limits<float>::max());
  Eigen::Vector3f mx = Eigen::Vector3f::Constant(std::numeric_limits<float>::min());
  for (const auto& p : in.points) {
    mn = mn.cwiseMin(p);
    mx = mx.cwiseMax(p);
  }
  const uint64_t nx = static_cast<uint64_t>(static_cast<double>(mx.x() - mn.x()) / size) + 1;
  const uint64_t ny = static_cast<uint64_t>(static_cast<double>(mx.y() - mn.y()) / size) + 1;
  std::vector<std::pair<uint64_t, int>> keys(in.size());
  for (size_t i = 0; i < in.size(); ++i) {
    const Eigen::Vector3f& p = in.points[i];
    const auto kx = static_cast<uint64_t>(static_cast<double>(p.x() - mn.x()) / size);
    const auto ky = static_cast<uint64_t>(static_cast<double>(p.y() - mn.y()) / size);
    const auto kz = static_cast<uint64_t>(static_cast<double>(p.z() - mn.z()) / size);
    keys[i] = {(kz * ny + ky) * nx + kx, static_cast<int>(i)};
  }
  std::stable_sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  for (size_t s = 0; s < keys.size();) {
    const uint64_t key = keys[s].first;
    const uint64_t kx = key % nx, ky = (key / nx) % ny, kz = key / nx / ny;
    Eigen::Vector3f c(static_cast<float>((static_cast<double>(kx) + 0.5) * size),
                      static_cast<float>((static_cast<double>(ky) + 0.5) * size),
                      static_cast<float>((static_cast<double>(kz) + 0.5) * size));
    if (!factoryCentre) c += mn;
    int best = keys[s].second;
    float bestD = (in.points[best] - c).squaredNorm();
    size_t e = s + 1;
    for (; e < keys.size() && keys[e].first == key; ++e) {
      const float d = (in.points[keys[e].second] - c).squaredNorm();
      if (d < bestD) {
        bestD = d;
        best = keys[e].second;
      }
    }
    out.points.push_back(in.points[best]);
    out.normals.push_back(best < static_cast<int>(in.normals.size()) ? in.normals[best] : Eigen::Vector3f::Zero());
    out.colors.push_back(best < static_cast<int>(in.colors.size()) ? in.colors[best] : cv::Vec3b(0, 0, 0));
    s = e;
  }
  return out;
}

namespace {

// Nearest neighbour within `radius` by a uniform grid with cell size = radius: the 27 cells around the query contain every
// point closer than the radius, so the result equals the KD-tree's nearest neighbour whenever that is within the radius.
class RadiusGrid {
 public:
  RadiusGrid(const Cloud& c, double radius) : pts_(&c.points), inv_(1.0 / radius) {
    const size_t n = c.size();
    keys_.resize(n);
    order_.resize(n);
    for (size_t i = 0; i < n; ++i) {
      keys_[i] = key(cell(c.points[i].x()), cell(c.points[i].y()), cell(c.points[i].z()));
      order_[i] = static_cast<uint32_t>(i);
    }
    std::sort(order_.begin(), order_.end(), [&](uint32_t a, uint32_t b) { return keys_[a] != keys_[b] ? keys_[a] < keys_[b] : a < b; });
    // Open-addressing table: cell key -> [begin, end) in order_.
    size_t cells = 0;
    for (size_t i = 0; i < n; ++i)
      if (i == 0 || keys_[order_[i]] != keys_[order_[i - 1]]) ++cells;
    size_t cap = 16;
    while (cap < 2 * cells) cap <<= 1;
    mask_ = cap - 1;
    slotKey_.assign(cap, kEmpty);
    slotBegin_.assign(cap, 0);
    slotEnd_.assign(cap, 0);
    for (size_t i = 0; i < n;) {
      const uint64_t k = keys_[order_[i]];
      size_t j = i;
      while (j < n && keys_[order_[j]] == k) ++j;
      size_t h = hash(k) & mask_;
      while (slotKey_[h] != kEmpty) h = (h + 1) & mask_;
      slotKey_[h] = k;
      slotBegin_[h] = static_cast<uint32_t>(i);
      slotEnd_[h] = static_cast<uint32_t>(j);
      i = j;
    }
    keys_.clear();
    keys_.shrink_to_fit();
  }
  // Index of the nearest point and its squared distance; -1 if none lies within the radius.
  int nearest(const Eigen::Vector3d& p, double* d2out) const {
    const int cx = cell(p.x()), cy = cell(p.y()), cz = cell(p.z());
    double best = std::numeric_limits<double>::max();
    int arg = -1;
    for (int dx = -1; dx <= 1; ++dx)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dz = -1; dz <= 1; ++dz) {
          const uint64_t k = key(cx + dx, cy + dy, cz + dz);
          size_t h = hash(k) & mask_;
          while (slotKey_[h] != kEmpty && slotKey_[h] != k) h = (h + 1) & mask_;
          if (slotKey_[h] == kEmpty) continue;
          for (uint32_t pos = slotBegin_[h]; pos < slotEnd_[h]; ++pos) {
            const uint32_t i = order_[pos];
            const double d2 = ((*pts_)[i].cast<double>() - p).squaredNorm();
            if (d2 < best || (d2 == best && static_cast<int>(i) < arg)) best = d2, arg = static_cast<int>(i);
          }
        }
    *d2out = best;
    return arg;
  }

 private:
  int cell(double v) const { return static_cast<int>(std::floor(v * inv_)); }
  static uint64_t key(int x, int y, int z) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(x + (1 << 20)) & 0x1fffff) << 42) |
           (static_cast<uint64_t>(static_cast<uint32_t>(y + (1 << 20)) & 0x1fffff) << 21) |
           static_cast<uint64_t>(static_cast<uint32_t>(z + (1 << 20)) & 0x1fffff);
  }
  const std::vector<Eigen::Vector3f>* pts_;
  double inv_;
  static constexpr uint64_t kEmpty = ~0ull;
  static size_t hash(uint64_t k) { return static_cast<size_t>((k ^ (k >> 29)) * 0x9E3779B97F4A7C15ull >> 20); }
  std::vector<uint64_t> keys_, slotKey_;
  std::vector<uint32_t> order_, slotBegin_, slotEnd_;
  size_t mask_ = 0;
};

}  // namespace

CloudRefineResult refineClouds(const std::vector<Cloud>& clouds, std::vector<Mat4>& poses, double maxDistance,
                               double minNormalCos, int iterations, double convergence,
                               const std::function<bool(int, int)>& onIteration, bool fastNearest) {
  CloudRefineResult res;
  const int n = static_cast<int>(clouds.size());
  if (n < 2 || static_cast<int>(poses.size()) != n) return res;
  // KD-trees in each cloud's own frame (the clouds move rigidly).
  std::vector<std::unique_ptr<open3d::geometry::KDTreeFlann>> trees(n);
  std::vector<std::unique_ptr<RadiusGrid>> grids(n);
  std::vector<Eigen::Vector3d> lo(n), hi(n);
  for (int a = 0; a < n; ++a) {
    Eigen::MatrixXd data(3, clouds[a].size());
    lo[a] = Eigen::Vector3d::Constant(1e300);
    hi[a] = Eigen::Vector3d::Constant(-1e300);
    for (size_t k = 0; k < clouds[a].size(); ++k) {
      const Eigen::Vector3d w = (poses[a] * clouds[a].points[k].cast<double>().homogeneous()).head<3>();
      data.col(k) = clouds[a].points[k].cast<double>();
      lo[a] = lo[a].cwiseMin(w);
      hi[a] = hi[a].cwiseMax(w);
    }
    if (clouds[a].size() > 0) {
      if (fastNearest) grids[a] = std::make_unique<RadiusGrid>(clouds[a], maxDistance);
      else trees[a] = std::make_unique<open3d::geometry::KDTreeFlann>(data);
    }
  }
  std::vector<std::pair<int, int>> pairs;
  for (int a = 0; a < n; ++a)
    for (int b = a + 1; b < n; ++b) {
      if (!(trees[a] || grids[a]) || !(trees[b] || grids[b])) continue;
      const bool overlap = ((lo[a].array() - maxDistance) <= hi[b].array()).all() &&
                           ((lo[b].array() - maxDistance) <= hi[a].array()).all();
      if (overlap) pairs.emplace_back(a, b);
    }
  res.pairs = static_cast<int>(pairs.size());
  if (pairs.empty()) return res;
  const double d2max = maxDistance * maxDistance;
  std::vector<IcpSystem> sys(pairs.size());
  for (int it = 0; it < iterations; ++it) {
    if (onIteration && !onIteration(it, iterations)) break;
    cv::parallel_for_(cv::Range(0, static_cast<int>(pairs.size())), [&](const cv::Range& r) {
      std::vector<int> idx(1);
      std::vector<double> d2(1);
      for (int q = r.start; q < r.end; ++q) {
        const auto [a, b] = pairs[q];
        const Mat4 T = poses[b].inverse() * poses[a];
        const Eigen::Matrix3d R = T.topLeftCorner<3, 3>();
        const Eigen::Vector3d t = T.topRightCorner<3, 1>();
        IcpSystem s;
        for (size_t k = 0; k < clouds[a].size(); ++k) {
          const Eigen::Vector3d p = R * clouds[a].points[k].cast<double>() + t;
          if (fastNearest) {
            idx[0] = grids[b]->nearest(p, &d2[0]);
            if (idx[0] < 0 || d2[0] >= d2max) continue;
          } else if (trees[b]->SearchKNN(p, 1, idx, d2) < 1 || d2[0] >= d2max) {
            continue;
          }
          const Eigen::Vector3d nb = clouds[b].normals[idx[0]].cast<double>();
          if ((R * clouds[a].normals[k].cast<double>()).dot(nb) <= minNormalCos) continue;
          const double rr = (clouds[b].points[idx[0]].cast<double>() - p).dot(nb);
          Vec6 J;
          J.head<3>() = nb.cross(p);
          J.tail<3>() = -nb;
          s.H.noalias() += J * J.transpose();
          s.b.noalias() += J * rr;
          ++s.inliers;
        }
        sys[q] = s;
      }
    });
    const double step = solveJointStep(pairs, sys, poses);
    if (step < 0) break;
    res.iterations = it + 1;
    if (convergence > 0 && step < convergence) {
      res.converged = true;
      break;
    }
  }
  return res;
}

}  // namespace fox::fusion
