#include "export/mesh_ops.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <numeric>
#include <thread>

#include <open3d/geometry/PointCloud.h>
#include <open3d/geometry/TriangleMesh.h>

namespace fox::exp {

namespace o3 = open3d::geometry;

namespace {

// Runs fn(0..n-1) in contiguous chunks on all cores.
void parallelChunks(size_t n, const std::function<void(size_t, size_t)>& fn) {
  const size_t threads = std::max<size_t>(1, std::min<size_t>(std::thread::hardware_concurrency(), n / 4096 + 1));
  if (threads == 1) {
    fn(0, n);
    return;
  }
  std::vector<std::thread> pool;
  const size_t chunk = (n + threads - 1) / threads;
  for (size_t t = 0; t < threads; ++t) {
    const size_t a = t * chunk, b = std::min(n, a + chunk);
    if (a < b) pool.emplace_back(fn, a, b);
  }
  for (auto& th : pool) th.join();
}

// Runs `job` on a detached worker and polls the progress callback every 100 ms; false = cancelled (the worker finishes on
// its own, its result is dropped). `job` must own everything it uses.
template <class T>
bool runPolling(std::function<T()> job, const Progress& progress, const char* stage, T& out) {
  auto task = std::make_shared<std::packaged_task<T()>>(std::move(job));
  std::future<T> fut = task->get_future();
  std::thread([task] { (*task)(); }).detach();
  while (fut.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready)
    if (progress && !progress(-1.0, stage)) return false;
  out = fut.get();
  return true;
}

// Vertex adjacency (CSR, unique neighbours) and the boundary flag of the vertices.
struct Adjacency {
  std::vector<uint32_t> start;  // size n + 1
  std::vector<int> nb;
  std::vector<uint8_t> boundary;
};

Adjacency buildAdjacency(const TriMesh& m) {
  const size_t n = m.vertices.size();
  std::vector<uint64_t> edges;
  edges.reserve(m.triangles.size() * 3);
  for (const auto& t : m.triangles)
    for (int k = 0; k < 3; ++k) {
      const uint64_t a = static_cast<uint32_t>(t[k]), b = static_cast<uint32_t>(t[(k + 1) % 3]);
      edges.push_back(a < b ? (a << 32) | b : (b << 32) | a);
    }
  std::sort(edges.begin(), edges.end());
  Adjacency adj;
  adj.boundary.assign(n, 0);
  std::vector<uint32_t> deg(n, 0);
  std::vector<uint64_t> uniq;
  uniq.reserve(edges.size() / 2 + 1);
  for (size_t i = 0; i < edges.size();) {
    size_t j = i;
    while (j < edges.size() && edges[j] == edges[i]) ++j;
    const uint32_t a = static_cast<uint32_t>(edges[i] >> 32), b = static_cast<uint32_t>(edges[i] & 0xffffffffu);
    if (a != b) {
      uniq.push_back(edges[i]);
      ++deg[a];
      ++deg[b];
      if (j - i == 1) adj.boundary[a] = adj.boundary[b] = 1;
    }
    i = j;
  }
  adj.start.assign(n + 1, 0);
  for (size_t v = 0; v < n; ++v) adj.start[v + 1] = adj.start[v] + deg[v];
  adj.nb.resize(adj.start[n]);
  std::vector<uint32_t> fill(adj.start.begin(), adj.start.end() - 1);
  for (uint64_t e : uniq) {
    const uint32_t a = static_cast<uint32_t>(e >> 32), b = static_cast<uint32_t>(e & 0xffffffffu);
    adj.nb[fill[a]++] = static_cast<int>(b);
    adj.nb[fill[b]++] = static_cast<int>(a);
  }
  return adj;
}

// Keeps the triangles with keep[i] != 0 and drops the vertices nobody uses any more.
void compactMesh(TriMesh& m, const std::vector<uint8_t>& keep) {
  std::vector<int> remap(m.vertices.size(), -1);
  std::vector<std::array<int, 3>> tris;
  for (size_t i = 0; i < m.triangles.size(); ++i) {
    if (!keep[i]) continue;
    tris.push_back(m.triangles[i]);
    for (int v : m.triangles[i]) remap[static_cast<size_t>(v)] = 0;
  }
  const bool hasN = m.normals.size() == m.vertices.size();
  std::vector<Eigen::Vector3f> verts, normals;
  int next = 0;
  for (size_t v = 0; v < m.vertices.size(); ++v) {
    if (remap[v] < 0) continue;
    remap[v] = next++;
    verts.push_back(m.vertices[v]);
    if (hasN) normals.push_back(m.normals[v]);
  }
  for (auto& t : tris)
    for (int& v : t) v = remap[static_cast<size_t>(v)];
  m.vertices = std::move(verts);
  m.normals = std::move(normals);
  m.triangles = std::move(tris);
}

}  // namespace

Status statisticalOutliers(const std::vector<Eigen::Vector3f>& points, int neighbours, double stdRatio, std::vector<uint8_t>& outlier,
                           const Progress& progress) {
  outlier.assign(points.size(), 0);
  if (neighbours < 1 || !(stdRatio > 0)) return Status::error("export.error.badParam");
  if (points.size() <= static_cast<size_t>(neighbours) + 1) return Status::success();  // too few to judge: nothing is an outlier
  if (progress && !progress(0.0, "studio.stage.noise")) return Status::cancel();
  auto pc = std::make_shared<o3::PointCloud>();
  pc->points_.resize(points.size());
  parallelChunks(points.size(), [&](size_t a, size_t b) {
    for (size_t i = a; i < b; ++i) pc->points_[i] = points[i].cast<double>();
  });
  std::vector<size_t> inliers;
  const size_t nb = static_cast<size_t>(neighbours);
  if (!runPolling<std::vector<size_t>>(
          [pc, nb, stdRatio] {
            try {
              return std::get<1>(pc->RemoveStatisticalOutliers(nb, stdRatio));
            } catch (...) {
              return std::vector<size_t>();
            }
          },
          progress, "studio.stage.noise", inliers))
    return Status::cancel();
  if (inliers.empty()) return Status::error("export.error.noiseFailed");
  std::fill(outlier.begin(), outlier.end(), 1);
  for (size_t i : inliers) outlier[i] = 0;
  return Status::success();
}

size_t removeFloatingParts(TriMesh& m, const FloatingParams& p, size_t* partsBefore) {
  const size_t nt = m.triangles.size();
  if (partsBefore) *partsBefore = 0;
  if (nt == 0) return 0;
  // Edge-connected parts: union-find over triangles that share an undirected edge.
  std::vector<std::pair<uint64_t, uint32_t>> edges;
  edges.reserve(nt * 3);
  for (size_t i = 0; i < nt; ++i)
    for (int k = 0; k < 3; ++k) {
      const uint64_t a = static_cast<uint32_t>(m.triangles[i][k]), b = static_cast<uint32_t>(m.triangles[i][(k + 1) % 3]);
      edges.emplace_back(a < b ? (a << 32) | b : (b << 32) | a, static_cast<uint32_t>(i));
    }
  std::sort(edges.begin(), edges.end());
  std::vector<uint32_t> parent(nt);
  std::iota(parent.begin(), parent.end(), 0u);
  auto find = [&](uint32_t x) {
    while (parent[x] != x) x = parent[x] = parent[parent[x]];
    return x;
  };
  for (size_t i = 1; i < edges.size(); ++i)
    if (edges[i].first == edges[i - 1].first) parent[find(edges[i].second)] = find(edges[i - 1].second);
  std::vector<double> area(nt, 0.0);  // summed on the root
  double total = 0;
  for (size_t i = 0; i < nt; ++i) {
    const auto& t = m.triangles[i];
    const double a = 0.5 * (m.vertices[static_cast<size_t>(t[1])] - m.vertices[static_cast<size_t>(t[0])])
                               .cross(m.vertices[static_cast<size_t>(t[2])] - m.vertices[static_cast<size_t>(t[0])])
                               .cast<double>()
                               .norm();
    area[find(static_cast<uint32_t>(i))] += a;
    total += a;
  }
  std::vector<double> roots;
  for (size_t i = 0; i < nt; ++i)
    if (find(static_cast<uint32_t>(i)) == i) roots.push_back(area[i]);
  if (partsBefore) *partsBefore = roots.size();
  double threshold = p.minAreaRatio > 0 ? p.minAreaRatio * total : 0.0;
  if (p.keepLargest > 0 && static_cast<size_t>(p.keepLargest) < roots.size()) {
    std::nth_element(roots.begin(), roots.begin() + (p.keepLargest - 1), roots.end(), std::greater<double>());
    threshold = std::max(threshold, roots[static_cast<size_t>(p.keepLargest - 1)]);
  }
  if (threshold <= 0) return 0;
  std::vector<uint8_t> keep(nt, 1);
  size_t removed = 0;
  for (size_t i = 0; i < nt; ++i)
    if (area[find(static_cast<uint32_t>(i))] < threshold) {
      keep[i] = 0;
      ++removed;
    }
  if (removed == 0) return 0;
  compactMesh(m, keep);
  return removed;
}

size_t fillSmallHoles(TriMesh& m, double maxPerimeterMm) {
  if (!(maxPerimeterMm > 0)) return 0;
  return fillHoles(m, 20000, maxPerimeterMm);
}

Status simplifyQuadric(TriMesh& m, size_t targetTriangles, const Progress& progress) {
  if (m.triangles.size() < 4) return Status::success();
  if (targetTriangles >= m.triangles.size()) return Status::success();
  if (progress && !progress(0.0, "studio.stage.simplify")) return Status::cancel();
  auto in = std::make_shared<o3::TriangleMesh>();
  in->vertices_.resize(m.vertices.size());
  for (size_t i = 0; i < m.vertices.size(); ++i) in->vertices_[i] = m.vertices[i].cast<double>();
  in->triangles_.resize(m.triangles.size());
  for (size_t i = 0; i < m.triangles.size(); ++i) in->triangles_[i] = Eigen::Vector3i(m.triangles[i][0], m.triangles[i][1], m.triangles[i][2]);
  const int target = static_cast<int>(std::max<size_t>(4, targetTriangles));
  std::shared_ptr<o3::TriangleMesh> res;
  if (!runPolling<std::shared_ptr<o3::TriangleMesh>>(
          [in, target]() -> std::shared_ptr<o3::TriangleMesh> {
            try {
              return in->SimplifyQuadricDecimation(target, std::numeric_limits<double>::infinity(), 1.0);
            } catch (...) {
              return nullptr;
            }
          },
          progress, "studio.stage.simplify", res))
    return Status::cancel();
  if (!res || res->triangles_.empty()) return Status::error("export.error.simplifyFailed");
  TriMesh out;
  out.vertices.reserve(res->vertices_.size());
  for (const auto& v : res->vertices_) out.vertices.emplace_back(static_cast<float>(v.x()), static_cast<float>(v.y()), static_cast<float>(v.z()));
  out.triangles.reserve(res->triangles_.size());
  for (const auto& f : res->triangles_) out.triangles.push_back({f[0], f[1], f[2]});
  computeNormals(out);
  m = std::move(out);
  return Status::success();
}

Status smoothMesh(TriMesh& m, const SmoothParams& p, const Progress& progress) {
  if (m.triangles.empty() || p.iterations <= 0) return Status::success();
  const Adjacency adj = buildAdjacency(m);
  const size_t n = m.vertices.size();
  std::vector<Eigen::Vector3f> cur = m.vertices, next(n);
  auto step = [&](float factor) {  // x += factor * (mean of neighbours - x), boundary vertices fixed
    parallelChunks(n, [&](size_t a, size_t b) {
      for (size_t v = a; v < b; ++v) {
        const uint32_t s = adj.start[v], e = adj.start[v + 1];
        if (adj.boundary[v] || s == e) {
          next[v] = cur[v];
          continue;
        }
        Eigen::Vector3f mean = Eigen::Vector3f::Zero();
        for (uint32_t k = s; k < e; ++k) mean += cur[static_cast<size_t>(adj.nb[k])];
        mean /= static_cast<float>(e - s);
        next[v] = cur[v] + factor * (mean - cur[v]);
      }
    });
    cur.swap(next);
  };
  for (int it = 0; it < p.iterations; ++it) {
    if (progress && !progress(static_cast<double>(it) / p.iterations, "studio.stage.denoise")) return Status::cancel();
    if (p.method == SmoothMethod::Taubin) {
      step(static_cast<float>(p.lambda));
      step(static_cast<float>(p.mu));
    } else {
      TriMesh tmp;
      tmp.vertices = cur;
      tmp.triangles = m.triangles;
      computeNormals(tmp);
      parallelChunks(n, [&](size_t a, size_t b) {
        std::vector<float> h, t2;
        for (size_t v = a; v < b; ++v) {
          const uint32_t s = adj.start[v], e = adj.start[v + 1];
          next[v] = cur[v];
          if (adj.boundary[v] || e - s < 2) continue;
          const Eigen::Vector3f nrm = tmp.normals[v];
          h.clear();
          t2.clear();
          double meanT = 0;
          for (uint32_t k = s; k < e; ++k) {
            const Eigen::Vector3f d = cur[static_cast<size_t>(adj.nb[k])] - cur[v];
            h.push_back(nrm.dot(d));
            t2.push_back(d.squaredNorm());
            meanT += std::sqrt(d.squaredNorm());
          }
          meanT /= static_cast<double>(e - s);
          double mh = 0;
          for (float x : h) mh += x;
          mh /= static_cast<double>(h.size());
          double var = 0;
          for (float x : h) var += (x - mh) * (x - mh);
          const double sigmaS = std::max(std::sqrt(var / static_cast<double>(h.size())), 1e-4);
          const double sigmaC = std::max(meanT, 1e-4);
          double sum = 0, norm = 0;
          for (size_t k = 0; k < h.size(); ++k) {
            const double w = std::exp(-t2[k] / (2 * sigmaC * sigmaC)) * std::exp(-static_cast<double>(h[k]) * h[k] / (2 * sigmaS * sigmaS));
            sum += w * h[k];
            norm += w;
          }
          if (norm > 1e-12) next[v] = cur[v] + nrm * static_cast<float>(sum / norm);
        }
      });
      cur.swap(next);
    }
  }
  for (const auto& v : cur)
    if (!v.allFinite()) return Status::error("export.error.denoiseFailed");
  m.vertices = std::move(cur);
  computeNormals(m);
  if (progress && !progress(1.0, "studio.stage.denoise")) return Status::cancel();
  return Status::success();
}

double meshRoughness(const TriMesh& m) {
  if (m.triangles.empty()) return 0;
  const Adjacency adj = buildAdjacency(m);
  TriMesh tmp;
  tmp.vertices = m.vertices;
  tmp.triangles = m.triangles;
  computeNormals(tmp);
  double sum = 0;
  size_t count = 0;
  for (size_t v = 0; v < m.vertices.size(); ++v) {
    const uint32_t s = adj.start[v], e = adj.start[v + 1];
    if (adj.boundary[v] || s == e) continue;
    Eigen::Vector3f mean = Eigen::Vector3f::Zero();
    for (uint32_t k = s; k < e; ++k) mean += m.vertices[static_cast<size_t>(adj.nb[k])];
    mean /= static_cast<float>(e - s);
    sum += std::abs(tmp.normals[v].dot(mean - m.vertices[v]));
    ++count;
  }
  return count ? sum / static_cast<double>(count) : 0.0;
}

}  // namespace fox::exp
