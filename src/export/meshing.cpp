#include "export/meshing.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <future>
#include <memory>
#include <thread>

#include <open3d/geometry/PointCloud.h>
#include <open3d/geometry/TriangleMesh.h>

#include "settings/log.h"

namespace fox::exp {

namespace o3 = open3d::geometry;

int poissonDepth(double extentMm, const MeshParams& p) {
  if (p.depthOverride > 0) return p.depthOverride;
  const double r = std::max(extentMm, 1e-6) / std::max(p.resolution, 1e-6);
  return std::clamp(static_cast<int>(std::ceil(std::log2(std::max(r, 1.0)))), p.minDepth, p.maxDepth);
}

namespace {

struct PoissonOut {
  std::shared_ptr<o3::TriangleMesh> mesh;
  std::vector<double> density;
  std::string error;
};

TriMesh fromO3(const o3::TriangleMesh& m) {
  TriMesh t;
  t.vertices.reserve(m.vertices_.size());
  for (const auto& v : m.vertices_) t.vertices.emplace_back(static_cast<float>(v.x()), static_cast<float>(v.y()), static_cast<float>(v.z()));
  t.triangles.reserve(m.triangles_.size());
  for (const auto& f : m.triangles_) t.triangles.push_back({f[0], f[1], f[2]});
  return t;
}

}  // namespace

std::vector<bool> farFromPoints(const std::vector<Eigen::Vector3d>& points, const std::vector<Eigen::Vector3d>& queries,
                                double radius, int threads) {
  std::vector<bool> far(queries.size(), true);
  if (points.empty() || queries.empty() || radius <= 0) return far;
  Eigen::Vector3d lo = points[0];
  for (const auto& p : points) lo = lo.cwiseMin(p);
  const double inv = 1.0 / radius;
  // Cell key with a 1-cell margin so that neighbour lookups never go negative; 21 bits per axis.
  auto cell = [&](const Eigen::Vector3d& p, int64_t c[3]) {
    for (int k = 0; k < 3; ++k) c[k] = static_cast<int64_t>(std::floor((p[k] - lo[k]) * inv)) + 2;
  };
  auto pack = [](int64_t x, int64_t y, int64_t z) { return (x << 42) | (y << 21) | z; };
  const int64_t lim = (int64_t{1} << 21) - 4;
  std::vector<std::pair<int64_t, uint32_t>> keyed(points.size());
  for (size_t i = 0; i < points.size(); ++i) {
    int64_t c[3];
    cell(points[i], c);
    for (auto& v : c) v = std::clamp<int64_t>(v, 0, lim);
    keyed[i] = {pack(c[0], c[1], c[2]), static_cast<uint32_t>(i)};
  }
  std::sort(keyed.begin(), keyed.end());
  std::vector<int64_t> keys(keyed.size());
  for (size_t i = 0; i < keyed.size(); ++i) keys[i] = keyed[i].first;
  const double r2 = radius * radius;
  std::vector<char> res(queries.size(), 1);
  auto work = [&](size_t a, size_t b) {
    for (size_t qi = a; qi < b; ++qi) {
      const Eigen::Vector3d& q = queries[qi];
      int64_t c[3];
      cell(q, c);
      for (auto& v : c) v = std::clamp<int64_t>(v, -2, lim + 4);
      bool found = false;
      for (int64_t dx = -1; dx <= 1 && !found; ++dx)
        for (int64_t dy = -1; dy <= 1 && !found; ++dy)
          for (int64_t dz = -1; dz <= 1 && !found; ++dz) {
            const int64_t x = c[0] + dx, y = c[1] + dy, z = c[2] + dz;
            if (x < 0 || y < 0 || z < 0 || x > lim + 2 || y > lim + 2 || z > lim + 2) continue;
            const int64_t key = pack(x, y, z);
            for (auto it = std::lower_bound(keys.begin(), keys.end(), key); it != keys.end() && *it == key; ++it)
              if ((points[keyed[static_cast<size_t>(it - keys.begin())].second] - q).squaredNorm() <= r2) { found = true; break; }
          }
      res[qi] = found ? 0 : 1;
    }
  };
  unsigned nt = threads > 0 ? static_cast<unsigned>(threads) : std::max(1u, std::thread::hardware_concurrency());
  nt = std::min<unsigned>(nt, static_cast<unsigned>(std::max<size_t>(1, queries.size() / 2048)));
  std::vector<std::thread> pool;
  const size_t chunk = (queries.size() + nt - 1) / nt;
  for (unsigned t = 0; t < nt; ++t) {
    const size_t a = t * chunk, b = std::min(queries.size(), a + chunk);
    if (a >= b) break;
    pool.emplace_back(work, a, b);
  }
  for (auto& t : pool) t.join();
  for (size_t i = 0; i < res.size(); ++i) far[i] = res[i] != 0;
  return far;
}

Status poissonMesh(const PointSet& cloud, const MeshParams& prm, TriMesh& out, MeshReport* report,
                   const Progress& progress) {
  const auto t0 = std::chrono::steady_clock::now();
  MeshReport rep;
  auto cancelled = [&](double f, const char* stage) { return progress && !progress(f, stage); };
  try {
    if (cloud.points.size() < 100) return Status::error("export.error.tooFewPoints", {std::to_string(cloud.points.size())});
    if (cloud.normals.size() != cloud.points.size()) return Status::error("export.error.noNormals");
    if (cancelled(0.0, "export.stage.prepare")) return Status::cancel();

    auto pc = std::make_shared<o3::PointCloud>();
    pc->points_.reserve(cloud.points.size());
    pc->normals_.reserve(cloud.points.size());
    Eigen::Vector3d lo = Eigen::Vector3d::Constant(1e300), hi = Eigen::Vector3d::Constant(-1e300);
    for (size_t i = 0; i < cloud.points.size(); ++i) {
      const Eigen::Vector3d p = cloud.points[i].cast<double>();
      if (!p.allFinite() || !cloud.normals[i].allFinite()) continue;
      pc->points_.push_back(p);
      pc->normals_.push_back(cloud.normals[i].cast<double>().normalized());
      lo = lo.cwiseMin(p);
      hi = hi.cwiseMax(p);
    }
    if (pc->points_.size() < 100) return Status::error("export.error.tooFewPoints", {std::to_string(pc->points_.size())});
    rep.inputPoints = pc->points_.size();
    rep.extentMm = (hi - lo).maxCoeff();
    if (rep.extentMm <= 0) return Status::error("export.error.degenerate");
    rep.depth = poissonDepth(rep.extentMm, prm);
    // Factory scale = 2^depth * resolution / extent keeps the finest cell ~ resolution; never below Open3D's 1.1.
    const double scale = std::max(1.1, std::ldexp(prm.resolution, rep.depth) / rep.extentMm);
    jm::log::info("export", "Poisson depth " + std::to_string(rep.depth) + ", scale " + std::to_string(scale) + ", " +
                                std::to_string(rep.inputPoints) + " points, extent " + std::to_string(rep.extentMm) + " mm");

    // The Poisson call is blocking; run it on a worker so that progress/cancel stay responsive.
    auto task = std::make_shared<std::packaged_task<PoissonOut()>>([=]() {
      PoissonOut r;
      try {
        auto [m, d] = o3::TriangleMesh::CreateFromPointCloudPoisson(
            *pc, static_cast<size_t>(rep.depth), 0.0f, static_cast<float>(scale), false, prm.threads, 5,
            static_cast<float>(prm.samplesPerNode), static_cast<float>(prm.pointWeight));
        r.mesh = std::move(m);
        r.density = std::move(d);
      } catch (const std::exception& e) {
        r.error = e.what();
      } catch (...) {
        r.error = "unknown error";
      }
      return r;
    });
    std::future<PoissonOut> fut = task->get_future();
    std::thread([task] { (*task)(); }).detach();
    while (fut.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready)
      if (cancelled(-1.0, "export.stage.poisson")) return Status::cancel();
    PoissonOut po = fut.get();
    if (!po.error.empty() || !po.mesh) return Status::error("export.error.poisson", {po.error});
    o3::TriangleMesh& mesh = *po.mesh;
    if (mesh.triangles_.empty()) return Status::error("export.error.emptyResult");

    // Density trim.
    if (cancelled(0.0, "export.stage.trim")) return Status::cancel();
    const double q = prm.watertight ? prm.watertightTrimQuantile : prm.trimQuantile;
    const double absThr = prm.watertight ? 0.0 : prm.trimDensity;
    const double delta = prm.watertight ? 0.0 : prm.trimBelowMedian;
    if ((q > 0 || absThr > 0 || delta > 0) && po.density.size() == mesh.vertices_.size()) {
      std::vector<double> sorted = po.density;
      auto nth = [&](double frac) {
        const size_t k = std::min(sorted.size() - 1, static_cast<size_t>(frac * static_cast<double>(sorted.size())));
        std::nth_element(sorted.begin(), sorted.begin() + static_cast<long>(k), sorted.end());
        return sorted[k];
      };
      jm::log::debug("export", "density p1 " + std::to_string(nth(0.01)) + " p10 " + std::to_string(nth(0.1)) + " median " +
                                     std::to_string(nth(0.5)) + " p90 " + std::to_string(nth(0.9)));
      const double thr = std::max(q > 0 ? nth(q) : 0.0, std::max(absThr, delta > 0 ? nth(0.5) - delta : 0.0));
      std::vector<bool> mask(po.density.size());
      for (size_t i = 0; i < mask.size(); ++i) mask[i] = po.density[i] < thr;
      const size_t before = mesh.vertices_.size();
      mesh.RemoveVerticesByMask(mask);
      rep.trimmedVertices = before - mesh.vertices_.size();
    }

    // Maximum gap / long-edge filters (not in the watertight mode, which fills holes on purpose).
    if (!prm.watertight && (prm.maxGapMm > 0 || prm.maxEdgeFactor > 0) && !mesh.triangles_.empty()) {
      if (cancelled(0.0, "export.stage.gap")) return Status::cancel();
      const auto tg = std::chrono::steady_clock::now();
      if (prm.maxGapMm > 0) {
        const std::vector<bool> far = farFromPoints(pc->points_, mesh.vertices_, prm.maxGapMm, prm.threads);
        std::vector<size_t> del;
        for (size_t i = 0; i < mesh.triangles_.size(); ++i) {
          const auto& f = mesh.triangles_[i];
          if (far[static_cast<size_t>(f[0])] || far[static_cast<size_t>(f[1])] || far[static_cast<size_t>(f[2])]) del.push_back(i);
        }
        rep.gapVertices = static_cast<size_t>(std::count(far.begin(), far.end(), true));
        rep.gapTriangles = del.size();
        if (!del.empty()) mesh.RemoveTrianglesByIndex(del);
      }
      if (prm.maxEdgeFactor > 0) {
        const double lim2 = std::pow(prm.maxEdgeFactor * prm.resolution, 2);
        std::vector<size_t> del;
        for (size_t i = 0; i < mesh.triangles_.size(); ++i) {
          const auto& f = mesh.triangles_[i];
          const auto& a = mesh.vertices_[static_cast<size_t>(f[0])];
          const auto& b = mesh.vertices_[static_cast<size_t>(f[1])];
          const auto& c = mesh.vertices_[static_cast<size_t>(f[2])];
          if (std::max({(a - b).squaredNorm(), (b - c).squaredNorm(), (c - a).squaredNorm()}) > lim2) del.push_back(i);
        }
        rep.longEdgeTriangles = del.size();
        if (!del.empty()) mesh.RemoveTrianglesByIndex(del);
      }
      mesh.RemoveUnreferencedVertices();
      rep.gapSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg).count();
      if (mesh.triangles_.empty()) return Status::error("export.error.emptyResult");
    }

    // Island removal: drop edge-connected components whose area is below islandAreaRatio of the total.
    if (cancelled(0.0, "export.stage.islands")) return Status::cancel();
    if ((prm.islandAreaRatio > 0 || prm.keepComponents > 0) && !mesh.triangles_.empty()) {
      auto [cluster, counts, areas] = mesh.ClusterConnectedTriangles();
      double total = 0;
      for (double a : areas) total += a;
      double keepAbove = prm.islandAreaRatio * total;
      if (prm.keepComponents > 0 && static_cast<size_t>(prm.keepComponents) < areas.size()) {
        std::vector<double> sorted(areas.begin(), areas.end());
        std::nth_element(sorted.begin(), sorted.begin() + (prm.keepComponents - 1), sorted.end(), std::greater<double>());
        keepAbove = std::max(keepAbove, sorted[static_cast<size_t>(prm.keepComponents - 1)]);
      }
      std::vector<size_t> del;
      for (size_t i = 0; i < cluster.size(); ++i)
        if (areas[static_cast<size_t>(cluster[i])] < keepAbove) del.push_back(i);
      rep.islandTriangles = del.size();
      if (!del.empty()) mesh.RemoveTrianglesByIndex(del);
    }
    mesh.RemoveUnreferencedVertices();
    if (mesh.triangles_.empty()) return Status::error("export.error.emptyResult");

    if (prm.watertight) {
      if (cancelled(0.0, "export.stage.holes")) return Status::cancel();
      mesh.RemoveDegenerateTriangles();
      mesh.RemoveDuplicatedTriangles();
      mesh.RemoveNonManifoldEdges();
      mesh.RemoveUnreferencedVertices();
    }
    out = fromO3(mesh);
    if (!prm.watertight && prm.fillHolesMm > 0) {
      if (cancelled(0.0, "export.stage.holes")) return Status::cancel();
      rep.holesFilled = fillHoles(out, prm.maxHoleEdges, prm.fillHolesMm);
    }
    if (prm.watertight) {
      rep.holesFilled = fillHoles(out, prm.maxHoleEdges);
      // Filling can expose new islands/non-manifold fans only rarely; the report below tells the truth either way.
    }
    computeNormals(out);
    rep.stats = analyseMesh(out);
    rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (report) *report = rep;
    if (cancelled(1.0, "export.stage.done")) return Status::cancel();
    return Status::success();
  } catch (const std::exception& e) {
    jm::log::error("export", std::string("meshing failed: ") + e.what());
    return Status::error("export.error.poisson", {e.what()});
  } catch (...) {
    return Status::error("export.error.poisson", {"unknown error"});
  }
}

}  // namespace fox::exp
