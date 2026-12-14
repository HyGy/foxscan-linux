#include "export/mesh.h"

#include <map>
#include <numeric>
#include <unordered_map>

namespace fox::exp {

namespace {
using Edge = std::pair<int, int>;
struct EdgeHash {
  size_t operator()(const Edge& e) const { return std::hash<long long>()((static_cast<long long>(e.first) << 32) ^ e.second); }
};
}  // namespace

MeshStats analyseMesh(const TriMesh& m) {
  MeshStats s;
  s.vertices = m.vertices.size();
  s.triangles = m.triangles.size();
  std::unordered_map<Edge, int, EdgeHash> directed;
  directed.reserve(m.triangles.size() * 3);
  for (const auto& t : m.triangles) {
    for (int k = 0; k < 3; ++k) ++directed[{t[k], t[(k + 1) % 3]}];
    const Eigen::Vector3d a = m.vertices[t[0]].cast<double>(), b = m.vertices[t[1]].cast<double>(),
                          c = m.vertices[t[2]].cast<double>();
    s.area += 0.5 * (b - a).cross(c - a).norm();
    s.volume += a.dot(b.cross(c)) / 6.0;
  }
  // Boundary / non-manifold classification per undirected edge.
  std::unordered_map<int, std::vector<int>> next;  // boundary half-edge a->b, for loop counting
  for (const auto& [e, n] : directed) {
    const auto rev = directed.find({e.second, e.first});
    const int nr = rev == directed.end() ? 0 : rev->second;
    if (n > 1) {
      ++s.nonManifoldEdges;  // same direction twice: inconsistent orientation or a non-manifold fan
    } else if (nr == 0) {
      ++s.boundaryEdges;
      next[e.first].push_back(e.second);
    } else if (nr > 1) {
      ++s.nonManifoldEdges;
    }
  }
  // Boundary loops: follow a->b chains.
  {
    std::map<Edge, bool> seen;
    for (const auto& [a, outs] : next)
      for (int b : outs) {
        if (seen[{a, b}]) continue;
        ++s.holes;
        int ca = a, cb = b;
        while (!seen[{ca, cb}]) {
          seen[{ca, cb}] = true;
          const auto it = next.find(cb);
          if (it == next.end()) break;
          int pick = -1;
          for (int c : it->second)
            if (!seen[{cb, c}]) { pick = c; break; }
          if (pick < 0) break;
          ca = cb;
          cb = pick;
        }
      }
  }
  // Components (edge-connected) by union-find over triangles sharing an undirected edge.
  std::vector<int> parent(m.triangles.size());
  std::iota(parent.begin(), parent.end(), 0);
  auto find = [&](int x) {
    while (parent[x] != x) x = parent[x] = parent[parent[x]];
    return x;
  };
  std::unordered_map<Edge, int, EdgeHash> owner;
  owner.reserve(m.triangles.size() * 3);
  for (size_t i = 0; i < m.triangles.size(); ++i)
    for (int k = 0; k < 3; ++k) {
      Edge e{m.triangles[i][k], m.triangles[i][(k + 1) % 3]};
      if (e.first > e.second) std::swap(e.first, e.second);
      const auto [it, fresh] = owner.emplace(e, static_cast<int>(i));
      if (!fresh) parent[find(static_cast<int>(i))] = find(it->second);
    }
  for (size_t i = 0; i < m.triangles.size(); ++i)
    if (find(static_cast<int>(i)) == static_cast<int>(i)) ++s.components;
  s.watertight = !m.triangles.empty() && s.boundaryEdges == 0 && s.nonManifoldEdges == 0;
  return s;
}

size_t fillHoles(TriMesh& m, size_t maxLoopEdges, double maxPerimeterMm) {
  std::unordered_map<Edge, int, EdgeHash> directed;
  for (const auto& t : m.triangles)
    for (int k = 0; k < 3; ++k) ++directed[{t[k], t[(k + 1) % 3]}];
  std::unordered_map<int, std::vector<int>> next;
  for (const auto& [e, n] : directed)
    if (n == 1 && directed.find({e.second, e.first}) == directed.end()) next[e.first].push_back(e.second);
  size_t filled = 0;
  std::map<Edge, bool> seen;
  for (const auto& [a0, outs0] : next)
    for (int b0 : outs0) {
      if (seen[{a0, b0}]) continue;
      std::vector<int> loop{a0};
      int a = a0, b = b0;
      bool closed = false, ok = true;
      while (true) {
        seen[{a, b}] = true;
        if (b == a0) { closed = true; break; }
        loop.push_back(b);
        if (loop.size() > maxLoopEdges + 1) { ok = false; break; }
        const auto it = next.find(b);
        if (it == next.end()) { ok = false; break; }
        int pick = -1;
        for (int c : it->second)
          if (!seen[{b, c}]) { pick = c; break; }
        if (pick < 0) { ok = false; break; }
        a = b;
        b = pick;
      }
      if (!closed || !ok || loop.size() < 3) continue;
      if (maxPerimeterMm > 0) {
        double perimeter = 0;
        for (size_t i = 0; i < loop.size(); ++i) perimeter += (m.vertices[loop[(i + 1) % loop.size()]] - m.vertices[loop[i]]).norm();
        if (perimeter > maxPerimeterMm) continue;
      }
      Eigen::Vector3f c = Eigen::Vector3f::Zero();
      for (int v : loop) c += m.vertices[v];
      c /= static_cast<float>(loop.size());
      const int ci = static_cast<int>(m.vertices.size());
      m.vertices.push_back(c);
      if (!m.normals.empty()) m.normals.push_back(Eigen::Vector3f::Zero());
      // Boundary edge a->b belongs to an existing face with that direction; the patch uses b->a.
      for (size_t i = 0; i < loop.size(); ++i) m.triangles.push_back({loop[(i + 1) % loop.size()], loop[i], ci});
      ++filled;
    }
  if (filled && !m.normals.empty()) computeNormals(m);
  return filled;
}

void computeNormals(TriMesh& m) {
  m.normals.assign(m.vertices.size(), Eigen::Vector3f::Zero());
  for (const auto& t : m.triangles) {
    const Eigen::Vector3f n = (m.vertices[t[1]] - m.vertices[t[0]]).cross(m.vertices[t[2]] - m.vertices[t[0]]);
    for (int k = 0; k < 3; ++k) m.normals[t[k]] += n;
  }
  for (auto& n : m.normals) {
    const float l = n.norm();
    if (l > 0) n /= l;
  }
}

}  // namespace fox::exp
