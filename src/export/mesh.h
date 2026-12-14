// Data types shared by the export module: point set, triangle mesh, status/progress, mesh analysis.
// Units are millimetres in the scanner (world) frame; the module never rescales or transforms.
#pragma once
#include <array>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace fox::exp {

// Result of an operation. Errors are returned, never thrown. `key` is an i18n key ("export.error.*") and `args`
// its "{0}", "{1}", ... values; show it with Translator::tr(key, args).
struct Status {
  bool ok = true;
  bool cancelled = false;
  std::string key;
  std::vector<std::string> args;
  explicit operator bool() const { return ok; }
  static Status success() { return {}; }
  static Status cancel() { return {false, true, "export.error.cancelled", {}}; }
  static Status error(std::string key, std::vector<std::string> args = {}) {
    return {false, false, std::move(key), std::move(args)};
  }
};

// Progress callback: fraction in [0,1] (or -1 when unknown) and an i18n key naming the current stage
// ("export.stage.*"). Return false to cancel the operation. May be empty.
using Progress = std::function<bool(double fraction, const char* stageKey)>;

struct PointSet {
  std::vector<Eigen::Vector3f> points;
  std::vector<Eigen::Vector3f> normals;  // empty or the same size as points
};

struct TriMesh {
  std::vector<Eigen::Vector3f> vertices;
  std::vector<Eigen::Vector3f> normals;  // empty or the same size as vertices
  std::vector<std::array<int, 3>> triangles;
};

struct MeshStats {
  size_t vertices = 0, triangles = 0;
  size_t boundaryEdges = 0;     // edges used by exactly one triangle
  size_t nonManifoldEdges = 0;  // edges used by more than two triangles, or twice in the same direction
  size_t holes = 0;             // boundary loops
  size_t components = 0;        // edge-connected triangle groups
  double area = 0;              // mm^2
  double volume = 0;            // mm^3, signed (positive for outward-oriented closed meshes)
  bool watertight = false;      // no boundary and no non-manifold edge, consistently oriented (self-intersections
                                // are NOT checked)
};

MeshStats analyseMesh(const TriMesh& m);

// Fills boundary loops of at most `maxLoopEdges` edges (and, when `maxPerimeterMm` > 0, of at most that perimeter) with a
// centroid fan (adds one vertex per hole). Returns the number of holes filled.
size_t fillHoles(TriMesh& m, size_t maxLoopEdges, double maxPerimeterMm = 0);

// Recomputes area-weighted vertex normals.
void computeNormals(TriMesh& m);

}  // namespace fox::exp
