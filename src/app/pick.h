// GUI-free picking and measuring (task 18, phase A3): rays through a pixel, ray / triangle intersection with a bounding-volume
// hierarchy over a mesh, nearest point to a ray in screen space for point clouds, and the distance of two picked points.
#pragma once
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "export/mesh.h"
#include "app/edit_ops.h"

namespace fox::app::pick {

struct Ray {
  Eigen::Vector3d origin = Eigen::Vector3d::Zero();
  Eigen::Vector3d dir = Eigen::Vector3d::UnitZ();  // unit length
};

// The ray through pixel (px, py) (top left origin, y down) for the OpenGL `viewProj` of edit::ScreenView; origin on the near
// plane. False if the matrix is singular.
bool pixelRay(const edit::ScreenView& view, double px, double py, Ray* out);

// Moeller-Trumbore, double sided. Returns true with the ray parameter t > 0 (distance along dir) and the barycentric u, v.
bool rayTriangle(const Ray& r, const Eigen::Vector3d& a, const Eigen::Vector3d& b, const Eigen::Vector3d& c, double* t, double* u = nullptr,
                 double* v = nullptr);

struct MeshHit {
  double t = 0;           // distance along the ray
  int triangle = -1;
  Eigen::Vector3d point = Eigen::Vector3d::Zero();
};

// Bounding-volume hierarchy of a mesh (binary tree of boxes, median split). The mesh must outlive the BVH.
class MeshBvh {
 public:
  void build(const fox::exp::TriMesh& mesh);
  bool empty() const { return nodes_.empty(); }
  // Nearest hit in front of the ray origin; false if none.
  bool intersect(const Ray& r, MeshHit* hit) const;
  size_t nodeCount() const { return nodes_.size(); }

 private:
  struct Node {
    Eigen::Vector3f lo, hi;
    int left = -1, right = -1;  // children, or -1
    int first = 0, count = 0;   // leaf: range in order_
  };
  const fox::exp::TriMesh* mesh_ = nullptr;
  std::vector<Node> nodes_;
  std::vector<int> order_;
  int buildNode(int begin, int end, const std::vector<Eigen::Vector3f>& centroid);
};

struct PointHit {
  size_t index = 0;
  double depth = 0;      // distance along the view direction (clip w)
  double pixelDist = 0;  // distance of the projection to the clicked pixel
  Eigen::Vector3d point = Eigen::Vector3d::Zero();
};

// Among the points whose projection lies within `radiusPx` of (px, py) picks the one closest to the camera (the visible surface
// of a cloud), ties within `depthTolMm` go to the smaller pixel distance. False if none is within the radius.
bool pickPoint(const std::vector<Eigen::Vector3f>& points, const edit::ScreenView& view, double px, double py, double radiusPx, PointHit* hit,
               double depthTolMm = 2.0);

// One measurement: two picked points in the session frame (mm).
struct Measurement {
  int id = 0;
  Eigen::Vector3d a = Eigen::Vector3d::Zero(), b = Eigen::Vector3d::Zero();
  Eigen::Vector3d delta() const { return b - a; }
  double distanceMm() const { return (b - a).norm(); }
};

}  // namespace fox::app::pick
