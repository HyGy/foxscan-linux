// GUI-free editing primitives of the scan data (task 18, phase A2): screen-space point selection (lasso / rectangle),
// removal of points as compact per-frame diffs, a bounded undo/redo history and the base-plane helpers for hand scans.
// Everything here works on plain vectors; ScanEngine (engine_edit.cpp) applies it to the scans under its lock.
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "app/scan_data.h"
#include "fusion/turntable.h"

namespace fox::app::edit {

// ---- screen projection and polygon test ------------------------------------------------------------------------------

// Free-hand outline in pixels (y down). `contains` is the even-odd rule; the bounding box is a cheap pre-test.
struct Polygon {
  std::vector<Eigen::Vector2d> v;
  double minX = 0, minY = 0, maxX = 0, maxY = 0;
  void finish();  // computes the bounding box; call after the last vertex was added
  bool valid() const { return v.size() >= 3; }
  bool inBox(double x, double y) const { return x >= minX && x <= maxX && y >= minY && y <= maxY; }
  bool contains(double x, double y) const;  // exact even-odd test
  static Polygon rectangle(double x0, double y0, double x1, double y1);
};
bool pointInPolygon(const std::vector<Eigen::Vector2d>& poly, double x, double y);

// World -> pixel with the OpenGL convention: `viewProj` is projection * view (column vectors), pixel (0,0) is the top left.
struct ScreenView {
  Eigen::Matrix4d viewProj = Eigen::Matrix4d::Identity();
  int width = 1, height = 1;
  // False when the point is behind the camera or outside the near/far planes. `depth` = clip w (distance along the view
  // direction for a perspective projection).
  bool project(const Eigen::Vector3d& p, double& sx, double& sy, double& depth) const;
};

// ---- selection --------------------------------------------------------------------------------------------------------

struct FrameKey {
  int scan = 0, frame = 0;
  bool operator<(const FrameKey& o) const { return scan != o.scan ? scan < o.scan : frame < o.frame; }
  bool operator==(const FrameKey& o) const { return scan == o.scan && frame == o.frame; }
};

// The selected points: sorted, unique point indices per frame. `epoch` is the engine's edit epoch at the time of the
// selection; deleting with a stale selection is refused.
struct Selection {
  uint64_t epoch = 0;
  std::map<FrameKey, std::vector<uint32_t>> frames;
  size_t count() const;
  bool empty() const { return count() == 0; }
  void clear() { frames.clear(); }
};
void selectionAdd(Selection& a, const Selection& b);       // a = a union b
void selectionSubtract(Selection& a, const Selection& b);  // a = a minus b

// One frame as the selector sees it: its points in the frame's own coordinates and the matrix to the session frame
// (scan transform * frame pose).
struct FrameView {
  FrameKey key;
  const std::vector<Eigen::Vector3f>* points = nullptr;
  Eigen::Matrix4d toWorld = Eigen::Matrix4d::Identity();
};

struct SelectParams {
  ScreenView view;
  Polygon polygon;
  // false (default, as the factory): every point whose projection lies inside the outline is selected ("select through").
  // true: only the visible surface - a point is selected when no other point of the given frames covers its pixel cell
  // closer to the camera by more than `frontTolMm`.
  bool frontOnly = false;
  double frontTolMm = 3.0;
  int zCell = 3;  // size of the depth-buffer cell in pixels (frontOnly); the buffer is min-filtered over 3x3 cells
};

struct SelectStats {
  double ms = 0;
  size_t tested = 0, selected = 0;
};

// Runs over the frames on all CPU cores. The result has only non-empty frames.
Selection selectInPolygon(const std::vector<FrameView>& frames, const SelectParams& p, SelectStats* stats = nullptr);

// Runs fn(0..n-1) on up to `threads` threads (0 = hardware concurrency); returns when all are done.
void parallelFor(size_t n, const std::function<void(size_t)>& fn, unsigned threads = 0);

// ---- removal as diffs -------------------------------------------------------------------------------------------------

// The arrays of one frame (normals / colours may be empty or shorter: only arrays with the size of `points` are touched).
struct FrameRef {
  std::vector<Eigen::Vector3f>* points = nullptr;
  std::vector<Eigen::Vector3f>* normals = nullptr;
  std::vector<cv::Vec3b>* colors = nullptr;
};

// What was removed from one frame: the original (ascending) indices plus the removed data, enough to put it back.
struct FrameDiff {
  FrameKey key;
  std::vector<uint32_t> index;
  std::vector<Eigen::Vector3f> points, normals;
  std::vector<cv::Vec3b> colors;
  size_t bytes() const;
};

// Removes the points at `sortedIdx` (ascending, unique, in range; others are ignored) keeping the order of the rest.
FrameDiff removeIndices(const FrameRef& f, const FrameKey& key, const std::vector<uint32_t>& sortedIdx);
// Inverse of removeIndices.
void restoreIndices(const FrameRef& f, const FrameDiff& d);
std::vector<uint32_t> indicesFromKeepMask(const std::vector<uint8_t>& keep);  // indices where keep == 0
std::vector<uint32_t> indicesFromMask(const std::vector<uint8_t>& mask);      // indices where mask != 0

// ---- bounded undo / redo history --------------------------------------------------------------------------------------

struct DeletedScan {
  ScanData data;
  size_t position = 0;  // index in the scan list
};

// One undoable edit: removed points per frame, or a deleted scan. Symmetric: undo puts it back, redo removes it again.
struct EditEntry {
  std::string labelKey;  // i18n key "studio.edit.*"
  std::vector<FrameDiff> diffs;
  bool isScanDelete = false;
  int scanId = -1;       // isScanDelete
  DeletedScan scan;      // holds the scan while the deletion is applied
  size_t removedPoints = 0;
  // Alignment: the scan transforms before and after (scan id -> scan frame to session frame). Undo restores `transformsBefore`.
  bool isTransform = false;
  std::vector<std::pair<int, Eigen::Matrix4d>> transformsBefore, transformsAfter;
  size_t bytes() const;
};

class EditHistory {
 public:
  explicit EditHistory(size_t budgetBytes = size_t(1) << 30) : budget_(budgetBytes) {}
  void setBudget(size_t bytes);
  size_t budget() const { return budget_; }
  // Stores an applied edit, drops the redo stack and the oldest entries beyond the byte budget (the newest is always kept).
  void push(EditEntry e);
  bool canUndo() const { return !undo_.empty(); }
  bool canRedo() const { return !redo_.empty(); }
  EditEntry& topUndo() { return undo_.back(); }
  const EditEntry& topUndo() const { return undo_.back(); }
  EditEntry& topRedo() { return redo_.back(); }
  void moveUndoToRedo();  // after the engine reverted topUndo()
  void moveRedoToUndo();  // after the engine re-applied topRedo()
  void clear();
  size_t bytes() const;
  size_t undoCount() const { return undo_.size(); }
  size_t redoCount() const { return redo_.size(); }
  size_t dropped() const { return dropped_; }  // entries lost to the budget
  std::vector<std::string> undoLabels() const;  // newest first
  std::vector<std::string> redoLabels() const;  // next redo first

 private:
  void trim();
  size_t budget_;
  std::vector<EditEntry> undo_, redo_;
  size_t dropped_ = 0;
};

// ---- base plane (hand scans) ------------------------------------------------------------------------------------------

struct PlaneFit {
  bool ok = false;
  fox::fusion::BasePlaneStatus status = fox::fusion::BasePlaneStatus::TooFewPoints;
  Eigen::Vector3d origin = Eigen::Vector3d::Zero();
  Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();  // "above" = positive side (towards the bulk of the other points)
  int inliers = 0, total = 0;
  double rmsMm = 0;
  double aboveFraction = 0;  // of the points that are not on the plane
  // Rectangle of the inliers in the plane (for drawing): centre on the plane, orthonormal in-plane axes, half sizes.
  Eigen::Vector3d centre = Eigen::Vector3d::Zero(), axisU = Eigen::Vector3d::UnitX(), axisV = Eigen::Vector3d::UnitY();
  double halfU = 0, halfV = 0;
};

// Dominant plane of `points` (any frame; RANSAC on a subsample + least-squares refit, src/fusion/turntable). Unlike the
// turntable detection no camera-side plausibility rule is applied (a hand scan can look at the sheet from any angle); the
// normal is oriented towards the side that holds most of the other points.
PlaneFit fitDominantPlane(const std::vector<Eigen::Vector3f>& points, double inlierTolMm = 1.5);

struct PlaneRemoveParams {
  Eigen::Vector3d origin = Eigen::Vector3d::Zero();
  Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
  double tolAboveMm = 3.0;       // points with height < tolAbove are removed (the sheet and its noise)
  double tolBelowMm = -1e6;      // ... and > tolBelow ("all" = a very large negative number)
  bool keepOnlyCluster = false;  // after the cut keep only the cluster that stands on the plane
  double clusterVoxelMm = 3.0;
};

// Keep mask (1 = keep) of world-frame points for the slab rule alone (the factory TurnTableConstraint without radius).
std::vector<uint8_t> planeKeepMask(const PlaneRemoveParams& p, const std::vector<Eigen::Vector3f>& worldPoints);

// Connected components on a voxel grid (26 neighbours) of the points marked 1 in `alive`; returns the component id per
// point (-1 for dead points) and the sizes. Used for "keep only the cluster on the plane".
struct Clusters {
  std::vector<int> label;
  std::vector<size_t> size;
};
Clusters voxelClusters(const std::vector<Eigen::Vector3f>& points, const std::vector<uint8_t>& alive, double voxelMm);
// The cluster that stands on the plane: the largest component that has a point within tolAbove + 3 voxels of the plane;
// when none touches it, the largest component. Returns -1 when there are no components.
int clusterOnPlane(const Clusters& c, const std::vector<Eigen::Vector3f>& points, const PlaneRemoveParams& p);

}  // namespace fox::app::edit
