// Export of the merged scan cloud as a mesh (Poisson, optional watertight) or a point cloud, as a cancellable task.
#pragma once
#include <string>

#include "app/task_runner.h"
#include "export/meshing.h"
#include "settings/settings.h"

namespace fox::app {

enum class ExportKind { Mesh, PointCloud };

struct ExportRequest {
  std::string path;  // extension selects the format: mesh ply/stl/obj, cloud ply/asc
  ExportKind kind = ExportKind::Mesh;
  bool watertight = false;
  double resolutionMm = 1.7;
  double maxGapMm = 0.0;  // > 0: drop surface farther than this from every measured point (ignored when watertight)
  // Factory mesh level instead of `resolutionMm`: chosen from the longest bounding-box edge of the cloud, the scan mode and
  // the Scan Quality (fox::app::factoryMeshLevel). Off by default (the manual resolution is used).
  bool factoryLevel = false;
  int levelOffset = 0;  // added to the factory level (clamped to 1..7)
  bool handScan = true;
  bool fine = false;
  // Merged-cloud thinning (factory voxel_filter 1 mm; 0 = all points) used by the callers for engine.mergedCloud(voxelMm), for
  // meshes and for the plain point-cloud export alike (runExport itself works on the cloud it is given).
  double voxelMm = 1.0;
  double trimBelowMedian = 0.5;      // Poisson density trim (0 = off)
  double islandAreaRatio = 5e-5;     // components below this fraction of the area are dropped
  int keepComponents = 0;            // > 0: keep only this many largest mesh components
  double fillHolesMm = 0.0;          // close boundary loops up to this perimeter (0 = off; real data gaps should stay open)
  size_t* trianglesOut = nullptr;  // optional: number of triangles of the written mesh (the pointee must outlive the task)
};

// Meshes (if requested) and writes the file. Progress and cancel go through `ctx`; errors become an outcome whose key is
// an "export.error.*" i18n key.
TaskOutcome runExport(const fox::exp::PointSet& cloud, const ExportRequest& req, TaskContext& ctx);

// Only the meshing half of runExport (same parameters, same progress / cancel): the Fusion step of the Process panel keeps the
// mesh as a scene object instead of writing it. `report` (optional) receives the meshing report.
TaskOutcome runMeshing(const fox::exp::PointSet& cloud, const ExportRequest& req, TaskContext& ctx, fox::exp::TriMesh& mesh,
                       fox::exp::MeshReport* report = nullptr);

// Copies the export fields of the settings (resolution, level, max-gap, voxel, trim, island, hole fill, watertight) into `req`.
void applyExportSettings(ExportRequest& req, const jm::settings::ScanSettings& sc);

// Chooses the kind from a file extension ("ply" is ambiguous and keeps `fallback`).
ExportKind kindFromExtension(const std::string& ext, ExportKind fallback);

}  // namespace fox::app
