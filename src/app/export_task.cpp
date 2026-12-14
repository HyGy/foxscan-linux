#include "app/export_task.h"

#include <algorithm>
#include <filesystem>

#include "export/factory_level.h"
#include "export/io.h"

namespace fox::app {
namespace {
TaskOutcome fromStatus(const fox::exp::Status& s) {
  if (s.ok) return TaskOutcome::success();
  if (s.cancelled) return TaskOutcome::cancel();
  return TaskOutcome::error(s.key, s.args);
}
}  // namespace

ExportKind kindFromExtension(const std::string& ext, ExportKind fallback) {
  std::string e = ext;
  if (!e.empty() && e[0] == '.') e.erase(0, 1);
  std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (e == "stl" || e == "obj") return ExportKind::Mesh;
  if (e == "asc") return ExportKind::PointCloud;
  return fallback;
}

void applyExportSettings(ExportRequest& req, const jm::settings::ScanSettings& sc) {
  req.watertight = sc.exportWatertight;
  req.resolutionMm = sc.exportResolutionMm;
  req.maxGapMm = sc.exportMaxGapMm;
  req.factoryLevel = sc.exportFactoryLevel;
  req.levelOffset = sc.exportLevelOffset;
  req.fine = sc.quality == "fine";
  req.voxelMm = sc.exportVoxelMm;
  req.trimBelowMedian = sc.exportTrimBelowMedian;
  req.islandAreaRatio = sc.exportIslandRatio;
  req.fillHolesMm = sc.exportFillHolesMm;
  req.keepComponents = sc.exportKeepComponents;
}

TaskOutcome runMeshing(const fox::exp::PointSet& cloud, const ExportRequest& req, TaskContext& ctx, fox::exp::TriMesh& mesh,
                       fox::exp::MeshReport* report) {
  const fox::exp::Progress progress = [&ctx](double f, const char* stage) {
    ctx.progress(f, stage ? stage : "");
    return !ctx.cancelled();
  };
  if (cloud.points.empty()) return TaskOutcome::error("app.error.noFrames");
  fox::exp::MeshParams mp;
  mp.resolution = req.resolutionMm;
  if (req.factoryLevel) {
    const fox::exp::MeshLevelParams lp =
        fox::exp::factoryMeshLevelParams(fox::exp::factoryMeshLevel(fox::exp::boundingBoxMaxLength(cloud.points), req.handScan, req.fine) + req.levelOffset);
    mp.resolution = lp.resolutionMm;
    mp.samplesPerNode = lp.samplesPerNode;
  }
  mp.watertight = req.watertight;
  mp.maxGapMm = req.maxGapMm;
  mp.trimBelowMedian = req.trimBelowMedian;
  mp.islandAreaRatio = req.islandAreaRatio;
  mp.fillHolesMm = req.fillHolesMm;
  mp.keepComponents = req.keepComponents;
  fox::exp::MeshReport rep;
  const fox::exp::Status st = fox::exp::poissonMesh(cloud, mp, mesh, &rep, progress);
  if (report) *report = rep;
  if (!st.ok) return fromStatus(st);
  if (ctx.cancelled()) return TaskOutcome::cancel();
  return TaskOutcome::success();
}

TaskOutcome runExport(const fox::exp::PointSet& cloud, const ExportRequest& req, TaskContext& ctx) {
  const fox::exp::Progress progress = [&ctx](double f, const char* stage) {
    ctx.progress(f, stage ? stage : "");
    return !ctx.cancelled();
  };
  if (cloud.points.empty()) return TaskOutcome::error("app.error.noFrames");
  if (req.kind == ExportKind::PointCloud) {
    ctx.progress(0.0, "export.stage.write");
    return fromStatus(fox::exp::writeCloud(req.path, cloud, progress));
  }
  fox::exp::TriMesh mesh;
  const TaskOutcome meshed = runMeshing(cloud, req, ctx, mesh);
  if (!meshed.ok) return meshed;
  const TaskOutcome written = fromStatus(fox::exp::writeMesh(req.path, mesh, progress));
  if (written.ok && req.trianglesOut) *req.trianglesOut = mesh.triangles.size();
  return written;
}

}  // namespace fox::app
