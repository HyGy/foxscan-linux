// fox-mesh: merged cloud PLY (with normals) -> Poisson mesh (PLY/STL/OBJ) or converted cloud (PLY/ASC).
#include <algorithm>
#include <filesystem>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "export/factory_level.h"
#include "export/io.h"
#include "export/meshing.h"
#include "fusion/posegraph.h"
#include "settings/i18n.h"
#include "settings/log.h"
#include "settings/settings.h"

using namespace fox::exp;

static void usage() {
  std::printf(
      "fox-mesh IN.ply OUT.{ply|stl|obj|asc} [options]\n"
      "  Reads a point cloud with normals (e.g. merged_optimised.ply from fox-replay).\n"
      "  OUT .ply/.stl/.obj -> Poisson mesh (mm); OUT .asc, or --cloud with .ply -> point cloud only.\n"
      "  --resolution MM   cell size (default 1.7)       --trim D   remove vertices with density below (median - D) (default 0.5)\n"
      "  --island R        island area ratio (5e-5)      --depth N  override octree depth\n"
      "  --preset NAME     factory|detailed: sets voxel, trim, max-gap, island, hole fill and the factory level (later flags override)\n"
      "  --keep N          keep only the N largest components (0 = off, default)\n"
      "  --fill-holes MM   close boundary loops with a perimeter up to MM (0 = off, default); not with --watertight\n"
      "  --factory-level normal|fine [--table]\n"
      "                    factory fusion level from the cloud's bounding box and the Scan Quality (hand scan; --table =\n"
      "                    turntable scan); sets the resolution (overrides --resolution)\n"
      "  --level-offset N  with --factory-level: use the factory level + N (1..7; +1 = one step finer)\n"
      "  --voxel MM        thin the input first: one point per MM voxel as the factory voxel_filter (0 = off, default)\n"
      "  --max-gap MM      remove surface farther than MM from every input point (0 = off, default); not with --watertight\n"
      "  --max-edge K      remove triangles whose longest edge exceeds K x resolution (0 = off, default)\n"
      "  --watertight      closed mesh for printing (no trim, holes filled), reports watertightness\n"
      "  --lang en|hu      message language (default en)  --i18n DIR  translation folder (default ./i18n)\n");
}

int main(int argc, char** argv) {
  if (argc < 3) { usage(); return 2; }
  const std::string in = argv[1], out = argv[2];
  MeshParams p;
  bool cloudOnly = false;
  std::string lang = "en", i18nDir = "i18n", factoryQuality;
  bool tableScan = false;
  int levelOffset = 0;
  double voxelMm = 0;
  std::string preset;
  for (int i = 3; i + 1 < argc; ++i)  // a preset sets the defaults; explicit flags below override them
    if (std::string(argv[i]) == "--preset") {
      preset = argv[i + 1];
      if (preset != "factory" && preset != "detailed") { usage(); return 2; }
      const jm::settings::ExportPresetValues v = jm::settings::exportPresetValues(preset);
      voxelMm = v.voxelMm == 1.0 && preset == "factory" ? 0 : v.voxelMm;  // factory: the input cloud is used as given
      p.trimBelowMedian = v.trimBelowMedian;
      p.maxGapMm = v.maxGapMm;
      p.islandAreaRatio = v.islandRatio;
      p.fillHolesMm = v.fillHolesMm;
      p.keepComponents = v.keepComponents;
      if (v.factoryLevel) factoryQuality = "normal";
      else p.resolution = v.resolutionMm;
    }
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : "0"; };
    if (a == "--resolution") p.resolution = std::atof(next());
    else if (a == "--trim") p.trimBelowMedian = std::atof(next());
    else if (a == "--island") p.islandAreaRatio = std::atof(next());
    else if (a == "--preset") preset = next();
    else if (a == "--keep") p.keepComponents = std::atoi(next());
    else if (a == "--fill-holes") p.fillHolesMm = std::atof(next());
    else if (a == "--depth") p.depthOverride = std::atoi(next());
    else if (a == "--voxel") voxelMm = std::atof(next());
    else if (a == "--max-gap") p.maxGapMm = std::atof(next());
    else if (a == "--max-edge") p.maxEdgeFactor = std::atof(next());
    else if (a == "--watertight") p.watertight = true;
    else if (a == "--cloud") cloudOnly = true;
    else if (a == "--factory-level") factoryQuality = next();
    else if (a == "--table") tableScan = true;
    else if (a == "--level-offset") levelOffset = std::atoi(next());
    else if (a == "--lang") lang = next();
    else if (a == "--i18n") i18nDir = next();
    else { usage(); return 2; }
  }
  jm::i18n::Translator tr;
  tr.load(i18nDir, lang);
  auto fail = [&](const Status& s) {
    std::fprintf(stderr, "%s\n", tr.tr(s.key, s.args).c_str());
    jm::log::error("fox-mesh", s.key);
    return s.cancelled ? 130 : 1;
  };
  auto progress = [&](double f, const char* stage) {
    if (f < 0) std::fprintf(stderr, "\r%-40s", tr.tr(stage).c_str());
    else std::fprintf(stderr, "\r%-40s %3.0f%%", tr.tr(stage).c_str(), f * 100);
    return true;
  };
  PointSet cloud;
  if (Status s = readPly(in, &cloud); !s) return fail(s);
  std::printf("%zu points read\n", cloud.points.size());
  if (voxelMm > 0) {
    fox::fusion::Cloud c;
    c.points = std::move(cloud.points);
    c.normals = std::move(cloud.normals);
    c = fox::fusion::voxelFilter(c, voxelMm, true);
    cloud.points = std::move(c.points);
    cloud.normals = std::move(c.normals);
    std::printf("voxel %.2f mm: %zu points\n", voxelMm, cloud.points.size());
  }
  Format fmt;
  if (!formatFromExtension(std::filesystem::path(out).extension().string(), fmt)) return fail(Status::error("export.error.format", {out}));
  if (cloudOnly || fmt == Format::Asc) {
    if (Status s = writeCloud(out, cloud, progress); !s) return fail(s);
    std::printf("\n%s\n", out.c_str());
    return 0;
  }
  if (!factoryQuality.empty()) {
    if (factoryQuality != "normal" && factoryQuality != "fine") { usage(); return 2; }
    const int level = std::clamp(factoryMeshLevel(boundingBoxMaxLength(cloud.points), !tableScan, factoryQuality == "fine") + levelOffset, 1, 7);
    const MeshLevelParams lp = factoryMeshLevelParams(level);
    p.resolution = lp.resolutionMm;
    p.samplesPerNode = lp.samplesPerNode;
    std::printf("factory fusion level %d: resolution %.2f mm, samples per node %.2f\n", level, lp.resolutionMm, lp.samplesPerNode);
  }
  TriMesh mesh;
  MeshReport rep;
  if (Status s = poissonMesh(cloud, p, mesh, &rep, progress); !s) return fail(s);
  if (Status s = writeMesh(out, mesh, progress); !s) return fail(s);
  std::printf("\ndepth %d, %zu vertices, %zu triangles, area %.0f mm2, volume %.0f mm3, %.1f s\n", rep.depth,
              rep.stats.vertices, rep.stats.triangles, rep.stats.area, rep.stats.volume, rep.seconds);
  if (p.maxGapMm > 0 || p.maxEdgeFactor > 0 || p.fillHolesMm > 0)
    std::printf("max-gap removed %zu vertices / %zu triangles, max-edge removed %zu triangles, islands %zu triangles, holes filled %zu, filter %.2f s\n", rep.gapVertices,
                rep.gapTriangles, rep.longEdgeTriangles, rep.islandTriangles, rep.holesFilled, rep.gapSeconds);
  if (rep.stats.watertight) std::printf("%s\n", tr.tr("export.report.watertight").c_str());
  else
    std::printf("%s\n", tr.tr("export.report.notWatertight", {std::to_string(rep.stats.holes), std::to_string(rep.stats.boundaryEdges),
                                                              std::to_string(rep.stats.nonManifoldEdges)}).c_str());
  std::printf("%s\n", out.c_str());
  return 0;
}
