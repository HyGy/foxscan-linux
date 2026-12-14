// fox-align: automatic alignment of several scan clouds (PLY with normals) into the frame of a reference scan.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "align/align.h"
#include "export/io.h"
#include "settings/i18n.h"
#include "settings/log.h"

using namespace fox::align;

static void usage() {
  std::printf(
      "fox-align OUT.ply IN1.ply IN2.ply [IN3.ply ...] [options]\n"
      "  Aligns the scans (point clouds with normals, mm) to the reference and writes the merged cloud.\n"
      "  --ref N          reference scan index, 0-based (default 0)\n"
      "  --transforms F   write the per-scan 4x4 transforms (scan -> reference, row-major) as JSON\n"
      "  --pose-graph     global pose-graph optimisation over all pair results\n"
      "  --voxel MM       global registration voxel (default 10)   --delta MM  ICP inlier distance (default 5)\n"
      "  --min-overlap F  accept pairs with overlap >= F (default 0.3)   --merge-voxel MM  average the merged cloud\n"
      "  --lang en|hu     message language (default en)   --i18n DIR  translation folder (default ./i18n)\n");
}

int main(int argc, char** argv) {
  std::vector<std::string> files;
  std::string out, lang = "en", i18nDir = "i18n", transformsPath;
  int ref = 0;
  AlignParams p;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : "0"; };
    if (a == "--ref") ref = std::atoi(next());
    else if (a == "--transforms") transformsPath = next();
    else if (a == "--pose-graph") p.poseGraph = true;
    else if (a == "--voxel") p.voxel = std::atof(next());
    else if (a == "--delta") p.delta = std::atof(next());
    else if (a == "--min-overlap") p.minOverlap = std::atof(next());
    else if (a == "--merge-voxel") p.mergeVoxel = std::atof(next());
    else if (a == "--lang") lang = next();
    else if (a == "--i18n") i18nDir = next();
    else if (!a.empty() && a[0] == '-') { usage(); return 2; }
    else if (out.empty()) out = a;
    else files.push_back(a);
  }
  if (out.empty() || files.empty()) { usage(); return 2; }
  p.ransacDistance = 1.5 * p.voxel;
  jm::i18n::Translator tr;
  tr.load(i18nDir, lang);
  auto fail = [&](const fox::exp::Status& s) {
    std::fprintf(stderr, "\n%s\n", tr.tr(s.key, s.args).c_str());
    jm::log::error("fox-align", s.key);
    return s.cancelled ? 130 : 1;
  };
  std::vector<PointSet> scans(files.size());
  for (size_t i = 0; i < files.size(); ++i) {
    if (auto s = fox::exp::readPly(files[i], &scans[i]); !s) return fail(s);
    std::printf("scan %zu: %zu points (%s)\n", i, scans[i].points.size(), files[i].c_str());
  }
  auto progress = [&](double f, const char* stage) {
    std::fprintf(stderr, "\r%-40s %3.0f%%", tr.tr(stage).c_str(), f * 100);
    return true;
  };
  AlignResult res;
  if (auto s = alignScans(scans, ref, p, &res, progress); !s) return fail(s);
  std::printf("\n");
  for (size_t i = 0; i < res.scans.size(); ++i) {
    const auto& r = res.scans[i];
    if (static_cast<int>(i) == ref) std::printf("scan %zu: reference\n", i);
    else if (r.status) std::printf("scan %zu: aligned to %d, overlap %.0f %%, inlier rms %.2f mm\n", i, r.parent, r.pair.overlap * 100, r.pair.rmse);
    else std::printf("scan %zu: NOT aligned: %s\n", i, tr.tr(r.status.key, r.status.args).c_str());
  }
  std::printf("rms over all pairs %.2f mm, %.1f s%s\n", res.rmsAllEdges, res.ms / 1000, res.poseGraphApplied ? ", pose graph" : "");
  if (auto s = fox::exp::writePly(out, res.merged); !s) return fail(s);
  if (!transformsPath.empty()) {
    FILE* f = std::fopen(transformsPath.c_str(), "w");
    if (!f) return fail(fox::exp::Status::error("export.error.io", {transformsPath}));
    std::fprintf(f, "{\"reference\": %d, \"scans\": [\n", ref);
    for (size_t i = 0; i < res.transforms.size(); ++i) {
      std::fprintf(f, "  {\"index\": %zu, \"aligned\": %s, \"file\": \"%s\", \"transform\": [", i,
                   (static_cast<int>(i) == ref || res.scans[i].status) ? "true" : "false", files[i].c_str());
      for (int k = 0; k < 16; ++k) std::fprintf(f, "%s%.9g", k ? ", " : "", res.transforms[i](k / 4, k % 4));
      std::fprintf(f, "]}%s\n", i + 1 < res.transforms.size() ? "," : "");
    }
    std::fprintf(f, "]}\n");
    std::fclose(f);
  }
  std::printf("%s\n", out.c_str());
  return 0;
}
