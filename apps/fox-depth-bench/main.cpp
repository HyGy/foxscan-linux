// fox-depth-bench: decode camera-A frames with the one-shot decoder, print per-stage timings, optionally write PLY.
//
// usage: fox-depth-bench --calib calib.txt [options] IMAGE|DIR...
//   --noflip            images are already flipped by 180 deg (fox-capture output); default: flip like the prototype
//   --repeat N          decode every frame N times (timing), default 1
//   --threads N         OpenCV worker threads (cv::setNumThreads), default: OpenCV's choice
//   --horiz vendor|intuitive   horizontal Viterbi direction (default vendor = factory)
//   --remap factory|opencv     camera-A remap (default factory; opencv = the Python prototype)
//   --ply DIR           write <frame>_points.ply (all points) and <frame>_mesh.ply (mesh + normals)
//   --rgbd DIR          write the 1/8 and 1/4 depth (16-bit PNG, 0.1 mm units) and colour images
// For DIR arguments every A_*.png is decoded; the camera-B image is the same name with A_ -> B_ (if present).
#include <opencv2/core.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "depth/oneshot.h"

namespace fs = std::filesystem;

namespace {

int usage() {
  std::fprintf(stderr,
               "usage: fox-depth-bench --calib calib.txt [--noflip] [--repeat N] [--threads N] "
               "[--horiz vendor|intuitive] [--remap opencv|factory] [--ply DIR] [--rgbd DIR] IMAGE|DIR...\n");
  return 2;
}

std::string bPartner(const fs::path& a) {
  const std::string name = a.filename().string();
  if (name.rfind("A_", 0) != 0) return {};
  const fs::path b = a.parent_path() / ("B_" + name.substr(2));
  return fs::exists(b) ? b.string() : std::string();
}

}  // namespace

int main(int argc, char** argv) {
  std::string calibPath, plyDir, rgbdDir;
  bool flip = true;
  int repeat = 1, threads = -1;
  fox::OneShotParams params;
  std::vector<std::string> inputs;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
    if (a == "--calib") calibPath = next();
    else if (a == "--noflip") flip = false;
    else if (a == "--repeat") repeat = std::max(1, std::atoi(next().c_str()));
    else if (a == "--threads") threads = std::atoi(next().c_str());
    else if (a == "--ply") plyDir = next();
    else if (a == "--rgbd") rgbdDir = next();
    else if (a == "--horiz") {
      const std::string v = next();
      if (v != "vendor" && v != "intuitive") return usage();
      params.horizontal = v == "vendor" ? fox::OneShotParams::Horizontal::Vendor : fox::OneShotParams::Horizontal::Intuitive;
    } else if (a == "--remap") {
      const std::string v = next();
      if (v != "opencv" && v != "factory") return usage();
      params.remap = v == "opencv" ? fox::OneShotParams::Remap::OpenCV : fox::OneShotParams::Remap::Factory;
    } else if (!a.empty() && a[0] == '-') return usage();
    else inputs.push_back(a);
  }
  if (calibPath.empty() || inputs.empty()) return usage();
  if (threads >= 0) cv::setNumThreads(threads);

  const fox::ParseResult pr = fox::loadCalibrationFile(calibPath);
  if (!pr.ok) {
    std::fprintf(stderr, "calibration: %s\n", pr.error.c_str());
    return 1;
  }
  std::string err;
  const auto dec = fox::OneShotDecoder::create(pr.calib, params, &err);
  if (!dec) {
    std::fprintf(stderr, "decoder: %s\n", err.c_str());
    return 1;
  }

  std::vector<fs::path> frames;
  for (const std::string& in : inputs) {
    if (fs::is_directory(in)) {
      std::vector<fs::path> v;
      for (const auto& e : fs::directory_iterator(in)) {
        const std::string n = e.path().filename().string();
        if (n.rfind("A_", 0) == 0 && e.path().extension() == ".png") v.push_back(e.path());
      }
      std::sort(v.begin(), v.end());
      frames.insert(frames.end(), v.begin(), v.end());
    } else {
      frames.emplace_back(in);
    }
  }
  for (const std::string& d : {plyDir, rgbdDir})
    if (!d.empty()) fs::create_directories(d);

  std::printf("threads %d, flip %d, horiz %s, remap %s\n", cv::getNumThreads(), flip ? 1 : 0,
              params.horizontal == fox::OneShotParams::Horizontal::Vendor ? "vendor" : "intuitive",
              params.remap == fox::OneShotParams::Remap::OpenCV ? "opencv" : "factory");
  fox::OneShotTimings sum;
  int runs = 0, failed = 0;
  fox::OneShotResult res;
  for (const fs::path& fp : frames) {
    cv::Mat a = cv::imread(fp.string(), cv::IMREAD_GRAYSCALE);
    if (a.empty()) {
      std::fprintf(stderr, "%s: cannot read\n", fp.string().c_str());
      ++failed;
      continue;
    }
    cv::Mat b;
    const std::string bp = bPartner(fp);
    if (!bp.empty()) b = cv::imread(bp, cv::IMREAD_COLOR);
    if (flip) {
      cv::flip(a, a, -1);
      if (!b.empty()) cv::flip(b, b, -1);
    }
    int status = 0;
    for (int r = 0; r < repeat; ++r) {
      status = dec->process(a, b, res);
      const fox::OneShotTimings& t = res.timings;
      sum.remap += t.remap, sum.derivatives += t.derivatives, sum.ridges += t.ridges, sum.linking += t.linking;
      sum.bits += t.bits, sum.labelling += t.labelling, sum.consistency += t.consistency;
      sum.triangulation += t.triangulation, sum.mesh += t.mesh, sum.rgbd += t.rgbd, sum.color += t.color;
      sum.total += t.total;
      ++runs;
    }
    int biggest = 0;
    for (int c : res.componentSizes) biggest = std::max(biggest, c);
    int depthPx = cv::countNonZero(res.depthLo);
    std::printf("%s: status %d, features %zu, chains %d, largest component %d, points %zu, mesh %zu v / %zu t, "
                "depth1/8 %d px, %.1f ms\n",
                fp.filename().string().c_str(), status, res.features.size(), res.chains, biggest, res.points.size(),
                res.mesh.vertices.size(), res.mesh.triangles.size(), depthPx, res.timings.total);
    const std::string stem = fp.stem().string();
    if (!plyDir.empty()) {
      std::vector<cv::Point3f> pts;
      for (const auto& p : res.points) pts.emplace_back(float(p.p.x), float(p.p.y), float(p.p.z));
      bool ok = fox::writePly((fs::path(plyDir) / (stem + "_points.ply")).string(), pts);
      ok = ok && fox::writePly((fs::path(plyDir) / (stem + "_mesh.ply")).string(), res.mesh.vertices,
                               &res.mesh.normals, &res.mesh.triangles);
      if (!ok) std::fprintf(stderr, "%s: PLY write failed\n", stem.c_str());
    }
    if (!rgbdDir.empty()) {
      auto save16 = [&](const cv::Mat& d, const std::string& n) {
        cv::Mat d16;
        d.convertTo(d16, CV_16U, 10.0);
        cv::imwrite((fs::path(rgbdDir) / (stem + n)).string(), d16);
      };
      save16(res.depthLo, "_depth_lo.png");
      save16(res.depthHi, "_depth_hi.png");
      if (!res.colorLo.empty()) {
        cv::imwrite((fs::path(rgbdDir) / (stem + "_color_lo.png")).string(), res.colorLo);
        cv::imwrite((fs::path(rgbdDir) / (stem + "_color_hi.png")).string(), res.colorHi);
      }
    }
  }
  if (runs > 0) {
    const double n = runs;
    std::printf("\nmean per frame over %d runs (ms):\n", runs);
    std::printf("  remap %.2f  derivatives %.2f  ridges %.2f  linking %.2f  bits %.2f  labelling %.2f\n",
                sum.remap / n, sum.derivatives / n, sum.ridges / n, sum.linking / n, sum.bits / n,
                sum.labelling / n);
    std::printf("  consistency %.2f  triangulation %.2f  mesh %.2f  rgbd %.2f  color %.2f\n", sum.consistency / n,
                sum.triangulation / n, sum.mesh / n, sum.rgbd / n, sum.color / n);
    std::printf("  total %.2f ms  ->  %.1f fps\n", sum.total / n, 1000.0 * n / sum.total);
  }
  return failed > 0 ? 1 : 0;
}
