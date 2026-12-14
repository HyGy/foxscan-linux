// fox-rscan-info: inspect and export factory JMStudio .rscan scan files (see src/rscan/rscan.h).
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "rscan/rscan.h"

namespace fs = std::filesystem;
using namespace fox::rscan;

namespace {

int usage(int rc) {
  std::fputs(
      "usage: fox-rscan-info FILE.rscan|PROJECT_DIR [--frames] [--ply OUT.ply [--every N]] [--images DIR]\n"
      "                      [--poses OUT.csv]\n"
      "Prints the header and a trajectory summary. --frames lists every frame. --ply writes the merged world-frame\n"
      "point cloud (positions, normals, colours; the stored points are already in the world frame, so the stored\n"
      "poses are not applied again). --images writes B_NNNN.png (BGR, factory orientation, only the frames that carry\n"
      "an image; camera A images are not stored in .rscan). --poses writes camera A -> world poses as CSV.\n",
      rc == 0 ? stdout : stderr);
  return rc;
}

std::string resolve(const std::string& arg) {
  std::error_code ec;
  if (!fs::is_directory(arg, ec)) return arg;
  for (const auto& e : fs::directory_iterator(fs::path(arg) / "Scans", ec))
    if (e.path().extension() == ".rscan") return e.path().string();
  return arg;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return usage(2);
  std::string in, ply, images, poses;
  bool frames = false;
  size_t every = 1;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&]() -> std::string { return i + 1 < argc ? argv[++i] : (std::exit(usage(2)), std::string()); };
    if (a == "-h" || a == "--help") return usage(0);
    if (a == "--frames") frames = true;
    else if (a == "--ply") ply = val();
    else if (a == "--every") every = std::strtoul(val().c_str(), nullptr, 10);
    else if (a == "--images") images = val();
    else if (a == "--poses") poses = val();
    else if (!a.empty() && a[0] != '-' && in.empty()) in = a;
    else return usage(2);
  }
  if (in.empty()) return usage(2);

  RScan scan;
  std::string err;
  if (!scan.open(resolve(in), &err)) {
    std::fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  const Header& h = scan.header();
  std::printf("version %s  name %s  items %u  (fields 2/3/5: %llu %llu %llu)\n", h.version.c_str(), h.name.c_str(),
              h.items, static_cast<unsigned long long>(h.field2), static_cast<unsigned long long>(h.field3),
              static_cast<unsigned long long>(h.field5));
  for (const auto& [k, v] : h.properties) std::printf("  %s = %s\n", k.c_str(), v.c_str());

  Summary s;
  if (!summarize(scan, s, &err)) {
    std::fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  std::printf("frames %zu  with image %zu  counter gaps %zu\n", s.frames, s.imageFrames, s.counterGaps);
  std::printf("points per frame min %zu mean %.0f max %zu\n", s.minPoints, s.meanPoints, s.maxPoints);
  std::printf("trajectory %.0f mm  max step %.1f mm  max rotation step %.1f deg  total rotation %.1f deg\n",
              s.trajectoryLength, s.maxStep, s.maxRotStepDeg, s.totalRotDeg);

  if (frames) {
    Frame f;
    for (size_t i = 0; i < scan.size(); ++i) {
      if (!scan.readFrame(i, f, false, &err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
      }
      std::printf("%4zu %-14s counter %u image %d points %5zu t = %8.2f %8.2f %8.2f\n", i, f.name.c_str(), f.counter,
                  f.hasImage ? 1 : 0, f.points.size(), f.pose(0, 3), f.pose(1, 3), f.pose(2, 3));
    }
  }
  if (!poses.empty() && !writePosesCsv(scan, poses, &err)) {
    std::fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  if (!images.empty()) {
    const size_t n = writeImages(scan, images, &err);
    std::printf("wrote %zu images to %s\n", n, images.c_str());
    if (!err.empty()) {
      std::fprintf(stderr, "error: %s\n", err.c_str());
      return 1;
    }
  }
  if (!ply.empty()) {
    if (!writeMergedPly(scan, ply, every, &err)) {
      std::fprintf(stderr, "error: %s\n", err.c_str());
      return 1;
    }
    std::printf("wrote %s\n", ply.c_str());
  }
  return 0;
}
