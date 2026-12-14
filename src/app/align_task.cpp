#include "app/align_task.h"

#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <sstream>

namespace fox::app {

fox::align::AlignParams alignParamsFor(const fox::exp::PointSet& reference) {
  fox::align::AlignParams p;
  if (!reference.points.empty()) {
    Eigen::Vector3f lo = reference.points[0], hi = reference.points[0];
    for (const auto& q : reference.points) {
      lo = lo.cwiseMin(q);
      hi = hi.cwiseMax(q);
    }
    const double diag = (hi - lo).cast<double>().norm();
    p.voxel = std::clamp(diag / 24.0, 1.5, 10.0);
  }
  p.delta = p.voxel / 2;
  p.ransacDistance = 1.5 * p.voxel;
  p.minPoints = 50;
  return p;
}

fox::exp::Status parseMarkerPairs(const std::string& text, std::vector<fox::align::MarkerPair>* out) {
  out->clear();
  std::istringstream in(text);
  std::string line;
  int no = 0;
  while (std::getline(in, line)) {
    ++no;
    for (char& c : line)
      if (c == ',' || c == ';' || c == '\t' || c == '\r') c = ' ';
    const size_t first = line.find_first_not_of(' ');
    if (first == std::string::npos || line[first] == '#') continue;
    std::istringstream ls(line);
    double v[6];
    int n = 0;
    std::string tok;
    while (ls >> tok) {
      char* end = nullptr;
      const double d = std::strtod(tok.c_str(), &end);
      if (n >= 6 || end == tok.c_str() || *end != '\0' || !std::isfinite(d)) return fox::exp::Status::error("app.align.parseError", {std::to_string(no)});
      v[n++] = d;
    }
    if (n != 6) return fox::exp::Status::error("app.align.parseError", {std::to_string(no)});
    out->push_back({Eigen::Vector3d(v[0], v[1], v[2]), Eigen::Vector3d(v[3], v[4], v[5])});
  }
  return fox::exp::Status::success();
}

std::string formatMarkerPairs(const std::vector<fox::align::MarkerPair>& pairs) {
  std::string s;
  char buf[200];
  for (const auto& p : pairs) {
    std::snprintf(buf, sizeof buf, "%.4f %.4f %.4f  %.4f %.4f %.4f\n", p.src.x(), p.src.y(), p.src.z(), p.dst.x(), p.dst.y(), p.dst.z());
    s += buf;
  }
  return s;
}

}  // namespace fox::app
