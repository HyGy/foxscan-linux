// fox-depth-coverage: measures how many points the one-shot decoder delivers per frame under several decoder
// configurations (task 11), including the low-resolution valid-normal count that the fusion first-frame rule uses.
//
// usage: fox-depth-coverage --calib calib.txt [--noflip] [--static] [--configs a,b,...] [--csv FILE] DIR|IMAGE...
//   --noflip   images are already flipped by 180 deg (fox-capture output)
//   --static   the frames show one static scene: extra points of a configuration are checked against the union of
//              the default-configuration points of all frames (consistent if a reference point is within 1.5 mm)
//   --configs  subset of: default, remap-factory, remap-opencv, horiz-intuitive, smooth10, comp200, comp100,
//              comp50, comp0 (default: all; "default" = OneShotParams defaults, always the reference)
//   --csv      per-frame, per-configuration rows
// Metrics: features, accepted grid cells, points inside the depth window, mesh vertices, low-res (160x90) pixels
// with a valid normal (fox::fusion::countValidNormals, the factory to_cloud count), code agreement of the accepted
// features (bit equals the code bit of the decoded stripe and row type; correct labels give ~0.85-0.9, wrong ones
// ~0.5), and for points that the default configuration does not deliver: their code agreement, the share in
// "suspect" components (the code agrees at least as well with the labels shifted by +-1 or +-2 stripes, i.e. the
// component is probably mislabelled) and (--static) their consistency with the reference surface.
#include <opencv2/core.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "depth/oneshot.h"
#include "fusion/frame.h"

namespace fs = std::filesystem;

namespace {

struct Config {
  std::string name;
  fox::OneShotParams params;
};

std::vector<Config> allConfigs() {
  std::vector<Config> v;
  fox::OneShotParams p;
  v.push_back({"default", p});
  p = {};
  p.remap = fox::OneShotParams::Remap::Factory;
  v.push_back({"remap-factory", p});
  p = {};
  p.remap = fox::OneShotParams::Remap::OpenCV;
  v.push_back({"remap-opencv", p});
  p = {};
  p.horizontal = fox::OneShotParams::Horizontal::Intuitive;
  v.push_back({"horiz-intuitive", p});
  p = {};
  p.smooth = 10;
  v.push_back({"smooth10", p});
  for (int c : {200, 100, 50, 0}) {
    p = {};
    p.minComponent = c;
    v.push_back({"comp" + std::to_string(c), p});
  }
  return v;
}

// Sparse 1 mm voxel hash for "is there a reference point within r" queries (r <= 1 voxel).
class PointHash {
 public:
  void add(const cv::Point3d& p) { cells_[key(cell(p.x), cell(p.y), cell(p.z))].push_back(p); }
  bool near(const cv::Point3d& p, double r) const {
    const int cx = cell(p.x), cy = cell(p.y), cz = cell(p.z);
    for (int dz = -1; dz <= 1; ++dz)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
          const auto it = cells_.find(key(cx + dx, cy + dy, cz + dz));
          if (it == cells_.end()) continue;
          for (const cv::Point3d& q : it->second)
            if (cv::norm(p - q) <= r) return true;
        }
    return false;
  }

 private:
  static int cell(double v) { return static_cast<int>(std::floor(v)); }
  static long long key(int x, int y, int z) {
    return (static_cast<long long>(x + 100000) * 200003LL + (y + 100000)) * 200003LL + (z + 100000);
  }
  std::unordered_map<long long, std::vector<cv::Point3d>> cells_;
};

struct FrameStats {
  int features = 0, cells = 0, points = 0, meshVertices = 0, loValid = 0;
  int agree = 0;                 // accepted points whose bit matches the code
  int extra = 0, extraAgree = 0, extraNear = 0;  // points not delivered by the default configuration
  int extraSuspect = 0;          // extra points in components whose code agrees as well with a shifted label
  int missing = 0;               // default points this configuration does not deliver
  int edgeInGrid = 0;            // feature 0 or N-1 in the grid (the factory never grids them)
};

struct Decoded {
  FrameStats st;
  std::vector<fox::OneShotPoint> points;
  std::vector<uint8_t> bits;  // symbol bit of the feature of each point
  std::vector<int> comps;     // component id of each point
};

int usage() {
  std::fprintf(stderr,
               "usage: fox-depth-coverage --calib calib.txt [--noflip] [--static] [--configs a,b,...] [--csv FILE] "
               "DIR|IMAGE...\n");
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  std::string calibPath, csvPath, configList;
  bool flip = true, staticScene = false;
  std::vector<std::string> inputs;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
    if (a == "--calib") calibPath = next();
    else if (a == "--noflip") flip = false;
    else if (a == "--static") staticScene = true;
    else if (a == "--configs") configList = next();
    else if (a == "--csv") csvPath = next();
    else if (!a.empty() && a[0] == '-') return usage();
    else inputs.push_back(a);
  }
  if (calibPath.empty() || inputs.empty()) return usage();

  std::vector<Config> configs = allConfigs();
  if (!configList.empty()) {
    std::vector<Config> sel;
    std::stringstream ss(configList);
    std::string n;
    while (std::getline(ss, n, ',')) {
      auto it = std::find_if(configs.begin(), configs.end(), [&](const Config& c) { return c.name == n; });
      if (it == configs.end()) {
        std::fprintf(stderr, "unknown configuration: %s\n", n.c_str());
        return 2;
      }
      sel.push_back(*it);
    }
    configs = sel;
  }
  if (configs.empty() || configs.front().name != "default") configs.insert(configs.begin(), allConfigs().front());

  const fox::ParseResult pr = fox::loadCalibrationFile(calibPath);
  if (!pr.ok) {
    std::fprintf(stderr, "calibration: %s\n", pr.error.c_str());
    return 1;
  }
  std::vector<std::unique_ptr<fox::OneShotDecoder>> decs;
  for (const Config& c : configs) {
    std::string err;
    decs.push_back(fox::OneShotDecoder::create(pr.calib, c.params, &err));
    if (!decs.back()) {
      std::fprintf(stderr, "decoder (%s): %s\n", c.name.c_str(), err.c_str());
      return 1;
    }
  }
  const fox::OneShotDecoder& d0 = *decs.front();
  const fox::fusion::Camera lo = fox::fusion::Camera::fromK(d0.cameraLo(), d0.sizeLo());
  const fox::DecoderTables& T = d0.tables();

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

  // Decode every frame with every configuration.
  const size_t nc = configs.size(), nf = frames.size();
  std::vector<std::vector<Decoded>> D(nc, std::vector<Decoded>(nf));
  int failed = 0;
  for (size_t f = 0; f < nf; ++f) {
    cv::Mat a = cv::imread(frames[f].string(), cv::IMREAD_GRAYSCALE);
    if (a.empty()) {
      std::fprintf(stderr, "%s: cannot read\n", frames[f].string().c_str());
      ++failed;
      continue;
    }
    if (flip) cv::flip(a, a, -1);
    cv::parallel_for_(cv::Range(0, static_cast<int>(nc)), [&](const cv::Range& r) {
      for (int c = r.start; c < r.end; ++c) {
        fox::OneShotResult res;
        decs[c]->process(a, cv::Mat(), res);
        Decoded& out = D[c][f];
        FrameStats& s = out.st;
        s.features = static_cast<int>(res.features.size());
        s.cells = cv::countNonZero(res.grid >= 0);
        s.points = static_cast<int>(res.points.size());
        s.meshVertices = static_cast<int>(res.mesh.vertices.size());
        const int N = s.features;
        for (int L = 0; L < res.grid.rows; ++L)
          for (int st = 0; st < res.grid.cols; ++st) {
            const int i = res.grid.at<int32_t>(L, st);
            if (i == 0 || (N > 0 && i == N - 1)) ++s.edgeInGrid;
          }
        for (const fox::OneShotPoint& p : res.points) {
          const fox::OneShotFeature& ft = res.features[p.feature];
          if (ft.bit == T.bits.at<uint8_t>(T.rowType[p.line], p.stripe)) ++s.agree;
        }
        if (!res.depthLo.empty()) {
          cv::Mat vmap, nmap;
          fox::fusion::computeVertexNormalMaps(res.depthLo, lo, vmap, nmap);
          s.loValid = fox::fusion::countValidNormals(nmap);
        }
        for (const fox::OneShotPoint& p : res.points) {
          out.bits.push_back(res.features[p.feature].bit);
          out.comps.push_back(res.features[p.feature].group);
        }
        out.points = std::move(res.points);
      }
    });
  }

  // Reference surface (static scene): union of the default-configuration points of all frames.
  PointHash ref;
  if (staticScene)
    for (const Decoded& d : D[0])
      for (const fox::OneShotPoint& p : d.points) ref.add(p.p);

  // Extra / missing points against the default configuration of the same frame (by grid cell).
  for (size_t c = 1; c < nc; ++c)
    for (size_t f = 0; f < nf; ++f) {
      std::unordered_map<int, const fox::OneShotPoint*> base;
      for (const fox::OneShotPoint& p : D[0][f].points) base[p.line * 1000 + p.stripe] = &p;
      FrameStats& s = D[c][f].st;
      int matched = 0;
      struct Shift {
        int agree[5] = {0, 0, 0, 0, 0}, total[5] = {0, 0, 0, 0, 0}, extra = 0;
      };
      std::unordered_map<int, Shift> shifts;  // component id -> code agreement of its extra points at label + k
      for (size_t k = 0; k < D[c][f].points.size(); ++k) {
        const fox::OneShotPoint& p = D[c][f].points[k];
        auto it = base.find(p.line * 1000 + p.stripe);
        if (it != base.end() && cv::norm(it->second->p - p.p) < 0.5) {
          ++matched;
          continue;
        }
        ++s.extra;
        Shift& sh = shifts[D[c][f].comps[k]];
        ++sh.extra;
        for (int d = -2; d <= 2; ++d) {
          const int st = p.stripe + d;
          if (st < 0 || st >= T.bits.cols) continue;
          ++sh.total[d + 2];
          sh.agree[d + 2] += D[c][f].bits[k] == T.bits.at<uint8_t>(T.rowType[p.line], st);
        }
        if (D[c][f].bits[k] == T.bits.at<uint8_t>(T.rowType[p.line], p.stripe)) ++s.extraAgree;
        if (staticScene && ref.near(p.p, 1.5)) ++s.extraNear;
      }
      s.missing = static_cast<int>(D[0][f].points.size()) - matched;
      for (const auto& [id, sh] : shifts) {
        const double a0 = sh.total[2] ? double(sh.agree[2]) / sh.total[2] : 0.0;
        bool suspect = false;
        for (int d = 0; d < 5; ++d)
          if (d != 2 && sh.total[d] && double(sh.agree[d]) / sh.total[d] >= a0) suspect = true;
        if (suspect) s.extraSuspect += sh.extra;
      }
    }

  // Summary.
  auto mean = [&](size_t c, auto get) {
    double sum = 0;
    for (size_t f = 0; f < nf; ++f) sum += get(D[c][f].st);
    return nf ? sum / nf : 0.0;
  };
  auto minmax = [&](size_t c, auto get) {
    int lo_ = 1 << 30, hi_ = -(1 << 30);
    for (size_t f = 0; f < nf; ++f) lo_ = std::min(lo_, get(D[c][f].st)), hi_ = std::max(hi_, get(D[c][f].st));
    return std::pair<int, int>(lo_, hi_);
  };
  std::printf("%zu frames, flip %d, static %d\n", nf, flip ? 1 : 0, staticScene ? 1 : 0);
  std::printf("| config | features | points | mesh v | lo valid (min-max) | >=501 | agree | extra | extra agree | "
              "extra suspect | extra near ref | missing | edge in grid |\n"
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
  for (size_t c = 0; c < nc; ++c) {
    int pass = 0;
    long agree = 0, pts = 0, extra = 0, extraAgree = 0, extraNear = 0, extraSuspect = 0;
    for (size_t f = 0; f < nf; ++f) {
      const FrameStats& s = D[c][f].st;
      pass += s.loValid >= 501;
      agree += s.agree, pts += s.points, extra += s.extra, extraAgree += s.extraAgree, extraNear += s.extraNear;
      extraSuspect += s.extraSuspect;
    }
    const auto mm = minmax(c, [](const FrameStats& s) { return s.loValid; });
    std::printf("| %s | %.0f | %.1f | %.1f | %.1f (%d-%d) | %d/%zu | %.3f | %.1f | %s | %s | %s | %.1f | %.1f |\n",
                configs[c].name.c_str(), mean(c, [](const FrameStats& s) { return s.features; }),
                mean(c, [](const FrameStats& s) { return s.points; }),
                mean(c, [](const FrameStats& s) { return s.meshVertices; }),
                mean(c, [](const FrameStats& s) { return s.loValid; }), mm.first, mm.second, pass, nf,
                pts ? double(agree) / pts : 0.0, nf ? double(extra) / nf : 0.0,
                c == 0 ? "-" : (extra ? cv::format("%.3f", double(extraAgree) / extra).c_str() : "-"),
                c == 0 ? "-" : (extra ? cv::format("%.3f", double(extraSuspect) / extra).c_str() : "-"),
                c == 0 || !staticScene ? "-" : (extra ? cv::format("%.3f", double(extraNear) / extra).c_str() : "-"),
                mean(c, [](const FrameStats& s) { return s.missing; }),
                mean(c, [](const FrameStats& s) { return s.edgeInGrid; }));
  }

  if (!csvPath.empty()) {
    std::ofstream os(csvPath);
    os << "frame,config,features,cells,points,mesh_vertices,lo_valid,agree,extra,extra_agree,extra_suspect,extra_near,missing,"
          "edge_in_grid\n";
    for (size_t f = 0; f < nf; ++f)
      for (size_t c = 0; c < nc; ++c) {
        const FrameStats& s = D[c][f].st;
        os << frames[f].filename().string() << ',' << configs[c].name << ',' << s.features << ',' << s.cells << ','
           << s.points << ',' << s.meshVertices << ',' << s.loValid << ',' << s.agree << ',' << s.extra << ','
           << s.extraAgree << ',' << s.extraSuspect << ',' << s.extraNear << ',' << s.missing << ',' << s.edgeInGrid << '\n';
      }
    if (!os) {
      std::fprintf(stderr, "%s: write failed\n", csvPath.c_str());
      return 1;
    }
  }
  return failed > 0 ? 1 : 0;
}
