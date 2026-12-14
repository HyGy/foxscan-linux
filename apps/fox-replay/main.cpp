// fox-replay: offline replay of a recorded Fox sequence (fox-capture output: A_NNNN.png, B_NNNN.png) through the
// one-shot decoder and the factory keyframe tracker (fox_fusion), then the factory post-scan optimisation. Writes
// per-frame poses (tracking and optimised) and the merged clouds.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <atomic>
#include <map>
#include <mutex>
#include <thread>
#include <memory>
#include <set>
#include <unordered_map>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "calib/calib.h"
#include "capture/synth_b.h"
#include "cloud/store.h"
#include "depth/oneshot.h"
#include "fusion/fusion.h"
#include "pipeline.h"
#include "settings/log.h"
#include "settings/settings.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using fox::fusion::FrameStatus;
using fox::fusion::Mat4;

namespace {

int usage(int rc) {
  std::fputs(
      "usage: fox-replay --in DIR [--out DIR] [--calib FILE] [--settings FILE] [--first N] [--count N]\n"
      "                  [--min-first-points N] [--reanchor [N]] [--reanchor-min-sift N]\n"
      "                  [--min-first-sift N] [--slam texture|geometry] [--sensitivity 1..10]\n"
      "                  [--no-postscan] [--no-offline] [--serial] [--kf-edge-ratio R]\n                  [--loop-fast] [--offline-fast-nn] [--compare] [--kf-icp] [--seed N] [--loop-max-angle DEG] [--loop-max-dist MM] [--loop-max-pairs N]\n"
      "                  [--prior] [--retry N] [--icp-schedule D1,D2,..] [--final-dist MM] [--final-iters N]\n"
      "                  [--max-pred-gap N] [--max-pred-err MM] [--max-last-step MM] [--icp-reloc N] [--ransac-retries N] [--frame-seed] [--diag] [--thickness] [-v]\n"
      "Replays a fox-capture recording (A_NNNN.png gray, B_NNNN.png BGR, both already flipped) through the one-shot\n"
      "decoder and the factory tracker (SIFT/FPFH + RANSAC, projective point-to-plane + photometric ICP, keyframes,\n"
      "relocalisation), then runs the factory post-scan optimisation: optimize_poses (pose graphs + keyframe loop\n"
      "pairs) and optimize_offline (grouped multi-view ICP). Writes into --out DIR (default ./fox-replay-out):\n"
      "  poses.csv            one row per pair: pair, status, frame index, keyframe, timings, tracking pose_A\n"
      "                       (camera A -> world, 3x4)\n"
      "  edges.csv            stored matches: src, dst (frame indices), T (3x4, camera-B frames), information diagonal\n"
      "  merged.ply           one-shot mesh vertices + normals of all tracked frames with the tracking poses\n"
      "                       (world = camera A of the first frame, mm)\n"
      "  poses_optimised.csv  pair, frame index, optimised pose_A (after the post-scan optimisation)\n"
      "  loop_edges.csv       accepted keyframe loop pairs (same columns as edges.csv)\n"
      "  merged_optimised.ply the same vertices with the optimised poses, through the factory voxel_filter (1 mm)\n"
      "--slam geometry = factory SLAM Mode Geometry (FPFH-only matching + point-to-plane ICP, no photometric term);\n"
      "texture (default) = SIFT then FPFH + photometric ICP. --sensitivity N = the factory Sensitivity slider (decoder\n"
      "vertical Viterbi bonus, default 5). Both default to --settings scan.slamMode / scan.sensitivity.\n"
      "--a-only = factory Color Scanning off: camera B is replaced by the image synthesised from A (as the camera-A-only\n"
      "capture mode delivers it) instead of the recorded B_NNNN.png.\n"
      "Tracking robustness (deviations, default off = factory; docs/tasks/06-fusion.md): --prior = ICP from a\n"
      "constant-velocity prediction before the feature match; --retry N = on failure ICP from the prediction against\n"
      "the last N tracked frames before relocalisation; --icp-schedule = ungated coarse ICP levels (mm) before the\n"
      "gated final level (--final-dist, default 3 mm, --final-iters, default 3); --max-pred-gap = pair gap beyond\n"
      "which the prediction is zero velocity (default 5); --max-pred-err = reject such poses farther than MM from the\n"
      "prediction (also bounds --icp-reloc); --max-last-step MM = reject them when the last ICP update is larger\n"
      "(not converged); --icp-reloc N = after a failed relocalisation try N keyframes by ICP\n"
      "(nearest to the last pose / in turn); --ransac-retries N = rerun a failed odometry RANSAC; --frame-seed = per-frame random engine.\n"
      "Each defaults to the --settings fusion.track* value. --diag writes diag.csv (per-pair tracking stages);\n"
      "--thickness prints the surface layer thickness of the tracking poses (consistency check).\n"
      "--bench NAME:SPEC (repeatable) --seeds 1,2,..: decode once, then track every variant x seed and print one\n"
      "summary line each (SPEC = comma list of prior, retry=N, sched=D1/D2, fdist=MM, fiters=N, gap=N, perr=MM, step=MM,\n"
      "reloc=N, rretry=N, fseed, kficp; empty or 'factory' = the base parameters); writes bench_NAME_sSEED.csv.\n"
      "--bench-jobs N runs N variants at the same time (timings then include the contention).\n"
      "--settings FILE reads the fusion settings (fusion.minFirstFramePoints, postScanOptimisation,\n"
      "offlineRefinement; defaults = factory). --min-first-points overrides the factory minimum of 501 valid points\n"
      "for the first frame (a deviation; use only for experiments). --no-postscan / --no-offline skip the post-scan\n"
      "steps. --reanchor [N] (deviation, default off): a model of <= 3 frames is discarded after N (default 15, or the\n"
      "settings value) consecutive lost frames and restarted on a frame with >= --reanchor-min-sift (default 30)\n"
      "SIFT keypoints; --min-first-sift N also gates the very first frame. --serial processes one pair at a time (honest per-frame timings for the 10 fps budget; by default\n"
      "pairs are decoded and preprocessed in parallel batches). Calibration: --calib FILE, else the first valid file\n"
      "in the local cache (no network access).\n",
      rc == 0 ? stdout : stderr);
  return rc;
}

std::string findCachedCalibration() {
  const std::string dir = jm::cloud::defaultCalibDir();
  std::error_code ec;
  for (const auto& e : fs::directory_iterator(dir, ec)) {
    const std::string n = e.path().filename().string();
    if (n.rfind("calib_", 0) != 0 || e.path().extension() != ".txt") continue;
    const std::string sn = n.substr(6, n.size() - 6 - 4);
    if (jm::cloud::hasValidCached(dir, sn)) return jm::cloud::calibPath(dir, sn);
  }
  return {};
}

std::string pairName(const char* prefix, int i) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%s_%04d.png", prefix, i);
  return buf;
}

double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

void printSeries(const char* name, const std::vector<double>& v) {
  const auto s = fox::live::summarize(v);
  std::printf("  %-14s n %5zu  min %7.2f  p50 %7.2f  p95 %7.2f  max %7.2f  mean %7.2f ms\n", name, s.n, s.min, s.p50,
              s.p95, s.max, s.mean);
}

const char* statusName(FrameStatus s) {
  switch (s) {
    case FrameStatus::Lost: return "lost";
    case FrameStatus::New: return "new";
    case FrameStatus::Ready: return "ready";
    case FrameStatus::Tracked: return "tracked";
    case FrameStatus::Keyframe: return "keyframe";
    case FrameStatus::Anchor: return "anchor";
  }
  return "?";
}

struct Slot {
  int pair = -1;
  bool decoded = false;
  fox::OneShotResult res;
  fox::fusion::FramePtr frame;
  double decodeMs = 0, preprocessMs = 0;
};


// ---- post-scan variant comparison (--compare) -------------------------------------------------------------------

struct VariantResult {
  std::string name;
  fox::fusion::PostScanReport post;
  fox::fusion::OfflineReport off;
  std::vector<Mat4> poses;
  std::set<std::pair<int, int>> loopPairs;
  double totalMs = 0;
};

// Vertices of a frame (camera-B frame), every `step`-th valid pixel.
std::vector<Eigen::Vector3f> frameVertices(const fox::fusion::Frame& f, int step) {
  std::vector<Eigen::Vector3f> v;
  int k = 0;
  for (int y = 0; y < f.vmap.rows; ++y)
    for (int x = 0; x < f.vmap.cols; ++x) {
      if (std::isnan(f.nmap.at<cv::Vec3f>(y, x)[0])) continue;
      if (k++ % step) continue;
      const cv::Vec3f p = f.vmap.at<cv::Vec3f>(y, x);
      v.emplace_back(p[0], p[1], p[2]);
    }
  return v;
}

// Layer thickness of the merged surface: for every sampled vertex the distance to the nearest vertex of another frame
// (|index difference| in [lo, hi]) within 2 mm; mean / RMS over the vertices that have a partner, and their share.
struct Thickness {
  double mean = 0, rms = 0, share = 0;
  std::vector<double> frameMean, frameShare;  // per frame: mean distance of the partnered vertices, partnered share
};
Thickness thickness(const std::vector<std::shared_ptr<fox::fusion::Frame>>& frames, const std::vector<Mat4>& poses, int lo, int hi) {
  const double cell = 2.0;
  std::unordered_map<uint64_t, std::vector<std::pair<int, Eigen::Vector3f>>> grid;
  auto key = [](int x, int y, int z) {
    return (uint64_t(uint32_t(x + 4096) & 0x1fffff) << 42) | (uint64_t(uint32_t(y + 4096) & 0x1fffff) << 21) | uint64_t(uint32_t(z + 4096) & 0x1fffff);
  };
  std::vector<std::vector<Eigen::Vector3f>> world(frames.size());
  for (size_t i = 0; i < frames.size(); ++i) {
    for (const Eigen::Vector3f& p : frameVertices(*frames[i], 2)) {
      const Eigen::Vector3f w = (poses[i] * p.cast<double>().homogeneous()).head<3>().cast<float>();
      world[i].push_back(w);
      grid[key(int(std::floor(w.x() / cell)), int(std::floor(w.y() / cell)), int(std::floor(w.z() / cell)))].emplace_back(int(i), w);
    }
  }
  std::vector<double> sum(frames.size(), 0), sum2(frames.size(), 0);
  std::vector<long> hit(frames.size(), 0), tot(frames.size(), 0);
  cv::parallel_for_(cv::Range(0, int(frames.size())), [&](const cv::Range& r) {
    for (int i = r.start; i < r.end; ++i)
      for (size_t k = 0; k < world[i].size(); k += 2) {
        const Eigen::Vector3f& w = world[i][k];
        ++tot[i];
        float best = 2.f * 2.f;
        bool found = false;
        const int cx = int(std::floor(w.x() / cell)), cy = int(std::floor(w.y() / cell)), cz = int(std::floor(w.z() / cell));
        for (int dx = -1; dx <= 1; ++dx)
          for (int dy = -1; dy <= 1; ++dy)
            for (int dz = -1; dz <= 1; ++dz) {
              auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
              if (it == grid.end()) continue;
              for (const auto& [j, p] : it->second) {
                const int d = std::abs(j - i);
                if (d < lo || d > hi) continue;
                const float d2 = (p - w).squaredNorm();
                if (d2 < best) best = d2, found = true;
              }
            }
        if (found) {
          ++hit[i];
          sum[i] += std::sqrt(best);
          sum2[i] += best;
        }
      }
  });
  Thickness t;
  double s = 0, s2 = 0;
  long h = 0, n = 0;
  for (size_t i = 0; i < frames.size(); ++i) {
    s += sum[i], s2 += sum2[i], h += hit[i], n += tot[i];
    t.frameMean.push_back(hit[i] ? sum[i] / hit[i] : -1);
    t.frameShare.push_back(tot[i] ? double(hit[i]) / tot[i] : 0);
  }
  if (h) t.mean = s / h, t.rms = std::sqrt(s2 / h);
  if (n) t.share = double(h) / n;
  return t;
}

// Mean displacement (mm) of every frame's vertices between two pose sets, summarised over the frames, and the largest rotation difference.
void poseDifference(const std::vector<std::shared_ptr<fox::fusion::Frame>>& frames, const std::vector<Mat4>& a, const std::vector<Mat4>& b,
                    double* meanMm, double* p95Mm, double* maxMm, double* maxDeg) {
  std::vector<double> per;
  *maxDeg = 0;
  for (size_t i = 0; i < frames.size(); ++i) {
    const auto v = frameVertices(*frames[i], 3);
    double s = 0;
    for (const auto& p : v) {
      const Eigen::Vector4d h = p.cast<double>().homogeneous();
      s += ((a[i] * h) - (b[i] * h)).head<3>().norm();
    }
    per.push_back(v.empty() ? 0 : s / v.size());
    const Eigen::Matrix3d R = a[i].topLeftCorner<3, 3>().transpose() * b[i].topLeftCorner<3, 3>();
    *maxDeg = std::max(*maxDeg, Eigen::AngleAxisd(R).angle() * 180.0 / M_PI);
  }
  std::sort(per.begin(), per.end());
  *meanMm = 0;
  for (double d : per) *meanMm += d / per.size();
  *p95Mm = per.empty() ? 0 : per[std::min(per.size() - 1, size_t(per.size() * 0.95))];
  *maxMm = per.empty() ? 0 : per.back();
}

// ---- tracking variants on the same decoded frames (--bench) ----------------------------------------------------

// Applies a variant spec ("prior,retry=3,sched=10/6,fdist=3,fiters=3,gap=5,perr=8,rretry=2,fseed,kficp") to params.
bool applySpec(const std::string& spec, fox::fusion::FusionParams& p) {
  size_t a = 0;
  while (a < spec.size()) {
    const size_t b = std::min(spec.find(',', a), spec.size());
    const std::string tok = spec.substr(a, b - a);
    a = b + 1;
    if (tok.empty() || tok == "factory") continue;
    const size_t eq = tok.find('=');
    const std::string k = tok.substr(0, eq), v = eq == std::string::npos ? "" : tok.substr(eq + 1);
    if (k == "prior") p.trackMotionPrior = true;
    else if (k == "retry") p.trackRetryFrames = std::atoi(v.c_str());
    else if (k == "sched") {
      p.trackIcpSchedule.clear();
      for (size_t c = 0; c < v.size();) {
        const size_t d = std::min(v.find('/', c), v.size());
        p.trackIcpSchedule.push_back(std::atof(v.substr(c, d - c).c_str()));
        c = d + 1;
      }
    } else if (k == "fdist") p.trackIcpFinalDistance = std::atof(v.c_str());
    else if (k == "fiters") p.trackFinalIterations = std::atoi(v.c_str());
    else if (k == "gap") p.trackMaxPredictGap = std::atoi(v.c_str());
    else if (k == "perr") p.trackMaxPredictionErrorMm = std::atof(v.c_str());
    else if (k == "step") p.trackMaxLastStepMm = std::atof(v.c_str());
    else if (k == "reloc") p.trackIcpRelocalisation = std::atoi(v.c_str());
    else if (k == "rretry") p.trackRansacRetries = std::atoi(v.c_str());
    else if (k == "fseed") p.trackPerFrameSeed = true;
    else if (k == "kficp") p.keyframeCheckIcp = true;
    else return false;
  }
  return true;
}

struct BenchInput {
  int pair;
  fox::fusion::FrameInput in;
};

// Runs every variant x seed on the same decoded frames (`jobs` of them at a time, each tracking its own Fusion in
// order): one summary line each, and bench_<name>_s<seed>.csv with the per-pair path, tracking time, per-frame
// agreement with non-neighbour frames and the tracking pose (camera B -> world) for offline checks.
int runBench(const std::vector<BenchInput>& inputs, int decodeFailed, const fox::fusion::FusionParams& base,
             const fox::fusion::Camera& lo, const fox::fusion::Camera& hi, const std::vector<std::string>& specs,
             const std::vector<int>& seeds, int jobs, const std::string& outDir) {
  using fox::fusion::TrackPath;
  static const char* kPath[] = {"none", "first", "prior", "factory", "retry", "relocalised", "icp_reloc", "lost"};
  std::printf("bench: %zu decoded pairs, %d decode failures\n", inputs.size(), decodeFailed);
  struct Job {
    std::string name;
    fox::fusion::FusionParams params;
    int seed;
  };
  std::vector<Job> list;
  for (const std::string& full : specs) {
    const size_t colon = full.find(':');
    const std::string name = colon == std::string::npos ? full : full.substr(0, colon);
    const std::string spec = colon == std::string::npos ? "" : full.substr(colon + 1);
    for (int seed : seeds) {
      fox::fusion::FusionParams vp = base;
      vp.seed = static_cast<uint32_t>(seed);
      if (!applySpec(spec, vp)) {
        std::fprintf(stderr, "bad variant spec: %s\n", full.c_str());
        return 2;
      }
      list.push_back({name, vp, seed});
    }
  }
  std::mutex outMu;
  auto runOne = [&](const Job& job) {
    fox::fusion::Fusion fu(job.params, lo, hi);
    std::vector<fox::fusion::FramePtr> frames(inputs.size());
    for (size_t k = 0; k < inputs.size(); ++k) frames[k] = fu.preprocess(inputs[k].in);
    std::vector<double> ms;
    std::vector<int> path(inputs.size());
    int lost = 0, reloc = 0, cur = 0, longLost = 0, episodes = 0;
    for (size_t k = 0; k < inputs.size(); ++k) {
      fox::fusion::TrackResult tr;
      try {
        tr = fu.track(frames[k]);
      } catch (const std::exception& e) {
        jm::log::error("replay", "tracking pair " + std::to_string(inputs[k].pair) + ": " + e.what());
        tr.status = FrameStatus::Lost;
        tr.diag.path = TrackPath::Lost;
      }
      ms.push_back(tr.ms);
      path[k] = static_cast<int>(tr.diag.path);
      const bool l = tr.status == FrameStatus::Lost;
      lost += l;
      reloc += tr.relocalised;
      if (l) ++cur;
      if ((!l || k + 1 == inputs.size()) && cur) {
        ++episodes;
        if (cur > 20) longLost += cur;
        cur = 0;
      }
    }
    std::vector<Mat4> P;
    for (const auto& f : fu.frames()) P.push_back(f->pose);
    const auto tn = thickness(fu.frames(), P, 1, 5);
    const auto tf = thickness(fu.frames(), P, 20, 100000);
    const auto tc = thickness(fu.frames(), P, 10, 100000);  // per-frame agreement with non-neighbour frames
    const auto st = fox::live::summarize(ms);
    const auto& ks = fu.trackStats();
    std::ofstream o(fs::path(outDir) / ("bench_" + job.name + "_s" + std::to_string(job.seed) + ".csv"));
    o << "pair,path,track_ms,far_mean,far_share,r00,r01,r02,tx,r10,r11,r12,ty,r20,r21,r22,tz\n";
    for (size_t k = 0; k < inputs.size(); ++k) {
      const auto& f = frames[k];
      const int fi = f->status != FrameStatus::Lost ? f->index : -1;
      o << inputs[k].pair << "," << kPath[path[k]] << "," << ms[k] << "," << (fi >= 0 ? tc.frameMean[fi] : -1) << ","
        << (fi >= 0 ? tc.frameShare[fi] : -1);
      const Mat4 T = fi >= 0 ? f->pose : Mat4::Zero();
      for (int i = 0; i < 3; ++i)
        for (int c = 0; c < 4; ++c) o << "," << T(i, c);
      o << "\n";
    }
    std::lock_guard<std::mutex> lk(outMu);
    std::printf("bench %-14s seed %d: tracked %4zu lost %4d reloc %3d keyframes %4zu | lost episodes %3d, in episodes >20: %4d"
                " | prior %d/%d retry %d/%d icpreloc %d rej %d nc %d | track p50 %.1f p95 %.1f max %.1f ms | thick nb %.3f"
                " far %.3f mm (%.0f%%)\n",
                job.name.c_str(), job.seed, fu.frames().size(), lost, reloc, fu.keyframes().size(), episodes, longLost,
                ks.priorOk, ks.priorTried, ks.retryOk, ks.retryTried, ks.icpRelocOk, ks.predictionRejected,
                ks.notConverged, st.p50, st.p95, st.max, tn.mean, tf.mean, 100 * tf.share);
    std::fflush(stdout);
  };
  std::atomic<size_t> next{0};
  std::vector<std::thread> pool;
  for (int t = 0; t < std::max(1, jobs); ++t)
    pool.emplace_back([&] {
      for (size_t j; (j = next++) < list.size();) {
        try {
          runOne(list[j]);
        } catch (const std::exception& e) {
          jm::log::error("replay", "bench " + list[j].name + ": " + e.what());
        }
      }
    });
  for (auto& t : pool) t.join();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string inDir, outDir = "fox-replay-out", calibArg, settingsArg;
  int first = 0, count = -1, minFirst = -1, reLost = -1, reSift = -1, firstSift = -1;
  bool reanchor = false;
  std::string slamArg;
  int sensitivity = -1;
  double kfEdgeRatio = -1, loopAngle = 0, loopDist = 0;
  int loopPairs = 0;
  bool loopFast = false, offlineFastNN = false, compare = false, kfIcp = false;
  int seed = -1;
  bool aOnly = false, verbose = false, serial = false, noPostScan = false, noOffline = false;
  bool prior = false, frameSeed = false, diag = false, printThickness = false;
  int retry = -1, finalIters = -1, maxPredGap = -1, ransacRetries = -1, icpReloc = -1;
  double finalDist = -1, maxPredErr = -1, maxLastStep = -1;
  std::string icpSchedule;
  std::vector<std::string> benchSpecs;
  std::vector<int> benchSeeds;
  int benchJobs = 1;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) std::exit(usage(2));
      return argv[++i];
    };
    if (a == "--in") inDir = next();
    else if (a == "--out") outDir = next();
    else if (a == "--calib") calibArg = next();
    else if (a == "--first") first = std::atoi(next().c_str());
    else if (a == "--count") count = std::atoi(next().c_str());
    else if (a == "--settings") settingsArg = next();
    else if (a == "--min-first-points") minFirst = std::atoi(next().c_str());
    else if (a == "--reanchor") {
      reanchor = true;
      if (i + 1 < argc && argv[i + 1][0] != '-') reLost = std::atoi(argv[++i]);
    } else if (a == "--reanchor-min-sift") reSift = std::atoi(next().c_str());
    else if (a == "--min-first-sift") firstSift = std::atoi(next().c_str());
    else if (a == "--slam") slamArg = next();
    else if (a == "--sensitivity") sensitivity = std::atoi(next().c_str());
    else if (a == "--kf-edge-ratio") kfEdgeRatio = std::atof(next().c_str());
    else if (a == "--compare") compare = true;
    else if (a == "--kf-icp") kfIcp = true;
    else if (a == "--seed") seed = std::atoi(next().c_str());
    else if (a == "--loop-fast") loopFast = true;
    else if (a == "--offline-fast-nn") offlineFastNN = true;
    else if (a == "--loop-max-angle") loopAngle = std::atof(next().c_str());
    else if (a == "--loop-max-dist") loopDist = std::atof(next().c_str());
    else if (a == "--loop-max-pairs") loopPairs = std::atoi(next().c_str());
    else if (a == "--a-only") aOnly = true;
    else if (a == "--prior") prior = true;
    else if (a == "--retry") retry = std::atoi(next().c_str());
    else if (a == "--icp-schedule") icpSchedule = next();
    else if (a == "--final-dist") finalDist = std::atof(next().c_str());
    else if (a == "--final-iters") finalIters = std::atoi(next().c_str());
    else if (a == "--max-pred-gap") maxPredGap = std::atoi(next().c_str());
    else if (a == "--max-pred-err") maxPredErr = std::atof(next().c_str());
    else if (a == "--max-last-step") maxLastStep = std::atof(next().c_str());
    else if (a == "--icp-reloc") icpReloc = std::atoi(next().c_str());
    else if (a == "--ransac-retries") ransacRetries = std::atoi(next().c_str());
    else if (a == "--frame-seed") frameSeed = true;
    else if (a == "--diag") diag = true;
    else if (a == "--thickness") printThickness = true;
    else if (a == "--bench") benchSpecs.push_back(next());
    else if (a == "--bench-jobs") benchJobs = std::atoi(next().c_str());
    else if (a == "--seeds") {
      const std::string v = next();
      for (size_t c = 0; c < v.size();) {
        const size_t d = std::min(v.find(',', c), v.size());
        benchSeeds.push_back(std::atoi(v.substr(c, d - c).c_str()));
        c = d + 1;
      }
    }
    else if (a == "--no-postscan") noPostScan = true;
    else if (a == "--no-offline") noOffline = true;
    else if (a == "--serial") serial = true;
    else if (a == "-v") verbose = true;
    else if (a == "-h" || a == "--help") return usage(0);
    else return usage(2);
  }
  if (inDir.empty()) return usage(2);
  jm::log::setLevel(verbose ? jm::log::Level::Debug : jm::log::Level::Info);
  jm::settings::FusionSettings fset;
  jm::settings::ScanSettings sset;
  if (!settingsArg.empty()) {
    const jm::settings::LoadResult lr = jm::settings::load(settingsArg);
    if (!lr.fileFound) {
      std::fprintf(stderr, "Settings file %s not found.\n", settingsArg.c_str());
      return 1;
    }
    fset = lr.settings.fusion;
    sset = lr.settings.scan;
  }
  if (!slamArg.empty() && slamArg != "texture" && slamArg != "geometry") return usage(2);
  if (!slamArg.empty()) sset.slamMode = slamArg;
  if (sensitivity > 0) sset.sensitivity = std::clamp(sensitivity, 1, 10);
  const bool geometry = sset.slamMode == "geometry";

  const std::string calibFile = calibArg.empty() ? findCachedCalibration() : calibArg;
  if (calibFile.empty()) {
    std::fprintf(stderr, "No calibration found in %s. Pass --calib FILE.\n", jm::cloud::defaultCalibDir().c_str());
    return 1;
  }
  const fox::ParseResult pr = fox::loadCalibrationFile(calibFile);
  if (!pr.ok) {
    jm::log::error("replay", "calibration " + calibFile + ": " + pr.error);
    return 1;
  }
  std::string err;
  fox::OneShotParams dparams;
  dparams.smooth = sset.sensitivity;
  const auto dec = fox::OneShotDecoder::create(pr.calib, dparams, &err);
  if (!dec) {
    jm::log::error("replay", "decoder: " + err);
    return 1;
  }
  std::error_code ec;
  fs::create_directories(outDir, ec);
  if (ec) {
    jm::log::error("replay", "cannot create " + outDir + ": " + ec.message());
    return 1;
  }

  std::vector<int> pairs;
  for (int i = first; count < 0 || static_cast<int>(pairs.size()) < count; ++i) {
    if (!fs::exists(fs::path(inDir) / pairName("A", i)) || !fs::exists(fs::path(inDir) / pairName("B", i))) break;
    pairs.push_back(i);
  }
  if (pairs.empty()) {
    std::fprintf(stderr, "No A_NNNN.png/B_NNNN.png pairs from %d in %s\n", first, inDir.c_str());
    return 1;
  }

  fox::fusion::FusionParams params =
      geometry ? fox::fusion::FusionParams::factoryGeometry() : fox::fusion::FusionParams::factory();
  params.minFirstFramePoints = minFirst >= 0 ? minFirst : fset.minFirstFramePoints;
  params.reanchorWhenLost = reanchor || fset.reanchorWhenLost;
  params.reanchorLostFrames = reLost > 0 ? reLost : fset.reanchorLostFrames;
  params.reanchorMinSift = reSift >= 0 ? reSift : fset.reanchorMinSift;
  params.minFirstFrameSift = firstSift >= 0 ? firstSift : fset.minFirstFrameSift;
  params.optimizeOffline = fset.offlineRefinement && !noOffline;
  params.keyframeCheckIcp = kfIcp;
  if (seed >= 0) params.seed = static_cast<uint32_t>(seed);  // RANSAC / relocalisation random stream (experiments)
  params.loopFastMatch = loopFast;
  params.offlineFastNN = offlineFastNN;
  params.loopMaxAngleDeg = loopAngle;
  params.loopMaxDistMm = loopDist;
  params.loopMaxPairs = loopPairs;
  params.trackMotionPrior = prior || fset.trackMotionPrior;
  params.trackRetryFrames = retry >= 0 ? retry : fset.trackRetryFrames;
  params.trackIcpSchedule = fset.trackIcpSchedule;
  if (!icpSchedule.empty()) {
    params.trackIcpSchedule.clear();
    for (size_t p0 = 0; p0 < icpSchedule.size();) {
      const size_t p1 = std::min(icpSchedule.find(',', p0), icpSchedule.size());
      const double v = std::atof(icpSchedule.substr(p0, p1 - p0).c_str());
      if (v > 0) params.trackIcpSchedule.push_back(v);
      p0 = p1 + 1;
    }
  }
  params.trackIcpFinalDistance = finalDist > 0 ? finalDist : fset.trackIcpFinalDistance;
  params.trackFinalIterations = finalIters > 0 ? finalIters : fset.trackFinalIterations;
  params.trackMaxPredictGap = maxPredGap >= 0 ? maxPredGap : fset.trackMaxPredictGap;
  params.trackMaxPredictionErrorMm = maxPredErr >= 0 ? maxPredErr : fset.trackMaxPredictionErrorMm;
  params.trackMaxLastStepMm = maxLastStep >= 0 ? maxLastStep : fset.trackMaxLastStepMm;
  params.trackIcpRelocalisation = icpReloc >= 0 ? icpReloc : fset.trackIcpRelocalisation;
  params.trackRansacRetries = ransacRetries >= 0 ? ransacRetries : fset.trackRansacRetries;
  params.trackPerFrameSeed = frameSeed || fset.trackPerFrameSeed;
  if (kfEdgeRatio > 0) params.edgeRatioKeyframe = kfEdgeRatio;  // experiment only
  const bool postScan = fset.postScanOptimisation && !noPostScan;
  const fox::fusion::Camera lo = fox::fusion::Camera::fromK(dec->cameraLo(), dec->sizeLo());
  const fox::fusion::Camera hi = fox::fusion::Camera::fromK(dec->cameraHi(), dec->sizeHi());
  fox::fusion::Fusion fusion(params, lo, hi);

  Mat4 E = Mat4::Identity();  // camera A -> camera B
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) E(r, c) = dec->rotationAB()(r, c);
    E(r, 3) = dec->translationAB()[r];
  }

  if (!benchSpecs.empty()) {
    if (benchSeeds.empty()) benchSeeds.push_back(static_cast<int>(params.seed));
    std::vector<BenchInput> inputs(pairs.size());
    std::vector<char> okIn(pairs.size(), 0);
    cv::parallel_for_(cv::Range(0, static_cast<int>(pairs.size())), [&](const cv::Range& r) {
      for (int k = r.start; k < r.end; ++k) {
        try {
          const cv::Mat a = cv::imread((fs::path(inDir) / pairName("A", pairs[k])).string(), cv::IMREAD_GRAYSCALE);
          const cv::Mat bb = aOnly ? fox::capture::synthesizeBFromA(a)
                                   : cv::imread((fs::path(inDir) / pairName("B", pairs[k])).string(), cv::IMREAD_COLOR);
          fox::OneShotResult res;
          if (a.empty() || bb.empty() || dec->process(a, bb, res) != 0) continue;
          inputs[k].pair = pairs[k];
          inputs[k].in.depthLo = res.depthLo;
          inputs[k].in.colorLo = res.colorLo;
          if (!geometry) {
            inputs[k].in.depthHi = res.depthHi;
            inputs[k].in.colorHi = res.colorHi;
          }
          inputs[k].in.id = pairs[k];
          okIn[k] = 1;
        } catch (const std::exception& e) {
          jm::log::error("replay", "pair " + std::to_string(pairs[k]) + ": " + e.what());
        }
      }
    });
    std::vector<BenchInput> ok;
    for (size_t k = 0; k < inputs.size(); ++k)
      if (okIn[k]) ok.push_back(std::move(inputs[k]));
    const int failed = static_cast<int>(pairs.size() - ok.size());
    return runBench(ok, failed, params, lo, hi, benchSpecs, benchSeeds, benchJobs, outDir);
  }

  struct Row {
    int pair;
    std::string status;
    fox::fusion::FramePtr frame;  // null if not tracked
    double decodeMs, preprocessMs, trackMs;
  };
  std::vector<Row> rows;
  std::vector<cv::Point3f> cloudP, cloudN;
  std::map<int, fox::OneShotMesh> meshes;  // frame index -> one-shot mesh (camera A), for the optimised cloud
  std::vector<double> decodeMs, preMs, trackMs;
  int decodeFailed = 0, lost = 0, relocalised = 0, restarts = 0;
  std::ofstream diagCsv;
  if (diag) {
    diagCsv.open(fs::path(outDir) / "diag.csv");
    diagCsv << "pair,path,ref,gap,valid_points,odo,matches,inliers,ransac_ok,identity_fallback,icp_first,icp_last,"
               "icp_fail_it,icp_dist,trans_cond,prior,prior_ok,track_first,track_last,pred_err_mm,last_step_mm,retry_tried,reloc_tried,"
               "track_ms\n";
  }
  // Decode + preprocess a batch of pairs in parallel (independent per pair), then track them in order.
  const int batch = serial ? 1 : std::max(2, 2 * cv::getNumThreads());
  const auto tStart = Clock::now();
  for (size_t b0 = 0; b0 < pairs.size(); b0 += batch) {
    const size_t b1 = std::min(pairs.size(), b0 + batch);
    std::vector<Slot> slots(b1 - b0);
    cv::parallel_for_(cv::Range(0, static_cast<int>(slots.size())), [&](const cv::Range& r) {
      for (int k = r.start; k < r.end; ++k) {
        Slot& s = slots[k];
        s.pair = pairs[b0 + k];
        try {
          const cv::Mat a = cv::imread((fs::path(inDir) / pairName("A", s.pair)).string(), cv::IMREAD_GRAYSCALE);
          // --a-only: factory Color Scanning off, B is derived from A (synthesizeBFromA) instead of the recorded image.
          const cv::Mat bb = aOnly ? fox::capture::synthesizeBFromA(a)
                                   : cv::imread((fs::path(inDir) / pairName("B", s.pair)).string(), cv::IMREAD_COLOR);
          const auto t0 = Clock::now();
          s.decoded = !a.empty() && !bb.empty() && dec->process(a, bb, s.res) == 0;
          const auto t1 = Clock::now();
          s.decodeMs = ms(t0, t1);
          if (!s.decoded) continue;
          fox::fusion::FrameInput in;
          in.depthLo = s.res.depthLo;
          in.colorLo = s.res.colorLo;
          in.depthHi = s.res.depthHi;
          in.colorHi = s.res.colorHi;
          in.id = s.pair;
          s.frame = fusion.preprocess(std::move(in));
          s.preprocessMs = ms(t1, Clock::now());
        } catch (const std::exception& e) {
          s.decoded = false;
          s.frame.reset();
          jm::log::error("replay", "pair " + std::to_string(s.pair) + ": " + e.what());
        }
      }
    });
    for (Slot& s : slots) {
      if (!s.decoded || !s.frame) {
        ++decodeFailed;
        rows.push_back({s.pair, "decode_failed", nullptr, s.decodeMs, 0, 0});
        continue;
      }
      decodeMs.push_back(s.decodeMs);
      preMs.push_back(s.preprocessMs);
      fox::fusion::TrackResult tr;
      try {
        tr = fusion.track(s.frame);
      } catch (const std::exception& e) {
        jm::log::error("replay", "tracking pair " + std::to_string(s.pair) + ": " + e.what());
        tr.status = FrameStatus::Lost;
      }
      trackMs.push_back(tr.ms);
      if (diag) {
        static const char* kPath[] = {"none", "first", "prior", "factory", "retry", "relocalised", "icp_reloc", "lost"};
        const auto& d = tr.diag;
        diagCsv << s.pair << "," << kPath[static_cast<int>(d.path)] << "," << d.refId << "," << d.gap << ","
                << s.frame->validPoints << "," << d.odoRun << "," << d.matches << "," << d.inliers << "," << d.ransacOk
                << "," << d.identityFallback << "," << d.icpFirstRatio << "," << d.icpLastRatio << ","
                << d.icpFailIteration << "," << d.icpMaxDistance << "," << d.transCond << "," << d.priorRun << ","
                << d.priorOk << "," << d.priorFirstRatio << "," << d.priorLastRatio << "," << d.predErrorMm << "," << d.lastStepMm << ","
                << d.retryTried << "," << d.relocTried << "," << tr.ms << "\n";
      }
      lost += tr.status == FrameStatus::Lost;
      relocalised += tr.relocalised;
      if (tr.restarted) {
        ++restarts;
        std::printf("restart: model discarded at pair %d\n", s.pair);
        for (Row& row : rows) row.frame.reset();  // the discarded model's frames are not part of the output
        cloudP.clear();
        cloudN.clear();
        meshes.clear();
      }
      jm::log::debug("replay", "pair " + std::to_string(s.pair) + ": " + statusName(tr.status) + " (" +
                                   std::to_string(s.frame->validPoints) + " points, " +
                                   std::to_string(s.frame->sift.size()) + " SIFT)");
      const bool tracked = tr.status != FrameStatus::Lost;
      rows.push_back({s.pair, statusName(tr.status), tracked ? s.frame : nullptr, s.decodeMs, s.preprocessMs, tr.ms});
      if (!tracked) continue;
      const Mat4 PA = fox::fusion::poseBtoA(tr.pose, E);
      const Eigen::Matrix3d R = PA.topLeftCorner<3, 3>();
      const Eigen::Vector3d t = PA.topRightCorner<3, 1>();
      const auto& mesh = s.res.mesh;
      if (postScan) meshes[tr.index] = mesh;
      for (size_t i = 0; i < mesh.vertices.size(); ++i) {
        const Eigen::Vector3d p = R * Eigen::Vector3d(mesh.vertices[i].x, mesh.vertices[i].y, mesh.vertices[i].z) + t;
        const Eigen::Vector3d n = R * Eigen::Vector3d(mesh.normals[i].x, mesh.normals[i].y, mesh.normals[i].z);
        cloudP.emplace_back(static_cast<float>(p.x()), static_cast<float>(p.y()), static_cast<float>(p.z()));
        cloudN.emplace_back(static_cast<float>(n.x()), static_cast<float>(n.y()), static_cast<float>(n.z()));
      }
    }
  }
  const double wall = ms(tStart, Clock::now()) / 1000.0;

  // Written at the end: a frame may be promoted to keyframe after it was tracked. `status` is the status at
  // tracking time, `keyframe` the final role.
  std::ofstream poses(fs::path(outDir) / "poses.csv");
  poses << "pair,status,index,keyframe,decode_ms,preprocess_ms,track_ms,"
           "r00,r01,r02,tx,r10,r11,r12,ty,r20,r21,r22,tz\n";
  for (const Row& r : rows) {
    const auto& f = r.frame;
    const bool kf = f && (f->status == FrameStatus::Keyframe || f->status == FrameStatus::Anchor);
    poses << r.pair << "," << r.status << "," << (f ? f->index : -1) << "," << kf << "," << r.decodeMs << ","
          << r.preprocessMs << "," << r.trackMs;
    const Mat4 PA = f ? fox::fusion::poseBtoA(f->pose, E) : Mat4::Zero();
    for (int i = 0; i < 3; ++i)
      for (int c = 0; c < 4; ++c) poses << "," << PA(i, c);
    poses << "\n";
  }
  // Stored matches for the later pose-graph steps.
  std::ofstream edges(fs::path(outDir) / "edges.csv");
  edges << "src,dst,r00,r01,r02,tx,r10,r11,r12,ty,r20,r21,r22,tz,i00,i11,i22,i33,i44,i55\n";
  for (const auto& e : fusion.edges()) {
    edges << e.src << "," << e.dst;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 4; ++c) edges << "," << e.T(r, c);
    for (int k = 0; k < 6; ++k) edges << "," << e.information(k, k);
    edges << "\n";
  }
  const std::string ply = (fs::path(outDir) / "merged.ply").string();
  if (!fox::writePly(ply, cloudP, &cloudN)) jm::log::error("replay", "writing " + ply + " failed");


  if (compare) {
    // Post-scan variants on the SAME tracking result: reference = the parameters as given (factory exhaustive unless the
    // --loop-*/--offline-* flags say otherwise), then the accelerated options. Poses are compared in camera-B frames.
    struct Spec {
      const char* name;
      bool fastMatch, fastNN;
      double angle;
      int maxPairs;
    };
    const std::vector<Spec> specs = {{"factory (exhaustive)", false, false, 0, 0},
                                     {"fast match + grid NN (exhaustive pairs)", true, true, 0, 0},
                                     {"accelerated: + angle<=60deg", true, true, 60, 0},
                                     {"accelerated: + angle<=45deg", true, true, 45, 0},
                                     {"accelerated: + angle<=60deg, 20000 pairs", true, true, 60, 20000}};
    std::vector<VariantResult> results;
    for (const Spec& sp : specs) {
      fox::fusion::FusionParams vp = params;
      vp.loopFastMatch = sp.fastMatch;
      vp.offlineFastNN = sp.fastNN;
      vp.loopMaxAngleDeg = sp.angle;
      vp.loopMaxPairs = sp.maxPairs;
      auto copy = fusion.cloneForPostScan(&vp);
      VariantResult vr;
      vr.name = sp.name;
      const auto t0 = Clock::now();
      vr.post = copy->optimizePoses();
      if (params.optimizeOffline) vr.off = copy->optimizeOffline();
      vr.totalMs = ms(t0, Clock::now());
      for (const auto& f : copy->frames()) vr.poses.push_back(f->pose);
      for (const auto& e : copy->loopEdges()) vr.loopPairs.insert({e.src, e.dst});
      const auto th1 = thickness(copy->frames(), vr.poses, 1, 5);
      const auto th2 = thickness(copy->frames(), vr.poses, 20, 100000);
      double mean = 0, p95 = 0, mx = 0, deg = 0;
      if (!results.empty()) poseDifference(copy->frames(), results[0].poses, vr.poses, &mean, &p95, &mx, &deg);
      std::printf("         offline: intra %.0f ms, inter %.0f ms (%d pairs, %d iterations), %d groups\n", vr.off.intraMs, vr.off.interMs,
                  vr.off.interPairs, vr.off.interIterations, vr.off.groups);
      std::printf("compare: %-42s optimize_poses %8.1f ms (loop %8.1f ms, %d/%d matched, %d skipped) offline %7.1f ms total %8.1f ms\n", sp.name,
                  vr.post.totalMs, vr.post.loopMs, vr.post.loopPairsMatched, vr.post.loopPairsTried, vr.post.loopPairsSkipped, vr.off.totalMs,
                  vr.totalMs);
      std::printf("         vs reference: pose change mean %.3f / p95 %.3f / max %.3f mm, max rotation %.3f deg; loop pairs common %zu of %zu (ref %zu)\n",
                  mean, p95, mx, deg,
                  [&] { size_t c = 0; for (auto& p : vr.loopPairs) c += results.empty() ? 0 : results[0].loopPairs.count(p); return c; }(),
                  vr.loopPairs.size(), results.empty() ? vr.loopPairs.size() : results[0].loopPairs.size());
      std::printf("         surface layer thickness: neighbour frames (|di|<=5) mean %.3f rms %.3f mm (%.0f%% with partner); far frames (|di|>=20) mean %.3f rms %.3f mm (%.0f%%)\n",
                  th1.mean, th1.rms, 100 * th1.share, th2.mean, th2.rms, 100 * th2.share);
      results.push_back(std::move(vr));
    }
    {
      const auto th0 = thickness(fusion.frames(), [&] { std::vector<Mat4> p; for (const auto& f : fusion.frames()) p.push_back(f->pose); return p; }(), 1, 5);
      const auto th1 = thickness(fusion.frames(), [&] { std::vector<Mat4> p; for (const auto& f : fusion.frames()) p.push_back(f->pose); return p; }(), 20, 100000);
      std::printf("compare: tracking poses (no post-scan): neighbour thickness mean %.3f rms %.3f mm; far mean %.3f rms %.3f mm\n", th0.mean, th0.rms, th1.mean, th1.rms);
    }
    return 0;
  }

  if (printThickness && !fusion.frames().empty()) {
    std::vector<Mat4> P;
    for (const auto& f : fusion.frames()) P.push_back(f->pose);
    const auto tn = thickness(fusion.frames(), P, 1, 5);
    const auto tf = thickness(fusion.frames(), P, 20, 100000);
    std::printf("thickness (tracking poses): neighbour frames (|di|<=5) mean %.3f rms %.3f mm (%.0f%% with partner); "
                "far frames (|di|>=20) mean %.3f rms %.3f mm (%.0f%%)\n",
                tn.mean, tn.rms, 100 * tn.share, tf.mean, tf.rms, 100 * tf.share);
  }

  // Post-scan optimisation (RGBDFusion::stopSLAM: optimize_poses, then optimize_offline if SingleBuildAFScan=1).
  fox::fusion::PostScanReport post;
  fox::fusion::OfflineReport off;
  if (postScan && !fusion.frames().empty()) {
    try {
      post = fusion.optimizePoses();
      if (params.optimizeOffline) off = fusion.optimizeOffline();
    } catch (const std::exception& e) {
      jm::log::error("replay", std::string("post-scan optimisation failed: ") + e.what());
    }
    std::ofstream po(fs::path(outDir) / "poses_optimised.csv");
    po << "pair,index,r00,r01,r02,tx,r10,r11,r12,ty,r20,r21,r22,tz\n";
    std::vector<cv::Point3f> optP, optN;
    for (const auto& f : fusion.frames()) {
      const Mat4 PA = fox::fusion::poseBtoA(f->pose, E);
      po << f->in.id << "," << f->index;
      for (int i = 0; i < 3; ++i)
        for (int c = 0; c < 4; ++c) po << "," << PA(i, c);
      po << "\n";
      const auto it = meshes.find(f->index);
      if (it == meshes.end()) continue;
      const Eigen::Matrix3d R = PA.topLeftCorner<3, 3>();
      const Eigen::Vector3d t = PA.topRightCorner<3, 1>();
      for (size_t i = 0; i < it->second.vertices.size(); ++i) {
        const cv::Point3f& v = it->second.vertices[i];
        const cv::Point3f& nn = it->second.normals[i];
        const Eigen::Vector3d p = R * Eigen::Vector3d(v.x, v.y, v.z) + t;
        const Eigen::Vector3d n = R * Eigen::Vector3d(nn.x, nn.y, nn.z);
        optP.emplace_back(static_cast<float>(p.x()), static_cast<float>(p.y()), static_cast<float>(p.z()));
        optN.emplace_back(static_cast<float>(n.x()), static_cast<float>(n.y()), static_cast<float>(n.z()));
      }
    }
    std::ofstream le(fs::path(outDir) / "loop_edges.csv");
    le << "src,dst,r00,r01,r02,tx,r10,r11,r12,ty,r20,r21,r22,tz,i00,i11,i22,i33,i44,i55\n";
    for (const auto& e : fusion.loopEdges()) {
      le << e.src << "," << e.dst;
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c) le << "," << e.T(r, c);
      for (int k = 0; k < 6; ++k) le << "," << e.information(k, k);
      le << "\n";
    }
    // Factory voxel_filter at the optimize_offline voxel size (P+0x78 = 1 mm).
    fox::fusion::Cloud c;
    for (size_t i = 0; i < optP.size(); ++i) {
      c.points.emplace_back(optP[i].x, optP[i].y, optP[i].z);
      c.normals.emplace_back(optN[i].x, optN[i].y, optN[i].z);
      c.colors.emplace_back(0, 0, 0);
    }
    const fox::fusion::Cloud v = fox::fusion::voxelFilter(c, params.offlineVoxel, params.voxelFactoryCentre);
    std::vector<cv::Point3f> vp, vn;
    for (size_t i = 0; i < v.size(); ++i) {
      vp.emplace_back(v.points[i].x(), v.points[i].y(), v.points[i].z());
      vn.emplace_back(v.normals[i].x(), v.normals[i].y(), v.normals[i].z());
    }
    const std::string oply = (fs::path(outDir) / "merged_optimised.ply").string();
    if (!fox::writePly(oply, vp, &vn)) jm::log::error("replay", "writing " + oply + " failed");
    std::printf("post-scan: optimize_poses %.1f ms (frame graph %d/%d edges kept, %d/%d loop pairs matched (%d skipped) in %.1f ms,"
                " keyframe graph %d/%d, grouped graph %d/%d)\n",
                post.totalMs, post.frameGraph.keptEdges, post.frameGraph.edges, post.loopPairsMatched,
                post.loopPairsTried, post.loopPairsSkipped, post.loopMs, post.keyframeGraph.keptEdges, post.keyframeGraph.edges,
                post.groupedGraph.keptEdges, post.groupedGraph.edges);
    std::printf("post-scan: loop pair CPU time (all threads): descriptor match %.0f ms, RANSAC %.0f ms, ICP %.0f ms\n",
                post.loopCpuMatchMs, post.loopCpuRansacMs, post.loopCpuIcpMs);
    if (off.ran)
      std::printf("post-scan: optimize_offline %.1f ms (%d groups of <= %d frames, intra %.1f ms, inter %.1f ms,"
                  " %d overlapping group pairs, %d iterations, %zu group-cloud points)\n",
                  off.totalMs, off.groups, off.groupSize, off.intraMs, off.interMs, off.interPairs, off.interIterations,
                  off.cloudPoints);
    std::printf("output: %s/poses_optimised.csv, loop_edges.csv, merged_optimised.ply (%zu points after the voxel"
                " filter)\n", outDir.c_str(), vp.size());
  }

  const size_t tracked = fusion.frames().size();
  std::printf("settings: slam %s, sensitivity %d\n", geometry ? "geometry" : "texture", sset.sensitivity);
  std::printf("replay: %zu pairs in %.2f s (%.1f pairs/s, %s)\n", pairs.size(), wall, wall > 0 ? pairs.size() / wall : 0.0,
              serial ? "serial" : "parallel decode/preprocess");
  std::printf("frames: %zu tracked, %d lost, %d relocalised, %d decode failures; %d restarts; %zu keyframes; %zu edges\n", tracked,
              lost, relocalised, decodeFailed, restarts, fusion.keyframes().size(), fusion.edges().size());
  {
    const auto& ks = fusion.trackStats();
    std::printf("keyframes: %d first/anchor, %d by interval (15), %d by failed keyframe check, %d by relocalisation"
                "; keyframe checks %d, feature check failures %d (%d RANSAC, %d ICP), %d rescued by chained-pose ICP\n", ks.kfFirst,
                ks.kfByInterval, ks.kfByFailure, ks.kfByRelocalisation, ks.kfChecks, ks.kfRansacFail + ks.kfIcpFail, ks.kfRansacFail,
                ks.kfIcpFail, ks.kfIcpSaved);
    std::printf("odometry: %d tried, %d ok, %d feature-RANSAC failures, %d ICP failures; relocalisation %d/%d; mean mutual matches %.1f\n",
                ks.odoTried, ks.odoOk, ks.odoRansacFail, ks.odoIcpFail, ks.relocOk, ks.relocTried,
                ks.ransacCalls ? double(ks.ransacMatchesSum) / ks.ransacCalls : 0.0);
    if (params.trackMotionPrior || params.trackRetryFrames > 0 || params.trackIcpRelocalisation > 0)
      std::printf("robustness: prior %d/%d ok, retry %d/%d frames saved, ICP relocalisation %d/%d, %d poses rejected by the"
                  " prediction check, %d not converged\n", ks.priorOk, ks.priorTried, ks.retryOk, ks.retryTried, ks.icpRelocOk,
                  ks.icpRelocTried, ks.predictionRejected, ks.notConverged);
  }
  std::printf("per-frame time (PNG reading excluded):\n");
  printSeries("decode", decodeMs);
  printSeries("preprocess", preMs);
  printSeries("track", trackMs);
  std::printf("output: %s/poses.csv, edges.csv, merged.ply (%zu points)\n", outDir.c_str(), cloudP.size());
  return 0;
}
