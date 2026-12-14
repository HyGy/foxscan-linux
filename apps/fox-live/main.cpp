// fox-live: live capture of the Fox, decoded on a worker thread; per-run summary, optional PLY output.
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>

#include <opencv2/imgcodecs.hpp>

#include "capture/fox_capture.h"
#include "cloud/store.h"
#include "depth/oneshot.h"
#include "pipeline.h"
#include "settings/log.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {
std::atomic<bool> gStop{false};
void onSignal(int) { gStop = true; }

int usage(int rc) {
  std::fputs(
      "usage: fox-live [--seconds N=10] [--frames N] [--save-every K] [--out DIR] [--calib FILE]\n"
      "                [--horiz vendor|intuitive] [--remap opencv|factory] [--queue N=2] [-v]\n"
      "Streams both Fox cameras, decodes every pair on a worker thread (the oldest queued pair is dropped and counted\n"
      "when the decoder falls behind) and prints a summary. Stops after --seconds or --frames (decoded), or on Ctrl-C.\n"
      "--save-every K writes every K-th decoded frame into --out DIR (default ./fox-live-out) as\n"
      "  frame_NNNNNN_points.ply (camera-A frame, mm), frame_NNNNNN_mesh.ply, A_NNNNNN.png and B_NNNNNN.png (flipped).\n"
      "Calibration: --calib FILE, else the first valid file in the local cache (no network access).\n",
      rc == 0 ? stdout : stderr);
  return rc;
}

// Finds a calibration in the local cache directory (calib_<SN>.txt), without network access.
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

void printSeries(const char* name, const fox::live::SeriesSummary& s, const char* unit) {
  std::printf("  %-22s min %8.2f  p50 %8.2f  p95 %8.2f  max %8.2f  (mean %.2f) %s\n", name, s.min, s.p50, s.p95,
              s.max, s.mean, unit);
}
}  // namespace

int main(int argc, char** argv) {
  double seconds = 10;
  long maxFrames = 0, saveEvery = 0, queueCap = 2;
  std::string outDir = "fox-live-out", calibArg;
  bool verbose = false;
  fox::OneShotParams params;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) std::exit(usage(2));
      return argv[++i];
    };
    if (a == "--seconds") seconds = std::atof(next().c_str());
    else if (a == "--frames") maxFrames = std::atol(next().c_str());
    else if (a == "--save-every") saveEvery = std::atol(next().c_str());
    else if (a == "--out") outDir = next();
    else if (a == "--calib") calibArg = next();
    else if (a == "--queue") queueCap = std::max(1L, std::atol(next().c_str()));
    else if (a == "--horiz") {
      const std::string v = next();
      if (v != "vendor" && v != "intuitive") return usage(2);
      params.horizontal = v == "vendor" ? fox::OneShotParams::Horizontal::Vendor : fox::OneShotParams::Horizontal::Intuitive;
    } else if (a == "--remap") {
      const std::string v = next();
      if (v != "opencv" && v != "factory") return usage(2);
      params.remap = v == "opencv" ? fox::OneShotParams::Remap::OpenCV : fox::OneShotParams::Remap::Factory;
    } else if (a == "-v") verbose = true;
    else if (a == "-h" || a == "--help") return usage(0);
    else return usage(2);
  }
  jm::log::setLevel(verbose ? jm::log::Level::Debug : jm::log::Level::Info);

  // Calibration (no network).
  const std::string calibFile = calibArg.empty() ? findCachedCalibration() : calibArg;
  if (calibFile.empty()) {
    std::fprintf(stderr, "No calibration found in %s. Pass --calib FILE (see fox-calib-download).\n",
                 jm::cloud::defaultCalibDir().c_str());
    return 1;
  }
  const fox::ParseResult pr = fox::loadCalibrationFile(calibFile);
  if (!pr.ok) {
    jm::log::error("live", "calibration " + calibFile + ": " + pr.error);
    return 1;
  }
  std::string err;
  const auto dec = fox::OneShotDecoder::create(pr.calib, params, &err);
  if (!dec) {
    jm::log::error("live", "decoder: " + err);
    return 1;
  }
  jm::log::info("live", "calibration " + calibFile);

  if (saveEvery > 0) {
    std::error_code ec;
    fs::create_directories(outDir, ec);
    if (ec) {
      jm::log::error("live", "cannot create " + outDir + ": " + ec.message());
      return 1;
    }
  }

  std::signal(SIGINT, onSignal);
  std::signal(SIGTERM, onSignal);

  using fox::capture::FramePair;
  fox::live::DropQueue<FramePair> queue{size_t(queueCap)};
  fox::live::DecodeStats ds;
  std::atomic<uint64_t> decoded{0}, saveErrors{0};

  // Decoder worker. An error in one frame (decode failure, write failure) is logged and counted, never fatal.
  std::thread worker([&] {
    fox::OneShotResult res;
    uint64_t idx = 0;
    while (auto item = queue.pop()) {
      const FramePair& p = *item;
      int status = 4;
      const auto t0 = Clock::now();
      try {
        status = dec->process(p.a->image, p.b ? p.b->image : cv::Mat(), res);
      } catch (const std::exception& e) {
        jm::log::error("live", std::string("decoder exception: ") + e.what());
      }
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      ds.add(status, ms, status == 0 ? res.points.size() : 0);
      jm::log::debug("live", "pair " + std::to_string(p.id) + ": status " + std::to_string(status) + ", " +
                                 std::to_string(res.points.size()) + " points, " + std::to_string(ms) + " ms");
      if (saveEvery > 0 && status == 0 && idx % uint64_t(saveEvery) == 0) {
        char stem[64];
        std::snprintf(stem, sizeof stem, "frame_%06llu", (unsigned long long)idx);
        std::vector<cv::Point3f> pts;
        pts.reserve(res.points.size());
        for (const auto& q : res.points) pts.emplace_back(float(q.p.x), float(q.p.y), float(q.p.z));
        const std::string base = (fs::path(outDir) / stem).string();
        bool ok = fox::writePly(base + "_points.ply", pts);
        ok = ok && fox::writePly(base + "_mesh.ply", res.mesh.vertices, &res.mesh.normals, &res.mesh.triangles);
        char nm[64];
        std::snprintf(nm, sizeof nm, "A_%06llu.png", (unsigned long long)idx);
        ok = cv::imwrite((fs::path(outDir) / nm).string(), p.a->image) && ok;
        if (p.b) {
          std::snprintf(nm, sizeof nm, "B_%06llu.png", (unsigned long long)idx);
          ok = cv::imwrite((fs::path(outDir) / nm).string(), p.b->image) && ok;
        }
        if (!ok) {
          ++saveErrors;
          jm::log::error("live", std::string("saving ") + stem + " failed");
        }
      }
      ++idx;
      decoded = idx;
    }
  });

  fox::capture::FoxCaptureOptions opt;
  opt.log = [](fox::capture::LogLevel l, const std::string& m) {
    static const jm::log::Level map[] = {jm::log::Level::Debug, jm::log::Level::Info, jm::log::Level::Warn,
                                         jm::log::Level::Error};
    jm::log::write(map[int(l)], "capture", m);
  };
  fox::capture::FoxCapture cap(opt);
  cap.setStatusCallback([](bool c, const std::string& m) {
    jm::log::write(c ? jm::log::Level::Info : jm::log::Level::Warn, "capture",
                   std::string(c ? "connected: " : "DISCONNECTED: ") + m);
  });
  std::atomic<int64_t> firstMs{0}, lastMs{0};
  std::atomic<uint64_t> pairsIn{0};
  cap.setPairCallback([&](const FramePair& p) {
    if (!p.a) return;
    if (pairsIn++ == 0) firstMs = p.a->host_ms;
    lastMs = p.a->host_ms;
    queue.push(p);
  });

  const auto tStart = Clock::now();
  const fox::capture::Result r = cap.start();
  if (!r.ok) {
    jm::log::error("live", "capture start failed: " + r.error);
    queue.close();
    worker.join();
    return 1;
  }
  while (!gStop) {
    const double el = std::chrono::duration<double>(Clock::now() - tStart).count();
    if (maxFrames > 0 ? long(decoded.load()) >= maxFrames : el >= seconds) break;
    if (el > 300 && maxFrames > 0) break;  // safety net for --frames with a stalled camera
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  const bool interrupted = gStop.load();
  const fox::capture::FoxStats fs_ = cap.stats();
  cap.stop();
  queue.close();
  worker.join();
  const double wall = std::chrono::duration<double>(Clock::now() - tStart).count();

  const double span = double(lastMs.load() - firstMs.load()) / 1000.0;
  const auto dms = fox::live::summarize(ds.decodeMs);
  const auto pts = fox::live::summarize(ds.points);
  std::puts("\n=== fox-live summary ===");
  std::printf("run: %.1f s wall%s\n", wall, interrupted ? " (interrupted)" : "");
  std::printf("capture: %llu pairs, %.2f pairs/s\n", (unsigned long long)pairsIn.load(),
              fox::live::rateHz(pairsIn.load(), span));
  std::printf("pairing: frames A/B %llu/%llu, blank A/B %llu/%llu, drops A(code) %llu B(text) %llu, reconnects %llu\n",
              (unsigned long long)fs_.framesA, (unsigned long long)fs_.framesB, (unsigned long long)fs_.blankA,
              (unsigned long long)fs_.blankB, (unsigned long long)fs_.droppedA, (unsigned long long)fs_.droppedB,
              (unsigned long long)fs_.reconnects);
  std::printf("decoder: %llu frames (%llu ok, %llu without result), queue drops %llu (capacity %ld)\n",
              (unsigned long long)ds.decodeMs.size(), (unsigned long long)ds.ok, (unsigned long long)ds.failed,
              (unsigned long long)queue.drops(), queueCap);
  printSeries("decode time", dms, "ms");
  printSeries("points/frame", pts, "");
  if (saveEvery > 0)
    std::printf("saved every %ld-th decoded frame into %s (%llu errors)\n", saveEvery, outDir.c_str(),
                (unsigned long long)saveErrors.load());
  return ds.decodeMs.empty() ? 1 : 0;
}
