// fox-capture: record N paired frames from the Fox and report fps, pairing stats, drops and timestamp deltas.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>

#include <opencv2/imgcodecs.hpp>

#include "capture/fox_capture.h"

using namespace fox::capture;
namespace fs = std::filesystem;

namespace {
struct Series {
  std::vector<double> v;
  void add(double x) { v.push_back(x); }
  void print(const char* name, const char* unit) const {
    if (v.empty()) return;
    double mn = v[0], mx = v[0], sum = 0;
    for (double x : v) { mn = std::min(mn, x); mx = std::max(mx, x); sum += x; }
    const double mean = sum / v.size();
    double var = 0;
    for (double x : v) var += (x - mean) * (x - mean);
    std::printf("  %-34s mean %9.2f  min %9.2f  max %9.2f  sd %7.2f %s\n", name, mean, mn, mx,
                std::sqrt(var / v.size()), unit);
  }
};

void usage() {
  std::puts(
      "usage: fox-capture [--pairs N=100] [--out DIR] [--no-controls] [--exp-a LOG2] [--gain-a G] [--exp-b LOG2]\n"
      "                   [--gain-b G] [--no-flip] [--timeout S=60] [-v]\n"
      "Records N A/B pairs (A_NNNN.png gray, B_NNNN.png BGR, timestamps.csv) into DIR (default: none = stats only).\n"
      "Exposure values are DirectShow log2 seconds (factory: A -9 / gain 20, B -10 / gain 0).");
}
}  // namespace

int main(int argc, char** argv) {
  int pairs = 100, timeoutS = 60;
  std::string outDir;
  bool verbose = false;
  FoxCaptureOptions opt;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : (usage(), std::exit(2), nullptr); };
    if (a == "--pairs") pairs = std::atoi(next());
    else if (a == "--out") outDir = next();
    else if (a == "--no-controls") opt.applyFactoryControls = false;
    else if (a == "--exp-a") opt.settingsA.exposureLog2 = std::atof(next());
    else if (a == "--gain-a") opt.settingsA.gain = std::atoi(next());
    else if (a == "--exp-b") opt.settingsB.exposureLog2 = std::atof(next());
    else if (a == "--gain-b") opt.settingsB.gain = std::atoi(next());
    else if (a == "--no-flip") opt.rotate180 = false;
    else if (a == "--timeout") timeoutS = std::atoi(next());
    else if (a == "-v") verbose = true;
    else { usage(); return a == "-h" || a == "--help" ? 0 : 2; }
  }
  opt.log = [verbose](LogLevel l, const std::string& m) {
    if (l == LogLevel::Debug && !verbose) return;
    static const char* n[] = {"debug", "info", "warn", "error"};
    std::fprintf(stderr, "[%s] %s\n", n[static_cast<int>(l)], m.c_str());
  };
  if (!outDir.empty()) fs::create_directories(outDir);

  // Writer thread so PNG compression never stalls the pairing thread.
  struct Job { int idx; FramePair p; };
  std::mutex wm;
  std::condition_variable wcv;
  std::deque<Job> wq;
  bool wdone = false;
  std::thread writer([&] {
    for (;;) {
      Job j;
      {
        std::unique_lock<std::mutex> lk(wm);
        wcv.wait(lk, [&] { return !wq.empty() || wdone; });
        if (wq.empty()) return;
        j = std::move(wq.front());
        wq.pop_front();
      }
      char name[64];
      std::snprintf(name, sizeof name, "A_%04d.png", j.idx);
      cv::imwrite((fs::path(outDir) / name).string(), j.p.a->image, {cv::IMWRITE_PNG_COMPRESSION, 1});
      std::snprintf(name, sizeof name, "B_%04d.png", j.idx);
      cv::imwrite((fs::path(outDir) / name).string(), j.p.b->image, {cv::IMWRITE_PNG_COMPRESSION, 1});
    }
  });

  std::ofstream csv;
  if (!outDir.empty()) {
    csv.open(fs::path(outDir) / "timestamps.csv");
    csv << "idx,id,a_host_ms,b_host_ms,delta_ms,a_v4l2_us,b_v4l2_us,a_seq,b_seq,a_v4l2_minus_host_us,b_v4l2_minus_host_us\n";
  }

  std::mutex sm;
  std::condition_variable scv;
  std::atomic<int> got{0};
  Series dHost, dV4l2, lagA, lagB, periodA, periodB, brightA, brightB;
  int64_t firstMs = 0, lastMs = 0, prevA = -1, prevB = -1;
  bool tsMono = true;

  FoxCapture cap(opt);
  cap.setStatusCallback([](bool c, const std::string& m) { std::fprintf(stderr, "status: %s (%s)\n", c ? "connected" : "DISCONNECTED", m.c_str()); });
  cap.setPairCallback([&](const FramePair& p) {
    std::lock_guard<std::mutex> lk(sm);
    const int idx = got.load();
    if (idx >= pairs) return;
    if (idx == 0) firstMs = p.a->host_ms;
    lastMs = p.a->host_ms;
    dHost.add(static_cast<double>(p.b->host_ms - p.a->host_ms));
    dV4l2.add((p.b->v4l2_ts_us - p.a->v4l2_ts_us) / 1000.0);
    lagA.add(static_cast<double>(p.a->v4l2_ts_us - p.a->host_mono_us));
    lagB.add(static_cast<double>(p.b->v4l2_ts_us - p.b->host_mono_us));
    tsMono = tsMono && p.a->v4l2_ts_monotonic && p.b->v4l2_ts_monotonic;
    if (prevA >= 0) periodA.add(static_cast<double>(p.a->host_ms - prevA));
    if (prevB >= 0) periodB.add(static_cast<double>(p.b->host_ms - prevB));
    prevA = p.a->host_ms;
    prevB = p.b->host_ms;
    brightA.add(cv::mean(p.a->image)[0]);
    brightB.add(cv::mean(p.b->image)[0]);
    if (csv.is_open())
      csv << idx << ',' << p.id << ',' << p.a->host_ms << ',' << p.b->host_ms << ','
          << p.b->host_ms - p.a->host_ms << ',' << p.a->v4l2_ts_us << ',' << p.b->v4l2_ts_us << ','
          << p.a->sequence << ',' << p.b->sequence << ',' << p.a->v4l2_ts_us - p.a->host_mono_us << ','
          << p.b->v4l2_ts_us - p.b->host_mono_us << '\n';
    if (!outDir.empty()) {
      std::lock_guard<std::mutex> wl(wm);
      wq.push_back({idx, p});
      wcv.notify_one();
    }
    if (++got >= pairs) scv.notify_all();
  });

  const auto t0 = std::chrono::steady_clock::now();
  const Result r = cap.start();
  if (!r.ok) {
    std::fprintf(stderr, "start failed: %s\n", r.error.c_str());
    { std::lock_guard<std::mutex> lk(wm); wdone = true; }
    wcv.notify_all();
    writer.join();
    return 1;
  }
  {
    std::unique_lock<std::mutex> lk(sm);
    scv.wait_for(lk, std::chrono::seconds(timeoutS), [&] { return got.load() >= pairs; });
  }
  const FoxStats s = cap.stats();
  cap.stop();
  { std::lock_guard<std::mutex> lk(wm); wdone = true; }
  wcv.notify_all();
  writer.join();
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  std::lock_guard<std::mutex> lk(sm);
  const double span = (lastMs - firstMs) / 1000.0;
  std::printf("pairs recorded: %d (requested %d), wall %.1f s\n", got.load(), pairs, wall);
  if (span > 0) std::printf("pairs/s over recording: %.2f\n", (got.load() - 1) / span);
  std::printf("frames A/B: %llu / %llu, blank A/B: %llu / %llu, pairs total %llu\n",
              (unsigned long long)s.framesA, (unsigned long long)s.framesB, (unsigned long long)s.blankA,
              (unsigned long long)s.blankB, (unsigned long long)s.pairs);
  std::printf("pairing drops: A(code) %llu, B(text) %llu; reconnects %llu\n", (unsigned long long)s.droppedA,
              (unsigned long long)s.droppedB, (unsigned long long)s.reconnects);
  periodA.print("A frame period (host)", "ms");
  periodB.print("B frame period (host)", "ms");
  dHost.print("delta B-A host", "ms");
  dV4l2.print("delta B-A V4L2 buffer ts", "ms");
  lagA.print("A V4L2 ts - host monotonic", "us");
  lagB.print("B V4L2 ts - host monotonic", "us");
  brightA.print("A mean brightness", "");
  brightB.print("B mean brightness", "");
  std::printf("V4L2 timestamps monotonic clock: %s\n", tsMono ? "yes" : "no");
  return got.load() >= pairs ? 0 : 1;
}
