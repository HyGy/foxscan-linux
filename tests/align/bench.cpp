// Measurement tool: success rate / accuracy / time of the alignment on synthetic views (not run by ctest).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "synth.h"

using namespace fox::align;
using namespace fox::align::testing;

int main(int argc, char** argv) {
  const int trials = argc > 1 ? std::atoi(argv[1]) : 10;
  const std::string mode = argc > 2 ? argv[2] : "all";  // pairs | rings | all
  const Model m = makeModel(20000);
  struct Case { const char* name; double step, noise, outl; };
  const Case cases[] = {{"pair 30deg", 30, 0.3, 0.01}, {"pair 50deg", 50, 0.3, 0.01}, {"pair 70deg", 70, 0.3, 0.01},
                        {"pair 50deg noise1.0", 50, 1.0, 0.03}, {"pair 90deg", 90, 0.3, 0.01}, {"pair 100deg", 100, 0.3, 0.01}, {"pair 110deg", 110, 0.3, 0.01},
                        {"pair 130deg", 130, 0.3, 0.01}, {"pair 180deg (no overlap)", 180, 0.3, 0.01}};
  std::printf("| case | trials | accepted | correct (<2deg,<3mm) | median rot deg | median rms mm | median overlap | median inlier rmse mm | median RANSAC fitness | median s |\n|---|---|---|---|---|---|---|---|---|---|\n");
  for (const Case& c : cases) {
    if (mode == "rings") break;
    int acc = 0, good = 0;
    std::vector<double> rot, rms, ov, sec, rm, rf;
    for (int t = 0; t < trials; ++t) {
      std::mt19937 rng(1000 + t);
      View a = makeView(m, {dirAt(0), 0.2}, rng, c.noise, c.outl), b = makeView(m, {dirAt(c.step), 0.2}, rng, c.noise, c.outl);
      PairReport r;
      const auto t0 = std::chrono::steady_clock::now();
      const Status s = alignPair(b.scan, a.scan, AlignParams{}, &r);
      sec.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      ov.push_back(r.overlap); rm.push_back(r.rmse); rf.push_back(r.ransacFitness);
      if (!s) continue;
      ++acc;
      const Err e = poseError(r.T, a.pose, b.pose, m);
      rot.push_back(e.rotDeg);
      rms.push_back(e.rmsMm);
      if (e.rotDeg < 2 && e.rmsMm < 3) ++good;
    }
    auto med = [](std::vector<double> v) { if (v.empty()) return -1.0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    std::printf("| %s | %d | %d | %d | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |\n", c.name, trials, acc, good, med(rot), med(rms), med(ov), med(rm), med(rf), med(sec));
  }
  // ring of N views: pose graph off/on
  std::printf("\n| ring | pose graph | trials | all scans ok | median max rms mm | median mean rms mm | median edge rms mm | median s |\n|---|---|---|---|---|---|---|---|\n");
  for (int n : {4, 6, 8}) for (bool g : {false, true}) {
    if (mode == "pairs") break;
    int allOk = 0;
    std::vector<double> mx, mean, edge, sec;
    for (int t = 0; t < trials; ++t) {
      std::mt19937 rng(2000 + t);
      std::vector<View> v;
      std::vector<PointSet> s;
      for (int i = 0; i < n; ++i) { v.push_back(makeView(m, {dirAt(i * 360.0 / n), 0.2}, rng, 0.3, 0.01)); s.push_back(v.back().scan); }
      AlignParams p;
      p.poseGraph = g;
      AlignResult res;
      const auto t0 = std::chrono::steady_clock::now();
      const Status st = alignScans(s, 0, p, &res);
      sec.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      if (!st) continue;
      bool ok = true;
      double worst = 0, sum = 0;
      for (int i = 0; i < n; ++i) {
        if (!res.scans[i].status) { ok = false; continue; }
        const Err e = poseError(res.transforms[i], v[0].pose, v[i].pose, m);
        worst = std::max(worst, e.rmsMm);
        sum += e.rmsMm;
      }
      if (ok) { ++allOk; mx.push_back(worst); mean.push_back(sum / n); edge.push_back(res.rmsAllEdges); }
    }
    auto med = [](std::vector<double> v) { if (v.empty()) return -1.0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    std::printf("| %d views | %s | %d | %d | %.2f | %.2f | %.2f | %.2f |\n", n, g ? "on" : "off", trials, allOk, med(mx), med(mean), med(edge), med(sec));
  }
}
