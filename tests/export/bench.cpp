// Measurement tool for task 08 (not a ctest): Poisson meshing against analytic shapes.
#include <cstdio>

#include "export/meshing.h"
#include "metrics.h"
#include "settings/log.h"

using namespace fox::exp;
using namespace fox::exp::testing;

static void run(const char* name, const Shape& s, MeshParams p) {
  TriMesh m;
  MeshReport r;
  const Status st = poissonMesh(s.cloud, p, m, &r);
  if (!st) { std::printf("%-26s FAILED %s\n", name, st.key.c_str()); return; }
  const Fit f = measureFit(m, s);
  std::printf("%-26s d=%2d tri=%8zu rms=%.3f maxV=%.3f maxS->M=%.3f holes=%zu bnd=%zu nm=%zu comp=%zu wt=%d "
              "area=%.0f/%.0f vol=%.0f/%.0f t=%.2fs\n",
              name, r.depth, r.stats.triangles, f.rmsMeshToTruth, f.maxMeshToTruth, f.maxTruthToMesh, r.stats.holes,
              r.stats.boundaryEdges, r.stats.nonManifoldEdges, r.stats.components, r.stats.watertight, r.stats.area,
              s.area, r.stats.volume, s.volume, r.seconds);
}

int main() {
  jm::log::setLevel(jm::log::Level::Debug);
  // Fox-like: 60 mm objects, 0.3 mm noise, ~1 point / 0.5 mm^2.
  const Shape sph = makeSphere(50, {10, 20, 30}, 150000, 0.3);
  const Shape box = makeBox({40, 30, 20}, {0, 0, 0}, 150000, 0.3);
  // Sphere with a missing cap (unscanned bottom), to test holes.
  Shape cap = makeSphere(50, {0, 0, 0}, 150000, 0.3);
  {
    PointSet c;
    for (size_t i = 0; i < cap.cloud.points.size(); ++i)
      if (cap.cloud.points[i].z() > -30) { c.points.push_back(cap.cloud.points[i]); c.normals.push_back(cap.cloud.normals[i]); }
    cap.cloud = c;
  }
  for (double res : {3.0, 1.7, 1.0}) {
    MeshParams p;
    p.resolution = res;
    char n[64];
    std::snprintf(n, sizeof n, "sphere res %.1f", res);
    run(n, sph, p);
    std::snprintf(n, sizeof n, "box res %.1f", res);
    run(n, box, p);
  }
  for (double d : {0.0, 0.1, 0.25, 0.5, 1.0, 2.0}) {
    MeshParams p;
    p.resolution = 1.7;
    p.trimBelowMedian = d;
    char n[64];
    std::snprintf(n, sizeof n, "cap trim median-%.2f", d);
    run(n, cap, p);
  }
  for (double d : {0.0, 0.1, 0.25, 0.5}) {
    MeshParams p;
    p.resolution = 1.7;
    p.trimBelowMedian = d;
    char n[64];
    std::snprintf(n, sizeof n, "sphere trim median-%.2f", d);
    run(n, sph, p);
    std::snprintf(n, sizeof n, "box trim median-%.2f", d);
    run(n, box, p);
  }
  MeshParams w;
  w.resolution = 1.7;
  w.watertight = true;
  run("cap watertight", cap, w);
  run("sphere watertight", sph, w);
  run("box watertight", box, w);
  return 0;
}
