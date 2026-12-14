// Post-processing steps of the Process panel (task 18, A3 part 3) on point sets and triangle meshes: statistical outlier
// detection, removal of floating parts, small-hole filling (see fillHoles in mesh.h), quadric simplification and smoothing.
// All steps return a Status (never throw), report progress and honour the cancel return of the progress callback.
#pragma once
#include <cstdint>
#include <vector>

#include "export/mesh.h"

namespace fox::exp {

// Statistical outlier removal as Open3D / PCL define it: for every point the mean distance to its `neighbours` nearest
// points; a point is an outlier when that mean is above (mean of means + stdRatio * standard deviation of the means).
// `outlier[i]` = 1 for outliers. The KD-tree search itself cannot be interrupted; a cancel returns at once.
Status statisticalOutliers(const std::vector<Eigen::Vector3f>& points, int neighbours, double stdRatio, std::vector<uint8_t>& outlier,
                           const Progress& progress = {});

struct FloatingParams {
  int keepLargest = 0;        // > 0: keep only this many largest (by area) edge-connected parts (0 = off)
  double minAreaRatio = 0.0;  // > 0: drop parts whose area is below this fraction of the total area (0 = off)
};

// Removes the floating parts and the vertices only they used. Returns the number of removed triangles; `partsBefore`
// (optional) receives the number of parts the mesh had.
size_t removeFloatingParts(TriMesh& m, const FloatingParams& p, size_t* partsBefore = nullptr);

// Fills boundary loops with a perimeter of at most `maxPerimeterMm` (centroid fan). Larger loops - real data gaps and the
// open rim of the scan - stay open. Returns the number of holes filled.
size_t fillSmallHoles(TriMesh& m, double maxPerimeterMm);

// Quadric edge-collapse decimation (Open3D) down to about `targetTriangles`. Needs at least 4 triangles.
Status simplifyQuadric(TriMesh& m, size_t targetTriangles, const Progress& progress = {});

enum class SmoothMethod { Taubin, Bilateral };
struct SmoothParams {
  SmoothMethod method = SmoothMethod::Taubin;
  int iterations = 10;
  double lambda = 0.5, mu = -0.53;  // Taubin: shrink / inflate factors (|mu| slightly above lambda: no net shrinkage)
};

// Smooths the vertex positions; vertices on a boundary (rim, hole edge) stay where they are, so open meshes do not curl
// up. Taubin = alternating Laplacian steps (low-pass, almost volume preserving); Bilateral = Fleishman bilateral mesh
// denoising (moves each vertex along its normal by a weighted mean of its neighbours' offsets; edges are kept).
Status smoothMesh(TriMesh& m, const SmoothParams& p, const Progress& progress = {});

// Mean absolute distance (mm) of the interior vertices from the plane through their neighbours' centroid with the
// vertex normal: a noise measure that falls when a mesh gets smoother.
double meshRoughness(const TriMesh& m);

}  // namespace fox::exp
