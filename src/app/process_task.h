// Mesh steps of the Process panel (task 18, A3 part 3): Remove Floating Parts, Repair Gaps, Simplify, Mesh Denoising on one
// triangle mesh, as one cancellable task body. GUI-free. The dropdown choices are stored as short preset strings in the
// settings ("process.*") and turned into numbers here.
#pragma once
#include <string>
#include <vector>

#include "app/task_runner.h"
#include "export/mesh.h"
#include "export/mesh_ops.h"

namespace fox::app {

struct SimplifyTarget {
  bool percent = true;  // true: `value` is the percentage of the faces to keep; false: the face count to aim for
  double value = 50.0;
  size_t trianglesFor(size_t current) const;
};

struct MeshStepParams {
  bool floating = false, gaps = false, simplify = false, denoise = false;
  fox::exp::FloatingParams floatingParams;
  double gapsMm = 6.0;  // fill boundary loops up to this perimeter; larger real data gaps stay open
  SimplifyTarget simplifyTarget;
  fox::exp::SmoothParams smooth;
  bool any() const { return floating || gaps || simplify || denoise; }
};

// Preset strings (settings): floating "keep<N>" (N largest parts) | "area<P>" (drop parts below P percent of the area);
// simplify "p<P>" (percent of the faces) | "f<N>" (face count); denoise method "generic" | "advanced", level "low" |
// "moderate" | "high". Unknown text -> false and `out` is left at its default.
bool parseFloatingPreset(const std::string& s, fox::exp::FloatingParams& out);
bool parseSimplifyPreset(const std::string& s, SimplifyTarget& out);
// Generic = Taubin smoothing, Advanced = bilateral (feature-preserving) smoothing; the levels set the iteration count.
// ASSUMPTION: the factory meaning of Generic / Advanced and Low / Moderate / High is unknown (not found in the RE).
bool smoothParamsFor(const std::string& method, const std::string& level, fox::exp::SmoothParams& out);

struct StepReport {
  std::string nameKey;  // "studio.process.floating" ...
  size_t trianglesBefore = 0, trianglesAfter = 0;
  size_t changed = 0;   // floating: removed triangles; gaps: holes filled
  double seconds = 0;
};

struct MeshStepReport {
  std::vector<StepReport> steps;
  size_t trianglesBefore = 0, trianglesAfter = 0;
  double roughnessBefore = -1, roughnessAfter = -1;  // mm, only measured when denoising ran
  Eigen::Vector3f extentBefore = Eigen::Vector3f::Zero(), extentAfter = Eigen::Vector3f::Zero();  // bounding box size, mm
  double areaBefore = 0, areaAfter = 0;                                                        // mm^2
  double seconds = 0;
};

// Applies the ticked steps in the panel order to a copy of `in`. Progress / cancel through `ctx`. Errors become an outcome.
TaskOutcome runMeshSteps(const fox::exp::TriMesh& in, const MeshStepParams& p, TaskContext& ctx, fox::exp::TriMesh& out, MeshStepReport& report);

}  // namespace fox::app
