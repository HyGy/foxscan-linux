#include "app/process_task.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>

namespace fox::app {
namespace {

bool parseNumber(const std::string& s, size_t from, double& v) {
  if (from >= s.size()) return false;
  char* end = nullptr;
  const double x = std::strtod(s.c_str() + from, &end);
  if (end == s.c_str() + from || *end != '\0' || !std::isfinite(x)) return false;
  v = x;
  return true;
}

void extentAndArea(const fox::exp::TriMesh& m, Eigen::Vector3f& extent, double& area) {
  extent.setZero();
  area = 0;
  if (m.vertices.empty()) return;
  Eigen::Vector3f lo = m.vertices[0], hi = m.vertices[0];
  for (const auto& v : m.vertices) {
    lo = lo.cwiseMin(v);
    hi = hi.cwiseMax(v);
  }
  extent = hi - lo;
  for (const auto& t : m.triangles) {
    const auto& a = m.vertices[static_cast<size_t>(t[0])];
    area += 0.5 * (m.vertices[static_cast<size_t>(t[1])] - a).cross(m.vertices[static_cast<size_t>(t[2])] - a).cast<double>().norm();
  }
}

fox::exp::Progress stepProgress(TaskContext& ctx) {
  return [&ctx](double f, const char* stage) {
    ctx.progress(f, stage ? stage : "");
    return !ctx.cancelled();
  };
}

TaskOutcome fromStatus(const fox::exp::Status& s) {
  if (s.ok) return TaskOutcome::success();
  if (s.cancelled) return TaskOutcome::cancel();
  return TaskOutcome::error(s.key, s.args);
}

}  // namespace

size_t SimplifyTarget::trianglesFor(size_t current) const {
  const double t = percent ? static_cast<double>(current) * value / 100.0 : value;
  return static_cast<size_t>(std::clamp(t, 4.0, static_cast<double>(std::max<size_t>(current, 4))));
}

bool parseFloatingPreset(const std::string& s, fox::exp::FloatingParams& out) {
  double v = 0;
  if (s.rfind("keep", 0) == 0 && parseNumber(s, 4, v) && v >= 1 && v <= 1000) {
    out = {static_cast<int>(v), 0.0};
    return true;
  }
  if (s.rfind("area", 0) == 0 && parseNumber(s, 4, v) && v > 0 && v < 100) {
    out = {0, v / 100.0};
    return true;
  }
  return false;
}

bool parseSimplifyPreset(const std::string& s, SimplifyTarget& out) {
  double v = 0;
  if (s.size() > 1 && s[0] == 'p' && parseNumber(s, 1, v) && v > 0 && v < 100) {
    out = {true, v};
    return true;
  }
  if (s.size() > 1 && s[0] == 'f' && parseNumber(s, 1, v) && v >= 100) {
    out = {false, std::floor(v)};
    return true;
  }
  return false;
}

bool smoothParamsFor(const std::string& method, const std::string& level, fox::exp::SmoothParams& out) {
  int idx = -1;
  if (level == "low") idx = 0;
  else if (level == "moderate") idx = 1;
  else if (level == "high") idx = 2;
  if (idx < 0) return false;
  fox::exp::SmoothParams p;
  if (method == "generic") {
    static const int kIter[3] = {10, 40, 120};
    p.method = fox::exp::SmoothMethod::Taubin;
    p.iterations = kIter[idx];
  } else if (method == "advanced") {
    static const int kIter[3] = {2, 5, 12};
    p.method = fox::exp::SmoothMethod::Bilateral;
    p.iterations = kIter[idx];
  } else {
    return false;
  }
  out = p;
  return true;
}

TaskOutcome runMeshSteps(const fox::exp::TriMesh& in, const MeshStepParams& p, TaskContext& ctx, fox::exp::TriMesh& out, MeshStepReport& rep) {
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();
  rep = MeshStepReport();
  if (in.triangles.empty()) return TaskOutcome::error("studio.error.emptyMesh");
  out = in;
  rep.trianglesBefore = out.triangles.size();
  extentAndArea(out, rep.extentBefore, rep.areaBefore);
  const fox::exp::Progress progress = stepProgress(ctx);
  auto secs = [](Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); };
  auto begin = [&](const char* key, StepReport& s) {
    s.nameKey = key;
    s.trianglesBefore = out.triangles.size();
    ctx.progress(0.0, key);
  };
  try {
    if (p.floating) {
      StepReport s;
      begin("studio.stage.floating", s);
      const auto t = Clock::now();
      s.changed = fox::exp::removeFloatingParts(out, p.floatingParams);
      s.trianglesAfter = out.triangles.size();
      s.seconds = secs(t);
      s.nameKey = "studio.process.floating";
      rep.steps.push_back(s);
      if (ctx.cancelled()) return TaskOutcome::cancel();
      if (out.triangles.empty()) return TaskOutcome::error("studio.error.emptyMesh");
    }
    if (p.gaps) {
      StepReport s;
      begin("studio.stage.gaps", s);
      const auto t = Clock::now();
      s.changed = fox::exp::fillSmallHoles(out, p.gapsMm);
      s.trianglesAfter = out.triangles.size();
      s.seconds = secs(t);
      s.nameKey = "studio.process.gaps";
      rep.steps.push_back(s);
      if (ctx.cancelled()) return TaskOutcome::cancel();
    }
    if (p.simplify) {
      StepReport s;
      begin("studio.stage.simplify", s);
      const auto t = Clock::now();
      const TaskOutcome o = fromStatus(fox::exp::simplifyQuadric(out, p.simplifyTarget.trianglesFor(out.triangles.size()), progress));
      if (!o.ok) return o;
      s.trianglesAfter = out.triangles.size();
      s.changed = s.trianglesBefore - std::min(s.trianglesBefore, s.trianglesAfter);
      s.seconds = secs(t);
      s.nameKey = "studio.process.simplify";
      rep.steps.push_back(s);
    }
    if (p.denoise) {
      StepReport s;
      begin("studio.stage.denoise", s);
      const auto t = Clock::now();
      rep.roughnessBefore = fox::exp::meshRoughness(out);
      const TaskOutcome o = fromStatus(fox::exp::smoothMesh(out, p.smooth, progress));
      if (!o.ok) return o;
      rep.roughnessAfter = fox::exp::meshRoughness(out);
      s.trianglesAfter = out.triangles.size();
      s.seconds = secs(t);
      s.nameKey = "studio.process.denoise";
      rep.steps.push_back(s);
    }
  } catch (const std::exception& e) {
    return TaskOutcome::error("studio.error.processFailed", {e.what()});
  } catch (...) {
    return TaskOutcome::error("studio.error.processFailed", {"unknown error"});
  }
  if (out.normals.size() != out.vertices.size() || p.floating || p.gaps) fox::exp::computeNormals(out);
  rep.trianglesAfter = out.triangles.size();
  extentAndArea(out, rep.extentAfter, rep.areaAfter);
  rep.seconds = secs(t0);
  return TaskOutcome::success();
}

}  // namespace fox::app
