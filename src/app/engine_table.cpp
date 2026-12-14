// Table Scan quick init (task 18, A3 part 2b): learn the table plane from the first decoded preview frames of the empty
// table, without tracking, and hand it to the fusion before the scan starts.
#include <algorithm>
#include <cmath>

#include "app/engine.h"
#include "fusion/turntable.h"
#include "settings/log.h"

namespace fox::app {

namespace {
// Rectangle of the plane inliers (for drawing the plane in the viewport), same rule as edit::fitDominantPlane.
void fillExtent(edit::PlaneFit& f, const std::vector<Eigen::Vector3f>& pts, double tol) {
  const Eigen::Vector3d seed = std::abs(f.normal.x()) < 0.9 ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY();
  const Eigen::Vector3d u = f.normal.cross(seed).normalized();
  const Eigen::Vector3d v = f.normal.cross(u).normalized();
  const size_t stride = std::max<size_t>(1, pts.size() / 40000);
  double u0 = 1e300, u1 = -1e300, v0 = 1e300, v1 = -1e300;
  for (size_t i = 0; i < pts.size(); i += stride) {
    if (!pts[i].allFinite()) continue;
    const Eigen::Vector3d d = pts[i].cast<double>() - f.origin;
    if (std::abs(d.dot(f.normal)) >= tol) continue;
    u0 = std::min(u0, d.dot(u));
    u1 = std::max(u1, d.dot(u));
    v0 = std::min(v0, d.dot(v));
    v1 = std::max(v1, d.dot(v));
  }
  f.axisU = u;
  f.axisV = v;
  if (u1 >= u0 && v1 >= v0) {
    f.centre = f.origin + u * (0.5 * (u0 + u1)) + v * (0.5 * (v0 + v1));
    f.halfU = 0.5 * (u1 - u0) * 1.05;
    f.halfV = 0.5 * (v1 - v0) * 1.05;
  } else {
    f.centre = f.origin;
    f.halfU = f.halfV = 50;
  }
}
}  // namespace

ScanEngine::EditResult ScanEngine::startTableInit(int frames, bool factoryPlane, int boostGain, double boostExposureLog2) {
  EditResult r;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    if (!ready_ || !turntableWantedLocked()) {
      r.ok = false;
      r.errorKey = "app.error.tableInitOff";
      return r;
    }
    if (phase_ == EnginePhase::Scanning || (fusion_ && !fusion_->frames().empty())) {
      r.ok = false;
      r.errorKey = "app.error.notNow";
      return r;
    }
    havePlane_ = skipPlane_ = false;  // the old plane is forgotten; a cancel or a failure leaves none
    initPts_.clear();
    initTarget_ = frames > 0 ? frames : std::max(1, cfg_.turntableInitFrames);
    initCollected_ = initAttempts_ = 0;
    planeInfoA_ = {};
    initFactory_ = factoryPlane;
    initBoostGain_ = std::clamp(boostGain, 0, 100);
    initBoostExp_ = boostExposureLog2;
    initRunning_ = true;
    applyTurntableLocked();  // clears the constraint, state Initialising
    std::lock_guard<std::mutex> sl(stMu_);
    st_.initCollected = 0;
    st_.initTarget = initTarget_;
  }
  jm::log::info("app", "table init started: " + std::to_string(initTarget_) + " frames");
  notify();
  return r;
}

void ScanEngine::cancelTableInit() {
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    if (!initRunning_) return;
    initRunning_ = false;
    initPts_.clear();
    applyTurntableLocked();
    std::lock_guard<std::mutex> sl(stMu_);
    st_.initCollected = st_.initTarget = 0;
  }
  jm::log::info("app", "table init cancelled");
  notify();
}

void ScanEngine::resetTableInit() {
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    if (phase_ == EnginePhase::Scanning) return;
    havePlane_ = skipPlane_ = false;
    initRunning_ = false;
    initPts_.clear();
    planeInfoA_ = {};
    applyTurntableLocked();
    std::lock_guard<std::mutex> sl(stMu_);
    st_.initCollected = st_.initTarget = 0;
  }
  notify();
}

void ScanEngine::feedInitFrame(const std::vector<Eigen::Vector3f>* points) {
  bool changed = false;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    if (!initRunning_) return;
    changed = true;
    ++initAttempts_;
    if (points && !points->empty()) {
      // About 60000 points over the whole init are plenty for the plane fit (which subsamples to 20000 anyway).
      const size_t perFrame = std::max<size_t>(1, 60000 / static_cast<size_t>(std::max(1, initTarget_)));
      const size_t stride = std::max<size_t>(1, points->size() / perFrame);
      for (size_t i = 0; i < points->size(); i += stride) initPts_.push_back((*points)[i]);
      ++initCollected_;
    }
    {
      std::lock_guard<std::mutex> sl(stMu_);
      st_.initCollected = initCollected_;
      st_.initTarget = initTarget_;
    }
    const bool enough = initCollected_ >= initTarget_;
    const bool hopeless = !enough && initAttempts_ >= 4 * initTarget_;  // the decoder keeps failing: do not wait forever
    if (enough || hopeless) {
      fox::fusion::BasePlaneParams bp;
      bp.inlierTolMm = cfg_.turntable.baseTolMm;
      const fox::fusion::BasePlaneResult res =
          initFactory_ ? fox::fusion::fitBasePlaneFactory(initPts_, bp.inlierTolMm)
                       : hopeless ? fox::fusion::BasePlaneResult{} : fox::fusion::fitBasePlane(initPts_, bp);  // default status: too few points
      initRunning_ = false;
      if (!res.ok()) {
        const std::string reason = fox::fusion::basePlaneStatusName(res.status);
        jm::log::warn("app", "table init failed: " + reason + " (" + std::to_string(initPts_.size()) + " points from " +
                                 std::to_string(initCollected_) + " frames, " + std::to_string(initAttempts_) + " attempts)");
        initPts_.clear();
        constraintA_.reset();
        setTurntableStatus(TurntableState::Failed, reason);
      } else {
        jm::log::info("app", std::string("table init") + (initFactory_ ? " (factory fit)" : "") + ": plane " + std::to_string(res.inliers) + "/" + std::to_string(res.total) +
                                 " inliers, rms " + std::to_string(res.rmsMm) + " mm");
        planeA_ = res.plane;
        edit::PlaneFit info;
        info.ok = true;
        info.origin = res.plane.origin;
        info.normal = res.plane.normal;
        info.inliers = res.inliers;
        info.total = res.total;
        info.rmsMm = res.rmsMm;
        info.aboveFraction = res.aboveFraction;
        fillExtent(info, initPts_, bp.inlierTolMm);
        planeInfoA_ = info;
        initPts_.clear();
        havePlane_ = true;
        applyTurntableLocked();
      }
    }
  }
  if (changed) notify();
}

bool ScanEngine::learnedTablePlane(int scanId, edit::PlaneFit* out) const {
  std::lock_guard<std::mutex> lk(fuMu_);
  if (!havePlane_ || !planeInfoA_.ok) return false;
  edit::PlaneFit f = planeInfoA_;
  if (scanId >= 0) {
    edit::FrameRef ref;
    fox::fusion::Mat4 pose = fox::fusion::Mat4::Identity();
    if (!frameRefLocked(scanId, 0, &ref, &pose)) return false;
    const Eigen::Matrix3d R = pose.topLeftCorner<3, 3>();
    const Eigen::Vector3d t = pose.topRightCorner<3, 1>();
    f.origin = R * f.origin + t;
    f.centre = R * f.centre + t;
    f.normal = (R * f.normal).normalized();
    f.axisU = (R * f.axisU).normalized();
    f.axisV = (R * f.axisV).normalized();
  }
  if (out) *out = f;
  return true;
}

}  // namespace fox::app
