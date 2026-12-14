// ScanEngine: editing of the point data (selection, undoable removal, base plane, copy / import of scans), task 18 phase A2.
#include <algorithm>
#include <chrono>
#include <numeric>

#include "app/engine.h"
#include "settings/log.h"

namespace fox::app {

using fox::fusion::Mat4;

size_t ScanEngine::frameCountLocked(const ScanData& s) const {
  return s.id == openScanId_ ? static_cast<size_t>(openFrameCountLocked()) : s.frames.size();
}

bool ScanEngine::frameRefLocked(int scanId, int frame, edit::FrameRef* ref, Mat4* pose) const {
  const ScanData* s = findScanLocked(scanId);
  if (!s || frame < 0) return false;
  // The arrays are modified through the ref although the lookup is const: the caller holds the engine lock.
  if (scanId == openScanId_) {
    if (!fusion_ || frame >= openFrameCountLocked() || static_cast<size_t>(frame) >= stored_.size()) return false;
    auto& fc = const_cast<FrameCloud&>(stored_[static_cast<size_t>(frame)]);
    if (ref) *ref = {&fc.points, &fc.normals, &fc.colors};
    if (pose) *pose = poseA(fusion_->frames()[static_cast<size_t>(frame)]->pose);
    return true;
  }
  if (static_cast<size_t>(frame) >= s->frames.size()) return false;
  auto& f = const_cast<ScanFrame&>(s->frames[static_cast<size_t>(frame)]);
  if (ref) *ref = {&f.points, &f.normals, &f.colors};
  if (pose) *pose = f.pose;
  return true;
}

void ScanEngine::clearHistoryLocked() {
  history_.clear();
  ++editEpoch_;
  publishEditInfoLocked();
}

void ScanEngine::publishEditInfoLocked() {
  auto i = std::make_shared<EditInfo>();
  i->undoLabels = history_.undoLabels();
  i->redoLabels = history_.redoLabels();
  i->bytes = history_.bytes();
  i->dropped = history_.dropped();
  editInfo_.set(std::move(i));
}

void ScanEngine::invalidateScanLocked(int scanId) {
  if (scanId == openScanId_) {
    liveCloud_ = worldCloudLocked();
    ring_.clear();
  } else {
    eraseClosedCache(scanId);
  }
}

size_t ScanEngine::commitRemovalLocked(const std::map<edit::FrameKey, std::vector<uint32_t>>& idx, const char* labelKey) {
  edit::EditEntry e;
  e.labelKey = labelKey;
  std::vector<int> touched;
  for (const auto& kv : idx) {
    edit::FrameRef ref;
    if (!frameRefLocked(kv.first.scan, kv.first.frame, &ref, nullptr)) continue;
    edit::FrameDiff d = edit::removeIndices(ref, kv.first, kv.second);
    if (d.index.empty()) continue;
    e.removedPoints += d.index.size();
    if (touched.empty() || touched.back() != kv.first.scan) touched.push_back(kv.first.scan);
    e.diffs.push_back(std::move(d));
  }
  const size_t removed = e.removedPoints;
  if (removed == 0) return 0;
  for (int id : touched) invalidateScanLocked(id);
  history_.push(std::move(e));
  ++editEpoch_;
  publishEditInfoLocked();
  updateCountsLocked();
  publishModelLocked();
  return removed;
}

bool ScanEngine::applyEntryLocked(edit::EditEntry& e, bool undo) {
  if (e.isTransform) {
    bool any = false;
    for (const auto& t : undo ? e.transformsBefore : e.transformsAfter) {
      ScanData* s = findScanLocked(t.first);  // a scan deleted since is skipped
      if (!s) continue;
      s->transform = t.second;
      any = true;
    }
    return any;
  }
  if (e.isScanDelete) {
    if (undo) {
      const size_t pos = std::min(e.scan.position, scans_.size());
      for (const ScanData& s : scans_)
        if (s.id == e.scanId) return false;  // the id exists already: refuse instead of duplicating
      scans_.insert(scans_.begin() + static_cast<long>(pos), std::move(e.scan.data));
    } else {
      ScanData* s = findScanLocked(e.scanId);
      if (!s) return false;
      if (e.scanId == openScanId_) closeOpenScanLocked();
      s = findScanLocked(e.scanId);
      if (!s) return false;
      e.scan.position = static_cast<size_t>(s - scans_.data());
      e.scan.data = std::move(*s);
      scans_.erase(scans_.begin() + static_cast<long>(e.scan.position));
    }
    eraseClosedCache(e.scanId);
    return true;
  }
  std::vector<int> touched;
  bool any = false;
  for (const edit::FrameDiff& d : e.diffs) {
    edit::FrameRef ref;
    if (!frameRefLocked(d.key.scan, d.key.frame, &ref, nullptr)) continue;
    if (undo) edit::restoreIndices(ref, d);
    else edit::removeIndices(ref, d.key, d.index);
    any = true;
    if (std::find(touched.begin(), touched.end(), d.key.scan) == touched.end()) touched.push_back(d.key.scan);
  }
  for (int id : touched) invalidateScanLocked(id);
  return any;
}

// ---------------------------------------------------------------- selection

edit::Selection ScanEngine::selectRegion(const edit::SelectParams& p, edit::SelectStats* stats) const {
  std::lock_guard<std::mutex> lk(fuMu_);
  std::vector<edit::FrameView> views;
  for (const ScanData& s : scans_) {
    if (!s.visible) continue;
    const size_t n = frameCountLocked(s);
    for (size_t i = 0; i < n; ++i) {
      edit::FrameRef ref;
      Mat4 pose;
      if (!frameRefLocked(s.id, static_cast<int>(i), &ref, &pose) || !ref.points || ref.points->empty()) continue;
      edit::FrameView v;
      v.key = {s.id, static_cast<int>(i)};
      v.points = ref.points;
      v.toWorld = s.transform * pose;
      views.push_back(v);
    }
  }
  edit::Selection sel = edit::selectInPolygon(views, p, stats);
  sel.epoch = editEpoch_.load();
  return sel;
}

std::vector<Eigen::Vector3f> ScanEngine::selectionPoints(const edit::Selection& s, size_t maxPoints) const {
  std::lock_guard<std::mutex> lk(fuMu_);
  std::vector<Eigen::Vector3f> out;
  const size_t total = s.count();
  if (total == 0 || s.epoch != editEpoch_.load()) return out;
  const size_t stride = maxPoints > 0 ? std::max<size_t>(1, (total + maxPoints - 1) / maxPoints) : 1;
  out.reserve(std::min(total, maxPoints ? maxPoints + s.frames.size() : total));
  size_t counter = 0;
  for (const auto& kv : s.frames) {
    const ScanData* sc = findScanLocked(kv.first.scan);
    edit::FrameRef ref;
    Mat4 pose;
    if (!sc || !frameRefLocked(kv.first.scan, kv.first.frame, &ref, &pose)) continue;
    const Mat4 T = sc->transform * pose;
    const Eigen::Matrix3f R = T.topLeftCorner<3, 3>().cast<float>();
    const Eigen::Vector3f t = T.topRightCorner<3, 1>().cast<float>();
    for (uint32_t i : kv.second) {
      if (i >= ref.points->size()) continue;
      if (counter++ % stride == 0) out.push_back(R * (*ref.points)[i] + t);
    }
  }
  return out;
}

TaskOutcome ScanEngine::deleteSelection(const edit::Selection& s, size_t* removed) {
  if (phase_ == EnginePhase::Scanning) return TaskOutcome::error("app.error.notNow");
  size_t n = 0;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    if (s.epoch != editEpoch_.load()) return TaskOutcome::error("studio.error.staleSelection");
    if (s.empty()) return TaskOutcome::error("studio.error.noSelection");
    n = commitRemovalLocked(s.frames, "studio.edit.deleteSelection");
  }
  if (removed) *removed = n;
  notify();
  TaskOutcome o = TaskOutcome::success();
  o.key = "studio.info.deleted";
  o.args = {std::to_string(n)};
  return o;
}

// ---------------------------------------------------------------- base plane

TaskOutcome ScanEngine::fitScanPlane(int scanId, double inlierTolMm, edit::PlaneFit* out, TaskContext& ctx) {
  if (phase_ == EnginePhase::Scanning) return TaskOutcome::error("app.error.notNow");
  std::vector<Eigen::Vector3f> pts;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    const ScanData* s = findScanLocked(scanId);
    if (!s) return TaskOutcome::error("app.error.noScan");
    const size_t n = frameCountLocked(*s);
    size_t total = 0;
    for (size_t i = 0; i < n; ++i) {
      edit::FrameRef ref;
      if (frameRefLocked(scanId, static_cast<int>(i), &ref, nullptr)) total += ref.points->size();
    }
    if (total == 0) return TaskOutcome::error("app.error.noFrames");
    const size_t stride = std::max<size_t>(1, total / 60000);
    size_t counter = 0;
    for (size_t i = 0; i < n; ++i) {
      edit::FrameRef ref;
      Mat4 pose;
      if (!frameRefLocked(scanId, static_cast<int>(i), &ref, &pose)) continue;
      const Eigen::Matrix3f R = pose.topLeftCorner<3, 3>().cast<float>();
      const Eigen::Vector3f t = pose.topRightCorner<3, 1>().cast<float>();
      for (const auto& p : *ref.points)
        if (counter++ % stride == 0) pts.push_back(R * p + t);
    }
  }
  if (ctx.cancelled()) return TaskOutcome::cancel();
  ctx.progress(0.3, "studio.stage.fitPlane");
  const edit::PlaneFit fit = edit::fitDominantPlane(pts, inlierTolMm);
  if (out) *out = fit;
  if (!fit.ok) return TaskOutcome::error(std::string("studio.plane.") + fox::fusion::basePlaneStatusName(fit.status));
  return TaskOutcome::success();
}

bool ScanEngine::planeRemovalLocked(int scanId, const edit::PlaneRemoveParams& p, TaskContext& ctx,
                                    std::map<edit::FrameKey, std::vector<uint32_t>>* idxOut, size_t* totalOut, const char** err) {
  *err = nullptr;
  const ScanData* s = findScanLocked(scanId);
  if (!s) {
    *err = "app.error.noScan";
    return false;
  }
  const size_t n = frameCountLocked(*s);
  std::vector<std::vector<uint8_t>> keep(n);
  std::vector<Mat4> poses(n);
  std::vector<const std::vector<Eigen::Vector3f>*> pts(n, nullptr);
  size_t total = 0;
  for (size_t i = 0; i < n; ++i) {
    edit::FrameRef ref;
    if (!frameRefLocked(scanId, static_cast<int>(i), &ref, &poses[i])) continue;
    pts[i] = ref.points;
    total += ref.points->size();
  }
  if (total == 0) {
    *err = "app.error.noFrames";
    return false;
  }
  *totalOut = total;
  ctx.progress(0.1, "studio.stage.planeMask");
  edit::parallelFor(n, [&](size_t i) {
    if (!pts[i]) return;
    const Eigen::Matrix3f R = poses[i].topLeftCorner<3, 3>().cast<float>();
    const Eigen::Vector3f t = poses[i].topRightCorner<3, 1>().cast<float>();
    std::vector<Eigen::Vector3f> w(pts[i]->size());
    for (size_t k = 0; k < w.size(); ++k) w[k] = R * (*pts[i])[k] + t;
    keep[i] = edit::planeKeepMask(p, w);
  });
  if (ctx.cancelled()) return false;
  if (p.keepOnlyCluster) {
    ctx.progress(0.5, "studio.stage.planeCluster");
    std::vector<Eigen::Vector3f> all;
    std::vector<uint8_t> alive;
    std::vector<size_t> offset(n + 1, 0);
    for (size_t i = 0; i < n; ++i) {
      offset[i] = all.size();
      if (!pts[i]) continue;
      const Eigen::Matrix3f R = poses[i].topLeftCorner<3, 3>().cast<float>();
      const Eigen::Vector3f t = poses[i].topRightCorner<3, 1>().cast<float>();
      for (size_t k = 0; k < pts[i]->size(); ++k) {
        all.push_back(R * (*pts[i])[k] + t);
        alive.push_back(keep[i][k]);
      }
    }
    offset[n] = all.size();
    const edit::Clusters cl = edit::voxelClusters(all, alive, p.clusterVoxelMm);
    const int chosen = edit::clusterOnPlane(cl, all, p);
    if (ctx.cancelled()) return false;
    if (chosen >= 0)
      for (size_t i = 0; i < n; ++i)
        for (size_t k = 0; k < keep[i].size(); ++k)
          if (keep[i][k] && cl.label[offset[i] + k] != chosen) keep[i][k] = 0;
  }
  idxOut->clear();
  for (size_t i = 0; i < n; ++i) {
    std::vector<uint32_t> rm = edit::indicesFromKeepMask(keep[i]);
    if (!rm.empty()) (*idxOut)[{scanId, static_cast<int>(i)}] = std::move(rm);
  }
  return true;
}

TaskOutcome ScanEngine::removeBasePlane(int scanId, const edit::PlaneRemoveParams& p, size_t* removedOut, TaskContext& ctx) {
  if (phase_ == EnginePhase::Scanning) return TaskOutcome::error("app.error.notNow");
  size_t removed = 0, total = 0;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    std::map<edit::FrameKey, std::vector<uint32_t>> idx;
    const char* err = nullptr;
    if (!planeRemovalLocked(scanId, p, ctx, &idx, &total, &err)) return err ? TaskOutcome::error(err) : TaskOutcome::cancel();
    removed = commitRemovalLocked(idx, "studio.edit.basePlane");
  }
  if (removedOut) *removedOut = removed;
  notify();
  TaskOutcome o = TaskOutcome::success();
  o.key = "studio.info.planeRemoved";
  o.args = {std::to_string(removed), std::to_string(total - removed)};
  return o;
}

TaskOutcome ScanEngine::previewBasePlane(int scanId, const edit::PlaneRemoveParams& p, size_t maxPoints, edit::PlanePreview* out, TaskContext& ctx) {
  if (phase_ == EnginePhase::Scanning) return TaskOutcome::error("app.error.notNow");
  const auto t0 = std::chrono::steady_clock::now();
  edit::PlanePreview pv;
  std::lock_guard<std::mutex> lk(fuMu_);
  std::map<edit::FrameKey, std::vector<uint32_t>> idx;
  const char* err = nullptr;
  if (!planeRemovalLocked(scanId, p, ctx, &idx, &pv.total, &err)) return err ? TaskOutcome::error(err) : TaskOutcome::cancel();
  size_t removed = 0;
  for (const auto& kv : idx) removed += kv.second.size();
  pv.removed = removed;
  pv.kept = pv.total - removed;
  const ScanData* sc = findScanLocked(scanId);
  const size_t stride = maxPoints > 0 ? std::max<size_t>(1, (removed + maxPoints - 1) / maxPoints) : 1;
  size_t counter = 0;
  for (const auto& kv : idx) {
    edit::FrameRef ref;
    Mat4 pose;
    if (!sc || !frameRefLocked(scanId, kv.first.frame, &ref, &pose)) continue;
    const Mat4 T = sc->transform * pose;
    const Eigen::Matrix3f R = T.topLeftCorner<3, 3>().cast<float>();
    const Eigen::Vector3f t = T.topRightCorner<3, 1>().cast<float>();
    for (uint32_t i : kv.second)
      if (i < ref.points->size() && counter++ % stride == 0) pv.removedPoints.push_back(R * (*ref.points)[i] + t);
  }
  pv.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (out) *out = std::move(pv);
  return TaskOutcome::success();
}

bool ScanEngine::samplePlaneSceneLocked(int scanId, size_t maxPoints, std::vector<Eigen::Vector3f>* pts, std::vector<Eigen::Vector3f>* cams,
                                        size_t* totalOut) const {
  const ScanData* s = findScanLocked(scanId);
  if (!s) return false;
  const size_t n = frameCountLocked(*s);
  size_t total = 0;
  for (size_t i = 0; i < n; ++i) {
    edit::FrameRef ref;
    if (frameRefLocked(scanId, static_cast<int>(i), &ref, nullptr)) total += ref.points->size();
  }
  if (totalOut) *totalOut = total;
  if (total == 0) return false;
  const size_t stride = std::max<size_t>(1, total / std::max<size_t>(1, maxPoints));
  const size_t camStride = std::max<size_t>(1, n / 300);
  size_t counter = 0;
  for (size_t i = 0; i < n; ++i) {
    edit::FrameRef ref;
    Mat4 pose;
    if (!frameRefLocked(scanId, static_cast<int>(i), &ref, &pose)) continue;
    if (cams && i % camStride == 0 && !ref.points->empty()) cams->push_back(pose.topRightCorner<3, 1>().cast<float>());
    const Eigen::Matrix3f R = pose.topLeftCorner<3, 3>().cast<float>();
    const Eigen::Vector3f t = pose.topRightCorner<3, 1>().cast<float>();
    for (const auto& p : *ref.points)
      if (counter++ % stride == 0) pts->push_back(R * p + t);
  }
  return true;
}

TaskOutcome ScanEngine::findScanPlanes(int scanId, const edit::PlaneSearchParams& p, edit::PlaneSearchResult* out, TaskContext& ctx) {
  if (phase_ == EnginePhase::Scanning) return TaskOutcome::error("app.error.notNow");
  std::vector<Eigen::Vector3f> pts, cams;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    if (!findScanLocked(scanId)) return TaskOutcome::error("app.error.noScan");
    if (!samplePlaneSceneLocked(scanId, static_cast<size_t>(std::max(1000, p.maxPoints)), &pts, &cams, nullptr)) return TaskOutcome::error("app.error.noFrames");
  }
  if (ctx.cancelled()) return TaskOutcome::cancel();
  ctx.progress(0.3, "studio.stage.fitPlane");
  edit::PlaneSearchResult r = edit::findPlaneCandidates(pts, cams, p);
  const bool none = r.candidates.empty();
  if (out) *out = std::move(r);
  if (none) return TaskOutcome::error("studio.plane.no_plane");
  return TaskOutcome::success();
}

TaskOutcome ScanEngine::planeFromScanPoints(int scanId, const Eigen::Vector3d& a, const Eigen::Vector3d& b, const Eigen::Vector3d& c, double tolMm,
                                            bool flip, edit::PlaneFit* out, TaskContext& ctx) {
  if (phase_ == EnginePhase::Scanning) return TaskOutcome::error("app.error.notNow");
  std::vector<Eigen::Vector3f> pts, cams;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    if (!findScanLocked(scanId)) return TaskOutcome::error("app.error.noScan");
    if (!samplePlaneSceneLocked(scanId, 60000, &pts, &cams, nullptr)) return TaskOutcome::error("app.error.noFrames");
  }
  if (ctx.cancelled()) return TaskOutcome::cancel();
  const edit::PlaneFit f = edit::planeFromPoints(a, b, c, pts, cams, tolMm, flip);
  if (out) *out = f;
  if (!f.ok) return TaskOutcome::error(std::string("studio.plane.") + fox::fusion::basePlaneStatusName(f.status));
  return TaskOutcome::success();
}

TaskOutcome ScanEngine::orientByPlane(int scanId, const edit::PlaneRemoveParams& p, TaskContext& ctx) {
  if (phase_ == EnginePhase::Scanning) return TaskOutcome::error("app.error.notNow");
  std::vector<Eigen::Vector3f> pts, cams;
  Mat4 scanT;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    const ScanData* s = findScanLocked(scanId);
    if (!s) return TaskOutcome::error("app.error.noScan");
    scanT = s->transform;
    if (!samplePlaneSceneLocked(scanId, 60000, &pts, nullptr, nullptr)) return TaskOutcome::error("app.error.noFrames");
  }
  if (ctx.cancelled()) return TaskOutcome::cancel();
  // XY origin: the middle of the object = centroid of the points on the kept side (above the removal slab), projected on the plane
  const Eigen::Vector3d n = p.normal.normalized();
  Eigen::Vector3d sum = Eigen::Vector3d::Zero();
  size_t cnt = 0;
  for (const auto& q : pts) {
    if (!q.allFinite()) continue;
    const double h = (q.cast<double>() - p.origin).dot(n);
    if (h < std::max(p.tolAboveMm, 0.0)) continue;
    sum += q.cast<double>();
    ++cnt;
  }
  const Eigen::Vector3d mid = cnt ? Eigen::Vector3d(sum / double(cnt)) : p.origin;
  const Eigen::Matrix3d R0 = scanT.topLeftCorner<3, 3>();
  const Eigen::Vector3d t0 = scanT.topRightCorner<3, 1>();
  const Eigen::Matrix4d O = edit::orientToPlane(R0 * p.origin + t0, R0 * n, R0 * mid + t0);
  std::vector<std::pair<int, Mat4>> updates;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    for (const ScanData& s : scans_) updates.emplace_back(s.id, O * s.transform);
  }
  if (ctx.cancelled()) return TaskOutcome::cancel();
  const EditResult er = setScanTransforms(updates, true, "studio.edit.orientPlane");
  if (!er.ok) return TaskOutcome::error(er.errorKey);
  TaskOutcome o = TaskOutcome::success();
  o.key = "studio.info.oriented";
  return o;
}

// ---------------------------------------------------------------- undo / redo

bool ScanEngine::canUndoEdit() const {
  std::lock_guard<std::mutex> lk(fuMu_);
  return history_.canUndo();
}

bool ScanEngine::canRedoEdit() const {
  std::lock_guard<std::mutex> lk(fuMu_);
  return history_.canRedo();
}

ScanEngine::EditResult ScanEngine::undoEdit() {
  EditResult r = refuseWhenScanning();
  if (!r.ok) return r;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    if (!history_.canUndo()) return {false, "studio.error.nothingToUndo", -1};
    if (!applyEntryLocked(history_.topUndo(), true)) return {false, "studio.error.undoFailed", -1};
    history_.moveUndoToRedo();
    ++editEpoch_;
    publishEditInfoLocked();
    updateCountsLocked();
    publishModelLocked();
  }
  notify();
  return r;
}

ScanEngine::EditResult ScanEngine::redoEdit() {
  EditResult r = refuseWhenScanning();
  if (!r.ok) return r;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    if (!history_.canRedo()) return {false, "studio.error.nothingToRedo", -1};
    if (!applyEntryLocked(history_.topRedo(), false)) return {false, "studio.error.undoFailed", -1};
    history_.moveRedoToUndo();
    ++editEpoch_;
    publishEditInfoLocked();
    updateCountsLocked();
    publishModelLocked();
  }
  notify();
  return r;
}

std::vector<std::string> ScanEngine::undoLabels() const {
  std::lock_guard<std::mutex> lk(fuMu_);
  return history_.undoLabels();
}

std::vector<std::string> ScanEngine::redoLabels() const {
  std::lock_guard<std::mutex> lk(fuMu_);
  return history_.redoLabels();
}

void ScanEngine::setUndoBudget(size_t bytes) {
  std::lock_guard<std::mutex> lk(fuMu_);
  history_.setBudget(bytes);
  publishEditInfoLocked();
}

size_t ScanEngine::undoBytes() const {
  std::lock_guard<std::mutex> lk(fuMu_);
  return history_.bytes();
}

size_t ScanEngine::undoDropped() const {
  std::lock_guard<std::mutex> lk(fuMu_);
  return history_.dropped();
}

// ---------------------------------------------------------------- copy / import

ScanEngine::EditResult ScanEngine::copyScan(int scanId) {
  EditResult r = refuseWhenScanning();
  if (!r.ok) return r;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    const ScanData* src = findScanLocked(scanId);
    if (!src) return {false, "app.error.noScan", -1};
    ScanData out = *src;
    if (scanId == openScanId_) {
      out.frames.clear();
      const size_t n = static_cast<size_t>(openFrameCountLocked());
      for (size_t i = 0; i < n; ++i) out.frames.push_back(openFrameLocked(i));
    }
    out.id = nextScanId_++;
    out.visible = true;
    r.scanId = out.id;
    scans_.push_back(std::move(out));
    updateCountsLocked();
    publishModelLocked();
  }
  notify();
  return r;
}

ScanEngine::EditResult ScanEngine::importScans(std::vector<ScanData> scans) {
  EditResult r = refuseWhenScanning();
  if (!r.ok) return r;
  if (scans.empty()) return {false, "app.error.noFrames", -1};
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    for (ScanData& s : scans) {
      for (ScanFrame& f : s.frames) {  // same normalisation as loadScans
        if (f.normals.size() != f.points.size()) f.normals.assign(f.points.size(), Eigen::Vector3f::Zero());
        if (f.colors.size() != f.points.size()) f.colors.assign(f.points.size(), cv::Vec3b(160, 160, 160));
      }
      s.id = nextScanId_++;
      if (r.scanId < 0) r.scanId = s.id;
      scans_.push_back(std::move(s));
    }
    updateCountsLocked();
    publishModelLocked();
  }
  notify();
  return r;
}

}  // namespace fox::app
