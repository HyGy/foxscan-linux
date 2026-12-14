// ScanEngine: statistical noise removal on the scan points (Process panel), task 18 phase A3 part 3.
#include "app/engine.h"
#include "export/mesh_ops.h"

namespace fox::app {

using fox::fusion::Mat4;

TaskOutcome ScanEngine::removeStatisticalNoise(std::vector<int> scanIds, int neighbours, double stdRatio, size_t* removedOut, size_t* totalOut,
                                               TaskContext& ctx) {
  if (phase_ == EnginePhase::Scanning) return TaskOutcome::error("app.error.notNow");
  if (removedOut) *removedOut = 0;
  if (totalOut) *totalOut = 0;
  // Copy the points (session frame) of the scans under the lock; the search itself runs without it.
  std::vector<Eigen::Vector3f> pts;
  std::vector<edit::FrameKey> keys;
  std::vector<size_t> offset;
  uint64_t epoch = 0;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    epoch = editEpoch_.load();
    for (const ScanData& s : scans_) {
      if (scanIds.empty() ? !s.visible : std::find(scanIds.begin(), scanIds.end(), s.id) == scanIds.end()) continue;
      const size_t n = frameCountLocked(s);
      for (size_t i = 0; i < n; ++i) {
        edit::FrameRef ref;
        Mat4 pose;
        if (!frameRefLocked(s.id, static_cast<int>(i), &ref, &pose) || !ref.points || ref.points->empty()) continue;
        const Mat4 T = s.transform * pose;
        const Eigen::Matrix3f R = T.topLeftCorner<3, 3>().cast<float>();
        const Eigen::Vector3f t = T.topRightCorner<3, 1>().cast<float>();
        keys.push_back({s.id, static_cast<int>(i)});
        offset.push_back(pts.size());
        for (const auto& p : *ref.points) pts.push_back(R * p + t);
      }
    }
    offset.push_back(pts.size());
  }
  if (pts.empty()) return TaskOutcome::error("app.error.noFrames");
  if (totalOut) *totalOut = pts.size();
  std::vector<uint8_t> outlier;
  const fox::exp::Status st = fox::exp::statisticalOutliers(pts, neighbours, stdRatio, outlier, [&ctx](double f, const char* stage) {
    ctx.progress(f, stage ? stage : "");
    return !ctx.cancelled();
  });
  if (!st.ok) return st.cancelled ? TaskOutcome::cancel() : TaskOutcome::error(st.key, st.args);
  if (ctx.cancelled()) return TaskOutcome::cancel();
  size_t removed = 0;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    if (epoch != editEpoch_.load()) return TaskOutcome::error("studio.error.staleSelection");
    std::map<edit::FrameKey, std::vector<uint32_t>> idx;
    for (size_t f = 0; f < keys.size(); ++f) {
      std::vector<uint32_t> rm;
      for (size_t k = offset[f]; k < offset[f + 1]; ++k)
        if (outlier[k]) rm.push_back(static_cast<uint32_t>(k - offset[f]));
      if (!rm.empty()) idx[keys[f]] = std::move(rm);
    }
    removed = commitRemovalLocked(idx, "studio.edit.noise");
  }
  if (removedOut) *removedOut = removed;
  if (removed) notify();
  TaskOutcome o = TaskOutcome::success();
  o.key = "studio.info.noiseRemoved";
  o.args = {std::to_string(removed), std::to_string(pts.size())};
  return o;
}

}  // namespace fox::app
