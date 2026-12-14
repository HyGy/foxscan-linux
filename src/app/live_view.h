// Live-view logic of fox-scan that needs no GUI (task 07, "factory live view"). Evidence and the VERIFIED/ASSUMPTION
// labels: re/notes/live_view.md (static analysis of the vendor program; the Windows program was never run).
#pragma once
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

namespace fox::app {

// Tracking-state label of the factory scan window (signalSlamState, VERIFIED texts and colours).
// ASSUMPTION (notes section 2): the triggers of 1 and 2. We use: 1 = tracking of the frame failed (frame status < 3 in
// the factory display thread), 2 = the one-shot decoder failed on a frame while a scan has data ("move to the previously
// scanned area" makes no sense without data, so without data it is 1). 0, 3 and 4 follow the depth rule below.
enum class SlamState { Excellent = 0, OutOfSight = 1, LostTracking = 2, TooFar = 3, TooClose = 4 };
const char* slamStateKey(SlamState s);  // i18n key "app.slam.*"

struct Rgb8 {
  uint8_t r, g, b;
  bool operator==(const Rgb8& o) const { return r == o.r && g == o.g && b == o.b; }
};
// Label colour: Excellent blue-violet rgb(106,136,255), every problem pink-red rgb(255,26,168) (VERIFIED, exe 0x14011e9c0).
Rgb8 slamStateColor(SlamState s);

// Frame colours (VERIFIED, FUN_18003a0d0 / rveActor constructor): the newest frame bright green, point size
// VertexSize + 0.2, always on top; older frames VertexSize (2.0) and their own colour or uniform blue.
constexpr Rgb8 kNewestFrameColor{55, 255, 55};
constexpr Rgb8 kUniformFrameColor{0, 118, 170};
constexpr double kOldFramePointSize = 2.0;
constexpr double kNewestFramePointSize = 2.2;

// Near/far rule (ScannerParams::isFar/isNear, VERIFIED): mean depth of the frame's points above max - 25 % of the range
// is "far", below min + 25 % "near". The range is the decoder distance range. Empty frames are "Excellent" (no evidence).
constexpr double kNearFarFraction = 0.25;
SlamState depthState(double meanZ, double zMin, double zMax, double fraction = kNearFarFraction);
double meanDepth(const std::vector<Eigen::Vector3f>& points);  // 0 when empty

// Post-scan visibility (ASSUMPTION matching the factory: bKeyFrame = index % 5 == 0, "Show key frames" is the default).
constexpr int kKeyFrameStride = 5;
inline bool isViewKeyFrame(int index) { return index >= 0 && index % kKeyFrameStride == 0; }
inline bool frameVisible(int index, bool keyOnly) { return !keyOnly || isViewKeyFrame(index); }

// One tracked frame placed in the scan frame (immutable once published).
struct LiveFrame {
  int index = 0;  // tracked-frame index in the scan
  int pairId = -1;
  Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();  // camera A -> scan frame
  std::vector<Eigen::Vector3f> points, normals;  // scan frame, mm
  std::vector<cv::Vec3b> colors;                 // BGR, camera B
};
using LiveFramePtr = std::shared_ptr<const LiveFrame>;

// The most recent frames of the open scan, oldest first. The owner decides when to retire the oldest ones into the
// merged history (so that a retired frame never disappears from the view before the history contains it).
class LiveFrameRing {
 public:
  void push(LiveFramePtr f);
  size_t size() const { return frames_.size(); }
  size_t points() const { return points_; }
  const std::deque<LiveFramePtr>& frames() const { return frames_; }
  // Removes the oldest frames while there are more than `keepFrames` or more than `keepPoints` points (the newest frame
  // always stays). Returns the removed frames, oldest first.
  std::vector<LiveFramePtr> retire(size_t keepFrames, size_t keepPoints);
  void clear();

 private:
  std::deque<LiveFramePtr> frames_;
  size_t points_ = 0;
};

}  // namespace fox::app
