#pragma once
// One V4L2 camera: MJPEG mmap streaming in its own grab thread, decode + flip + host timestamp.
#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include <thread>
#include <vector>

#include "capture/types.h"

namespace fox::capture {

struct CameraConfig {
  std::string devnode;       // e.g. /dev/v4l/by-id/...-video-index0
  std::string name = "cam";  // for log messages ("A" / "B")
  int width = 1280, height = 720, fps = 10;
  bool gray = false;         // true: decode to CV_8UC1 (camera A), false: BGR (camera B)
  bool rotate180 = true;     // factory cv::flip(-1)
  int exposureUnits = -1;    // exposure_time_absolute (100 us units) in manual mode; -1 = leave untouched
  int gain = -1;             // -1 = leave untouched
  int maxBlankReads = 20;    // factory: 20 consecutive empty reads = disconnect
  int readTimeoutMs = 300;   // poll timeout of one read
};

class V4l2Camera {
 public:
  using FrameFn = std::function<void(FramePtr)>;
  using DisconnectFn = std::function<void(const std::string& reason)>;

  V4l2Camera(CameraConfig cfg, LogFn log = {});
  ~V4l2Camera();
  V4l2Camera(const V4l2Camera&) = delete;
  V4l2Camera& operator=(const V4l2Camera&) = delete;

  // Opens the device, applies format/fps/controls and starts the grab thread. Callbacks run on that thread.
  Result start(FrameFn onFrame, DisconnectFn onDisconnect);
  void stop();  // idempotent; must not be called from a callback
  bool running() const { return running_.load(); }
  bool disconnected() const { return disconnected_.load(); }

  uint64_t goodFrames() const { return good_.load(); }
  uint64_t blankFrames() const { return blank_.load(); }
  // Changes exposure (100 us units, manual mode) and/or gain (-1 = leave) of the running camera. The values saved at
  // start stay the ones restored by stop(). Returns false (and sets *error) if the camera is not running or refuses.
  bool updateControls(int exposureUnits, int gain, std::string* error = nullptr);
  // Control values read back after start (for diagnostics), "" if none.
  std::string appliedControls() const { return applied_; }

 private:
  void grabLoop();
  void log(LogLevel l, const std::string& m) const { if (log_) log_(l, "[" + cfg_.name + "] " + m); }
  bool setCtrl(uint32_t id, int value, const char* what, std::string* err, bool remember = true);
  void closeDevice();
  void restoreControls();

  CameraConfig cfg_;
  LogFn log_;
  FrameFn onFrame_;
  DisconnectFn onDisconnect_;
  int fd_ = -1;
  struct Buf { void* p = nullptr; size_t len = 0; };
  std::vector<Buf> bufs_;
  std::thread th_;
  std::atomic<bool> stopFlag_{false}, running_{false}, disconnected_{false};
  std::atomic<uint64_t> good_{0}, blank_{0};
  std::string applied_;
  std::mutex ctlMu_;  // guards fd_ use by updateControls() against closeDevice()
  std::vector<std::pair<uint32_t, int>> savedCtrls_;  // control id + value before we changed it, in change order
};

}  // namespace fox::capture
