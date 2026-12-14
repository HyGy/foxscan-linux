#pragma once
// FoxCapture: both Fox cameras, started like the factory (A first, B 50 ms later), delivering paired frames.
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

#include "capture/discovery.h"
#include "capture/exposure.h"
#include "capture/pairing.h"
#include "capture/types.h"
#include "capture/v4l2_camera.h"

namespace fox::capture {

struct FoxCaptureOptions {
  std::string devnodeA, devnodeB;  // empty = auto-discover by VID:PID (0c45:636a / 636b)
  int width = 1280, height = 720, fps = 10;
  bool applyFactoryControls = true;  // manual exposure + gain from the factory level-1 profile
  CameraSettings settingsA = kFactoryA, settingsB = kFactoryB;
  bool rotate180 = true;             // factory cv::flip(-1)
  // Factory Generic/CameraScanMode (start(mode)): true = cameras A and B (white LEDs strobe with B); false = camera A
  // only, camera B is never opened and its "image" is synthesised from A (synthesizeBFromA), like the factory.
  bool colorScanning = true;
  int pairWindowMs = 60;             // factory |tB - tA| <= 60 ms
  int startDelayBMs = 50;            // B is started this long after A delivered its first frame
  int firstFrameTimeoutMs = 5000;    // factory waits up to 5 s for A to open
  size_t maxQueue = 16;              // per-camera queue bound (factory: unbounded); oldest dropped beyond it
  bool autoReconnect = true;         // after a disconnect, retry every reconnectIntervalMs
  int reconnectIntervalMs = 1000;
  LogFn log;                         // default: silent
};

struct FoxStats {
  uint64_t framesA = 0, framesB = 0;    // good decoded frames
  uint64_t blankA = 0, blankB = 0;      // empty/undecodable reads
  uint64_t pairs = 0;
  uint64_t droppedA = 0, droppedB = 0;  // pairing drops ("code" = A, "text" = B) plus queue overflow
  uint64_t reconnects = 0;
};

// A-only mode: the pair for one A frame. B shares A's timestamps/sequence/frame index and holds the synthesised image.
// Returns a pair without B when the synthesis fails (empty A).
FramePair makeSyntheticPair(const FramePtr& a, uint16_t id);

class FoxCapture {
 public:
  using PairFn = std::function<void(const FramePair&)>;
  using StatusFn = std::function<void(bool connected, const std::string& message)>;

  explicit FoxCapture(FoxCaptureOptions opt = {});
  ~FoxCapture();
  FoxCapture(const FoxCapture&) = delete;
  FoxCapture& operator=(const FoxCapture&) = delete;

  void setPairCallback(PairFn fn);      // set before start(); runs on the pairing thread
  void setStatusCallback(StatusFn fn);  // connect/disconnect events (supervisor/grab threads)

  // Starts capture. On failure nothing keeps running; with autoReconnect the supervisor keeps retrying only
  // after a successful first start (a failed start() is returned to the caller).
  Result start();
  void stop();
  bool connected() const { return connected_.load(); }
  // Changes the exposure/gain of both cameras while running (applyFactoryControls only) and keeps the values for
  // reconnects. Returns false if a camera refused or is not running (never throws).
  bool setCameraSettings(const CameraSettings& a, const CameraSettings& b);
  FoxStats stats() const;

 private:
  Result startCameras();
  void stopCameras();
  void resetCameras();
  void pushFrame(bool isA, FramePtr f);
  void pairLoop();
  void superviseLoop();
  void log(LogLevel l, const std::string& m) const { if (opt_.log) opt_.log(l, m); }
  void setConnected(bool c, const std::string& msg);

  FoxCaptureOptions opt_;
  PairFn onPair_;
  StatusFn onStatus_;
  mutable std::mutex camMu_;  // guards the camA_/camB_ pointers (stats vs reconnect)
  std::unique_ptr<V4l2Camera> camA_, camB_;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<FramePtr> qA_, qB_;
  FoxStats st_;
  uint16_t pairId_ = 0;

  std::mutex lifeMu_;  // guards camera (re)creation
  std::atomic<bool> stopFlag_{false}, started_{false}, connected_{false}, lost_{false};
  std::thread pairTh_, superTh_;
  std::mutex superMu_;
  std::condition_variable superCv_;
};

}  // namespace fox::capture
