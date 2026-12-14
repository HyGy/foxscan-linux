#pragma once
// Common types of the capture module.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include <opencv2/core.hpp>

namespace fox::capture {

enum class LogLevel { Debug, Info, Warn, Error };
using LogFn = std::function<void(LogLevel, const std::string&)>;

// Success flag plus a human readable error; capture errors are reported, never thrown.
struct Result {
  bool ok = true;
  std::string error;
  static Result success() { return {}; }
  static Result fail(std::string msg) { return {false, std::move(msg)}; }
};

// One decoded frame of one camera.
struct CamFrame {
  cv::Mat image;               // A: CV_8UC1, B: CV_8UC3 (BGR); already rotated 180 deg when flip is on
  int64_t host_ms = 0;         // host wall clock (ms since epoch) taken right after dequeue (factory stamp)
  int64_t host_mono_us = 0;    // CLOCK_MONOTONIC (us) taken right after dequeue
  int64_t v4l2_ts_us = 0;      // V4L2 buffer timestamp (us); see v4l2_ts_monotonic
  bool v4l2_ts_monotonic = false;  // true if the driver reported V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC
  uint32_t sequence = 0;       // V4L2 buffer sequence counter
  uint32_t frame_index = 0;    // per-camera loop counter (counts good and bad reads, like the factory)
};
using FramePtr = std::shared_ptr<const CamFrame>;

struct FramePair {
  uint16_t id = 0;  // wrapping pair counter (0..65535)
  FramePtr a;
  FramePtr b;
};

}  // namespace fox::capture
