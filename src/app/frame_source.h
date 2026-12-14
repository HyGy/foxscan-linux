// Where frame pairs come from: the Fox (FoxCapture) or a recorded sequence (fox-capture output), so the whole
// pipeline can run without hardware (tests, fox-scan --replay).
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>

#include <opencv2/core.hpp>

#include "capture/fox_capture.h"
#include "settings/settings.h"

namespace fox::app {

// Host/driver timestamps of a delivered pair (zero when the source has none, e.g. replay).
struct PairTimes {
  int64_t aHostMs = 0, bHostMs = 0;      // host wall clock (ms since epoch)
  int64_t aMonoUs = 0, bMonoUs = 0;      // host CLOCK_MONOTONIC (us)
  int64_t aV4l2Us = 0, bV4l2Us = 0;      // V4L2 buffer timestamps (us)
  uint32_t aSeq = 0, bSeq = 0;           // V4L2 sequence counters
};

struct SourcePair {
  cv::Mat a;  // CV_8UC1, flipped like the factory
  cv::Mat b;  // CV_8UC3 BGR, flipped like the factory
  int id = 0;
  PairTimes times;
};

struct SourceStats {
  uint64_t pairs = 0;
  uint64_t droppedA = 0, droppedB = 0;  // pairing drops
  uint64_t reconnects = 0;
};

class FrameSource {
 public:
  using FrameFn = std::function<void(SourcePair&&)>;  // runs on the source's thread
  using StatusFn = std::function<void(bool connected, const std::string& message)>;
  virtual ~FrameSource() = default;
  // Starts delivering. On failure nothing keeps running and the error text is returned in result.error.
  virtual fox::capture::Result start(FrameFn onFrame, StatusFn onStatus) = 0;
  virtual void stop() = 0;
  virtual SourceStats stats() const = 0;
  // Brightness slider (1..9, 4 = factory profile) as an own exposure approximation (fox::capture::brightnessSettings).
  // Applies to a running camera at once and stays for reconnects. Sources without cameras ignore it. Never throws.
  virtual void setBrightness(int /*level*/) {}
  // Temporary camera-A boost (Table Scan quick init on a dark table): while on, camera A uses this exposure (DirectShow log2
  // seconds) and analog gain instead of the brightness profile; off restores the profile. Camera B is untouched. Never throws.
  virtual void setInitBoost(bool /*on*/, double /*exposureLog2*/, int /*gain*/) {}
  // False when the pairs come from camera A only (factory Color Scanning off): B is synthesised from A, the white LEDs
  // stay dark, and the engine stores no colours. Real or replayed colour recordings: true.
  virtual bool colorScanning() const { return true; }
};

// The factory's effective Color Scanning value: texture SLAM mode always runs with it on (the checkbox is hidden and
// forced), geometry mode uses the user's choice (default on).
inline bool effectiveColorScanning(const jm::settings::Settings& s) {
  return s.scan.colorScanning || s.scan.slamMode != "geometry";
}

// The Fox through V4L2. Exposure/gain: the factory profile unless settings.scan.exposureMode == "custom".
std::unique_ptr<FrameSource> makeCaptureSource(const jm::settings::Settings& s);

// Recorded pairs A_NNNN.png / B_NNNN.png from `dir`, delivered at `fps` (the pipeline drops frames like with a camera
// when it is slower, so use a realistic rate). `loop` restarts after the last pair.
// The folder's meta.json (colorScanning=false written by the raw recorder of an A-only scan) makes the source report
// colorScanning() == false; `forceColorScanningOff` does so for any recording and replaces B by the synthetic image
// derived from A (tests, A-only comparisons). Old recordings without meta.json are colour recordings.
std::unique_ptr<FrameSource> makeReplaySource(const std::string& dir, double fps = 10.0, bool loop = false,
                                              bool forceColorScanningOff = false);

// Calibration: `explicitFile` if not empty (an override), else the valid file of the detected device `sn` in the local
// calibration store, else (no `sn` known) the first valid file there. Returns an empty path (and sets error) when none
// is usable.
std::string findCalibration(const std::string& explicitFile, std::string* error = nullptr, const std::string& sn = {});

}  // namespace fox::app
