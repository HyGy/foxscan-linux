#include "app/frame_source.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>

#include <opencv2/imgcodecs.hpp>

#include "capture/synth_b.h"
#include "cloud/store.h"
#include "settings/log.h"

namespace fs = std::filesystem;

namespace fox::app {
namespace {

class CaptureSource : public FrameSource {
 public:
  explicit CaptureSource(const jm::settings::Settings& s) {
    opt_.width = s.capture.width;
    opt_.height = s.capture.height;
    opt_.fps = s.capture.fps;
    opt_.colorScanning = effectiveColorScanning(s);
    if (s.scan.exposureMode == "custom") {
      // V4L2 exposure units are 100 us; the capture options take the DirectShow log2(seconds) value.
      opt_.settingsA = {std::log2(s.capture.exposureA / 10000.0), s.capture.gainA};
      opt_.settingsB = {std::log2(s.capture.exposureB / 10000.0), s.capture.gainB};
    }
    base_[0] = opt_.settingsA;
    base_[1] = opt_.settingsB;
    brightnessActive_ = s.scan.exposureMode != "custom";  // custom exposure values are used as typed
    brightness_ = s.scan.brightness;
    applyBrightnessToOptions();
    opt_.log = [](fox::capture::LogLevel l, const std::string& m) {
      switch (l) {
        case fox::capture::LogLevel::Debug: jm::log::debug("capture", m); break;
        case fox::capture::LogLevel::Info: jm::log::info("capture", m); break;
        case fox::capture::LogLevel::Warn: jm::log::warn("capture", m); break;
        case fox::capture::LogLevel::Error: jm::log::error("capture", m); break;
      }
    };
  }
  ~CaptureSource() override { stop(); }

  fox::capture::Result start(FrameFn onFrame, StatusFn onStatus) override {
    stop();
    cap_ = std::make_unique<fox::capture::FoxCapture>(opt_);
    cap_->setPairCallback([onFrame](const fox::capture::FramePair& p) {
      if (!p.a || !p.b) return;
      SourcePair sp;
      sp.a = p.a->image;
      sp.b = p.b->image;
      sp.id = p.id;
      sp.times = {p.a->host_ms, p.b->host_ms, p.a->host_mono_us, p.b->host_mono_us,
                  p.a->v4l2_ts_us, p.b->v4l2_ts_us, p.a->sequence, p.b->sequence};
      onFrame(std::move(sp));
    });
    cap_->setStatusCallback(std::move(onStatus));
    const fox::capture::Result r = cap_->start();
    if (!r.ok) cap_.reset();
    return r;
  }
  void stop() override {
    if (cap_) cap_->stop();
    cap_.reset();
  }
  void setBrightness(int level) override {
    brightness_ = level;
    applyBrightnessToOptions();
    if (cap_) cap_->setCameraSettings(opt_.settingsA, opt_.settingsB);
  }
  void setInitBoost(bool on, double exposureLog2, int gain) override {
    boostOn_ = on;
    boostExp_ = exposureLog2;
    boostGain_ = gain;
    applyBrightnessToOptions();
    if (cap_) cap_->setCameraSettings(opt_.settingsA, opt_.settingsB);
  }
  bool colorScanning() const override { return opt_.colorScanning; }
  SourceStats stats() const override {
    SourceStats s;
    if (!cap_) return s;
    const fox::capture::FoxStats f = cap_->stats();
    s.pairs = f.pairs;
    s.droppedA = f.droppedA;
    s.droppedB = f.droppedB;
    s.reconnects = f.reconnects;
    return s;
  }

 private:
  void applyBrightnessToOptions() {
    const int level = brightnessActive_ ? brightness_ : 4;
    opt_.settingsA = fox::capture::brightnessSettings(base_[0], level);
    opt_.settingsB = fox::capture::brightnessSettings(base_[1], level);
    if (boostOn_) opt_.settingsA = {boostExp_, boostGain_};
  }
  fox::capture::CameraSettings base_[2];  // factory (or custom) profile at brightness level 4
  int brightness_ = 4;
  bool boostOn_ = false;
  double boostExp_ = -7.0;
  int boostGain_ = 20;
  bool brightnessActive_ = true;
  fox::capture::FoxCaptureOptions opt_;
  std::unique_ptr<fox::capture::FoxCapture> cap_;
};

class ReplaySource : public FrameSource {
 public:
  ReplaySource(std::string dir, double fps, bool loop, bool forceOff)
      : dir_(std::move(dir)), fps_(fps > 0 ? fps : 10.0), loop_(loop),
        colorScanning_(!forceOff && fox::capture::readRecordingColorScanning(dir_)), synth_(forceOff) {}
  bool colorScanning() const override { return colorScanning_; }
  ~ReplaySource() override { stop(); }

  fox::capture::Result start(FrameFn onFrame, StatusFn onStatus) override {
    stop();
    if (!fs::exists(fs::path(dir_) / name("A", 0)) || !fs::exists(fs::path(dir_) / name("B", 0)))
      return fox::capture::Result::fail("no A_0000.png / B_0000.png in " + dir_);
    stop_ = false;
    pairs_ = 0;
    th_ = std::thread([this, onFrame = std::move(onFrame), onStatus = std::move(onStatus)] {
      if (onStatus) onStatus(true, "replay");
      using clock = std::chrono::steady_clock;
      const auto period = std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(1.0 / fps_));
      auto next = clock::now();
      int i = 0;
      while (!stop_) {
        std::error_code ec;
        if (!fs::exists(fs::path(dir_) / name("B", i), ec) || !fs::exists(fs::path(dir_) / name("A", i), ec)) {
          if (loop_ && i > 0) {
            i = 0;
            continue;
          }
          break;
        }
        const cv::Mat a = cv::imread((fs::path(dir_) / name("A", i)).string(), cv::IMREAD_GRAYSCALE);
        const cv::Mat b = cv::imread((fs::path(dir_) / name("B", i)).string(), cv::IMREAD_COLOR);
        if (a.empty() || b.empty()) {
          if (loop_ && i > 0) {
            i = 0;
            continue;
          }
          break;
        }
        SourcePair sp;
        sp.a = a;
        sp.b = b;
        if (synth_) {
          sp.b = fox::capture::synthesizeBFromA(a);
          if (sp.b.empty()) break;
        }
        sp.id = i;
        ++pairs_;
        onFrame(std::move(sp));
        ++i;
        next += period;
        std::this_thread::sleep_until(next);
      }
      if (onStatus) onStatus(false, stop_ ? "stopped" : "end of recording");
    });
    return fox::capture::Result::success();
  }
  void stop() override {
    stop_ = true;
    if (th_.joinable()) th_.join();
  }
  SourceStats stats() const override {
    SourceStats s;
    s.pairs = pairs_;
    return s;
  }

 private:
  static std::string name(const char* prefix, int i) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%s_%04d.png", prefix, i);
    return buf;
  }
  std::string dir_;
  double fps_;
  bool loop_;
  bool colorScanning_ = true, synth_ = false;
  std::atomic<bool> stop_{false};
  std::atomic<uint64_t> pairs_{0};
  std::thread th_;
};

}  // namespace

std::unique_ptr<FrameSource> makeCaptureSource(const jm::settings::Settings& s) {
  return std::make_unique<CaptureSource>(s);
}

std::unique_ptr<FrameSource> makeReplaySource(const std::string& dir, double fps, bool loop, bool forceColorScanningOff) {
  return std::make_unique<ReplaySource>(dir, fps, loop, forceColorScanningOff);
}

std::string findCalibration(const std::string& explicitFile, std::string* error, const std::string& sn) {
  if (!explicitFile.empty()) {
    std::error_code ec;
    if (!fs::exists(explicitFile, ec)) {
      if (error) *error = explicitFile;
      return {};
    }
    return explicitFile;
  }
  const std::string dir = jm::cloud::defaultCalibDir();
  const std::string file = jm::cloud::selectStoredCalibration(dir, sn);
  if (file.empty() && error) *error = dir;
  return file;
}

}  // namespace fox::app
