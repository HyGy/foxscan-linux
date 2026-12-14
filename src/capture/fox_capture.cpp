#include "capture/fox_capture.h"

#include <chrono>

#include "capture/synth_b.h"

namespace fox::capture {
using namespace std::chrono_literals;

FoxCapture::FoxCapture(FoxCaptureOptions opt) : opt_(std::move(opt)) {}
FoxCapture::~FoxCapture() { stop(); }

FramePair makeSyntheticPair(const FramePtr& a, uint16_t id) {
  FramePair p;
  p.id = id;
  p.a = a;
  if (!a) return p;
  cv::Mat img = synthesizeBFromA(a->image);
  if (img.empty()) return p;
  auto b = std::make_shared<CamFrame>(*a);
  b->image = std::move(img);
  p.b = std::move(b);
  return p;
}

void FoxCapture::setPairCallback(PairFn fn) { onPair_ = std::move(fn); }
void FoxCapture::setStatusCallback(StatusFn fn) { onStatus_ = std::move(fn); }

FoxStats FoxCapture::stats() const {
  FoxStats s;
  {
    std::lock_guard<std::mutex> lk(mu_);
    s = st_;
  }
  std::lock_guard<std::mutex> ck(camMu_);
  if (camA_) { s.framesA = camA_->goodFrames(); s.blankA = camA_->blankFrames(); }
  if (camB_) { s.framesB = camB_->goodFrames(); s.blankB = camB_->blankFrames(); }
  return s;
}

void FoxCapture::setConnected(bool c, const std::string& msg) {
  connected_ = c;
  log(c ? LogLevel::Info : LogLevel::Warn, msg);
  if (onStatus_) {
    try {
      onStatus_(c, msg);
    } catch (...) {
    }
  }
}

bool FoxCapture::setCameraSettings(const CameraSettings& a, const CameraSettings& b) {
  std::lock_guard<std::mutex> ck(camMu_);
  opt_.settingsA = a;
  opt_.settingsB = b;
  if (!opt_.applyFactoryControls) return true;
  bool ok = true;
  std::string err;
  if (camA_ && !camA_->updateControls(dshowLog2ToV4l2Units(a.exposureLog2), a.gain, &err)) {
    log(LogLevel::Warn, "camera A exposure update: " + err);
    ok = false;
  }
  if (camB_ && !camB_->updateControls(dshowLog2ToV4l2Units(b.exposureLog2), b.gain, &err)) {
    log(LogLevel::Warn, "camera B exposure update: " + err);
    ok = false;
  }
  return ok;
}

Result FoxCapture::startCameras() {
  CameraSettings setA, setB;
  {
    std::lock_guard<std::mutex> ck(camMu_);
    setA = opt_.settingsA;
    setB = opt_.settingsB;
  }
  std::string pathA = opt_.devnodeA, pathB = opt_.devnodeB;
  if (pathA.empty() || (opt_.colorScanning && pathB.empty())) {
    UsbCamera a, b;
    if (!pickFoxPair(listFoxCameras(), &a, &b)) return Result::fail("Fox cameras (0c45:636a + 0c45:636b) not found");
    if (pathA.empty()) pathA = a.devnode;
    if (pathB.empty()) pathB = b.devnode;
  }
  const bool withB = opt_.colorScanning;
  CameraConfig ca, cb;
  ca.devnode = pathA; ca.name = "A"; ca.gray = true;
  cb.devnode = pathB; cb.name = "B"; cb.gray = false;
  for (CameraConfig* c : {&ca, &cb}) {
    c->width = opt_.width; c->height = opt_.height; c->fps = opt_.fps; c->rotate180 = opt_.rotate180;
  }
  if (opt_.applyFactoryControls) {
    ca.exposureUnits = dshowLog2ToV4l2Units(setA.exposureLog2);
    ca.gain = setA.gain;
    cb.exposureUnits = dshowLog2ToV4l2Units(setB.exposureLog2);
    cb.gain = setB.gain;
  }

  {
    std::lock_guard<std::mutex> lk(mu_);
    qA_.clear();
    qB_.clear();
  }
  lost_ = false;
  auto onLost = [this](const std::string& why) {
    lost_ = true;
    { std::lock_guard<std::mutex> lk(superMu_); }
    superCv_.notify_all();
    log(LogLevel::Warn, "disconnect: " + why);
  };
  // Shared with the grab thread, which may outlive this function's stack frame.
  struct First {
    std::mutex mu;
    std::condition_variable cv;
    bool got = false;
  };
  auto first = std::make_shared<First>();

  {
    std::lock_guard<std::mutex> lk(camMu_);
    camA_ = std::make_unique<V4l2Camera>(ca, opt_.log);
    if (withB) camB_ = std::make_unique<V4l2Camera>(cb, opt_.log);  // A-only: B is never opened
  }
  Result r = camA_->start(
      [this, first](FramePtr f) {
        pushFrame(true, std::move(f));
        { std::lock_guard<std::mutex> lk(first->mu); first->got = true; }
        first->cv.notify_all();
      },
      onLost);
  if (!r.ok) { resetCameras(); return r; }
  // Factory: A first, wait until it is open/delivering, then B after 50 ms.
  {
    std::unique_lock<std::mutex> lk(first->mu);
    // Poll in slices: a lost A never signals `first`.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(opt_.firstFrameTimeoutMs);
    while (!first->got && !camA_->disconnected() && std::chrono::steady_clock::now() < deadline)
      first->cv.wait_for(lk, 20ms);
    if (!first->got) {
      lk.unlock();
      camA_->stop();
      resetCameras();
      return Result::fail("camera A delivered no frame");
    }
  }
  if (!withB) return Result::success();
  std::this_thread::sleep_for(std::chrono::milliseconds(opt_.startDelayBMs));
  r = camB_->start([this](FramePtr f) { pushFrame(false, std::move(f)); }, onLost);
  if (!r.ok) {
    camA_->stop();
    resetCameras();
    return r;
  }
  return Result::success();
}

void FoxCapture::resetCameras() {
  std::lock_guard<std::mutex> lk(camMu_);
  camA_.reset();
  camB_.reset();
}

void FoxCapture::stopCameras() {
  if (camB_) camB_->stop();
  if (camA_) camA_->stop();
  std::lock_guard<std::mutex> lk(mu_);
  qA_.clear();
  qB_.clear();
}

void FoxCapture::pushFrame(bool isA, FramePtr f) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto& q = isA ? qA_ : qB_;
    q.push_back(std::move(f));
    while (q.size() > opt_.maxQueue) {
      q.pop_front();
      ++(isA ? st_.droppedA : st_.droppedB);
    }
  }
  cv_.notify_one();
}

Result FoxCapture::start() {
  std::lock_guard<std::mutex> life(lifeMu_);
  if (started_) return Result::fail("already started");
  stopFlag_ = false;
  Result r = startCameras();
  if (!r.ok) return r;
  started_ = true;
  setConnected(true, opt_.colorScanning ? "Fox cameras streaming" : "Fox camera A streaming (colour scanning off)");
  pairTh_ = std::thread([this] { pairLoop(); });
  superTh_ = std::thread([this] { superviseLoop(); });
  return Result::success();
}

void FoxCapture::stop() {
  std::lock_guard<std::mutex> life(lifeMu_);
  if (!started_) return;
  stopFlag_ = true;
  superCv_.notify_all();
  cv_.notify_all();
  if (superTh_.joinable()) superTh_.join();
  stopCameras();
  if (pairTh_.joinable()) pairTh_.join();
  started_ = false;
  connected_ = false;
}

void FoxCapture::pairLoop() {
  std::unique_lock<std::mutex> lk(mu_);
  auto deliver = [&](const FramePair& p) {
    if (!onPair_) return;
    lk.unlock();  // do not hold the queue lock while user code runs
    try {
      onPair_(p);
    } catch (const std::exception& e) {
      log(LogLevel::Error, std::string("pair callback threw: ") + e.what());
    } catch (...) {
      log(LogLevel::Error, "pair callback threw");
    }
    lk.lock();
  };
  while (!stopFlag_) {
    cv_.wait_for(lk, 10ms);
    for (;;) {
      FramePair p;
      int delta = 0;
      if (!opt_.colorScanning) {
        if (qA_.empty()) break;
        FramePtr a = std::move(qA_.front());
        qA_.pop_front();
        p = makeSyntheticPair(a, pairId_);
        if (!p.b) {
          ++st_.droppedA;
          log(LogLevel::Warn, "synthetic B failed (empty frame), pair dropped");
          continue;
        }
        ++pairId_;
        ++st_.pairs;
        deliver(p);
        continue;
      }
      const PairStep s = pairStep(qA_, qB_, opt_.pairWindowMs, &p, &delta);
      if (s == PairStep::NeedMore) break;
      if (s == PairStep::DroppedA) { ++st_.droppedA; log(LogLevel::Debug, "pair drop code (A) delta=" + std::to_string(delta)); continue; }
      if (s == PairStep::DroppedB) { ++st_.droppedB; log(LogLevel::Debug, "pair drop text (B) delta=" + std::to_string(delta)); continue; }
      p.id = pairId_++;
      ++st_.pairs;
      deliver(p);
    }
  }
}

void FoxCapture::superviseLoop() {
  while (!stopFlag_) {
    {
      std::unique_lock<std::mutex> lk(superMu_);
      superCv_.wait_for(lk, 200ms, [&] { return stopFlag_.load() || lost_.load(); });
    }
    if (stopFlag_ || !lost_) continue;
    if (connected_) setConnected(false, "Fox camera disconnected");
    stopCameras();
    if (!opt_.autoReconnect) {
      lost_ = false;  // stay disconnected
      std::unique_lock<std::mutex> lk(superMu_);
      superCv_.wait(lk, [&] { return stopFlag_.load(); });
      return;
    }
    while (!stopFlag_) {
      {
        std::unique_lock<std::mutex> lk(superMu_);
        superCv_.wait_for(lk, std::chrono::milliseconds(opt_.reconnectIntervalMs), [&] { return stopFlag_.load(); });
      }
      if (stopFlag_) break;
      Result r = startCameras();
      if (r.ok) {
        { std::lock_guard<std::mutex> lk(mu_); ++st_.reconnects; }
        setConnected(true, "Fox cameras reconnected");
        break;
      }
      log(LogLevel::Debug, "reconnect failed: " + r.error);
    }
  }
}

}  // namespace fox::capture
