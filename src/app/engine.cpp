#include "app/engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>

#include <opencv2/imgproc.hpp>

#include "calib/calib.h"
#include "settings/log.h"

namespace fs = std::filesystem;

namespace fox::app {
namespace {

using Clock = std::chrono::steady_clock;
using fox::fusion::Mat4;

double nowSec() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }
double msSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// Camera A (depth) is shown larger than B. The two widths must differ: Open3D's ImageWidget::UpdateImage shares one
// texture between same-sized images (observed: two same-sized widgets both showed the last image updated).
constexpr int kPreviewWidthA = 384, kPreviewWidthB = 288;

cv::Mat toPreview(const cv::Mat& src, bool gray, int width) {
  cv::Mat small, out;
  if (src.empty()) return out;
  const int h = std::max(1, src.rows * width / std::max(1, src.cols));
  cv::resize(src, small, cv::Size(width, h), 0, 0, cv::INTER_AREA);
  cv::cvtColor(small, out, gray ? cv::COLOR_GRAY2RGB : cv::COLOR_BGR2RGB);
  return out;
}

}  // namespace

const char* trackingKey(Tracking t) {
  switch (t) {
    case Tracking::None: return "app.tracking.none";
    case Tracking::Ok: return "app.tracking.ok";
    case Tracking::Lost: return "app.tracking.lost";
    case Tracking::NoData: return "app.tracking.nodata";
    case Tracking::Near: return "app.tracking.near";
    case Tracking::Far: return "app.tracking.far";
  }
  return "app.tracking.none";
}

const char* turntableStateKey(TurntableState s) {
  switch (s) {
    case TurntableState::Off: return "app.turntable.state.off";
    case TurntableState::Searching: return "app.turntable.state.searching";
    case TurntableState::Active: return "app.turntable.state.active";
    case TurntableState::Failed: return "app.turntable.state.failed";
    case TurntableState::Skipped: return "app.turntable.state.skipped";
    case TurntableState::Initialising: return "app.turntable.state.initialising";
  }
  return "app.turntable.state.off";
}

std::string turntableReasonKey(const std::string& reason) { return "app.turntable.reason." + reason; }

ScanEngine::ScanEngine() = default;
ScanEngine::~ScanEngine() {
  stop();
  finishKeyViewThread();
  finishRecorders();
}

Mat4 ScanEngine::poseA(const Mat4& poseB) const { return fox::fusion::poseBtoA(poseB, E_); }

bool ScanEngine::init(const EngineConfig& cfg, std::string* error) {
  stop();
  const fox::ParseResult pr = fox::loadCalibrationFile(cfg.calibrationFile);
  if (!pr.ok) {
    if (error) *error = cfg.calibrationFile + ": " + pr.error;
    return false;
  }
  std::string err;
  auto dec = fox::OneShotDecoder::create(pr.calib, cfg.decoder, &err);
  if (!dec) {
    if (error) *error = err;
    return false;
  }
  std::lock_guard<std::mutex> lk(fuMu_);
  cfg_ = cfg;
  ready_ = true;
  decoder_ = std::move(dec);
  camLo_ = fox::fusion::Camera::fromK(decoder_->cameraLo(), decoder_->sizeLo());
  camHi_ = fox::fusion::Camera::fromK(decoder_->cameraHi(), decoder_->sizeHi());
  E_ = Mat4::Identity();
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) E_(r, c) = decoder_->rotationAB()(r, c);
    E_(r, 3) = decoder_->translationAB()[r];
  }
  resetKeepingScansLocked();
  return true;
}

bool ScanEngine::initSynthetic(const EngineConfig& cfg, const fox::fusion::Camera& lo, const fox::fusion::Camera& hi) {
  stop();
  std::lock_guard<std::mutex> lk(fuMu_);
  cfg_ = cfg;
  decoder_.reset();
  camLo_ = lo;
  camHi_ = hi;
  E_ = Mat4::Identity();
  ready_ = true;
  resetKeepingScansLocked();
  return true;
}

void ScanEngine::freshTrackerLocked() {
  if (!ready_) {  // scans loaded before the first Connect: no cameras, no tracker yet
    fusion_.reset();
    ++fusionGen_;
    stored_.clear();
    liveCloud_ = {};
    ring_.clear();
    base_.reset();
    retiredSince_ = 0;
    return;
  }
  fox::fusion::FusionParams p =
      cfg_.slamGeometry ? fox::fusion::FusionParams::factoryGeometry() : fox::fusion::FusionParams::factory();
  p.minFirstFramePoints = cfg_.minFirstFramePoints;
  p.optimizeOffline = cfg_.offlineRefinement;
  p.reanchorWhenLost = cfg_.reanchorWhenLost;
  p.reanchorLostFrames = cfg_.reanchorLostFrames;
  p.reanchorMinSift = cfg_.reanchorMinSift;
  p.minFirstFrameSift = cfg_.minFirstFrameSift;
  p.keyframeCheckIcp = cfg_.keyframeCheckIcp;
  p.offlineFastNN = cfg_.offlineFastNN;
  p.loopFastMatch = cfg_.loopFastMatch;
  p.loopMaxAngleDeg = cfg_.loopMaxAngleDeg;
  p.loopMaxDistMm = cfg_.loopMaxDistMm;
  p.loopMaxPairs = cfg_.loopMaxPairs;
  p.trackMotionPrior = cfg_.trackMotionPrior;
  p.trackRetryFrames = cfg_.trackRetryFrames;
  p.trackIcpSchedule = cfg_.trackIcpSchedule;
  p.trackIcpFinalDistance = cfg_.trackIcpFinalDistance;
  p.trackFinalIterations = cfg_.trackFinalIterations;
  p.trackMaxPredictGap = cfg_.trackMaxPredictGap;
  p.trackMaxPredictionErrorMm = cfg_.trackMaxPredictionErrorMm;
  p.trackMaxLastStepMm = cfg_.trackMaxLastStepMm;
  p.trackIcpRelocalisation = cfg_.trackIcpRelocalisation;
  p.trackRansacRetries = cfg_.trackRansacRetries;
  p.trackPerFrameSeed = cfg_.trackPerFrameSeed;
  p.turntable = cfg_.turntable;
  p.turntable.enabled = turntableWantedLocked();
  fusion_ = std::make_unique<fox::fusion::Fusion>(p, camLo_, camHi_);
  ++fusionGen_;
  stored_.clear();
  liveCloud_ = {};
  ring_.clear();
  base_.reset();
  retiredSince_ = 0;
  applyTurntableLocked();
  std::lock_guard<std::mutex> lk(stMu_);
  st_.lostFrames = st_.relocalisations = st_.restarts = 0;
  st_.waitingFirstFrame = false;
}

void ScanEngine::setTurntableStatus(TurntableState s, const std::string& reason) {
  std::lock_guard<std::mutex> lk(stMu_);
  st_.turntable = s;
  st_.turntableReason = reason;
  if (s != TurntableState::Searching && s != TurntableState::Failed) st_.turntableHeld = 0;
}

// Brings the tracker's constraint and the state in line with the config and the known plane.
void ScanEngine::applyTurntableLocked() {
  planePts_.clear();
  planeFrames_ = 0;
  if (!turntableWantedLocked()) {
    havePlane_ = skipPlane_ = false;
    initRunning_ = false;
    constraintA_.reset();
    if (fusion_) fusion_->clearTurntable();
    setTurntableStatus(TurntableState::Off, "");
    return;
  }
  if (havePlane_) {
    constraintA_ = std::make_shared<const fox::fusion::TurntableConstraint>(
        fox::fusion::TurntableConstraint::fromPlane(planeA_, cfg_.turntable));
    if (fusion_) fusion_->setTurntableConstraint(constraintA_->transformed(E_));
    setTurntableStatus(TurntableState::Active, "");
    return;
  }
  constraintA_.reset();
  if (fusion_) fusion_->clearTurntable();
  setTurntableStatus(initRunning_ ? TurntableState::Initialising : skipPlane_ ? TurntableState::Skipped : TurntableState::Searching, "");
}

void ScanEngine::setTurntableConfig(bool tableMode, const fox::fusion::TurntableParams& p) {
  std::lock_guard<std::mutex> lk(fuMu_);
  const bool was = turntableWantedLocked();
  cfg_.tableMode = tableMode;
  cfg_.turntable = p;
  if (was != turntableWantedLocked()) {
    havePlane_ = skipPlane_ = false;
    initRunning_ = false;
  }
  if (!ready_) return;
  if (!fusion_ || fusion_->frames().empty()) freshTrackerLocked();
  else if (!turntableWantedLocked()) applyTurntableLocked();  // keep the open scan, only drop the constraint
}

void ScanEngine::continueWithoutTurntable() {
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    if (!turntableWantedLocked() || havePlane_) return;
    skipPlane_ = true;
    applyTurntableLocked();
  }
  notify();
}

// Collects the camera-A points of the first frames (the camera does not move relative to the table) and fits the base
// plane. The frames used for the detection are held back; the frame that completes a successful detection is processed.
bool ScanEngine::detectPlaneLocked(const FrameCloud& cloud) {
  planePts_.insert(planePts_.end(), cloud.points.begin(), cloud.points.end());
  ++planeFrames_;
  {
    std::lock_guard<std::mutex> sl(stMu_);
    st_.turntableHeld = planeFrames_;
  }
  if (planeFrames_ < std::max(1, cfg_.turntablePlaneFrames)) return false;
  fox::fusion::BasePlaneParams bp;
  bp.inlierTolMm = cfg_.turntable.baseTolMm;
  const fox::fusion::BasePlaneResult r = fox::fusion::fitBasePlane(planePts_, bp);
  planePts_.clear();
  planeFrames_ = 0;
  if (!r.ok()) {
    const std::string reason = fox::fusion::basePlaneStatusName(r.status);
    jm::log::warn("app", "base plane not found: " + reason);
    setTurntableStatus(TurntableState::Failed, reason);
    return false;
  }
  jm::log::info("app", "base plane found: " + std::to_string(r.inliers) + "/" + std::to_string(r.total) + " inliers, rms " +
                           std::to_string(r.rmsMm) + " mm");
  planeA_ = r.plane;
  havePlane_ = true;
  applyTurntableLocked();
  return true;
}

// A project may have been loaded before the first Connect (no cameras yet): the loaded scans survive init().
void ScanEngine::resetKeepingScansLocked() {
  if (scans_.empty()) {
    resetLocked();
    return;
  }
  const uint64_t rev = revision_.load();  // initialising the cameras does not change the data
  freshTrackerLocked();
  openScanId_ = -1;
  clearClosedCache();
  {
    std::lock_guard<std::mutex> lk(stMu_);
    st_.tracking = Tracking::None;
  }
  updateCountsLocked();
  publishModelLocked();
  revision_ = rev;
}

void ScanEngine::resetLocked() {
  clearHistoryLocked();
  // The learned table plane survives a reset: the camera and the table do not move ("Re-initialise" forgets it).
  freshTrackerLocked();
  scans_.clear();
  clearClosedCache();
  openScanId_ = -1;
  nextScanId_ = 1;
  {
    std::lock_guard<std::mutex> lk(stMu_);
    st_.tracking = Tracking::None;
  }
  updateCountsLocked();
  model_.set(std::make_shared<ModelSnapshot>());
}

void ScanEngine::setMinFirstFramePoints(int n) {
  std::lock_guard<std::mutex> lk(fuMu_);
  cfg_.minFirstFramePoints = std::max(1, n);
  if (ready_ && fusion_ && fusion_->frames().empty()) freshTrackerLocked();
  std::lock_guard<std::mutex> sl(stMu_);
  st_.minFirstFramePoints = cfg_.minFirstFramePoints;
}

void ScanEngine::setScanOptions(bool geometry, int sensitivity) {
  std::lock_guard<std::mutex> lk(fuMu_);
  const bool changed = cfg_.slamGeometry != geometry;
  cfg_.slamGeometry = geometry;
  cfg_.decoder.smooth = std::clamp(sensitivity, 1, 10);
  if (decoder_) decoder_->setSmooth(cfg_.decoder.smooth);
  if (changed && ready_ && fusion_ && fusion_->frames().empty()) freshTrackerLocked();
}

void ScanEngine::setBrightness(int level) {
  std::lock_guard<std::mutex> lk(srcMu_);
  if (source_) source_->setBrightness(level);
}

void ScanEngine::syncInitBoost() {
  const bool want = initRunning_.load() && initBoostGain_.load() > 0;
  if (want == initBoostApplied_.load()) return;
  std::lock_guard<std::mutex> lk(srcMu_);
  if (!source_) return;
  source_->setInitBoost(want, initBoostExp_.load(), initBoostGain_.load());
  initBoostApplied_ = want;
  jm::log::info("app", want ? "table init: camera A gain " + std::to_string(initBoostGain_.load()) + ", exposure 2^" +
                                  std::to_string(initBoostExp_.load()) + " s"
                            : std::string("table init over: camera A back to the brightness profile"));
}

void ScanEngine::reset() {
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    resetLocked();
  }
  notify();
}

void ScanEngine::setUpdateCallback(std::function<void()> fn) {
  std::lock_guard<std::mutex> lk(cbMu_);
  onUpdate_ = std::move(fn);
}

void ScanEngine::notify() {
  std::function<void()> fn;
  {
    std::lock_guard<std::mutex> lk(cbMu_);
    fn = onUpdate_;
  }
  if (fn) fn();
}

void ScanEngine::logRecorderSummary(const RecorderStats& s) {
  const std::string m = "raw recording " + s.dir + ": " + std::to_string(s.written) + " pairs written, " +
                        std::to_string(s.dropped) + " dropped, " + std::to_string(s.errors) + " errors";
  if (s.dropped || s.errors) jm::log::warn("record", m);
  else jm::log::info("record", m);
}

void ScanEngine::startRecordingLocked() {
  if (!recWanted_ || rec_) return;
  auto r = std::make_shared<RawRecorder>();
  std::string err;
  const std::string root = effectiveRecordDir(recRoot_);
  if (!r->start(root, &err, [](const std::string& e) { jm::log::error("record", "write failed: " + e); },
                colorScanning_.load())) {
    jm::log::error("record", "cannot start the raw recording: " + err);
    return;
  }
  rec_ = std::move(r);
  jm::log::info("record", "raw recording to " + rec_->stats().dir);
}

void ScanEngine::stopRecordingLocked() {
  if (!rec_) return;
  rec_->finish();
  recRetired_.push_back(std::move(rec_));
  rec_.reset();
}

void ScanEngine::reapRecordersLocked() const {
  for (auto it = recRetired_.begin(); it != recRetired_.end();) {
    if ((*it)->finished()) {
      const RecorderStats s = (*it)->stats();
      it = recRetired_.erase(it);  // the destructor joins the (already exited) writer
      logRecorderSummary(s);
    } else {
      ++it;
    }
  }
}

void ScanEngine::setRawRecording(bool on, const std::string& root) {
  std::lock_guard<std::mutex> lk(recMu_);
  recWanted_ = on;
  recRoot_ = root;
  if (!on || phase_ != EnginePhase::Scanning) stopRecordingLocked();
  else if (rec_ && effectiveRecordDir(root) != fs::path(rec_->stats().dir).parent_path().string()) {
    stopRecordingLocked();
    startRecordingLocked();
  } else {
    startRecordingLocked();
  }
  reapRecordersLocked();
}

void ScanEngine::setPhase(EnginePhase p) {
  if (p == EnginePhase::Scanning && optimising_) return;  // the tracker is being optimised: no new frames
  const EnginePhase prev = phase_.exchange(p);
  if (prev != p && (p == EnginePhase::Scanning || prev == EnginePhase::Scanning)) {
    std::lock_guard<std::mutex> lk(recMu_);
    if (p == EnginePhase::Scanning) startRecordingLocked();
    else stopRecordingLocked();
    reapRecordersLocked();
  }
  std::lock_guard<std::mutex> lk(stMu_);
  st_.phase = p;
  if (p != EnginePhase::Scanning) st_.waitingFirstFrame = false;
}

fox::capture::Result ScanEngine::start(std::unique_ptr<FrameSource> source) {
  if (!ready_) return fox::capture::Result::fail("engine not initialised");
  stop();
  auto queue = std::make_unique<fox::live::DropQueue<SourcePair>>(cfg_.queueCapacity);
  auto* q = queue.get();
  FrameSource* src = source.get();
  colorScanning_ = source->colorScanning();
  {
    std::lock_guard<std::mutex> lk(srcMu_);
    queue_ = std::move(queue);
    source_ = std::move(source);
    initBoostApplied_ = false;  // a new source starts with the brightness profile
  }
  running_ = true;
  worker_ = std::thread([this, q] { run(q); });
  const fox::capture::Result r = src->start(
      [this, q](SourcePair&& p) {
        {
          std::lock_guard<std::mutex> lk(stMu_);
          ++st_.received;
          const double t = nowSec();
          if (lastArrival_ > 0 && t > lastArrival_) {
            const double inst = 1.0 / (t - lastArrival_);
            st_.fps = st_.fps <= 0 ? inst : 0.8 * st_.fps + 0.2 * inst;
          }
          lastArrival_ = t;
        }
        if (phase_ == EnginePhase::Scanning) {
          std::lock_guard<std::mutex> rl(recMu_);
          if (rec_) rec_->push(p);  // never blocks; a full writer queue drops and counts
        }
        q->push(std::move(p));
      },
      [this](bool up, const std::string& msg) {
        {
          std::lock_guard<std::mutex> lk(stMu_);
          st_.sourceUp = up;
          st_.sourceMessage = msg;
          if (!up) st_.fps = 0;
        }
        if (!up) lastArrival_ = 0;
        notify();
      });
  if (!r.ok) {
    stop();
    return r;
  }
  return r;
}

void ScanEngine::stop() {
  // The source and the queue leave the engine first, so status() (GUI thread) never sees them while they are torn down;
  // the slow parts (camera close, worker join) then run without any lock.
  std::unique_ptr<FrameSource> src;
  std::unique_ptr<fox::live::DropQueue<SourcePair>> q;
  {
    std::lock_guard<std::mutex> lk(srcMu_);
    src = std::move(source_);
    q = std::move(queue_);
  }
  if (src) src->stop();
  {
    // The raw-pair writer drains what it accepted in the background; the summary is logged when it has finished
    // (reapRecordersLocked / the destructor).
    std::lock_guard<std::mutex> lk(recMu_);
    stopRecordingLocked();
  }
  if (q) q->close();
  if (worker_.joinable()) worker_.join();
  running_ = false;
  {
    std::lock_guard<std::mutex> lk(stMu_);
    st_.sourceUp = false;
    st_.fps = 0;
    st_.queueDrops += q ? q->drops() : 0;
    if (src) st_.source = src->stats();
  }
  lastArrival_ = 0;
}

void ScanEngine::finishRecorders() {
  std::lock_guard<std::mutex> lk(recMu_);
  stopRecordingLocked();
  for (auto& r : recRetired_) {
    r->wait();
    logRecorderSummary(r->stats());
  }
  recRetired_.clear();
}

EngineStatus ScanEngine::status() const {
  EngineStatus s;
  {
    std::lock_guard<std::mutex> lk(stMu_);
    s = st_;
  }
  {
    std::lock_guard<std::mutex> lk(recMu_);
    if (rec_) {
      const RecorderStats r = rec_->stats();
      s.recording = true;
      s.recordWritten = r.written;
      s.recordDropped = r.dropped;
      s.recordErrors = r.errors;
      s.recordDir = r.dir;
    }
    reapRecordersLocked();
  }
  std::lock_guard<std::mutex> lk(srcMu_);
  if (queue_) s.queueDrops += queue_->drops();
  if (source_) s.source = source_->stats();
  return s;
}

void ScanEngine::run(fox::live::DropQueue<SourcePair>* q) {
  while (auto p = q->pop()) {
    try {
      processPair(*p);
    } catch (const std::exception& e) {
      jm::log::error("pipeline", std::string("frame processing failed: ") + e.what());
      std::lock_guard<std::mutex> lk(stMu_);
      ++st_.errors;
    } catch (...) {
      jm::log::error("pipeline", "frame processing failed (unknown exception)");
      std::lock_guard<std::mutex> lk(stMu_);
      ++st_.errors;
    }
  }
}

void ScanEngine::processPair(SourcePair& p) {
  const auto t0 = Clock::now();
  // A fresh result per frame: the fusion frame keeps references to the depth/colour images.
  auto res = std::make_unique<fox::OneShotResult>();
  const int dst = decoder_->process(p.a, p.b, *res);
  const double decodeMs = msSince(t0);

  auto pv = std::make_shared<PreviewFrame>();
  pv->gray = toPreview(p.a, true, kPreviewWidthA);
  pv->color = toPreview(p.b, false, kPreviewWidthB);
  pv->pairId = p.id;
  pv->decodeStatus = dst;
  if (dst == 0) {
    const auto& m = res->mesh;
    pv->points.reserve(m.vertices.size());
    pv->colors.reserve(m.vertices.size());
    std::vector<float> zs;
    zs.reserve(m.vertices.size());
    const cv::Mat& col = res->colorLo;
    for (size_t i = 0; i < m.vertices.size(); ++i) {
      pv->points.emplace_back(m.vertices[i].x, m.vertices[i].y, m.vertices[i].z);
      zs.push_back(m.vertices[i].z);
      cv::Vec3b c(200, 200, 200);
      if (colorScanning_ && !col.empty() && i < m.texcoords.size()) {
        const int x = std::clamp(int(m.texcoords[i].x * col.cols), 0, col.cols - 1);
        const int y = std::clamp(int((1.f - m.texcoords[i].y) * col.rows), 0, col.rows - 1);
        c = col.at<cv::Vec3b>(y, x);
      }
      pv->colors.push_back(c);
    }
    if (!zs.empty()) {
      std::nth_element(zs.begin(), zs.begin() + zs.size() / 2, zs.end());
      pv->medianZ = zs[zs.size() / 2];
    }
  }

  SlamState slam = SlamState::OutOfSight;
  double meanZ = 0;
  Tracking tracking = Tracking::NoData;
  if (dst == 0) {
    const auto& dpp = decoder_->params();
    meanZ = meanDepth(pv->points);
    slam = depthState(meanZ, dpp.zMin, dpp.zMax);
    tracking = Tracking::Ok;
    const auto& dp = decoder_->params();
    if (pv->medianZ < dp.zMin + cfg_.nearFarMarginMm) tracking = Tracking::Near;
    else if (pv->medianZ > dp.zMax - cfg_.nearFarMarginMm) tracking = Tracking::Far;
  }

  double trackMs = -1;
  if (dst == 0 && phase_ == EnginePhase::Scanning) {
    fox::fusion::FrameInput in;
    in.depthLo = res->depthLo;
    in.colorLo = res->colorLo;
    in.depthHi = res->depthHi;
    in.colorHi = res->colorHi;
    in.id = p.id;
    FrameCloud cloud;
    const auto& m = res->mesh;
    cloud.points.resize(m.vertices.size());
    cloud.normals.resize(m.vertices.size());
    cloud.colors = pv->colors;
    for (size_t i = 0; i < m.vertices.size(); ++i) {
      cloud.points[i] = Eigen::Vector3f(m.vertices[i].x, m.vertices[i].y, m.vertices[i].z);
      cloud.normals[i] = Eigen::Vector3f(m.normals[i].x, m.normals[i].y, m.normals[i].z);
    }
    const FeedOutcome fo = feedInternal(std::move(in), std::move(cloud));
    if (fo.processed && fo.track.status == fox::fusion::FrameStatus::Lost) {
      tracking = Tracking::Lost;
      slam = SlamState::OutOfSight;  // ASSUMPTION: tracker failure = factory state 1
    }
    trackMs = fo.trackMs;
  }
  syncInitBoost();
  if (initRunning_.load() && phase_ != EnginePhase::Scanning) feedInitFrame(dst == 0 ? &pv->points : nullptr);

  {
    std::lock_guard<std::mutex> lk(stMu_);
    st_.tracking = tracking;
    st_.meanDepthMm = meanZ;
    // ASSUMPTION: a decoder failure is factory state 2 only when the open scan already has data, else state 1.
    st_.slam = dst != 0 && st_.fusedFrames > 0 && phase_ == EnginePhase::Scanning ? SlamState::LostTracking : slam;
    if (dst == 0) ++st_.decoded;
    else ++st_.decodeFailed;
    st_.decodeMs = decodeMs;
    if (trackMs >= 0) st_.trackMs = trackMs;
  }
  preview_.set(std::move(pv));
  notify();
}

namespace {
void appendTransformed(fox::fusion::Cloud& dst, const fox::fusion::Cloud& src, const Mat4& T) {
  const Eigen::Matrix3f R = T.topLeftCorner<3, 3>().cast<float>();
  const Eigen::Vector3f t = T.topRightCorner<3, 1>().cast<float>();
  dst.points.reserve(dst.points.size() + src.points.size());
  dst.normals.reserve(dst.normals.size() + src.normals.size());
  dst.colors.reserve(dst.colors.size() + src.colors.size());
  for (size_t i = 0; i < src.points.size(); ++i) {
    dst.points.push_back(R * src.points[i] + t);
    dst.normals.push_back(R * src.normals[i]);
    dst.colors.push_back(src.colors[i]);
  }
}
}  // namespace

fox::fusion::Cloud ScanEngine::buildScanCloud(const ScanData& s, bool keyOnly) {
  fox::fusion::Cloud c;
  for (size_t i = 0; i < s.frames.size(); ++i) {
    if (!frameVisible(static_cast<int>(i), keyOnly)) continue;
    const ScanFrame& f = s.frames[i];
    fox::fusion::Cloud one;
    one.points = f.points;
    one.normals = f.normals;
    one.colors = f.colors;
    appendTransformed(c, one, f.pose);
  }
  return c;
}

namespace {
// Display thinning of a finished scan: voxel size <= 0 keeps every point.
fox::fusion::Cloud thinned(fox::fusion::Cloud c, double voxelMm) {
  return voxelMm > 0 ? fox::fusion::voxelFilter(c, voxelMm, true) : c;
}
}  // namespace

const fox::fusion::Cloud& ScanEngine::closedCloudLocked(const ScanData& s) {
  auto it = closedCloud_.find(s.id);
  if (it == closedCloud_.end())
    it = closedCloud_.emplace(s.id, thinned(buildScanCloud(s, false), cfg_.finishedVoxelMm)).first;
  return it->second;
}

const fox::fusion::Cloud& ScanEngine::closedKeyCloudLocked(const ScanData& s) {
  auto it = closedKeyCloud_.find(s.id);
  if (it == closedKeyCloud_.end())
    it = closedKeyCloud_.emplace(s.id, thinned(buildScanCloud(s, true), cfg_.finishedVoxelMm)).first;
  return it->second;
}

void ScanEngine::eraseClosedCache(int scanId) {
  closedCloud_.erase(scanId);
  closedKeyCloud_.erase(scanId);
}

void ScanEngine::clearClosedCache() {
  closedCloud_.clear();
  closedKeyCloud_.clear();
}

// The model rebuild of a view switch (voxel filtering of the key frames) takes tens to hundreds of milliseconds, so it runs
// on a helper thread: the GUI only flips the wanted state, which is cheap and never waits for the engine lock.
void ScanEngine::setKeyFrameView(bool on) {
  if (keyViewWanted_.exchange(on) == on) return;
  std::lock_guard<std::mutex> lk(keyViewMu_);
  if (!keyViewThread_.joinable()) keyViewThread_ = std::thread([this] { keyViewLoop(); });
  keyViewPending_ = true;
  keyViewCv_.notify_one();
}

bool ScanEngine::keyFrameView() const { return keyViewWanted_.load(); }

void ScanEngine::keyViewLoop() {
  std::unique_lock<std::mutex> lk(keyViewMu_);
  while (true) {
    keyViewCv_.wait(lk, [this] { return keyViewPending_ || keyViewStop_; });
    if (keyViewStop_) return;
    keyViewPending_ = false;
    lk.unlock();
    try {
      {
        std::lock_guard<std::mutex> fl(fuMu_);
        const bool on = keyViewWanted_.load();
        if (keyView_ != on) {
          keyView_ = on;
          publishModelLocked();
        }
      }
      notify();
    } catch (const std::exception& e) {
      jm::log::error("app", std::string("key frame view rebuild failed: ") + e.what());
    }
    lk.lock();
  }
}

void ScanEngine::finishKeyViewThread() {
  {
    std::lock_guard<std::mutex> lk(keyViewMu_);
    keyViewStop_ = true;
    keyViewCv_.notify_one();
  }
  if (keyViewThread_.joinable()) keyViewThread_.join();
}

// Moves the oldest recent frames into the history cloud. The ring holds up to liveFrames + liveEvery frames; when that is
// exceeded the oldest liveEvery frames (or more, for the point cap) are merged at once, so the history batch is rebuilt
// (and re-uploaded by the GUI) only once per liveEvery frames and a frame is never missing from the view in between.
void ScanEngine::retireRecentLocked(bool all) {
  const size_t keep = static_cast<size_t>(std::max(1, cfg_.liveFrames));
  const size_t slack = static_cast<size_t>(std::max(1, cfg_.liveEvery));
  if (!all && ring_.size() < keep + slack && ring_.points() <= cfg_.liveMaxPoints) return;
  for (const LiveFramePtr& f : ring_.retire(keep, cfg_.liveMaxPoints)) {
    liveCloud_.points.insert(liveCloud_.points.end(), f->points.begin(), f->points.end());
    liveCloud_.normals.insert(liveCloud_.normals.end(), f->normals.begin(), f->normals.end());
    liveCloud_.colors.insert(liveCloud_.colors.end(), f->colors.begin(), f->colors.end());
    ++retiredSince_;
  }
}

void ScanEngine::publishModelLocked(bool rebuildBase) {
  int frames = 0;
  for (const ScanData& s : scans_)
    frames += s.id == openScanId_ ? static_cast<int>(fusion_->frames().size()) : static_cast<int>(s.frames.size());
  if (rebuildBase || !base_) {
    retiredSince_ = 0;
    if (liveCloud_.size() > 0 && !liveFiltered_) liveCloud_ = fox::fusion::voxelFilter(liveCloud_, cfg_.liveVoxelMm, true);
    liveFiltered_ = false;
    fox::fusion::Cloud all;
    std::vector<ModelBase::ScanRange> ranges;
    for (const ScanData& s : scans_) {
      if (!s.visible) continue;
      const size_t rangeBegin = all.points.size();
      if (s.id != openScanId_) {
        appendTransformed(all, keyView_ ? closedKeyCloudLocked(s) : closedCloudLocked(s), s.transform);
      } else if (keyView_) {  // key frames of the open scan: from the stored clouds, not from the history
        appendTransformed(all, thinned(worldCloudLocked(true), cfg_.finishedVoxelMm), s.transform);
      } else {
        appendTransformed(all, liveCloud_, s.transform);
      }
      if (all.points.size() > rangeBegin) ranges.push_back({s.id, rangeBegin, all.points.size()});
    }
    auto b = std::make_shared<ModelBase>();
    b->ranges = std::move(ranges);
    b->points = std::move(all.points);
    b->colors = std::move(all.colors);
    b->version = ++baseVersion_;
    base_ = std::move(b);
  }
  auto snap = std::make_shared<ModelSnapshot>();
  snap->base = base_;
  snap->frames = frames;
  snap->openScanId = openScanId_;
  snap->keyFramesOnly = keyView_;
  if (!keyView_ && openScanId_ >= 0) {
    for (const ScanData& s : scans_)
      if (s.id == openScanId_ && s.visible) {
        snap->recentTransform = s.transform;
        snap->recent.assign(ring_.frames().begin(), ring_.frames().end());
      }
  }
  model_.set(std::move(snap));
}

fox::fusion::Cloud ScanEngine::worldCloudWithPoses(const std::vector<Mat4>& poses) const {
  fox::fusion::Cloud c;
  for (size_t i = 0; i < poses.size() && i < stored_.size(); ++i) {
    if (!frameVisible(static_cast<int>(i), false)) continue;
    const Mat4 PA = poseA(poses[i]);
    const Eigen::Matrix3f R = PA.topLeftCorner<3, 3>().cast<float>();
    const Eigen::Vector3f t = PA.topRightCorner<3, 1>().cast<float>();
    const FrameCloud& sf = stored_[i];
    for (size_t k = 0; k < sf.points.size(); ++k) {
      c.points.push_back(R * sf.points[k] + t);
      c.normals.push_back(R * sf.normals[k]);
      c.colors.push_back(sf.colors[k]);
    }
  }
  return c;
}

fox::fusion::Cloud ScanEngine::worldCloudLocked(bool keyOnly) const {
  fox::fusion::Cloud c;
  if (!fusion_) return c;
  const auto& frames = fusion_->frames();
  for (size_t i = 0; i < frames.size() && i < stored_.size(); ++i) {
    if (!frameVisible(static_cast<int>(i), keyOnly)) continue;
    const Mat4 PA = poseA(frames[i]->pose);
    const Eigen::Matrix3f R = PA.topLeftCorner<3, 3>().cast<float>();
    const Eigen::Vector3f t = PA.topRightCorner<3, 1>().cast<float>();
    const FrameCloud& sf = stored_[i];
    for (size_t k = 0; k < sf.points.size(); ++k) {
      c.points.push_back(R * sf.points[k] + t);
      c.normals.push_back(R * sf.normals[k]);
      c.colors.push_back(sf.colors[k]);
    }
  }
  return c;
}

int ScanEngine::trackedFrames() const {
  std::lock_guard<std::mutex> lk(fuMu_);
  return fusion_ ? static_cast<int>(fusion_->frames().size()) : 0;
}

// ---------------------------------------------------------------- tracking of one decoded frame

ScanEngine::FeedOutcome ScanEngine::feedInternal(fox::fusion::FrameInput in, FrameCloud&& cloud) {
  FeedOutcome o;
  const auto t1 = Clock::now();
  fox::fusion::FramePtr f;
  {
    std::lock_guard<std::mutex> lk(fuMu_);  // fusion_ is replaced by reset()/newScan(); preprocess itself is const
    if (!fusion_) return o;
    // Base plane first: until it is known (or skipped) the first frames are only used to find it.
    if (phase_ == EnginePhase::Scanning && turntableWantedLocked() && !havePlane_ && !skipPlane_ && !detectPlaneLocked(cloud))
      return o;
    f = fusion_->preprocess(std::move(in));
  }
  o.validPoints = f ? f->validPoints : 0;
  bool notifyListing = false;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    if (!f || phase_ != EnginePhase::Scanning) return o;
    o.track = fusion_->track(f);
    o.processed = true;
    o.trackMs = msSince(t1);
    if (o.track.restarted) {  // the nearly empty model was discarded: drop what was shown / stored for it
      stored_.clear();
      liveCloud_ = {};
      ring_.clear();
      retiredSince_ = 0;
      if (openScanId_ >= 0) {
        if (ScanData* s = findScanLocked(openScanId_)) scans_.erase(scans_.begin() + (s - scans_.data()));
        openScanId_ = -1;
      }
      publishModelLocked(true);
      std::lock_guard<std::mutex> sl(stMu_);
      ++st_.restarts;
    }
    if (o.track.status != fox::fusion::FrameStatus::Lost) {
      if (openScanId_ < 0) {
        ScanData sd;
        sd.id = nextScanId_++;
        scans_.push_back(std::move(sd));
        openScanId_ = scans_.back().id;
      }
      const size_t idx = static_cast<size_t>(o.track.index);
      if (stored_.size() <= idx) stored_.resize(idx + 1);
      const Mat4 PA = poseA(o.track.pose);
      const Eigen::Matrix3f R = PA.topLeftCorner<3, 3>().cast<float>();
      const Eigen::Vector3f t = PA.topRightCorner<3, 1>().cast<float>();
      if (constraintA_) {  // factory stage 2: the kept per-frame cloud is filtered by the same judge
        const std::vector<uint8_t> keep = fox::fusion::keepMask(*constraintA_, cloud.points);
        fox::fusion::compactByMask(cloud.points, keep);
        fox::fusion::compactByMask(cloud.normals, keep);
        fox::fusion::compactByMask(cloud.colors, keep);
      }
      stored_[idx] = std::move(cloud);
      const FrameCloud& sf = stored_[idx];
      auto lf = std::make_shared<LiveFrame>();
      lf->index = o.track.index;
      lf->pose = PA;
      lf->points.reserve(sf.points.size());
      lf->normals.reserve(sf.points.size());
      for (size_t i = 0; i < sf.points.size(); ++i) {
        lf->points.push_back(R * sf.points[i] + t);
        lf->normals.push_back(R * sf.normals[i]);
      }
      lf->colors = sf.colors;
      ring_.push(std::move(lf));
      retireRecentLocked(false);
      // The merged batch is rebuilt only when frames were retired; otherwise only the recent list is refreshed.
      publishModelLocked(retiredSince_ > 0 || fusion_->frames().size() == 1);
    }
    {
      std::lock_guard<std::mutex> sl(stMu_);
      const bool lost = o.track.status == fox::fusion::FrameStatus::Lost;
      if (lost) ++st_.lostFrames;
      if (o.track.relocalised) ++st_.relocalisations;
      st_.lastValidPoints = o.validPoints;
      st_.waitingFirstFrame = lost && fusion_->frames().empty() && o.validPoints < cfg_.minFirstFramePoints;
      st_.minFirstFramePoints = cfg_.minFirstFramePoints;
    }
    updateCountsLocked();
    notifyListing = true;
  }
  (void)notifyListing;
  return o;
}

bool ScanEngine::feedFrame(fox::fusion::FrameInput in, FrameCloud&& cloud, fox::fusion::TrackResult* result) {
  const FeedOutcome o = feedInternal(std::move(in), std::move(cloud));
  if (o.processed) {
    {
      std::lock_guard<std::mutex> lk(stMu_);
      st_.tracking = o.track.status == fox::fusion::FrameStatus::Lost ? Tracking::Lost : Tracking::Ok;
      st_.slam = o.track.status == fox::fusion::FrameStatus::Lost ? SlamState::OutOfSight : SlamState::Excellent;
    }
    if (result) *result = o.track;
    notify();
  }
  return o.processed;
}

// ---------------------------------------------------------------- scan list

int ScanEngine::openFrameCountLocked() const {
  return openScanId_ >= 0 && fusion_ ? static_cast<int>(fusion_->frames().size()) : 0;
}

ScanData* ScanEngine::findScanLocked(int id) {
  for (ScanData& s : scans_)
    if (s.id == id) return &s;
  return nullptr;
}

const ScanData* ScanEngine::findScanLocked(int id) const {
  for (const ScanData& s : scans_)
    if (s.id == id) return &s;
  return nullptr;
}

ScanFrame ScanEngine::openFrameLocked(size_t i) const {
  ScanFrame f;
  const auto& fr = fusion_->frames();
  f.pairId = fr[i]->in.id;
  f.pose = poseA(fr[i]->pose);
  for (const auto& k : fusion_->keyframes())
    if (k->index == static_cast<int>(i)) f.keyframe = true;
  if (i < stored_.size()) {
    f.points = stored_[i].points;
    f.normals = stored_[i].normals;
    f.colors = stored_[i].colors;
  }
  return f;
}

void ScanEngine::publishListingLocked() {
  auto l = std::make_shared<ScanListing>();
  for (const ScanData& s : scans_) {
    ScanInfo si;
    si.id = s.id;
    si.name = s.name;
    si.visible = s.visible;
    si.transform = s.transform;
    si.open = s.id == openScanId_;
    if (si.open && fusion_) {
      const auto& fr = fusion_->frames();
      std::vector<char> kf(fr.size(), 0);
      for (const auto& k : fusion_->keyframes())
        if (k->index >= 0 && k->index < static_cast<int>(kf.size())) kf[k->index] = 1;
      for (size_t i = 0; i < fr.size(); ++i)
        si.frameList.push_back({int(i), fr[i]->in.id, kf[i] != 0, i < stored_.size() ? int(stored_[i].points.size()) : 0});
    } else {
      for (size_t i = 0; i < s.frames.size(); ++i)
        si.frameList.push_back({int(i), s.frames[i].pairId, s.frames[i].keyframe, int(s.frames[i].points.size())});
    }
    si.frames = static_cast<int>(si.frameList.size());
    for (const FrameInfo& fi : si.frameList) si.keyframes += fi.keyframe ? 1 : 0;
    l->scans.push_back(std::move(si));
  }
  listing_.set(std::move(l));
}

void ScanEngine::updateCountsLocked() {
  ++revision_;
  const int open = openFrameCountLocked();
  int total = open;
  for (const ScanData& s : scans_)
    if (s.id != openScanId_) total += static_cast<int>(s.frames.size());
  {
    std::lock_guard<std::mutex> sl(stMu_);
    st_.fusedFrames = open;
    st_.keyframes = open > 0 ? static_cast<int>(fusion_->keyframes().size()) : 0;
    st_.totalFrames = total;
    st_.scanCount = static_cast<int>(scans_.size());
    st_.minFirstFramePoints = cfg_.minFirstFramePoints;
  }
  publishListingLocked();
}

void ScanEngine::closeOpenScanLocked() {
  if (openScanId_ >= 0 && fusion_) {
    ScanData* s = findScanLocked(openScanId_);
    const size_t n = fusion_->frames().size();
    if (s && n > 0) {
      s->frames.reserve(n);
      for (size_t i = 0; i < n; ++i) {
        ScanFrame f = openFrameLocked(i);
        s->frames.push_back(std::move(f));
      }
    } else if (s) {
      scans_.erase(scans_.begin() + (s - scans_.data()));
    }
    eraseClosedCache(openScanId_);
  }
  openScanId_ = -1;
  freshTrackerLocked();
}

ScanEngine::EditResult ScanEngine::refuseWhenScanning() const {
  if (phase_ == EnginePhase::Scanning) return {false, "app.error.notNow", -1};
  if (optimising_) return {false, "app.error.dataBusy", -1};
  return {};
}

ScanEngine::EditResult ScanEngine::newScan() {
  EditResult r = refuseWhenScanning();
  if (!r.ok) return r;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    if (!ready_) return {false, "app.error.notNow", -1};
    closeOpenScanLocked();
    updateCountsLocked();
    publishModelLocked();
  }
  notify();
  return r;
}

ScanEngine::EditResult ScanEngine::moveFrames(int scanId, std::vector<int> indices, bool copy) {
  EditResult r = refuseWhenScanning();
  if (!r.ok) return r;
  std::sort(indices.begin(), indices.end());
  indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    ScanData* src = findScanLocked(scanId);
    if (!src) return {false, "app.error.noScan", -1};
    if (indices.empty()) return {false, "app.error.noSelection", -1};
    const bool open = scanId == openScanId_;
    const int n = open ? openFrameCountLocked() : static_cast<int>(src->frames.size());
    if (indices.front() < 0 || indices.back() >= n) return {false, "app.error.noSelection", -1};
    ScanData out;
    out.id = nextScanId_;
    std::vector<ScanFrame> picked;
    if (open && copy) {
      out.transform = src->transform;
      for (int i : indices) picked.push_back(openFrameLocked(static_cast<size_t>(i)));
    } else {
      if (open) closeOpenScanLocked();  // the tracker cannot lose frames: the scan becomes plain data
      src = findScanLocked(scanId);
      out.transform = src->transform;
      for (int i : indices) {
        if (copy) picked.push_back(src->frames[i]);
        else picked.push_back(std::move(src->frames[i]));
      }
      if (!copy) {
        for (auto it = indices.rbegin(); it != indices.rend(); ++it) src->frames.erase(src->frames.begin() + *it);
        eraseClosedCache(scanId);
        if (src->frames.empty()) scans_.erase(scans_.begin() + (src - scans_.data()));
      }
    }
    clearHistoryLocked();  // frame indices changed
    ++nextScanId_;
    out.frames = std::move(picked);
    r.scanId = out.id;
    scans_.push_back(std::move(out));
    updateCountsLocked();
    publishModelLocked();
  }
  notify();
  return r;
}

ScanEngine::EditResult ScanEngine::deleteScan(int scanId) {
  EditResult r = refuseWhenScanning();
  if (!r.ok) return r;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    ScanData* s = findScanLocked(scanId);
    if (!s) return {false, "app.error.noScan", -1};
    if (scanId == openScanId_) {
      closeOpenScanLocked();  // the frames become plain data so that the deletion can be undone
      s = findScanLocked(scanId);
    }
    if (s) {
      edit::EditEntry e;
      e.labelKey = "studio.edit.deleteScan";
      e.isScanDelete = true;
      e.scanId = scanId;
      e.scan.position = static_cast<size_t>(s - scans_.data());
      e.scan.data = std::move(*s);
      scans_.erase(scans_.begin() + static_cast<long>(e.scan.position));
      history_.push(std::move(e));
    }
    eraseClosedCache(scanId);
    ++editEpoch_;
    publishEditInfoLocked();
    updateCountsLocked();
    publishModelLocked();
  }
  notify();
  return r;
}

ScanEngine::EditResult ScanEngine::setScanVisible(int scanId, bool visible) {
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    ScanData* s = findScanLocked(scanId);
    if (!s) return {false, "app.error.noScan", -1};
    s->visible = visible;
    updateCountsLocked();
    publishModelLocked();
  }
  notify();
  return {};
}

ScanEngine::EditResult ScanEngine::setScanTransform(int scanId, const Eigen::Matrix4d& t) {
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    ScanData* s = findScanLocked(scanId);
    if (!s) return {false, "app.error.noScan", -1};
    s->transform = t;
    updateCountsLocked();
    publishModelLocked();
  }
  notify();
  return {};
}

ScanEngine::EditResult ScanEngine::setScanTransforms(const std::vector<std::pair<int, Eigen::Matrix4d>>& t, bool recordUndo,
                                                     const char* labelKey) {
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    for (const auto& e : t)
      if (!findScanLocked(e.first)) return {false, "app.error.noScan", -1};
    edit::EditEntry entry;
    for (const auto& e : t) {
      ScanData* s = findScanLocked(e.first);
      if (recordUndo) {
        entry.transformsBefore.emplace_back(e.first, s->transform);
        entry.transformsAfter.emplace_back(e.first, e.second);
      }
      s->transform = e.second;
    }
    if (recordUndo && !t.empty()) {
      entry.labelKey = labelKey ? labelKey : "studio.edit.align";
      entry.isTransform = true;
      history_.push(std::move(entry));
      ++editEpoch_;  // a selection highlight is in world coordinates
      publishEditInfoLocked();
    }
    updateCountsLocked();
    publishModelLocked();
  }
  notify();
  return {};
}

bool ScanEngine::canUndoAlign() const {
  std::lock_guard<std::mutex> lk(fuMu_);
  return history_.canUndo() && history_.topUndo().isTransform;
}

ScanEngine::EditResult ScanEngine::undoAlign() {
  if (!canUndoAlign()) return {false, "app.error.noUndo", -1};
  return undoEdit();
}

bool ScanEngine::scanWorldPoints(int scanId, fox::exp::PointSet* out) {
  std::lock_guard<std::mutex> lk(fuMu_);
  ScanData* s = findScanLocked(scanId);
  if (!s || scanId == openScanId_) return false;
  fox::fusion::Cloud c;
  appendTransformed(c, closedCloudLocked(*s), s->transform);
  out->points = std::move(c.points);
  out->normals = std::move(c.normals);
  return true;
}

TaskOutcome ScanEngine::alignToReference(int reference, std::vector<int> targets, AlignReport* report, TaskContext& ctx) {
  if (phase_ == EnginePhase::Scanning) return TaskOutcome::error("app.error.notNow");
  std::vector<fox::exp::PointSet> sets;
  std::vector<int> ids;  // ids[0] = reference
  fox::align::AlignParams params;
  Mat4 refTransform;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    ScanData* ref = findScanLocked(reference);
    if (!ref) return TaskOutcome::error("app.error.noScan");
    if (targets.empty())
      for (const ScanData& s : scans_)
        if (s.visible && s.id != reference) targets.push_back(s.id);
    targets.erase(std::remove(targets.begin(), targets.end(), reference), targets.end());
    if (targets.empty()) return TaskOutcome::error("app.error.alignNeedTwo");
    ids.push_back(reference);
    ids.insert(ids.end(), targets.begin(), targets.end());
    for (int id : ids) {
      ScanData* s = findScanLocked(id);
      if (!s) return TaskOutcome::error("app.error.noScan");
      if (id == openScanId_) return TaskOutcome::error("app.error.alignOpen");
      const fox::fusion::Cloud& c = closedCloudLocked(*s);
      fox::exp::PointSet ps;
      ps.points = c.points;
      ps.normals = c.normals;
      sets.push_back(std::move(ps));
    }
    refTransform = ref->transform;
  }
  params = alignParamsFor(sets[0]);
  AlignReport rep;
  rep.reference = reference;
  rep.voxel = params.voxel;
  rep.delta = params.delta;
  fox::align::AlignResult res;
  const fox::exp::Status st = fox::align::alignScans(
      sets, 0, params, &res, [&ctx](double f, const char* key) {
        ctx.progress(f, key ? key : "");
        return !ctx.cancelled();
      });
  if (!st.ok) return st.cancelled || ctx.cancelled() ? TaskOutcome::cancel() : TaskOutcome::error(st.key, st.args);
  std::vector<std::pair<int, Mat4>> updates;
  for (size_t i = 1; i < ids.size(); ++i) {
    AlignItem item;
    item.scanId = ids[i];
    if (i < res.scans.size()) {
      const fox::align::ScanReport& sr = res.scans[i];
      item.status = sr.status;
      item.aligned = sr.status.ok;
      item.overlap = sr.pair.overlap;
      item.rmse = sr.pair.rmse;
      item.parent = sr.parent >= 0 && static_cast<size_t>(sr.parent) < ids.size() ? ids[sr.parent] : -1;
    } else {
      item.status = fox::exp::Status::error("align.error.internal", {"missing result"});
    }
    if (item.aligned) updates.emplace_back(item.scanId, refTransform * res.transforms[i]);
    rep.items.push_back(std::move(item));
  }
  rep.rmsAllEdges = res.rmsAllEdges;
  if (report) *report = rep;
  if (updates.empty()) return TaskOutcome::success();
  const EditResult er = setScanTransforms(updates, true);
  if (!er.ok) return TaskOutcome::error(er.errorKey);  // a scan was deleted during the run
  return TaskOutcome::success();
}

TaskOutcome ScanEngine::alignByMarkers(int source, int reference, const std::vector<fox::align::MarkerPair>& pairs, bool refine,
                                       ManualAlignReport* report, TaskContext& ctx) {
  if (phase_ == EnginePhase::Scanning) return TaskOutcome::error("app.error.notNow");
  if (source == reference) return TaskOutcome::error("app.error.alignNeedTwo");
  fox::exp::PointSet src, dst;
  Mat4 srcTransform;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    ScanData* s = findScanLocked(source);
    ScanData* r = findScanLocked(reference);
    if (!s || !r) return TaskOutcome::error("app.error.noScan");
    if (source == openScanId_ || reference == openScanId_) return TaskOutcome::error("app.error.alignOpen");
    auto world = [&](ScanData& sd, fox::exp::PointSet& ps) {  // the markers are in the world frame: so are the clouds
      fox::fusion::Cloud c;
      appendTransformed(c, closedCloudLocked(sd), sd.transform);
      ps.points = std::move(c.points);
      ps.normals = std::move(c.normals);
    };
    world(*s, src);
    world(*r, dst);
    srcTransform = s->transform;
  }
  fox::align::AlignParams params = alignParamsFor(dst);
  fox::align::ManualResult mr;
  const fox::exp::Status st = fox::align::alignManual(src, dst, pairs, refine, params, &mr,
                                                      [&ctx](double f, const char* key) {
                                                        ctx.progress(f, key ? key : "");
                                                        return !ctx.cancelled();
                                                      });
  if (!st.ok) return st.cancelled || ctx.cancelled() ? TaskOutcome::cancel() : TaskOutcome::error(st.key, st.args);
  if (report) {
    report->pairRms = mr.pairRms;
    report->pairRmsAfterIcp = mr.pairRmsAfterIcp;
    report->icpUsed = mr.icp.ok;
  }
  const EditResult er = setScanTransforms({{source, mr.T * srcTransform}}, true, "studio.edit.alignManual");
  if (!er.ok) return TaskOutcome::error(er.errorKey);
  return TaskOutcome::success();
}

ScanEngine::EditResult ScanEngine::setScanName(int scanId, const std::string& name) {
  std::lock_guard<std::mutex> lk(fuMu_);
  ScanData* s = findScanLocked(scanId);
  if (!s) return {false, "app.error.noScan", -1};
  s->name = name;
  updateCountsLocked();
  return {};
}

bool ScanEngine::scanData(int scanId, ScanData* out) const {
  std::lock_guard<std::mutex> lk(fuMu_);
  for (const ScanData& s : scans_) {
    if (s.id != scanId) continue;
    if (!out) return true;
    *out = s;
    if (s.id == openScanId_ && fusion_) {
      out->frames.clear();
      for (size_t i = 0; i < fusion_->frames().size(); ++i) out->frames.push_back(openFrameLocked(i));
    }
    return true;
  }
  return false;
}

std::vector<ScanData> ScanEngine::snapshotScans(int* nextScanId) const {
  std::lock_guard<std::mutex> lk(fuMu_);
  std::vector<ScanData> out = scans_;
  if (openScanId_ >= 0 && fusion_) {
    for (ScanData& s : out) {
      if (s.id != openScanId_) continue;
      s.frames.clear();
      for (size_t i = 0; i < fusion_->frames().size(); ++i) s.frames.push_back(openFrameLocked(i));
    }
  }
  if (nextScanId) *nextScanId = nextScanId_;
  return out;
}

ScanEngine::EditResult ScanEngine::loadScans(std::vector<ScanData> scans, int nextScanId) {
  EditResult r = refuseWhenScanning();
  if (!r.ok) return r;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    int maxId = 0;
    for (ScanData& s : scans) {
      maxId = std::max(maxId, s.id);
      for (ScanFrame& f : s.frames) {  // loaded data may lack normals/colors: the cloud code needs one per point
        if (f.normals.size() != f.points.size()) f.normals.assign(f.points.size(), Eigen::Vector3f::Zero());
        if (f.colors.size() != f.points.size()) f.colors.assign(f.points.size(), cv::Vec3b(160, 160, 160));
      }
    }
    scans_ = std::move(scans);
    clearHistoryLocked();
      clearClosedCache();
    openScanId_ = -1;  // loaded scans are closed: the tracker state is not stored
    nextScanId_ = std::max(nextScanId, maxId + 1);
    freshTrackerLocked();
    {
      std::lock_guard<std::mutex> sl(stMu_);
      st_.tracking = Tracking::None;
    }
    updateCountsLocked();
    publishModelLocked();
  }
  notify();
  return r;
}

TaskOutcome ScanEngine::optimise(TaskContext& ctx) {
  struct Flag {
    std::atomic<bool>& f;
    explicit Flag(std::atomic<bool>& x) : f(x) { f = true; }
    ~Flag() { f = false; }
  };
  std::unique_ptr<fox::fusion::Fusion> work;
  uint64_t gen = 0;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    if (!fusion_ || openScanId_ < 0 || fusion_->frames().empty()) return TaskOutcome::error("app.error.noFrames");
    if (phase_ == EnginePhase::Scanning) return TaskOutcome::error("app.error.notNow");
    if (cfg_.postScanOptimisation) work = fusion_->cloneForPostScan();  // images are shared, poses are separate
    gen = fusionGen_.load();
  }
  const Flag busy(optimising_);
  // The heavy part runs without any engine lock on the private copy. Overall progress: poses 2-50 %, offline 50-92 %.
  fox::fusion::PostScanControl ctl;
  ctl.cancel = ctx.cancelFlag();
  double base = 0.02, span = 0.48;
  ctl.progress = [&ctx, &base, &span](double f, const char* stage) { ctx.progress(base + span * f, stage); };
  if (work) {
    ctx.progress(0.02, "app.stage.optimiseGraph");
    const fox::fusion::PostScanReport r = work->optimizePoses(&ctl);
    jm::log::info("app", "optimize_poses " + std::to_string(r.totalMs) + " ms, loop pairs " +
                             std::to_string(r.loopPairsMatched) + "/" + std::to_string(r.loopPairsTried) +
                             (r.loopPairsSkipped ? " (" + std::to_string(r.loopPairsSkipped) + " skipped)" : std::string()));
    if (r.cancelled || ctx.cancelled()) return TaskOutcome::cancel();
    if (cfg_.offlineRefinement) {
      base = 0.5;
      span = 0.42;
      const fox::fusion::OfflineReport o = work->optimizeOffline(&ctl);
      jm::log::info("app", "optimize_offline " + std::to_string(o.totalMs) + " ms, groups " + std::to_string(o.groups));
      if (o.cancelled || ctx.cancelled()) return TaskOutcome::cancel();
    }
  }
  ctx.progress(0.93, "app.stage.rebuild");
  // New world cloud of the open scan from the optimised poses, built outside the lock: edits and new scans are refused
  // while `optimising_` is set, so the stored clouds do not change (a replaced tracker is detected below).
  fox::fusion::Cloud live;
  {
    std::vector<Mat4> poses;
    {
      std::lock_guard<std::mutex> lk(fuMu_);
      if (!fusion_ || gen != fusionGen_.load()) return TaskOutcome::cancel();
      for (size_t i = 0; i < fusion_->frames().size(); ++i)
        poses.push_back(work ? work->frames()[i]->pose : fusion_->frames()[i]->pose);
    }
    live = worldCloudWithPoses(poses);
    live = thinned(std::move(live), cfg_.finishedVoxelMm);  // the scan is finished: show every point, not the live-model thinning
  }
  if (ctx.cancelled()) return TaskOutcome::cancel();
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    if (!fusion_ || gen != fusionGen_.load()) return TaskOutcome::cancel();
    if (work && !fusion_->adoptPostScan(*work)) return TaskOutcome::error("app.error.internal", {"frame count changed"});
    liveCloud_ = std::move(live);
    liveFiltered_ = true;
    ring_.clear();
    publishModelLocked();
  }
  return TaskOutcome::success();
}

TaskOutcome ScanEngine::deleteExcessData(std::vector<int> scanIds, TaskContext& ctx) {
  if (phase_ == EnginePhase::Scanning) return TaskOutcome::error("app.error.notNow");
  size_t removed = 0;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    if (!constraintA_) return TaskOutcome::error("app.error.noPlane");
    if (scanIds.empty())
      for (const ScanData& s : scans_) scanIds.push_back(s.id);
    struct Job {
      ScanData* scan;
      bool open;
      std::vector<std::vector<uint8_t>> masks;
    };
    std::vector<Job> jobs;
    size_t totalFrames = 0;
    for (int id : scanIds) {
      ScanData* s = findScanLocked(id);
      if (!s) return TaskOutcome::error("app.error.noScan");
      const bool open = id == openScanId_;
      const size_t n = open ? static_cast<size_t>(openFrameCountLocked()) : s->frames.size();
      if (n == 0) continue;
      jobs.push_back({s, open, {}});
      jobs.back().masks.resize(n);
      totalFrames += n;
    }
    size_t done = 0;
    for (Job& j : jobs) {
      const size_t n = j.masks.size();
      const Mat4 pose0 = j.open ? poseA(fusion_->frames()[0]->pose) : j.scan->frames[0].pose;
      const fox::fusion::TurntableConstraint c = fox::fusion::constraintInWorld(*constraintA_, pose0);
      for (size_t i = 0; i < n; ++i) {
        if (ctx.cancelled()) return TaskOutcome::cancel();
        ctx.progress(double(done++) / double(totalFrames), "app.stage.deleteExcess");
        const Mat4 pose = j.open ? poseA(fusion_->frames()[i]->pose) : j.scan->frames[i].pose;
        const std::vector<Eigen::Vector3f>& pts = j.open ? stored_[i].points : j.scan->frames[i].points;
        const Eigen::Matrix3f R = pose.topLeftCorner<3, 3>().cast<float>();
        const Eigen::Vector3f t = pose.topRightCorner<3, 1>().cast<float>();
        std::vector<Eigen::Vector3f> world(pts.size());
        for (size_t k = 0; k < pts.size(); ++k) world[k] = R * pts[k] + t;
        j.masks[i] = fox::fusion::keepMask(c, world);
      }
    }
    std::map<edit::FrameKey, std::vector<uint32_t>> idx;  // nothing was changed before this point: a cancel leaves the data untouched
    for (Job& j : jobs)
      for (size_t i = 0; i < j.masks.size(); ++i) {
        std::vector<uint32_t> rm = edit::indicesFromKeepMask(j.masks[i]);
        if (!rm.empty()) idx[{j.scan->id, static_cast<int>(i)}] = std::move(rm);
      }
    removed = commitRemovalLocked(idx, "studio.edit.deleteExcess");
  }
  notify();
  TaskOutcome out = TaskOutcome::success();
  out.key = "app.info.excessDeleted";
  out.args = {std::to_string(removed)};
  return out;
}

fox::exp::PointSet ScanEngine::mergedCloud(double voxelMm, const std::vector<int>& scanIds) {
  fox::fusion::Cloud c;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    for (const ScanData& s : scans_) {
      if (std::find(scanIds.begin(), scanIds.end(), s.id) == scanIds.end()) continue;
      if (s.id == openScanId_) appendTransformed(c, worldCloudLocked(), s.transform);
      else appendTransformed(c, buildScanCloud(s, false), s.transform);
    }
  }
  if (voxelMm > 0) c = fox::fusion::voxelFilter(c, voxelMm, true);
  fox::exp::PointSet ps;
  ps.points = std::move(c.points);
  ps.normals = std::move(c.normals);
  return ps;
}

fox::exp::PointSet ScanEngine::mergedCloud(double voxelMm) {
  fox::fusion::Cloud c;
  {
    std::lock_guard<std::mutex> lk(fuMu_);
    for (const ScanData& s : scans_) {
      if (!s.visible) continue;
      if (s.id == openScanId_) appendTransformed(c, worldCloudLocked(), s.transform);
      else appendTransformed(c, buildScanCloud(s, false), s.transform);
    }
  }
  if (voxelMm > 0) c = fox::fusion::voxelFilter(c, voxelMm, true);
  fox::exp::PointSet ps;
  ps.points = std::move(c.points);
  ps.normals = std::move(c.normals);
  return ps;
}

}  // namespace fox::app
