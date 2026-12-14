#include <gtest/gtest.h>

#include <future>

#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <thread>

#include "app/engine.h"
#include "app/export_task.h"
#include "app/frame_source.h"
#include "app/gpu.h"
#include "app/latest.h"
#include "app/messages.h"
#include "app/session.h"
#include "app/task_runner.h"
#include "export/io.h"
#include "settings/i18n.h"
#include "synthetic.h"

namespace fs = std::filesystem;
using namespace fox::app;
using namespace std::chrono_literals;

namespace {
const std::string kFixtures = JM_FIXTURES_DIR;
const std::string kCalib = kFixtures + "/private/calib_JMM0000000.txt";
const std::string kSeq = kFixtures + "/private/seq_static_frog";

fs::path tmpDir(const std::string& name) {
  fs::path p = fs::path(JM_TEST_TMP_DIR) / name;
  std::error_code ec;
  fs::remove_all(p, ec);
  fs::create_directories(p);
  return p;
}

template <class F>
bool waitFor(F f, std::chrono::milliseconds timeout) {
  const auto end = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < end) {
    if (f()) return true;
    std::this_thread::sleep_for(10ms);
  }
  return f();
}

fox::exp::PointSet sphere(int n, double r) {
  fox::exp::PointSet ps;
  const double ga = M_PI * (3.0 - std::sqrt(5.0));
  for (int i = 0; i < n; ++i) {
    const double z = 1.0 - 2.0 * (i + 0.5) / n, rad = std::sqrt(1 - z * z), th = ga * i;
    const Eigen::Vector3f d(float(rad * std::cos(th)), float(rad * std::sin(th)), float(z));
    ps.points.push_back(d * float(r));
    ps.normals.push_back(d);
  }
  return ps;
}
}  // namespace

// ---- session state machine ----
TEST(Session, ConnectScanPauseStopExportFlow) {
  ScanSession s;
  EXPECT_EQ(s.phase(), Phase::Disconnected);
  EXPECT_FALSE(s.can(Action::StartScan));
  EXPECT_TRUE(s.apply(Action::Connect));
  EXPECT_EQ(s.phase(), Phase::Connecting);
  EXPECT_FALSE(s.can(Action::Connect));
  s.onConnectResult(true);
  EXPECT_EQ(s.phase(), Phase::Preview);
  EXPECT_TRUE(s.apply(Action::StartScan));
  EXPECT_EQ(s.phase(), Phase::Scanning);
  s.onFramesFused(10);
  EXPECT_TRUE(s.apply(Action::Pause));
  EXPECT_EQ(s.phase(), Phase::Paused);
  EXPECT_TRUE(s.apply(Action::Resume));
  EXPECT_TRUE(s.apply(Action::Stop));
  EXPECT_EQ(s.phase(), Phase::Optimising);
  EXPECT_FALSE(s.can(Action::Export));
  EXPECT_FALSE(s.can(Action::Reset));
  EXPECT_EQ(s.apply(Action::Reset).errorKey, "app.error.dataBusy");
  s.onOptimiseDone();
  EXPECT_EQ(s.phase(), Phase::Review);
  EXPECT_TRUE(s.apply(Action::Export));
  EXPECT_TRUE(s.exporting());
  EXPECT_FALSE(s.can(Action::Export));
  EXPECT_FALSE(s.can(Action::Reset));
  EXPECT_FALSE(s.can(Action::Disconnect));
  s.onExportFinished();
  EXPECT_TRUE(s.can(Action::Disconnect));
}

TEST(Session, ResetNeedsConfirmationAndClearsData) {
  ScanSession s;
  s.apply(Action::Connect);
  s.onConnectResult(true);
  s.apply(Action::StartScan);
  s.onFramesFused(5);
  s.apply(Action::Pause);
  const Outcome ask = s.apply(Action::Reset, false);
  EXPECT_TRUE(ask.ok);
  EXPECT_TRUE(ask.needConfirm);
  EXPECT_TRUE(s.hasData());
  EXPECT_TRUE(s.apply(Action::Reset, true));
  EXPECT_FALSE(s.hasData());
  EXPECT_EQ(s.phase(), Phase::Preview);
}

TEST(Session, StopWithoutFramesAndFailedConnect) {
  ScanSession s;
  s.apply(Action::Connect);
  s.onConnectResult(false);
  EXPECT_EQ(s.phase(), Phase::Disconnected);
  s.apply(Action::Connect);
  s.onConnectResult(true);
  s.apply(Action::StartScan);
  const Outcome o = s.apply(Action::Stop);
  EXPECT_FALSE(o.ok);
  EXPECT_EQ(o.errorKey, "app.error.noFrames");
  EXPECT_EQ(s.phase(), Phase::Preview);
}

TEST(Session, TableModeAutoStopAndModeLock) {
  ScanSession s;
  s.setFrameLimit(320);
  EXPECT_TRUE(s.setMode(ScanMode::Hand));
  EXPECT_TRUE(s.setMode(ScanMode::Table));
  s.apply(Action::Connect);
  s.onConnectResult(true);
  s.apply(Action::StartScan);
  s.onFramesFused(319);
  EXPECT_FALSE(s.autoStopDue());
  s.onFramesFused(320);
  EXPECT_TRUE(s.autoStopDue());
  EXPECT_EQ(s.setMode(ScanMode::Hand).errorKey, "app.error.modeLocked");
  s.apply(Action::Pause);
  EXPECT_FALSE(s.autoStopDue());  // only while scanning
  ScanSession h;
  h.setMode(ScanMode::Hand);
  h.apply(Action::Connect);
  h.onConnectResult(true);
  h.apply(Action::StartScan);
  h.onFramesFused(1000);
  EXPECT_FALSE(h.autoStopDue());  // hand mode never stops itself
}

TEST(Session, DisconnectOnlyFromPreviewOrReview) {
  ScanSession s;
  s.apply(Action::Connect);
  s.onConnectResult(true);
  EXPECT_TRUE(s.can(Action::Disconnect));
  s.apply(Action::StartScan);
  EXPECT_FALSE(s.can(Action::Disconnect));
  EXPECT_EQ(s.apply(Action::Disconnect).errorKey, "app.error.notNow");
  s.onLink(false);  // a USB drop while scanning is an event, not a phase change
  EXPECT_EQ(s.phase(), Phase::Scanning);
  EXPECT_FALSE(s.linkUp());
}

// ---- helpers ----
TEST(Latest, VersionAndSnapshot) {
  Latest<int> l;
  uint64_t seen = 0;
  EXPECT_EQ(l.getIfNewer(seen), nullptr);
  l.set(std::make_shared<int>(7));
  auto v = l.getIfNewer(seen);
  ASSERT_NE(v, nullptr);
  EXPECT_EQ(*v, 7);
  EXPECT_EQ(l.getIfNewer(seen), nullptr);
  l.set(std::make_shared<int>(8));
  EXPECT_EQ(*l.get(), 8);
}

TEST(TaskRunner, ProgressSuccessAndSingleTask) {
  TaskRunner r;
  std::atomic<bool> release{false};
  std::atomic<bool> done{false};
  TaskOutcome got;
  ASSERT_TRUE(r.start("app.task.export", [&](TaskContext& c) {
    c.progress(0.5, "export.stage.write");
    while (!release) std::this_thread::sleep_for(1ms);
    return TaskOutcome::success();
  }, [&](const std::string&, const TaskOutcome& o) { got = o; done = true; }));
  ASSERT_TRUE(waitFor([&] { return r.info().fraction == 0.5; }, 2000ms));
  EXPECT_EQ(r.info().stageKey, "export.stage.write");
  EXPECT_TRUE(r.busy());
  EXPECT_FALSE(r.start("x", [](TaskContext&) { return TaskOutcome::success(); }));
  release = true;
  ASSERT_TRUE(waitFor([&] { return done.load() && !r.busy(); }, 2000ms));
  EXPECT_TRUE(got.ok);
  EXPECT_TRUE(r.start("again", [](TaskContext&) { return TaskOutcome::success(); }));  // reusable
}

TEST(TaskRunner, CancelAndException) {
  TaskRunner r;
  std::atomic<bool> done{false};
  TaskOutcome got;
  r.start("t", [](TaskContext& c) {
    while (!c.cancelled()) std::this_thread::sleep_for(1ms);
    return TaskOutcome::cancel();
  }, [&](const std::string&, const TaskOutcome& o) { got = o; done = true; });
  r.cancel();
  EXPECT_TRUE(waitFor([&] { return done.load(); }, 2000ms));
  EXPECT_TRUE(got.cancelled);
  r.wait();
  done = false;
  r.start("t2", [](TaskContext&) -> TaskOutcome { throw std::runtime_error("boom"); },
          [&](const std::string&, const TaskOutcome& o) { got = o; done = true; });
  EXPECT_TRUE(waitFor([&] { return done.load(); }, 2000ms));
  EXPECT_FALSE(got.ok);
  EXPECT_EQ(got.key, "app.error.internal");
  EXPECT_EQ(got.args.at(0), "boom");
  r.wait();
}

TEST(Messages, ReportIsTranslatedAndLoggedModuleErrorsAppear) {
  jm::i18n::Translator hu, en;
  hu.load(JM_I18N_DIR, "hu");
  en.load(JM_I18N_DIR, "en");
  MessageBoard b;
  b.setTranslators(&hu, &en);
  b.attachToLog();
  b.report(jm::log::Level::Error, "app.error.noFrames");
  jm::log::error("capture", "device lost");      // a module error reaches the board through the log
  jm::log::info("capture", "just information");  // below the threshold
  const auto msgs = b.snapshot();
  ASSERT_EQ(msgs.size(), 2u);
  EXPECT_EQ(msgs[0].text, hu.tr("app.error.noFrames"));
  EXPECT_NE(msgs[0].text, en.tr("app.error.noFrames"));
  EXPECT_NE(msgs[0].text, "app.error.noFrames");  // the key exists
  EXPECT_NE(msgs[1].text.find("device lost"), std::string::npos);
  b.detachFromLog();
  jm::log::error("capture", "later");
  EXPECT_EQ(b.snapshot().size(), 2u);
}

TEST(Messages, BoundedAndThreadSafe) {
  MessageBoard b(50);
  std::vector<std::thread> th;
  for (int t = 0; t < 4; ++t)
    th.emplace_back([&] { for (int i = 0; i < 200; ++i) b.addRaw(jm::log::Level::Warn, "x"); });
  for (auto& t : th) t.join();
  EXPECT_EQ(b.snapshot().size(), 50u);
}

TEST(I18n, AppKeysExistInBothLanguages) {
  jm::i18n::Translator en, hu;
  en.load(JM_I18N_DIR, "en");
  hu.load(JM_I18N_DIR, "hu");
  for (Phase p : {Phase::Disconnected, Phase::Connecting, Phase::Preview, Phase::Scanning, Phase::Paused,
                  Phase::Optimising, Phase::Review}) {
    EXPECT_TRUE(en.has(phaseKey(p))) << phaseKey(p);
    EXPECT_TRUE(hu.has(phaseKey(p))) << phaseKey(p);
  }
  for (Tracking t : {Tracking::None, Tracking::Ok, Tracking::Lost, Tracking::NoData, Tracking::Near, Tracking::Far})
    EXPECT_TRUE(en.has(trackingKey(t))) << trackingKey(t);
  for (const char* k : {"app.error.notNow", "app.error.modeLocked", "app.error.dataBusy", "app.error.noFrames",
                        "app.error.internal", "app.task.cancelled", "app.stage.optimisePoses",
                        "app.stage.optimiseOffline", "app.stage.rebuild"}) {
    EXPECT_TRUE(en.has(k)) << k;
    EXPECT_TRUE(hu.has(k)) << k;
  }
}

TEST(Gpu, EnvironmentChoices) {
  EXPECT_TRUE(gpuEnvironment("auto").set.empty());
  const GpuEnv d = gpuEnvironment("discrete");
  bool nv = false;
  for (auto& [k, v] : d.set) nv |= k == "__NV_PRIME_RENDER_OFFLOAD" && v == "1";
  EXPECT_TRUE(nv);
  bool vkNv = false;
  for (auto& [k, v] : d.set) vkNv |= k == "VK_LOADER_DRIVERS_SELECT" && v == "nvidia_icd*";
  EXPECT_TRUE(vkNv);
  const GpuEnv i = gpuEnvironment("integrated");
  bool mesa = false;
  for (auto& [k, v] : i.set) mesa |= k == "__GLX_VENDOR_LIBRARY_NAME" && v == "mesa";
  EXPECT_TRUE(mesa);
}

TEST(Calibration, ExplicitMissingFileFails) {
  std::string err;
  EXPECT_TRUE(findCalibration("/nonexistent/calib.txt", &err).empty());
  EXPECT_FALSE(err.empty());
}

// ---- export task ----
TEST(ExportTask, SphereMeshWatertightAndCloud) {
  const fs::path dir = tmpDir("export");
  const auto cloud = sphere(30000, 40.0);
  TaskRunner r;
  TaskOutcome out;
  std::atomic<bool> done{false};
  ExportRequest req;
  req.path = (dir / "s.stl").string();
  req.watertight = true;
  req.resolutionMm = 2.5;
  double lastFrac = -2;
  r.start("app.task.export", [&](TaskContext& c) { auto o = runExport(cloud, req, c); lastFrac = r.info().fraction; return o; },
          [&](const std::string&, const TaskOutcome& o) { out = o; done = true; });
  ASSERT_TRUE(waitFor([&] { return done.load(); }, 60000ms));
  r.wait();
  ASSERT_TRUE(out.ok) << out.key;
  fox::exp::TriMesh m;
  ASSERT_TRUE(fox::exp::readStl(req.path, m).ok);
  EXPECT_GT(m.triangles.size(), 1000u);
  EXPECT_TRUE(fox::exp::analyseMesh(m).watertight);
  (void)lastFrac;

  TaskContext ctx;
  ExportRequest pc;
  pc.kind = ExportKind::PointCloud;
  pc.path = (dir / "c.asc").string();
  EXPECT_TRUE(runExport(cloud, pc, ctx).ok);
  EXPECT_TRUE(fs::exists(pc.path));
  EXPECT_EQ(kindFromExtension("asc", ExportKind::Mesh), ExportKind::PointCloud);
  EXPECT_EQ(kindFromExtension(".stl", ExportKind::PointCloud), ExportKind::Mesh);
}

TEST(ExportTask, ErrorsAreOutcomesNotCrashes) {
  TaskContext ctx;
  ExportRequest req;
  req.path = "/nonexistent-dir/x/y.ply";
  const auto cloud = sphere(5000, 30.0);
  const TaskOutcome o = runExport(cloud, req, ctx);
  EXPECT_FALSE(o.ok);
  EXPECT_EQ(o.key.rfind("export.error.", 0), 0u) << o.key;
  EXPECT_FALSE(runExport({}, req, ctx).ok);  // empty cloud
  req.path = (tmpDir("export2") / "x.xyz").string();
  EXPECT_FALSE(runExport(cloud, req, ctx).ok);  // unknown format
}

// ---- engine (needs the private calibration + recorded sequence) ----
namespace {
class BlankSource : public FrameSource {
 public:
  ~BlankSource() override { stop(); }
  fox::capture::Result start(FrameFn f, StatusFn s) override {
    stop();
    stop_ = false;
    th_ = std::thread([this, f, s] {
      s(true, "blank");
      for (int i = 0; i < 20 && !stop_; ++i) {
        SourcePair p;
        p.a = cv::Mat::zeros(720, 1280, CV_8UC1);
        p.b = cv::Mat::zeros(720, 1280, CV_8UC3);
        p.id = i;
        f(std::move(p));
        std::this_thread::sleep_for(20ms);
      }
      s(false, "unplugged");  // a camera drop must not crash anything
    });
    return fox::capture::Result::success();
  }
  void stop() override {
    stop_ = true;
    if (th_.joinable()) th_.join();
  }
  SourceStats stats() const override { return {}; }

 private:
  std::atomic<bool> stop_{false};
  std::thread th_;
};
}  // namespace

namespace {
// Records the camera-A boost switches the engine pushes to the source.
class BoostLogSource : public BlankSource {
 public:
  struct Call {
    bool on;
    double exposure;
    int gain;
  };
  BoostLogSource(std::vector<Call>* calls, std::mutex* mu) : calls_(calls), mu_(mu) {}
  void setInitBoost(bool on, double exposureLog2, int gain) override {
    std::lock_guard<std::mutex> lk(*mu_);
    calls_->push_back({on, exposureLog2, gain});
  }

 private:
  std::vector<Call>* calls_;
  std::mutex* mu_;
};
}  // namespace

TEST(Engine, TableInitBoostsCameraAOnlyWhileItRunsThenRestoresTheProfile) {
  if (!fs::exists(kCalib)) GTEST_SKIP() << "private calibration missing";
  ScanEngine e;
  EngineConfig cfg;
  cfg.calibrationFile = kCalib;
  cfg.tableMode = true;
  cfg.turntable.enabled = true;
  std::string err;
  ASSERT_TRUE(e.init(cfg, &err)) << err;
  std::vector<BoostLogSource::Call> calls;
  std::mutex mu;
  e.setPhase(EnginePhase::Preview);
  ASSERT_TRUE(e.start(std::make_unique<BoostLogSource>(&calls, &mu)).ok);
  ASSERT_TRUE(e.startTableInit(3, false, 60, -7.0).ok);
  // Blank frames never decode: after 4 x 3 attempts the init gives up (state Failed) and the boost must be switched off.
  ASSERT_TRUE(waitFor([&] { return e.status().turntable == TurntableState::Failed; }, 10000ms));
  ASSERT_TRUE(waitFor([&] {
    std::lock_guard<std::mutex> lk(mu);
    return calls.size() >= 2;
  }, 5000ms));
  e.stop();
  std::lock_guard<std::mutex> lk(mu);
  ASSERT_GE(calls.size(), 2u);
  EXPECT_TRUE(calls[0].on);
  EXPECT_EQ(calls[0].gain, 60);
  EXPECT_DOUBLE_EQ(calls[0].exposure, -7.0);
  EXPECT_FALSE(calls[1].on);
}

TEST(Engine, BadCalibrationIsAnErrorNotACrash) {
  ScanEngine e;
  EngineConfig cfg;
  cfg.calibrationFile = "/nonexistent/calib.txt";
  std::string err;
  EXPECT_FALSE(e.init(cfg, &err));
  EXPECT_FALSE(err.empty());
  EXPECT_FALSE(e.start(makeReplaySource("/nonexistent", 10)).ok);
}

TEST(Engine, BlankFramesAndDisconnectDoNotCrash) {
  if (!fs::exists(kCalib)) GTEST_SKIP() << "private calibration missing";
  ScanEngine e;
  EngineConfig cfg;
  cfg.calibrationFile = kCalib;
  std::string err;
  ASSERT_TRUE(e.init(cfg, &err)) << err;
  e.setPhase(EnginePhase::Scanning);
  ASSERT_TRUE(e.start(std::make_unique<BlankSource>()).ok);
  ASSERT_TRUE(waitFor([&] { return e.status().decodeFailed >= 10; }, 10000ms));
  ASSERT_TRUE(waitFor([&] { return !e.status().sourceUp; }, 5000ms));
  EXPECT_EQ(e.status().fusedFrames, 0);
  EXPECT_EQ(e.status().tracking, Tracking::NoData);
  e.stop();
  EXPECT_EQ(e.optimise(*std::make_unique<TaskContext>()).key, "app.error.noFrames");
}

TEST(Engine, ReplayScanOptimiseAndExport) {
  if (!fs::exists(kCalib) || !fs::exists(kSeq)) GTEST_SKIP() << "private fixtures missing";
  ScanEngine e;
  EngineConfig cfg;
  cfg.calibrationFile = kCalib;
  cfg.minFirstFramePoints = 200;  // the frog fixture is below the factory minimum of 501 (task 06/11)
  std::string err;
  ASSERT_TRUE(e.init(cfg, &err)) << err;
  std::atomic<int> updates{0};
  e.setUpdateCallback([&] { ++updates; });
  e.setPhase(EnginePhase::Preview);
  ASSERT_TRUE(e.start(makeReplaySource(kSeq, 20)).ok);
  // Preview first: images and a frame cloud, nothing fused.
  ASSERT_TRUE(waitFor([&] { return e.status().decoded >= 3; }, 10000ms));
  auto pv = e.preview().get();
  ASSERT_NE(pv, nullptr);
  EXPECT_EQ(pv->decodeStatus, 0);
  EXPECT_FALSE(pv->points.empty());
  EXPECT_EQ(pv->gray.type(), CV_8UC3);
  EXPECT_EQ(e.status().fusedFrames, 0);
  e.stop();

  e.setPhase(EnginePhase::Scanning);
  ASSERT_TRUE(e.start(makeReplaySource(kSeq, 20)).ok);
  ASSERT_TRUE(waitFor([&] { return !e.status().sourceUp && e.status().received >= 40; }, 30000ms));
  ASSERT_TRUE(waitFor([&] { return e.status().decoded + e.status().decodeFailed + e.status().queueDrops >= 40; }, 10000ms));
  e.setPhase(EnginePhase::Paused);
  const EngineStatus st = e.status();
  EXPECT_GE(st.fusedFrames, 30);
  EXPECT_GT(st.keyframes, 0);
  EXPECT_EQ(st.tracking == Tracking::Ok || st.tracking == Tracking::Near || st.tracking == Tracking::Far, true);
  EXPECT_GT(updates.load(), 10);
  auto model = e.model().get();
  ASSERT_NE(model, nullptr);
  ASSERT_NE(model->base, nullptr);
  // Paused right after scanning: the oldest frames are merged into the base, the newest ones are separate point sets.
  size_t modelPoints = model->base->points.size();
  for (const auto& f : model->recent) modelPoints += f->points.size();
  EXPECT_GT(modelPoints, 100u);
  EXPECT_EQ(model->base->points.size(), model->base->colors.size());
  e.stop();

  TaskContext ctx;
  const TaskOutcome o = e.optimise(ctx);
  ASSERT_TRUE(o.ok) << o.key;
  const auto cloud = e.mergedCloud(1.0);
  ASSERT_GT(cloud.points.size(), 100u);
  EXPECT_EQ(cloud.points.size(), cloud.normals.size());

  // A cancel after the first step restores the poses: the merged cloud is unchanged.
  const auto before = e.mergedCloud(1.0);
  TaskContext cancelCtx;
  cancelCtx.requestCancel();
  const TaskOutcome co = e.optimise(cancelCtx);
  EXPECT_TRUE(co.cancelled);
  const auto after = e.mergedCloud(1.0);
  ASSERT_EQ(before.points.size(), after.points.size());
  for (size_t i = 0; i < before.points.size(); ++i) ASSERT_LT((before.points[i] - after.points[i]).norm(), 1e-4);

  ExportRequest req;
  req.path = (tmpDir("engine") / "frog.ply").string();
  req.watertight = true;
  TaskContext ec;
  const TaskOutcome eo = runExport(cloud, req, ec);
  EXPECT_TRUE(eo.ok) << eo.key;
  fox::exp::PointSet back;
  fox::exp::TriMesh mesh;
  ASSERT_TRUE(fox::exp::readPly(req.path, &back, &mesh).ok);
  EXPECT_GT(mesh.triangles.size(), 100u);

  e.reset();
  EXPECT_EQ(e.trackedFrames(), 0);
  EXPECT_EQ(e.status().fusedFrames, 0);
  EXPECT_TRUE(e.mergedCloud(1.0).points.empty());
}

// ---- session: several scans ----
TEST(Session, NewScanAndTotals) {
  ScanSession s;
  s.apply(Action::Connect);
  s.onConnectResult(true);
  EXPECT_FALSE(s.can(Action::NewScan));  // nothing scanned yet
  s.apply(Action::StartScan);
  s.onScans(20, 20);
  s.apply(Action::Stop);
  s.onOptimiseDone();
  EXPECT_EQ(s.phase(), Phase::Review);
  EXPECT_FALSE(s.can(Action::StartScan));  // the open scan has frames: start a new scan first
  EXPECT_TRUE(s.can(Action::NewScan));
  EXPECT_TRUE(s.can(Action::EditScans));
  EXPECT_TRUE(s.apply(Action::NewScan));
  EXPECT_EQ(s.phase(), Phase::Preview);
  s.onScans(0, 20);  // the first scan is kept
  EXPECT_TRUE(s.hasData());
  EXPECT_EQ(s.totalFrames(), 20);
  EXPECT_TRUE(s.can(Action::StartScan));
  EXPECT_FALSE(s.can(Action::Resume));
  EXPECT_TRUE(s.can(Action::Export));  // the closed scan can be exported
  EXPECT_FALSE(s.can(Action::SetMode));
  s.apply(Action::StartScan);
  s.onScans(5, 25);
  s.apply(Action::Pause);
  EXPECT_TRUE(s.can(Action::EditScans));
  EXPECT_FALSE(s.can(Action::NewScan));  // stop (process) the paused scan first
  s.onScans(0, 20);  // the paused scan was moved away: nothing left to continue
  EXPECT_EQ(s.phase(), Phase::Preview);
  EXPECT_TRUE(s.apply(Action::Reset, true));
  EXPECT_EQ(s.totalFrames(), 0);
  EXPECT_FALSE(s.hasData());
}

// ---- engine with synthetic frames (no calibration, no hardware) ----
namespace {
using fox::fusion::test::Scene;
using fox::fusion::test::makePose;
using fox::fusion::test::transError;

FrameCloud cloudOf(const fox::fusion::FrameInput& in) {
  FrameCloud c;
  const auto cam = fox::fusion::test::camLo();
  for (int y = 0; y < in.depthLo.rows; y += 4)
    for (int x = 0; x < in.depthLo.cols; x += 4) {
      const float z = in.depthLo.at<float>(y, x);
      if (z <= 0) continue;
      c.points.emplace_back(float((x - cam.cx) * z / cam.fx), float((y - cam.cy) * z / cam.fy), z);
      c.normals.emplace_back(0.f, 0.f, -1.f);
      c.colors.push_back(in.colorLo.at<cv::Vec3b>(y, x));
    }
  return c;
}

struct SynthEngine {
  Scene scene{7, 300, 420};
  ScanEngine e;
  explicit SynthEngine(int minFirst = 501) {
    EngineConfig cfg;
    cfg.minFirstFramePoints = minFirst;
    cfg.liveEvery = 2;
    cfg.offlineRefinement = false;
    e.initSynthetic(cfg, fox::fusion::test::camLo(), fox::fusion::test::camHi());
  }
  bool feed(const Eigen::Matrix4d& pose, fox::fusion::TrackResult* r = nullptr, double limit = 1e9) {
    auto in = scene.frame(pose, limit);
    FrameCloud c = cloudOf(in);
    return e.feedFrame(std::move(in), std::move(c), r);
  }
  void walk(int from, int to) {  // 9 mm per frame along x
    for (int i = from; i < to; ++i) {
      fox::fusion::TrackResult r;
      ASSERT_TRUE(feed(makePose(0, 0, 0, 9.0 * i, 0, 0), &r));
      ASSERT_NE(r.status, fox::fusion::FrameStatus::Lost) << i;
    }
  }
  ScanData openScan() {
    const auto l = e.listing().get();
    ScanData d;
    for (const auto& s : l->scans)
      if (s.open) e.scanData(s.id, &d);
    return d;
  }
};
}  // namespace

TEST(EngineScans, PauseContinueTrackingLossAndRelocalisation) {
  SynthEngine t;
  t.e.setPhase(EnginePhase::Scanning);
  t.walk(0, 20);
  EXPECT_EQ(t.e.status().fusedFrames, 20);
  EXPECT_GE(t.e.status().keyframes, 2);
  const int kf = t.e.status().keyframes;

  // Pause: frames are not tracked, nothing changes.
  t.e.setPhase(EnginePhase::Paused);
  EXPECT_FALSE(t.feed(makePose(0, 0, 0, 180, 0, 0)));
  EXPECT_EQ(t.e.status().fusedFrames, 20);

  // Continue next to the last frame: normal tracking continues the same scan.
  t.e.setPhase(EnginePhase::Scanning);
  fox::fusion::TrackResult r;
  ASSERT_TRUE(t.feed(makePose(0, 0, 0, 20 * 9.0, 0, 0), &r));
  EXPECT_EQ(r.status, fox::fusion::FrameStatus::Tracked);
  EXPECT_EQ(t.e.status().fusedFrames, 21);

  // Deliberate tracking loss: a view without any overlap.
  ASSERT_TRUE(t.feed(makePose(0, 0, 0, -300, 0, 0), &r));
  EXPECT_EQ(r.status, fox::fusion::FrameStatus::Lost);
  EXPECT_EQ(t.e.status().tracking, Tracking::Lost);
  EXPECT_EQ(t.e.status().lostFrames, 1);
  EXPECT_EQ(t.e.status().fusedFrames, 21);  // the model is untouched

  // The user moves back to the previously scanned start: relocalised against a stored keyframe.
  const Eigen::Matrix4d gt = makePose(1, 0, 0, 4, 1, 0);
  ASSERT_TRUE(t.feed(gt, &r));
  ASSERT_TRUE(r.relocalised);
  EXPECT_EQ(t.e.status().relocalisations, 1);
  EXPECT_EQ(t.e.status().fusedFrames, 22);
  EXPECT_GT(t.e.status().keyframes, kf);
  const ScanData scan = t.openScan();
  ASSERT_EQ(scan.frames.size(), 22u);
  EXPECT_LT(transError(scan.frames.back().pose, gt), 1.0);  // the old model continues here
  EXPECT_TRUE(scan.frames.back().keyframe);

  // And tracking goes on from there, in the same scan.
  ASSERT_TRUE(t.feed(makePose(1, 0, 0, 13, 1, 0), &r));
  EXPECT_EQ(r.status, fox::fusion::FrameStatus::Tracked);
  EXPECT_EQ(t.e.status().fusedFrames, 23);
  EXPECT_EQ(t.e.listing().get()->scans.size(), 1u);
  EXPECT_LT(transError(t.openScan().frames.back().pose, makePose(1, 0, 0, 13, 1, 0)), 1.0);
}

TEST(EngineScans, FirstFrameMinimumIsReportedAndConfigurable) {
  SynthEngine t(501);
  t.e.setPhase(EnginePhase::Scanning);
  fox::fusion::TrackResult r;
  ASSERT_TRUE(t.feed(Eigen::Matrix4d::Identity(), &r, 5.0));  // tiny patch of valid depth
  EXPECT_EQ(r.status, fox::fusion::FrameStatus::Lost);
  EngineStatus st = t.e.status();
  EXPECT_TRUE(st.waitingFirstFrame);
  EXPECT_LT(st.lastValidPoints, 501);
  EXPECT_EQ(st.minFirstFramePoints, 501);
  EXPECT_EQ(st.fusedFrames, 0);
  EXPECT_TRUE(t.e.listing().get()->scans.empty());  // no empty scan appears
  t.e.setMinFirstFramePoints(1);  // the setting applies at once while nothing is tracked
  ASSERT_TRUE(t.feed(Eigen::Matrix4d::Identity(), &r, 5.0));
  EXPECT_NE(r.status, fox::fusion::FrameStatus::Lost);
  st = t.e.status();
  EXPECT_FALSE(st.waitingFirstFrame);
  EXPECT_EQ(st.minFirstFramePoints, 1);
  EXPECT_EQ(st.fusedFrames, 1);
  // Leaving the scanning phase clears the warning.
  t.e.reset();
  t.e.setMinFirstFramePoints(501);
  t.e.setPhase(EnginePhase::Scanning);
  t.feed(Eigen::Matrix4d::Identity(), &r, 5.0);
  EXPECT_TRUE(t.e.status().waitingFirstFrame);
  t.e.setPhase(EnginePhase::Paused);
  EXPECT_FALSE(t.e.status().waitingFirstFrame);
}

TEST(EngineScans, SeveralScansMoveCopyVisibilityDelete) {
  SynthEngine t;
  t.e.setPhase(EnginePhase::Scanning);
  t.walk(0, 20);
  // Edits are refused while scanning.
  EXPECT_FALSE(t.e.newScan().ok);
  EXPECT_EQ(t.e.moveFrames(1, {0}, true).errorKey, "app.error.notNow");
  t.e.setPhase(EnginePhase::Paused);

  auto l = t.e.listing().get();
  ASSERT_EQ(l->scans.size(), 1u);
  EXPECT_TRUE(l->scans[0].open);
  EXPECT_EQ(l->scans[0].frames, 20);
  const int firstId = l->scans[0].id;
  const int firstKeys = l->scans[0].keyframes;
  ASSERT_GE(firstKeys, 2);
  EXPECT_TRUE(l->scans[0].frameList[0].keyframe);

  // New scan: the first one is kept as plain data, a fresh tracker starts (counters restart).
  ASSERT_TRUE(t.e.newScan().ok);
  EXPECT_EQ(t.e.status().fusedFrames, 0);
  EXPECT_EQ(t.e.status().totalFrames, 20);
  l = t.e.listing().get();
  ASSERT_EQ(l->scans.size(), 1u);
  EXPECT_FALSE(l->scans[0].open);
  t.e.setPhase(EnginePhase::Scanning);
  t.walk(0, 16);
  t.e.setPhase(EnginePhase::Paused);
  l = t.e.listing().get();
  ASSERT_EQ(l->scans.size(), 2u);
  const int secondId = l->scans[1].id;
  EXPECT_NE(secondId, firstId);
  EXPECT_TRUE(l->scans[1].open);
  EXPECT_EQ(t.e.status().totalFrames, 36);
  EXPECT_EQ(t.e.status().scanCount, 2);

  // Copy three frames of the closed first scan: the source is unchanged.
  auto res = t.e.moveFrames(firstId, {0, 1, 2}, true);
  ASSERT_TRUE(res.ok);
  l = t.e.listing().get();
  ASSERT_EQ(l->scans.size(), 3u);
  EXPECT_EQ(l->scans[0].frames, 20);
  EXPECT_EQ(l->scans[2].id, res.scanId);
  EXPECT_EQ(l->scans[2].frames, 3);
  EXPECT_TRUE(l->scans[2].frameList[0].keyframe);  // flag kept
  // Move two frames: the source loses them.
  res = t.e.moveFrames(firstId, {5, 6, 6}, false);
  ASSERT_TRUE(res.ok);
  l = t.e.listing().get();
  EXPECT_EQ(l->scans[0].frames, 18);
  EXPECT_EQ(l->scans.back().frames, 2);
  EXPECT_EQ(t.e.status().totalFrames, 36 + 3);
  // Bad selections are errors, not crashes.
  EXPECT_EQ(t.e.moveFrames(firstId, {}, false).errorKey, "app.error.noSelection");
  EXPECT_EQ(t.e.moveFrames(firstId, {99}, false).errorKey, "app.error.noSelection");
  EXPECT_EQ(t.e.moveFrames(999, {0}, false).errorKey, "app.error.noScan");

  // Copy from the open scan keeps it open; move from it closes it (the tracker cannot lose frames).
  res = t.e.moveFrames(secondId, {0, 1}, true);
  ASSERT_TRUE(res.ok);
  EXPECT_EQ(t.e.status().fusedFrames, 16);
  res = t.e.moveFrames(secondId, {0, 1, 2, 3}, false);
  ASSERT_TRUE(res.ok);
  EXPECT_EQ(t.e.status().fusedFrames, 0);  // no open scan any more
  l = t.e.listing().get();
  for (const auto& s : l->scans) EXPECT_FALSE(s.open);
  EXPECT_EQ(t.e.status().totalFrames, 36 + 3 + 2);  // copies add frames, moves do not

  // Visibility drives the model snapshot and the merged cloud; the plain data is serialisable fields only.
  const size_t all = t.e.mergedCloud(0).points.size();
  ASSERT_GT(all, 0u);
  ASSERT_TRUE(t.e.setScanVisible(firstId, false).ok);
  const size_t without = t.e.mergedCloud(0).points.size();
  EXPECT_LT(without, all);
  ScanData d;
  ASSERT_TRUE(t.e.scanData(firstId, &d));
  EXPECT_FALSE(d.visible);
  EXPECT_EQ(d.frames.size(), 18u);
  EXPECT_EQ(all - without, [&] { size_t n = 0; for (auto& f : d.frames) n += f.points.size(); return n; }());
  // A scan transform (task 14) moves the scan in the merged cloud.
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  T(0, 3) = 1000;
  ASSERT_TRUE(t.e.setScanVisible(firstId, true).ok);
  ASSERT_TRUE(t.e.setScanTransform(firstId, T).ok);
  float maxX = -1e9f;
  for (const auto& p : t.e.mergedCloud(0).points) maxX = std::max(maxX, p.x());
  EXPECT_GT(maxX, 900.f);
  EXPECT_EQ(t.e.model().get()->base->points.size() > 0, true);

  // Delete one scan, then reset everything.
  ASSERT_TRUE(t.e.deleteScan(firstId).ok);
  EXPECT_FALSE(t.e.scanData(firstId, &d));
  EXPECT_EQ(t.e.deleteScan(firstId).errorKey, "app.error.noScan");
  t.e.reset();
  EXPECT_TRUE(t.e.listing().get()->scans.empty());
  EXPECT_EQ(t.e.status().totalFrames, 0);
  EXPECT_TRUE(t.e.mergedCloud(0).points.empty());
}

TEST(EngineScans, OptimiseOnlyTheOpenScan) {
  SynthEngine t;
  TaskContext ctx;
  EXPECT_EQ(t.e.optimise(ctx).key, "app.error.noFrames");
  t.e.setPhase(EnginePhase::Scanning);
  t.walk(0, 16);
  t.e.setPhase(EnginePhase::Paused);
  ASSERT_TRUE(t.e.optimise(ctx).ok);
  ASSERT_TRUE(t.e.newScan().ok);
  EXPECT_EQ(t.e.optimise(ctx).key, "app.error.noFrames");  // the closed scan is final
  EXPECT_EQ(t.e.status().totalFrames, 16);
}

// The post-scan optimisation holds no engine lock: while it runs, the calls the GUI makes on every refresh (status, key frame
// view) return at once and the calls that would change the data are refused (a deadlock here would hang the test).
TEST(EngineScans, OptimiseDoesNotBlockTheEngine) {
  SynthEngine t;
  t.e.setPhase(EnginePhase::Scanning);
  t.walk(0, 16);
  t.e.setPhase(EnginePhase::Paused);
  TaskContext ctx;
  int observed = 0;
  bool allReturned = true;
  ctx.observer = [&](double, const std::string&) {
    ++observed;
    auto f = std::async(std::launch::async, [&] {
      const auto t0 = std::chrono::steady_clock::now();
      (void)t.e.status();
      t.e.setKeyFrameView(true);
      t.e.setKeyFrameView(false);
      const auto refused = t.e.newScan();
      EXPECT_FALSE(refused.ok);
      EXPECT_EQ(refused.errorKey, "app.error.dataBusy");
      EXPECT_TRUE(t.e.optimising());
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    });
    if (f.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
      allReturned = false;
      return;
    }
    EXPECT_LT(f.get(), 200.0);
  };
  const TaskOutcome o = t.e.optimise(ctx);
  ASSERT_TRUE(o.ok) << o.key;
  EXPECT_GE(observed, 2);
  EXPECT_TRUE(allReturned);
  EXPECT_FALSE(t.e.optimising());
  EXPECT_TRUE(t.e.newScan().ok);  // refusal only lasts as long as the optimisation
}

// Cancelling keeps the tracking poses exactly (the work happens on a copy), also when the cancel arrives mid-way.
TEST(EngineScans, CancelledOptimisationKeepsTrackingPoses) {
  SynthEngine t;
  t.e.setPhase(EnginePhase::Scanning);
  t.walk(0, 16);
  t.e.setPhase(EnginePhase::Paused);
  const auto before = t.e.mergedCloud(1.0);
  TaskContext ctx;
  ctx.observer = [&](double f, const std::string&) {
    if (f >= 0.02) ctx.requestCancel();
  };
  const TaskOutcome o = t.e.optimise(ctx);
  EXPECT_TRUE(o.cancelled);
  const auto after = t.e.mergedCloud(1.0);
  ASSERT_EQ(before.points.size(), after.points.size());
  for (size_t i = 0; i < before.points.size(); ++i) ASSERT_EQ((before.points[i] - after.points[i]).norm(), 0.f);
  EXPECT_FALSE(t.e.optimising());
}

TEST(I18n, ScanListKeysExistInBothLanguages) {
  jm::i18n::Translator en, hu;
  en.load(JM_I18N_DIR, "en");
  hu.load(JM_I18N_DIR, "hu");
  for (const char* k : {"app.error.noScan", "app.error.noSelection", "app.error.calibMissing", "app.error.calibFileMissing",
                        "app.info.calibRemembered", "app.info.scanFinished", "app.info.relocalised", "app.info.newScan",
                        "app.info.moved", "app.info.copied", "app.info.scanDeleted", "app.warn.firstFrame",
                        "app.status.firstFrame", "app.status.scans", "app.status.cameraActive", "app.status.cameraReplay",
                        "app.status.cameraOff", "app.summary.scan", "app.hint.lost", "app.hint.reviewCamera",
                        "app.panel.scans", "app.panel.frames", "app.scan.name", "app.scan.open", "app.scan.hidden",
                        "app.scan.item", "app.frame.item", "app.frame.key", "app.frames.selected", "app.btn.newScan",
                        "app.btn.deleteScan", "app.btn.moveToNew", "app.btn.copyToNew", "app.btn.selectAll",
                        "app.btn.invertSel", "app.chk.visible", "app.chk.keyOnly", "app.delete.title", "app.delete.text",
                        "app.settings.minFirstPoints"}) {
    EXPECT_TRUE(en.has(k)) << k;
    EXPECT_TRUE(hu.has(k)) << k;
  }
  EXPECT_NE(en.tr("app.error.calibMissing").find("--calib"), std::string::npos);
  EXPECT_NE(hu.tr("app.error.calibMissing").find("--calib"), std::string::npos);
}

// ---- replay: pause / continue with a recorded sequence ----
TEST(EngineScans, ReplayPauseAndContinueKeepsTheModel) {
  if (!fs::exists(kCalib) || !fs::exists(kSeq)) GTEST_SKIP() << "private fixtures missing";
  ScanEngine e;
  EngineConfig cfg;
  cfg.calibrationFile = kCalib;
  cfg.minFirstFramePoints = 200;  // the frog fixture is below the factory minimum (task 06/11)
  std::string err;
  ASSERT_TRUE(e.init(cfg, &err)) << err;
  e.setPhase(EnginePhase::Scanning);
  ASSERT_TRUE(e.start(makeReplaySource(kSeq, 20, true)).ok);
  ASSERT_TRUE(waitFor([&] { return e.status().fusedFrames >= 8; }, 30000ms));
  e.setPhase(EnginePhase::Paused);
  std::this_thread::sleep_for(300ms);  // let the frame in flight finish
  const int atPause = e.status().fusedFrames;
  const uint64_t decodedAtPause = e.status().decoded;
  std::this_thread::sleep_for(700ms);
  EXPECT_GT(e.status().decoded, decodedAtPause);  // the preview keeps running while paused
  EXPECT_EQ(e.status().fusedFrames, atPause);     // ... but nothing is fused
  e.setPhase(EnginePhase::Scanning);
  ASSERT_TRUE(waitFor([&] { return e.status().fusedFrames >= atPause + 8; }, 30000ms));
  e.setPhase(EnginePhase::Paused);
  e.stop();
  const auto l = e.listing().get();
  ASSERT_EQ(l->scans.size(), 1u);  // still one scan: the old model continues
  EXPECT_EQ(l->scans[0].frames, e.status().fusedFrames);
  EXPECT_GT(e.status().keyframes, 0);
}

// ---- project save / load through the engine (task 15) ----
#include "project/project.h"

TEST(EngineProject, SaveLoadIntoFreshEngineKeepsScansAndNewScanContinues) {
  SynthEngine t;
  t.e.setPhase(EnginePhase::Scanning);
  t.walk(0, 20);
  t.e.setPhase(EnginePhase::Paused);
  ASSERT_TRUE(t.e.newScan().ok);
  t.e.setPhase(EnginePhase::Scanning);
  t.walk(0, 16);
  t.e.setPhase(EnginePhase::Paused);
  const auto ids = t.e.listing().get();
  ASSERT_EQ(ids->scans.size(), 2u);
  t.e.setScanVisible(ids->scans[0].id, false);
  Eigen::Matrix4d tf = Eigen::Matrix4d::Identity();
  tf(0, 3) = 12.5;
  tf(1, 1) = std::cos(0.3), tf(1, 2) = -std::sin(0.3), tf(2, 1) = std::sin(0.3), tf(2, 2) = std::cos(0.3);
  t.e.setScanTransform(ids->scans[1].id, tf);
  const uint64_t revBefore = t.e.revision();

  fox::project::Project p;
  p.scans = t.e.snapshotScans(&p.nextScanId);
  ASSERT_EQ(p.scans.size(), 2u);
  EXPECT_EQ(p.scans[0].frames.size(), 20u);
  EXPECT_EQ(p.scans[1].frames.size(), 16u);
  EXPECT_EQ(t.e.revision(), revBefore);  // reading changes nothing
  const fs::path dir = fs::path(JM_TEST_TMP_DIR) / "engine-project" / "p.foxproj";
  fs::remove_all(dir.parent_path());
  ASSERT_TRUE(fox::project::save(dir.string(), p));

  fox::project::Project q;
  ASSERT_TRUE(fox::project::load(dir.string(), q));
  SynthEngine u;  // fresh engine
  ASSERT_TRUE(u.e.loadScans(std::move(q.scans), q.nextScanId).ok);
  EXPECT_EQ(u.e.status().totalFrames, 36);
  EXPECT_EQ(u.e.status().scanCount, 2);
  const auto l = u.e.listing().get();
  ASSERT_EQ(l->scans.size(), 2u);
  EXPECT_FALSE(l->scans[0].open);  // loaded scans are closed
  EXPECT_FALSE(l->scans[0].visible);
  EXPECT_TRUE(l->scans[1].transform == tf);
  EXPECT_EQ(l->scans[0].keyframes, ids->scans[0].keyframes);
  const auto again = u.e.snapshotScans();
  ASSERT_EQ(again.size(), 2u);
  for (size_t i = 0; i < 2; ++i)
    for (size_t k = 0; k < again[i].frames.size(); ++k) {
      EXPECT_TRUE(again[i].frames[k].pose == p.scans[i].frames[k].pose);
      EXPECT_EQ(again[i].frames[k].points.size(), p.scans[i].frames[k].points.size());
    }
  // Same merged cloud (hidden scan excluded in both).
  EXPECT_EQ(u.e.mergedCloud(0).points.size(), t.e.mergedCloud(0).points.size());

  // Scanning on after loading: a new scan starts, ids are not reused, the loaded scans are untouched.
  u.e.setPhase(EnginePhase::Scanning);
  u.walk(0, 16);
  u.e.setPhase(EnginePhase::Paused);
  EXPECT_EQ(u.e.status().totalFrames, 36 + 16);
  const auto l2 = u.e.listing().get();
  ASSERT_EQ(l2->scans.size(), 3u);
  EXPECT_TRUE(l2->scans[2].open);
  EXPECT_GT(l2->scans[2].id, l2->scans[1].id);
  EXPECT_EQ(l2->scans[0].frames, 20);
  // Loading is refused while scanning.
  u.e.setPhase(EnginePhase::Scanning);
  EXPECT_FALSE(u.e.loadScans({}, 1).ok);
}

TEST(EngineProject, LoadBeforeInitialisationSurvivesInit) {
  fox::app::ScanEngine e;  // no cameras yet (before the first Connect)
  std::vector<ScanData> scans(1);
  scans[0].id = 4;
  scans[0].frames.resize(2);
  for (auto& f : scans[0].frames) {
    f.points = {{0, 0, 300}, {1, 0, 300}};  // no normals / colors: the engine fills them in
  }
  ASSERT_TRUE(e.loadScans(std::move(scans), 1).ok);
  EXPECT_EQ(e.status().totalFrames, 2);
  EXPECT_EQ(e.mergedCloud(0).points.size(), 4u);
  EngineConfig cfg;
  cfg.offlineRefinement = false;
  const uint64_t rev = e.revision();
  ASSERT_TRUE(e.initSynthetic(cfg, fox::fusion::test::camLo(), fox::fusion::test::camHi()));
  EXPECT_EQ(e.status().totalFrames, 2);  // kept
  EXPECT_EQ(e.revision(), rev);
  int next = 0;
  e.snapshotScans(&next);
  EXPECT_EQ(next, 5);  // ids stay above the loaded ones
}

TEST(I18n, ProjectKeysExistInBothLanguages) {
  jm::i18n::Translator en, hu;
  en.load(JM_I18N_DIR, "en");
  hu.load(JM_I18N_DIR, "hu");
  for (const char* k : {"app.btn.saveProject", "app.btn.saveProjectAs", "app.btn.openProject", "app.btn.dontSave",
                        "app.task.saveProject", "app.task.openProject", "app.info.projectSaved", "app.info.projectOpened",
                        "app.info.projectCancelled", "app.project.untitled", "app.project.dialogSave",
                        "app.project.dialogOpen", "app.project.filter", "app.project.unsavedTitle",
                        "app.project.unsavedText", "app.project.noData", "project.stage.prepare", "project.stage.frames",
                        "project.stage.verify", "project.stage.cache", "project.stage.manifest", "project.stage.finish",
                        "project.error.io", "project.error.manifest", "project.error.corrupt", "project.error.newer",
                        "project.error.notProject", "project.error.invalid", "project.error.memory",
                        "project.error.internal"}) {
    EXPECT_TRUE(en.has(k)) << k;
    EXPECT_TRUE(hu.has(k)) << k;
  }
}
