// Integration of the turntable (task 16) and alignment (task 14) modules into the engine / app layer: synthetic scenes
// only (no cameras, no GUI).
#include <gtest/gtest.h>

#include <thread>

#include <cmath>
#include <random>

#include "app/engine.h"
#include "app/table_flow.h"
#include "settings/i18n.h"
#include "fusion/turntable.h"
#include "synth.h"
#include "synthetic.h"

using namespace fox::app;
using fox::fusion::Mat4;

namespace {
using V3 = Eigen::Vector3d;

// A tilted table (plane through c, normal n towards the camera) with a dome and an off-axis bump that ROTATES with the
// table; camera and background stay fixed, as with a real turntable in front of a fixed scanner.
struct RotatingTable {
  fox::fusion::test::Scene tex{7, 300, 420, true};
  V3 c{0, 0, 300};
  V3 n = V3(0, -std::sin(40 * M_PI / 180), -std::cos(40 * M_PI / 180)).normalized();
  V3 u, v;
  bool withObject = true;  // false = the empty table (quick init)
  RotatingTable() {
    u = n.cross(V3::UnitX()).normalized();
    v = n.cross(u);
  }
  double objectHeight(double a, double b) const {
    double h = 0;
    if (!withObject) return h;
    const double r2 = a * a + b * b, R = 38;
    if (r2 < R * R) h = 30 * std::sqrt(1 - r2 / (R * R));
    const double da = a - 22, db = b + 15, rb = 11;
    if (da * da + db * db < rb * rb) h = std::max(h, 38 * std::sqrt(1 - (da * da + db * db) / (rb * rb)));
    return h;
  }
  void rot(double a, double b, double theta, double& ra, double& rb) const {  // plane coords in the object frame
    ra = std::cos(theta) * a + std::sin(theta) * b;
    rb = -std::sin(theta) * a + std::cos(theta) * b;
  }
  double inside(const V3& p, double theta) const {
    const V3 d = p - c;
    const double h = d.dot(n);
    double ra, rb;
    rot(d.dot(u), d.dot(v), theta, ra, rb);
    const double oh = objectHeight(ra, rb);
    return std::max(-h, oh > 0 ? oh - h : -1e9);
  }
  void render(double thetaDeg, const fox::fusion::Camera& cam, cv::Mat& depth, cv::Mat& color) const {
    const double theta = thetaDeg * M_PI / 180;
    depth.create(cam.height, cam.width, CV_32F);
    color.create(cam.height, cam.width, CV_8UC3);
    for (int y = 0; y < cam.height; ++y)
      for (int x = 0; x < cam.width; ++x) {
        const V3 d((x - cam.cx) / cam.fx, (y - cam.cy) / cam.fy, 1.0);
        float z = 0;
        uint8_t g = 0;
        double prev = 100;
        for (double s = 102; s < 600; s += 2) {
          if (inside(s * d, theta) > 0) {
            double lo = prev, hi = s;
            for (int k = 0; k < 14; ++k) {
              const double m = 0.5 * (lo + hi);
              (inside(m * d, theta) > 0 ? hi : lo) = m;
            }
            const double sh = 0.5 * (lo + hi);
            const V3 p = sh * d;
            z = static_cast<float>(sh);
            const V3 q = p - c;
            double ra, rb;
            rot(q.dot(u), q.dot(v), theta, ra, rb);
            const bool onObject = q.dot(n) > 0.8;
            g = static_cast<uint8_t>(onObject ? tex.texture(ra * 1.7, rb * 1.7) : tex.texture(p.x(), p.y()));
            break;
          }
          prev = s;
        }
        depth.at<float>(y, x) = z;
        color.at<cv::Vec3b>(y, x) = cv::Vec3b(g, g, g);
      }
  }
  fox::fusion::FrameInput frame(double thetaDeg) const {
    fox::fusion::FrameInput in;
    render(thetaDeg, fox::fusion::test::camLo(), in.depthLo, in.colorLo);
    render(thetaDeg, fox::fusion::test::camHi(), in.depthHi, in.colorHi);
    return in;
  }
};

FrameCloud cloudOf(const fox::fusion::FrameInput& in) {
  FrameCloud c;
  const auto cam = fox::fusion::test::camLo();
  for (int y = 0; y < in.depthLo.rows; y += 2)
    for (int x = 0; x < in.depthLo.cols; x += 2) {
      const float z = in.depthLo.at<float>(y, x);
      if (z <= 0) continue;
      c.points.emplace_back(float((x - cam.cx) * z / cam.fx), float((y - cam.cy) * z / cam.fy), z);
      c.normals.emplace_back(0.f, 0.f, -1.f);
      c.colors.push_back(in.colorLo.at<cv::Vec3b>(y, x));
    }
  return c;
}

fox::fusion::TurntableParams tableParams() {
  fox::fusion::TurntableParams tp;
  tp.enabled = true;
  tp.radiusMm = 55;
  tp.tolUpMm = 3.0;  // the synthetic tests remove the table surface; the factory default keeps it (-5)
  return tp;
}

std::unique_ptr<ScanEngine> makeEngine(bool table, bool turntable) {
  auto e = std::make_unique<ScanEngine>();
  EngineConfig cfg;
  cfg.minFirstFramePoints = 100;
  cfg.liveEvery = 2;
  cfg.offlineRefinement = false;
  cfg.tableMode = table;
  cfg.turntable = tableParams();
  cfg.turntable.enabled = turntable;
  e->initSynthetic(cfg, fox::fusion::test::camLo(), fox::fusion::test::camHi());
  return e;
}

// Per-frame statistics of the stored cloud of frame 0 (scan frame = camera frame): height above the table plane.
struct Heights {
  size_t total = 0, below = 0, above = 0, outside = 0;
};
Heights heights(const RotatingTable& t, const std::vector<Eigen::Vector3f>& pts, const fox::fusion::TurntableParams& tp) {
  Heights h;
  for (const auto& p : pts) {
    const V3 d = p.cast<double>() - t.c;
    const double hh = d.dot(t.n);
    ++h.total;
    if (hh < tp.tolUpMm - 0.5) ++h.below;
    if (hh > 5) ++h.above;
    const V3 radial = d - hh * t.n;
    if (radial.norm() > tp.radiusMm + 0.5) ++h.outside;
  }
  return h;
}

ScanData firstScan(ScanEngine& e) {
  ScanData d;
  const auto l = e.listing().get();
  if (l && !l->scans.empty()) e.scanData(l->scans.front().id, &d);
  return d;
}
}  // namespace

TEST(EngineTurntable, PlaneFoundTableExcludedObjectKeptAndTracked) {
  const RotatingTable t;
  auto e = makeEngine(true, true);
  EXPECT_EQ(e->status().turntable, TurntableState::Searching);
  e->setPhase(EnginePhase::Scanning);
  int processed = 0;
  std::vector<fox::fusion::FrameInput> inputs;
  for (int i = 0; i < 10; ++i) {
    auto in = t.frame(3.0 * i);
    FrameCloud c = cloudOf(in);
    fox::fusion::TrackResult r;
    const bool ok = e->feedFrame(std::move(in), std::move(c), &r);
    if (i < 2) {
      EXPECT_FALSE(ok) << "frame " << i << " must be held back for the plane detection";
      EXPECT_EQ(e->status().turntable, TurntableState::Searching);
      EXPECT_EQ(e->status().turntableHeld, i + 1);
    }
    processed += ok ? 1 : 0;
  }
  const EngineStatus st = e->status();
  ASSERT_EQ(st.turntable, TurntableState::Active) << st.turntableReason;
  EXPECT_EQ(processed, 8);
  EXPECT_EQ(st.fusedFrames, 8);
  EXPECT_EQ(st.lostFrames, 0);
  const ScanData scan = firstScan(*e);
  ASSERT_EQ(scan.frames.size(), 8u);
  const Heights h = heights(t, scan.frames[0].points, tableParams());
  EXPECT_GT(h.above, 300u);  // the dome and the bump are there
  EXPECT_EQ(h.below, 0u);    // nothing on or below the plane
  EXPECT_EQ(h.outside, 0u);  // nothing outside the radius

  // Reference: the same frame without the constraint keeps the table (far more points).
  auto plain = makeEngine(true, false);
  EXPECT_EQ(plain->status().turntable, TurntableState::Off);
  plain->setPhase(EnginePhase::Scanning);
  auto in = t.frame(0);
  FrameCloud c = cloudOf(in);
  ASSERT_TRUE(plain->feedFrame(std::move(in), std::move(c)));
  EXPECT_GT(firstScan(*plain).frames[0].points.size(), 2 * scan.frames[0].points.size());
}

TEST(EngineTurntable, NoPlaneIsReportedRetriedAndCanBeSkipped) {
  auto e = makeEngine(true, true);
  e->setPhase(EnginePhase::Scanning);
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> uni(-100, 100);
  auto noise = [&] {  // a cloud without any dominant plane
    FrameCloud c;
    for (int i = 0; i < 4000; ++i) {
      c.points.emplace_back(uni(rng), uni(rng), 300 + uni(rng));
      c.normals.emplace_back(0.f, 0.f, -1.f);
      c.colors.emplace_back(100, 100, 100);
    }
    return c;
  };
  for (int i = 0; i < 3; ++i) EXPECT_FALSE(e->feedFrame({}, noise()));
  EXPECT_EQ(e->status().turntable, TurntableState::Failed);
  EXPECT_FALSE(e->status().turntableReason.empty());
  EXPECT_FALSE(e->status().turntableReason == "ok");
  EXPECT_EQ(e->status().fusedFrames, 0);
  for (int i = 0; i < 3; ++i) EXPECT_FALSE(e->feedFrame({}, noise()));  // retried, still held back
  EXPECT_EQ(e->status().turntable, TurntableState::Failed);

  e->continueWithoutTurntable();
  EXPECT_EQ(e->status().turntable, TurntableState::Skipped);
  const RotatingTable t;
  auto in = t.frame(0);
  FrameCloud c = cloudOf(in);
  EXPECT_TRUE(e->feedFrame(std::move(in), std::move(c)));  // the scan goes on, unconstrained
  EXPECT_EQ(e->status().fusedFrames, 1);
  EXPECT_GT(firstScan(*e).frames[0].points.size(), 1000u);
}

TEST(EngineTurntable, HandModeAndSettingsClearTheConstraint) {
  const RotatingTable t;
  auto e = makeEngine(true, true);
  e->setPhase(EnginePhase::Scanning);
  for (int i = 0; i < 4; ++i) {
    auto in = t.frame(3.0 * i);
    FrameCloud c = cloudOf(in);
    e->feedFrame(std::move(in), std::move(c));
  }
  ASSERT_EQ(e->status().turntable, TurntableState::Active);
  const int frames = e->status().fusedFrames;
  ASSERT_GT(frames, 0);

  e->setTurntableConfig(false, tableParams());  // hand mode
  EXPECT_EQ(e->status().turntable, TurntableState::Off);
  EXPECT_EQ(e->status().fusedFrames, frames);  // the open scan survives

  // Back to table mode: the plane is searched again (it was forgotten), and a new scan keeps the table when Off.
  e->setPhase(EnginePhase::Paused);
  ASSERT_TRUE(e->newScan().ok);
  e->setPhase(EnginePhase::Scanning);
  auto in = t.frame(0);
  FrameCloud c = cloudOf(in);
  ASSERT_TRUE(e->feedFrame(std::move(in), std::move(c)));
  const auto l = e->listing().get();
  ScanData d;
  e->scanData(l->scans.back().id, &d);
  EXPECT_GT(d.frames[0].points.size(), 1000u);  // table points present

  e->setPhase(EnginePhase::Paused);
  ASSERT_TRUE(e->newScan().ok);  // the open scan keeps its tracker until it is closed: the new config applies to the next scan
  e->setTurntableConfig(true, tableParams());
  EXPECT_EQ(e->status().turntable, TurntableState::Searching);
  e->setTurntableConfig(true, [] { auto p = tableParams(); p.enabled = false; return p; }());
  EXPECT_EQ(e->status().turntable, TurntableState::Off);
}

TEST(EngineTurntable, DeleteExcessDataOnClosedScansCancelAndErrors) {
  const RotatingTable t;
  // No plane known: refused with a message key, nothing changes.
  {
    auto e = makeEngine(true, false);
    TaskContext ctx;
    const TaskOutcome o = e->deleteExcessData({}, ctx);
    EXPECT_FALSE(o.ok);
    EXPECT_EQ(o.key, "app.error.noPlane");
  }
  auto e = makeEngine(true, true);
  e->setPhase(EnginePhase::Scanning);
  for (int i = 0; i < 3; ++i) {
    auto in = t.frame(0);
    FrameCloud c = cloudOf(in);
    e->feedFrame(std::move(in), std::move(c));
  }
  ASSERT_EQ(e->status().turntable, TurntableState::Active);
  e->setPhase(EnginePhase::Paused);

  // A loaded (unfiltered) closed scan with the whole scene in it; the plane of the session is still known.
  ScanData sd;
  sd.id = 5;
  ScanFrame f;
  FrameCloud all = cloudOf(t.frame(0));
  f.points = all.points;
  f.normals = all.normals;
  f.colors = all.colors;
  sd.frames.push_back(f);
  ASSERT_TRUE(e->loadScans({sd}, 6).ok);
  ASSERT_EQ(e->status().turntable, TurntableState::Active);

  {  // cancelled before it starts: untouched
    TaskContext ctx;
    ctx.requestCancel();
    const TaskOutcome o = e->deleteExcessData({5}, ctx);
    EXPECT_TRUE(o.cancelled);
    EXPECT_EQ(firstScan(*e).frames[0].points.size(), all.points.size());
  }
  {
    TaskContext ctx;
    const TaskOutcome o = e->deleteExcessData({99}, ctx);
    EXPECT_FALSE(o.ok);
    EXPECT_EQ(o.key, "app.error.noScan");
  }
  TaskContext ctx;
  const TaskOutcome o = e->deleteExcessData({5}, ctx);
  ASSERT_TRUE(o.ok) << o.key;
  EXPECT_EQ(o.key, "app.info.excessDeleted");
  const ScanData after = firstScan(*e);
  ASSERT_EQ(after.frames.size(), 1u);
  const Heights h = heights(t, after.frames[0].points, tableParams());
  size_t objectPoints = 0;  // what the constraint must keep: clearly above the plane and inside the radius
  for (const auto& p : all.points) {
    const V3 d = p.cast<double>() - t.c;
    const double hh = d.dot(t.n);
    if (hh > 4.0 && (d - hh * t.n).norm() < 54.0) ++objectPoints;
  }
  EXPECT_GT(objectPoints, 300u);
  EXPECT_LT(after.frames[0].points.size(), all.points.size() * 6 / 10);
  EXPECT_GE(after.frames[0].points.size(), objectPoints);  // the object is kept
  EXPECT_LE(after.frames[0].points.size(), objectPoints * 11 / 10);
  EXPECT_GT(h.above, 300u);
  EXPECT_EQ(h.below, 0u);
  EXPECT_EQ(h.outside, 0u);
  EXPECT_EQ(after.frames[0].normals.size(), after.frames[0].points.size());
  EXPECT_EQ(after.frames[0].colors.size(), after.frames[0].points.size());
  EXPECT_EQ(std::to_string(all.points.size() - after.frames[0].points.size()), o.args.at(0));
}

// ---- Table Scan quick init (A3 part 2b) ---------------------------------------------------------------------------------

namespace {
RotatingTable emptyTable() {
  RotatingTable t;
  t.withObject = false;
  return t;
}
void initFeed(ScanEngine& e, const RotatingTable& t, int n) {
  for (int i = 0; i < n; ++i) {
    const FrameCloud c = cloudOf(t.frame(0));
    e.feedInitFrame(&c.points);
  }
}
double angleDeg(const V3& a, const V3& b) { return std::acos(std::clamp(a.normalized().dot(b.normalized()), -1.0, 1.0)) * 180 / M_PI; }
}  // namespace

TEST(EngineTableInit, LearnsTheEmptyTableThenFiltersTheObjectScanFromTheFirstFrame) {
  const RotatingTable object;
  const RotatingTable empty = emptyTable();
  auto e = makeEngine(true, true);
  EXPECT_EQ(e->status().turntable, TurntableState::Searching);
  ASSERT_TRUE(e->startTableInit(5).ok);
  EXPECT_EQ(e->status().turntable, TurntableState::Initialising);
  EXPECT_EQ(e->status().initTarget, 5);
  initFeed(*e, empty, 4);
  EXPECT_EQ(e->status().turntable, TurntableState::Initialising);
  EXPECT_EQ(e->status().initCollected, 4);
  const auto t0 = std::chrono::steady_clock::now();
  initFeed(*e, empty, 1);  // completes the init: the plane fit runs inside this call
  const double fitMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  RecordProperty("lastInitFrameMs", std::to_string(fitMs));
  ASSERT_EQ(e->status().turntable, TurntableState::Active) << e->status().turntableReason;
  EXPECT_EQ(e->status().fusedFrames, 0);  // nothing was tracked or stored

  fox::app::edit::PlaneFit pf;
  ASSERT_TRUE(e->learnedTablePlane(-1, &pf));
  EXPECT_LT(angleDeg(pf.normal, empty.n), 2.0);
  EXPECT_LT(std::abs((pf.origin - empty.c).dot(empty.n)), 1.5);  // the plane passes through the table
  EXPECT_GT(pf.halfU, 10.0);
  EXPECT_GT(pf.halfV, 10.0);

  // Now the object is placed: the very first scan frame is already constrained (nothing held back).
  e->setPhase(EnginePhase::Scanning);
  int processed = 0;
  for (int i = 0; i < 8; ++i) {
    auto in = object.frame(3.0 * i);
    FrameCloud c = cloudOf(in);
    const bool ok = e->feedFrame(std::move(in), std::move(c));
    if (i == 0) EXPECT_TRUE(ok) << "the first scan frame must be processed (the plane is known)";
    processed += ok ? 1 : 0;
  }
  EXPECT_EQ(processed, 8);
  EXPECT_EQ(e->status().fusedFrames, 8);
  EXPECT_EQ(e->status().lostFrames, 0);
  const ScanData scan = firstScan(*e);
  ASSERT_EQ(scan.frames.size(), 8u);
  const Heights h = heights(object, scan.frames[0].points, tableParams());
  EXPECT_GT(h.above, 300u);
  EXPECT_EQ(h.below, 0u);
  EXPECT_EQ(h.outside, 0u);

  // The same plane in the scan frame (frame 0 is the camera frame) for the one-click table removal.
  fox::app::edit::PlaneFit sf;
  e->setPhase(EnginePhase::Paused);
  ASSERT_TRUE(e->learnedTablePlane(scan.id, &sf));
  EXPECT_LT(angleDeg(sf.normal, empty.n), 2.0);
}

TEST(EngineTableInit, FactoryFitAcceptsFewPointsAndDoesNotGiveUpOnFailedFrames) {
  // A dark table: most frames do not decode, a few noisy points on a tilted plane are all there is.
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> uni(-60, 60);
  std::uniform_real_distribution<float> noise(-0.3f, 0.3f);
  std::vector<Eigen::Vector3f> pts;
  for (int k = 0; k < 40; ++k) {
    const float x = uni(rng), y = uni(rng);
    pts.emplace_back(x, y, 320 + 0.3f * y + noise(rng));
  }
  auto feed = [&](ScanEngine& e) {
    e.feedInitFrame(&pts);
    for (int i = 0; i < 20; ++i) e.feedInitFrame(nullptr);  // decoder failures; 3 frames x 4 attempts = 12 is the limit
  };
  auto robust = makeEngine(true, true);
  ASSERT_TRUE(robust->startTableInit(3, false).ok);
  feed(*robust);
  EXPECT_EQ(robust->status().turntable, TurntableState::Failed);  // 40 points are below the 300-inlier rule
  auto factory = makeEngine(true, true);
  ASSERT_TRUE(factory->startTableInit(3, true).ok);
  feed(*factory);
  ASSERT_EQ(factory->status().turntable, TurntableState::Active) << factory->status().turntableReason;
  fox::app::edit::PlaneFit pf;
  ASSERT_TRUE(factory->learnedTablePlane(-1, &pf));
  EXPECT_LE(pf.normal.z(), 0);  // factory orientation
  EXPECT_LT(std::abs(pf.normal.y() / pf.normal.z() + 0.3), 0.03);  // the plane tilt is recovered (normal flipped to n.z <= 0)
  auto none = makeEngine(true, true);
  ASSERT_TRUE(none->startTableInit(3, true).ok);
  for (int i = 0; i < 20; ++i) none->feedInitFrame(nullptr);  // nothing decoded at all: still a failure (< 10 points)
  EXPECT_EQ(none->status().turntable, TurntableState::Failed);
}

TEST(EngineTableInit, FailureIsReportedRetriedAndTheSkipFlowStillWorks) {
  const RotatingTable empty = emptyTable();
  auto e = makeEngine(true, true);
  std::mt19937 rng(5);
  std::uniform_real_distribution<float> uni(-100, 100);
  ASSERT_TRUE(e->startTableInit(3).ok);
  for (int i = 0; i < 3; ++i) {  // a cloud without any flat surface
    std::vector<Eigen::Vector3f> pts;
    for (int k = 0; k < 4000; ++k) pts.emplace_back(uni(rng), uni(rng), 300 + uni(rng));
    e->feedInitFrame(&pts);
  }
  EXPECT_EQ(e->status().turntable, TurntableState::Failed);
  EXPECT_FALSE(e->status().turntableReason.empty());
  EXPECT_FALSE(e->learnedTablePlane(-1, nullptr));
  ASSERT_TRUE(e->startTableInit(3).ok);  // Retry
  EXPECT_EQ(e->status().turntable, TurntableState::Initialising);
  EXPECT_TRUE(e->status().turntableReason.empty());
  initFeed(*e, empty, 3);
  EXPECT_EQ(e->status().turntable, TurntableState::Active);
  EXPECT_TRUE(e->learnedTablePlane(-1, nullptr));

  // Failure then "continue without base plane".
  auto f = makeEngine(true, true);
  ASSERT_TRUE(f->startTableInit(2).ok);
  f->feedInitFrame(nullptr);
  f->feedInitFrame(nullptr);  // frames that fail to decode do not count ...
  EXPECT_EQ(f->status().turntable, TurntableState::Initialising);
  EXPECT_EQ(f->status().initCollected, 0);
  for (int i = 0; i < 6; ++i) f->feedInitFrame(nullptr);  // ... and the init gives up after 4 x target attempts
  EXPECT_EQ(f->status().turntable, TurntableState::Failed);
  EXPECT_EQ(f->status().turntableReason, "too_few_points");
  f->continueWithoutTurntable();
  EXPECT_EQ(f->status().turntable, TurntableState::Skipped);
}

TEST(EngineTableInit, CancelReinitialiseAndRefusals) {
  const RotatingTable empty = emptyTable();
  auto e = makeEngine(true, true);
  ASSERT_TRUE(e->startTableInit(4).ok);
  initFeed(*e, empty, 2);
  e->cancelTableInit();
  EXPECT_EQ(e->status().turntable, TurntableState::Searching);
  initFeed(*e, empty, 4);  // frames after the cancel are ignored
  EXPECT_EQ(e->status().turntable, TurntableState::Searching);

  ASSERT_TRUE(e->startTableInit(4).ok);
  initFeed(*e, empty, 4);
  ASSERT_EQ(e->status().turntable, TurntableState::Active);
  // The plane survives a scan reset and a new scan (the camera and the table do not move) ...
  e->reset();
  EXPECT_EQ(e->status().turntable, TurntableState::Active);
  ASSERT_TRUE(e->newScan().ok);
  EXPECT_EQ(e->status().turntable, TurntableState::Active);
  // ... and "Re-initialise" forgets it.
  e->resetTableInit();
  EXPECT_EQ(e->status().turntable, TurntableState::Searching);
  EXPECT_FALSE(e->learnedTablePlane(-1, nullptr));
  ASSERT_TRUE(e->startTableInit(4).ok);
  initFeed(*e, empty, 4);
  EXPECT_EQ(e->status().turntable, TurntableState::Active);

  // Refusals: while scanning, with frames in the open scan, hand mode / base plane off.
  e->setPhase(EnginePhase::Scanning);
  EXPECT_EQ(e->startTableInit(4).errorKey, "app.error.notNow");
  const RotatingTable object;
  auto in = object.frame(0);
  FrameCloud c = cloudOf(in);
  ASSERT_TRUE(e->feedFrame(std::move(in), std::move(c)));
  e->setPhase(EnginePhase::Paused);
  EXPECT_EQ(e->startTableInit(4).errorKey, "app.error.notNow");
  e->setTurntableConfig(false, tableParams());  // hand mode
  EXPECT_EQ(e->startTableInit(4).errorKey, "app.error.tableInitOff");
  auto off = makeEngine(true, false);
  EXPECT_EQ(off->startTableInit(4).errorKey, "app.error.tableInitOff");
}

TEST(EngineTableInit, ProgressCountsOnlyDecodedFramesAndDefaultsToTheConfiguredCount) {
  const RotatingTable empty = emptyTable();
  auto e = std::make_unique<ScanEngine>();
  EngineConfig cfg;
  cfg.tableMode = true;
  cfg.turntable = tableParams();
  cfg.turntableInitFrames = 6;
  e->initSynthetic(cfg, fox::fusion::test::camLo(), fox::fusion::test::camHi());
  ASSERT_TRUE(e->startTableInit().ok);
  EXPECT_EQ(e->status().initTarget, 6);
  initFeed(*e, empty, 5);
  EXPECT_EQ(e->status().initCollected, 5);
  EXPECT_EQ(e->status().turntable, TurntableState::Initialising);
  initFeed(*e, empty, 1);
  EXPECT_EQ(e->status().turntable, TurntableState::Active);
}

TEST(TableFlow, ButtonStepsFollowSessionAndEngineState) {
  TableFlowInput in;
  in.mode = ScanMode::Table;
  in.wanted = true;
  auto step = [&](Phase p, TurntableState t, int scans = 0) {
    in.phase = p;
    in.turntable = t;
    in.scanCount = scans;
    return tableFlow(in);
  };
  EXPECT_EQ(step(Phase::Disconnected, TurntableState::Searching).step, TableStep::Off);
  EXPECT_EQ(step(Phase::Connecting, TurntableState::Searching).step, TableStep::Off);
  EXPECT_EQ(step(Phase::Preview, TurntableState::Searching).step, TableStep::NeedInit);
  EXPECT_EQ(step(Phase::Preview, TurntableState::Initialising).step, TableStep::Initialising);
  EXPECT_EQ(step(Phase::Preview, TurntableState::Failed).step, TableStep::InitFailed);
  EXPECT_FALSE(step(Phase::Preview, TurntableState::Failed).canScan);
  EXPECT_FALSE(step(Phase::Preview, TurntableState::Searching).canScan);
  TableFlow r = step(Phase::Preview, TurntableState::Active, 0);
  EXPECT_EQ(r.step, TableStep::Ready);
  EXPECT_TRUE(r.canScan);
  EXPECT_EQ(r.scanNumber, 1);
  EXPECT_EQ(step(Phase::Review, TurntableState::Active, 1).scanNumber, 2);   // next scan after a finished one
  EXPECT_EQ(step(Phase::Paused, TurntableState::Active, 2).scanNumber, 2);   // continuing the open scan
  r = step(Phase::Preview, TurntableState::Skipped, 0);
  EXPECT_EQ(r.step, TableStep::Ready);
  EXPECT_TRUE(r.skipped);
  EXPECT_EQ(step(Phase::Scanning, TurntableState::Active, 0).step, TableStep::Scanning);
  EXPECT_EQ(step(Phase::Optimising, TurntableState::Active, 1).step, TableStep::Off);
  in.mode = ScanMode::Hand;
  EXPECT_EQ(step(Phase::Preview, TurntableState::Searching).step, TableStep::Off);
  in.mode = ScanMode::Table;
  in.wanted = false;
  EXPECT_EQ(step(Phase::Preview, TurntableState::Off).step, TableStep::Off);
}

TEST(I18n, TurntableKeysExistInBothLanguages) {
  jm::i18n::Translator en, hu;
  en.load(JM_I18N_DIR, "en");
  hu.load(JM_I18N_DIR, "hu");
  std::vector<std::string> keys;
  for (TurntableState s : {TurntableState::Off, TurntableState::Searching, TurntableState::Active, TurntableState::Failed,
                           TurntableState::Skipped, TurntableState::Initialising})
    keys.push_back(turntableStateKey(s));
  for (fox::fusion::BasePlaneStatus s :
       {fox::fusion::BasePlaneStatus::TooFewPoints, fox::fusion::BasePlaneStatus::NoPlane,
        fox::fusion::BasePlaneStatus::TooFewInliers, fox::fusion::BasePlaneStatus::LineDegenerate,
        fox::fusion::BasePlaneStatus::EdgeOn, fox::fusion::BasePlaneStatus::ObjectBelow})
    keys.push_back(turntableReasonKey(fox::fusion::basePlaneStatusName(s)));
  for (const char* k : {"app.warn.turntableFailed", "app.info.turntableFound", "app.info.turntableSkipped", "app.btn.deleteExcess",
                        "app.btn.continueNoPlane", "app.excess.title", "app.excess.text", "app.info.excessDeleted",
                        "app.error.noPlane", "app.stage.deleteExcess", "app.task.deleteExcess", "app.settings.turntable",
                        "app.settings.turntableEnable", "app.settings.tolUp", "app.settings.tolDown", "app.settings.radius",
                        "app.error.tableInitOff", "studio.btn.initial", "studio.btn.initialing", "studio.btn.retryInit",
                        "studio.tip.counter", "studio.hint.title.table", "studio.hint.table.init", "studio.hint.table.initialising",
                        "studio.hint.table.ready", "studio.hint.table.failed", "studio.hint.table.skipped", "studio.info.tableInitStarted",
                        "studio.info.tableInitDone", "studio.warn.tableInitFailed", "studio.info.tableInitCancelled",
                        "studio.error.initFirst", "studio.act.reinit", "studio.act.skipPlane", "studio.act.removeTable",
                        "studio.tip.removeTable", "studio.hint.table.remove", "studio.info.tableRemoved", "studio.error.noTablePlane"})
    keys.push_back(k);
  for (const auto& k : keys) {
    EXPECT_TRUE(en.has(k)) << k;
    EXPECT_TRUE(hu.has(k)) << k;
  }
}

// ---------------------------------------------------------------- alignment (task 14)

namespace {
namespace at = fox::align::testing;

const at::Model& blob() {
  static const at::Model m = at::makeModel(20000);
  return m;
}

// Engine holding one closed scan per view (the view's cloud in the scan's own frame, one frame, identity pose).
struct AlignFixture {
  std::unique_ptr<ScanEngine> e = makeEngine(false, false);
  std::vector<at::View> views;
  explicit AlignFixture(const std::vector<double>& azimuthDeg, unsigned seed = 5) {
    std::mt19937 rng(seed);
    std::vector<ScanData> scans;
    for (size_t i = 0; i < azimuthDeg.size(); ++i) {
      views.push_back(at::makeView(blob(), {at::dirAt(azimuthDeg[i]), 0.2}, rng, 0.3, 0.01));
      ScanData sd;
      sd.id = int(i) + 1;
      ScanFrame f;
      f.points = views.back().scan.points;
      f.normals = views.back().scan.normals;
      f.colors.assign(f.points.size(), cv::Vec3b(150, 150, 150));
      sd.frames.push_back(std::move(f));
      scans.push_back(std::move(sd));
    }
    EXPECT_TRUE(e->loadScans(std::move(scans), int(azimuthDeg.size()) + 1).ok);
  }
  Mat4 transformOf(int id) const {
    ScanData d;
    EXPECT_TRUE(e->scanData(id, &d));
    return d.transform;
  }
};
}  // namespace

TEST(EngineAlign, AutoAlignWritesTransformsAndUndoRestoresThem) {
  AlignFixture fx({0, 50, 100});
  // A non-trivial reference transform: the others must end up in the reference's world position.
  Mat4 Tref = Mat4::Identity();
  Tref.topLeftCorner<3, 3>() = Eigen::AngleAxisd(0.4, Eigen::Vector3d(1, 2, 3).normalized()).toRotationMatrix();
  Tref.topRightCorner<3, 1>() = Eigen::Vector3d(30, -20, 10);
  ASSERT_TRUE(fx.e->setScanTransform(1, Tref).ok);
  EXPECT_FALSE(fx.e->canUndoAlign());

  TaskContext ctx;
  AlignReport rep;
  const TaskOutcome o = fx.e->alignToReference(1, {}, &rep, ctx);
  ASSERT_TRUE(o.ok) << o.key;
  ASSERT_EQ(rep.items.size(), 2u);
  EXPECT_EQ(rep.reference, 1);
  EXPECT_EQ(rep.alignedCount(), 2);
  EXPECT_GE(rep.voxel, 1.5);
  EXPECT_EQ(fx.transformOf(1), Tref);  // the reference does not move
  for (const AlignItem& it : rep.items) {
    EXPECT_TRUE(it.aligned) << it.status.key;
    EXPECT_GT(it.overlap, 0.3);
    EXPECT_GT(it.rmse, 0.0);
    EXPECT_LT(it.rmse, 2.0);
    const int i = it.scanId - 1;
    const at::Err err = at::poseError(Tref.inverse() * fx.transformOf(it.scanId), fx.views[0].pose, fx.views[i].pose, blob());
    EXPECT_LT(err.rotDeg, 2.0) << it.scanId;
    EXPECT_LT(err.rmsMm, 3.0) << it.scanId;
  }
  ASSERT_TRUE(fx.e->canUndoAlign());
  ASSERT_TRUE(fx.e->undoAlign().ok);
  EXPECT_EQ(fx.transformOf(2), Mat4::Identity());
  EXPECT_EQ(fx.transformOf(3), Mat4::Identity());
  EXPECT_EQ(fx.transformOf(1), Tref);
  EXPECT_FALSE(fx.e->canUndoAlign());
  EXPECT_EQ(fx.e->undoAlign().errorKey, "app.error.noUndo");
}

TEST(EngineAlign, AlignIsOneHistoryEntryWithExactUndoRedoAndMergedCloudUsesIt) {
  AlignFixture fx({0, 50});
  const size_t n0 = fx.e->undoLabels().size();
  const fox::exp::PointSet before = fx.e->mergedCloud(0);
  TaskContext ctx;
  AlignReport rep;
  ASSERT_TRUE(fx.e->alignToReference(1, {}, &rep, ctx).ok);
  ASSERT_EQ(rep.alignedCount(), 1);
  const Mat4 aligned = fx.transformOf(2);
  ASSERT_NE(aligned, Mat4::Identity());
  ASSERT_EQ(fx.e->undoLabels().size(), n0 + 1);
  EXPECT_EQ(fx.e->undoLabels().front(), "studio.edit.align");
  EXPECT_TRUE(fx.e->canUndoEdit());
  // The merged cloud (export / Fusion input) holds the scan at its aligned position.
  const fox::exp::PointSet merged = fx.e->mergedCloud(0);
  ASSERT_EQ(merged.points.size(), before.points.size());
  const size_t n1 = fx.views[0].scan.points.size();
  const Eigen::Vector3d p0 = fx.views[1].scan.points[0].cast<double>();
  const Eigen::Vector3d expect = aligned.topLeftCorner<3, 3>() * p0 + aligned.topRightCorner<3, 1>();
  EXPECT_LT((merged.points[n1].cast<double>() - expect).norm(), 1e-3);
  EXPECT_GT((before.points[n1] - merged.points[n1]).norm(), 0.1f);
  // Ctrl+Z / Ctrl+Y restore the transforms bit-exactly.
  ASSERT_TRUE(fx.e->undoEdit().ok);
  EXPECT_EQ(fx.transformOf(2), Mat4::Identity());
  EXPECT_EQ(fx.e->mergedCloud(0).points, before.points);
  ASSERT_TRUE(fx.e->redoEdit().ok);
  EXPECT_EQ(fx.transformOf(2), aligned);
  EXPECT_EQ(fx.e->mergedCloud(0).points, merged.points);
  ASSERT_TRUE(fx.e->undoEdit().ok);
  EXPECT_EQ(fx.transformOf(2), Mat4::Identity());
}

TEST(EngineAlign, FailingScanKeepsItsTransformAndIsReported) {
  AlignFixture fx({0, 50, 180});  // the third scan sees the opposite side: no overlap
  TaskContext ctx;
  AlignReport rep;
  const TaskOutcome o = fx.e->alignToReference(1, {}, &rep, ctx);
  ASSERT_TRUE(o.ok) << o.key;  // one scan failing is not an error of the run
  ASSERT_EQ(rep.items.size(), 2u);
  EXPECT_TRUE(rep.items[0].aligned);
  EXPECT_FALSE(rep.items[1].aligned);
  EXPECT_TRUE(rep.items[1].status.key == "align.error.lowOverlap" || rep.items[1].status.key == "align.error.noMatch")
      << rep.items[1].status.key;
  EXPECT_NE(fx.transformOf(2), Mat4::Identity());
  EXPECT_EQ(fx.transformOf(3), Mat4::Identity());
  fx.e->undoAlign();
  EXPECT_EQ(fx.transformOf(2), Mat4::Identity());
}

TEST(EngineAlign, ErrorPathsAndCancel) {
  AlignFixture fx({0, 50});
  AlignReport rep;
  {
    TaskContext ctx;
    EXPECT_EQ(fx.e->alignToReference(42, {}, &rep, ctx).key, "app.error.noScan");
  }
  {
    TaskContext ctx;
    EXPECT_EQ(fx.e->alignToReference(1, {1}, &rep, ctx).key, "app.error.alignNeedTwo");  // only the reference
  }
  {
    ASSERT_TRUE(fx.e->setScanVisible(2, false).ok);
    TaskContext ctx;
    EXPECT_EQ(fx.e->alignToReference(1, {}, &rep, ctx).key, "app.error.alignNeedTwo");  // the other scan is hidden
    ASSERT_TRUE(fx.e->setScanVisible(2, true).ok);
  }
  {
    TaskContext ctx;
    ctx.requestCancel();
    const TaskOutcome o = fx.e->alignToReference(1, {}, &rep, ctx);
    EXPECT_TRUE(o.cancelled);
    EXPECT_EQ(fx.transformOf(2), Mat4::Identity());
    EXPECT_FALSE(fx.e->canUndoAlign());
  }
  {  // not while scanning
    fx.e->setPhase(EnginePhase::Scanning);
    TaskContext ctx;
    EXPECT_EQ(fx.e->alignToReference(1, {}, &rep, ctx).key, "app.error.notNow");
    fx.e->setPhase(EnginePhase::Paused);
  }
  {  // the open scan cannot take part: close it first
    fx.e->setPhase(EnginePhase::Scanning);
    fox::fusion::test::Scene scene(7, 300, 420);
    auto in = scene.frame(fox::fusion::test::makePose(0, 0, 0, 0, 0, 0));
    FrameCloud c = cloudOf(in);
    ASSERT_TRUE(fx.e->feedFrame(std::move(in), std::move(c)));
    fx.e->setPhase(EnginePhase::Paused);
    const auto l = fx.e->listing().get();
    int openId = -1;
    for (const auto& s : l->scans) openId = s.open ? s.id : openId;
    ASSERT_GT(openId, 0);
    TaskContext ctx;
    EXPECT_EQ(fx.e->alignToReference(1, {}, &rep, ctx).key, "app.error.alignOpen");
    ASSERT_TRUE(fx.e->newScan().ok);  // closing it makes it an ordinary closed scan
    EXPECT_EQ(fx.e->listing().get()->scans.size(), 3u);
  }
  // Scan edits with unknown ids change nothing.
  EXPECT_FALSE(fx.e->setScanTransforms({{1, Mat4::Identity()}, {99, Mat4::Identity()}}, true).ok);
  EXPECT_FALSE(fx.e->canUndoAlign());
}

TEST(EngineAlign, ManualAlignFromMarkerPairsAndErrors) {
  AlignFixture fx({0, 60});
  const auto& m = blob();
  // Four spread model points seen in both scans: src = scan 2's coordinates, dst = scan 1's.
  std::vector<fox::align::MarkerPair> pairs;
  for (size_t k : {100u, 5000u, 9000u, 15000u}) {
    const Eigen::Vector3d p = m.pts[k];
    const Mat4& G0 = fx.views[0].pose;
    const Mat4& G1 = fx.views[1].pose;
    pairs.push_back({(G1.topLeftCorner<3, 3>() * p + G1.topRightCorner<3, 1>()),
                     (G0.topLeftCorner<3, 3>() * p + G0.topRightCorner<3, 1>())});
  }
  for (bool refine : {false, true}) {
    TaskContext ctx;
    ManualAlignReport rep;
    const TaskOutcome o = fx.e->alignByMarkers(2, 1, pairs, refine, &rep, ctx);
    ASSERT_TRUE(o.ok) << o.key;
    EXPECT_LT(rep.pairRms, 1e-3);
    const at::Err err = at::poseError(fx.transformOf(2), fx.views[0].pose, fx.views[1].pose, m);
    EXPECT_LT(err.rotDeg, 0.5) << "refine " << refine;
    EXPECT_LT(err.rmsMm, 1.0) << "refine " << refine;
    EXPECT_EQ(rep.icpUsed, refine && rep.icpUsed);  // ICP may be dropped when it loses overlap
    ASSERT_TRUE(fx.e->undoAlign().ok);
    EXPECT_EQ(fx.transformOf(2), Mat4::Identity());
  }
  TaskContext ctx;
  ManualAlignReport rep;
  std::vector<fox::align::MarkerPair> two(pairs.begin(), pairs.begin() + 2);
  EXPECT_EQ(fx.e->alignByMarkers(2, 1, two, false, &rep, ctx).key, "align.error.tooFewPairs");
  std::vector<fox::align::MarkerPair> line;
  for (int i = 0; i < 4; ++i) line.push_back({Eigen::Vector3d(i * 10.0, 0, 0), Eigen::Vector3d(i * 10.0, 5, 0)});
  EXPECT_EQ(fx.e->alignByMarkers(2, 1, line, false, &rep, ctx).key, "align.error.collinear");
  EXPECT_EQ(fx.e->alignByMarkers(2, 2, pairs, false, &rep, ctx).key, "app.error.alignNeedTwo");
  EXPECT_EQ(fx.e->alignByMarkers(7, 1, pairs, false, &rep, ctx).key, "app.error.noScan");
  EXPECT_FALSE(fx.e->canUndoAlign());
  EXPECT_EQ(fx.transformOf(2), Mat4::Identity());
}

TEST(EngineAlign, WorldPointsAndMarkerText) {
  AlignFixture fx({0, 60});
  Mat4 T = Mat4::Identity();
  T.topRightCorner<3, 1>() = Eigen::Vector3d(10, 20, 30);
  ASSERT_TRUE(fx.e->setScanTransform(2, T).ok);
  fox::exp::PointSet a, b;
  ASSERT_TRUE(fx.e->scanWorldPoints(2, &a));
  ASSERT_TRUE(fx.e->scanWorldPoints(1, &b));
  EXPECT_FALSE(fx.e->scanWorldPoints(99, &a));
  ASSERT_FALSE(a.points.empty());
  ASSERT_EQ(a.points.size(), a.normals.size());
  // The cached voxel-filtered cloud is in scan coordinates, the world cloud shifted by the transform.
  Eigen::Vector3f ca = Eigen::Vector3f::Zero(), cb = Eigen::Vector3f::Zero();
  for (const auto& p : a.points) ca += p / float(a.points.size());
  ScanData d;
  fx.e->setScanTransform(2, Mat4::Identity());
  fox::exp::PointSet a0;
  ASSERT_TRUE(fx.e->scanWorldPoints(2, &a0));
  for (const auto& p : a0.points) cb += p / float(a0.points.size());
  EXPECT_NEAR((ca - cb - Eigen::Vector3f(10, 20, 30)).norm(), 0.0, 1e-3);

  std::vector<fox::align::MarkerPair> pairs;
  const std::string text = "# comment\n1 2 3, 4 5 6\n\n7;8;9 10 11 12\n";
  ASSERT_TRUE(parseMarkerPairs(text, &pairs).ok);
  ASSERT_EQ(pairs.size(), 2u);
  EXPECT_EQ(pairs[0].src, Eigen::Vector3d(1, 2, 3));
  EXPECT_EQ(pairs[1].dst, Eigen::Vector3d(10, 11, 12));
  std::vector<fox::align::MarkerPair> again;
  ASSERT_TRUE(parseMarkerPairs(formatMarkerPairs(pairs), &again).ok);
  ASSERT_EQ(again.size(), 2u);
  EXPECT_NEAR((again[1].src - pairs[1].src).norm(), 0.0, 1e-9);
  for (const char* bad : {"1 2 3 4 5\n", "1 2 3 4 5 6 7\n", "1 2 3 4 5 x\n", "1 2 3\n4 5 6 7 8 9\n", "nan 2 3 4 5 6\n"}) {
    const auto st = parseMarkerPairs(bad, &pairs);
    EXPECT_FALSE(st.ok) << bad;
    EXPECT_EQ(st.key, "app.align.parseError");
    EXPECT_EQ(st.args.size(), 1u);
  }
  EXPECT_EQ(parseMarkerPairs("1 2 3\n4 5 6 7 8 9\n", &pairs).args.at(0), "1");
  EXPECT_TRUE(parseMarkerPairs("", &pairs).ok);
  EXPECT_TRUE(pairs.empty());
}

TEST(EngineAlign, ParametersScaleWithTheObject) {
  fox::exp::PointSet small, big;
  small.points = {{0, 0, 0}, {27, 25, 23}};
  big.points = {{0, 0, 0}, {400, 300, 300}};
  const auto ps = alignParamsFor(small), pb = alignParamsFor(big);
  EXPECT_NEAR(ps.voxel, 1.81, 0.01);  // diagonal 43.4 mm / 24
  EXPECT_DOUBLE_EQ(ps.delta, ps.voxel / 2);
  EXPECT_DOUBLE_EQ(pb.voxel, 10.0);  // factory value for big objects
}

TEST(I18n, AlignKeysExistInBothLanguages) {
  jm::i18n::Translator en, hu;
  en.load(JM_I18N_DIR, "en");
  hu.load(JM_I18N_DIR, "hu");
  for (const char* k : {"app.error.alignOpen", "app.error.alignNeedTwo", "app.error.noUndo", "app.panel.align", "app.btn.align",
                        "app.btn.undoAlign", "app.btn.alignManual", "app.btn.finishPick", "app.btn.close", "app.task.align",
                        "app.task.alignManual", "app.info.alignScan", "app.warn.alignScanFailed", "app.info.alignDone",
                        "app.info.alignManualDone", "app.info.alignManualIcp", "app.info.alignUndone", "app.info.pickStart",
                        "app.info.pickAdded", "app.align.parseError", "app.align.manual.title", "app.align.manual.help",
                        "app.align.manual.source", "app.align.manual.count", "app.align.manual.typed", "app.align.manual.refine",
                        "app.align.manual.add", "app.align.manual.pick", "app.align.manual.clear", "app.align.manual.run",
                        "align.error.lowOverlap", "align.error.noMatch", "align.error.tooFewPairs", "align.error.collinear"}) {
    EXPECT_TRUE(en.has(k)) << k;
    EXPECT_TRUE(hu.has(k)) << k;
  }
}

// ---- live view like the factory (re/notes/live_view.md)

TEST(LiveView, StateTextsColoursAndDepthRule) {
  jm::i18n::Translator en, hu;
  en.load(JM_I18N_DIR, "en");
  hu.load(JM_I18N_DIR, "hu");
  for (SlamState s : {SlamState::Excellent, SlamState::OutOfSight, SlamState::LostTracking, SlamState::TooFar, SlamState::TooClose}) {
    EXPECT_TRUE(en.has(slamStateKey(s))) << slamStateKey(s);
    EXPECT_TRUE(hu.has(slamStateKey(s))) << slamStateKey(s);
  }
  EXPECT_EQ(en.tr("app.slam.excellent"), "Excellent");
  EXPECT_EQ(en.tr("app.slam.outOfSight"), "Out of Sight");
  EXPECT_EQ(en.tr("app.slam.tooFar"), "Too Far");
  EXPECT_EQ(en.tr("app.slam.tooClose"), "Too Close");
  EXPECT_NE(en.tr("app.slam.lost").find("previously scanned area"), std::string::npos);
  EXPECT_EQ(static_cast<int>(SlamState::TooClose), 4);
  EXPECT_EQ(slamStateColor(SlamState::Excellent), (Rgb8{106, 136, 255}));
  for (SlamState s : {SlamState::OutOfSight, SlamState::LostTracking, SlamState::TooFar, SlamState::TooClose})
    EXPECT_EQ(slamStateColor(s), (Rgb8{255, 26, 168}));
  EXPECT_EQ(kNewestFrameColor, (Rgb8{55, 255, 55}));
  EXPECT_EQ(kUniformFrameColor, (Rgb8{0, 118, 170}));
  EXPECT_GT(kNewestFramePointSize, kOldFramePointSize);

  // Range 250..400 mm: far above 400 - 37.5 = 362.5, near below 250 + 37.5 = 287.5.
  EXPECT_EQ(depthState(320, 250, 400), SlamState::Excellent);
  EXPECT_EQ(depthState(362.0, 250, 400), SlamState::Excellent);
  EXPECT_EQ(depthState(363.0, 250, 400), SlamState::TooFar);
  EXPECT_EQ(depthState(287.0, 250, 400), SlamState::TooClose);
  EXPECT_EQ(depthState(288.0, 250, 400), SlamState::Excellent);
  EXPECT_EQ(depthState(0, 250, 400), SlamState::Excellent);  // no points: no evidence
  EXPECT_NEAR(meanDepth({{0, 0, 300}, {0, 0, 340}}), 320.0, 1e-9);
  EXPECT_EQ(meanDepth({}), 0.0);
}

TEST(LiveView, KeyFrameRuleAndRingCaps) {
  EXPECT_TRUE(isViewKeyFrame(0));
  EXPECT_FALSE(isViewKeyFrame(4));
  EXPECT_TRUE(isViewKeyFrame(5));
  EXPECT_TRUE(isViewKeyFrame(40));
  EXPECT_FALSE(isViewKeyFrame(-5));
  EXPECT_TRUE(frameVisible(3, false));
  EXPECT_FALSE(frameVisible(3, true));
  EXPECT_TRUE(frameVisible(10, true));

  LiveFrameRing ring;
  auto mk = [](int idx, size_t n) {
    auto f = std::make_shared<LiveFrame>();
    f->index = idx;
    f->points.assign(n, Eigen::Vector3f::Zero());
    return f;
  };
  for (int i = 0; i < 10; ++i) ring.push(mk(i, 100));
  EXPECT_EQ(ring.size(), 10u);
  EXPECT_EQ(ring.points(), 1000u);
  auto out = ring.retire(6, 10000);  // frame cap
  ASSERT_EQ(out.size(), 4u);
  EXPECT_EQ(out.front()->index, 0);
  EXPECT_EQ(ring.frames().front()->index, 4);
  out = ring.retire(6, 350);  // point cap: 3 frames of 100 points fit
  EXPECT_EQ(ring.size(), 3u);
  EXPECT_EQ(ring.frames().back()->index, 9);
  out = ring.retire(6, 1);  // the newest frame always stays
  EXPECT_EQ(ring.size(), 1u);
  EXPECT_EQ(ring.frames().front()->index, 9);
}

TEST(LiveView, EngineKeepsRecentFramesSeparateAndShowsKeyFramesAfterTheScan) {
  const RotatingTable t;
  auto e = std::make_unique<ScanEngine>();
  EngineConfig cfg;
  cfg.minFirstFramePoints = 100;
  cfg.liveEvery = 3;
  cfg.liveFrames = 6;
  cfg.offlineRefinement = false;
  e->initSynthetic(cfg, fox::fusion::test::camLo(), fox::fusion::test::camHi());
  e->setPhase(EnginePhase::Scanning);
  int fed = 0;
  double maxMs = 0;
  for (int i = 0; i < 24; ++i) {
    auto in = t.frame(2.0 * i);
    FrameCloud c = cloudOf(in);
    const auto t0 = std::chrono::steady_clock::now();
    if (e->feedFrame(std::move(in), std::move(c))) ++fed;
    maxMs = std::max(maxMs, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    const auto m = e->model().get();
    ASSERT_NE(m, nullptr);
    if (m->base && fed > 0) {
      // Never more than liveFrames + liveEvery separate frames; indices are contiguous and end at the newest frame.
      EXPECT_LE(m->recent.size(), static_cast<size_t>(cfg.liveFrames + cfg.liveEvery));
      ASSERT_FALSE(m->recent.empty());
      EXPECT_EQ(m->recent.back()->index, fed - 1);
      for (size_t k = 1; k < m->recent.size(); ++k) EXPECT_EQ(m->recent[k]->index, m->recent[k - 1]->index + 1);
      EXPECT_FALSE(m->recent.back()->points.empty());
    }
  }
  ASSERT_EQ(fed, 24);
  const auto live = e->model().get();
  // Older frames were merged into the base exactly when they left the recent list: base + recent cover every frame.
  EXPECT_GT(live->base->points.size(), 0u);
  EXPECT_EQ(live->recent.front()->index + static_cast<int>(live->recent.size()), fed);
  EXPECT_FALSE(live->keyFramesOnly);

  e->setPhase(EnginePhase::Paused);
  const size_t allPoints = [&] {
    const auto m = e->model().get();
    size_t n = m->base->points.size();
    for (const auto& f : m->recent) n += f->points.size();
    return n;
  }();
  // The model is rebuilt on a helper thread (the GUI never waits for it): wait until the new view is published.
  auto waitModel = [&](bool keyOnly) {
    for (int i = 0; i < 500 && e->model().get()->keyFramesOnly != keyOnly; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  };
  e->setKeyFrameView(true);
  EXPECT_TRUE(e->keyFrameView());
  waitModel(true);
  const auto key = e->model().get();
  EXPECT_TRUE(key->keyFramesOnly);
  EXPECT_TRUE(key->recent.empty());
  EXPECT_GT(key->base->points.size(), 0u);
  EXPECT_LT(key->base->points.size(), allPoints);
  EXPECT_NE(key->base->version, live->base->version);
  e->setKeyFrameView(false);
  waitModel(false);
  EXPECT_FALSE(e->model().get()->keyFramesOnly);
  EXPECT_FALSE(e->model().get()->recent.empty());
  RecordProperty("feedFrameMaxMs", std::to_string(maxMs));
}

TEST(LiveView, EngineStatusStateFollowsTracking) {
  auto e = makeEngine(false, false);
  EXPECT_EQ(e->status().slam, SlamState::Excellent);
  e->setPhase(EnginePhase::Scanning);
  const RotatingTable t;
  auto in = t.frame(0);
  FrameCloud c = cloudOf(in);
  ASSERT_TRUE(e->feedFrame(std::move(in), std::move(c)));
  EXPECT_EQ(e->status().slam, SlamState::Excellent);
}
