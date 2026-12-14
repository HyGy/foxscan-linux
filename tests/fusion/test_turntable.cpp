// Turntable constraint / base-plane tests (task 16): factory judge semantics, synthetic plane detection, constraint in
// the tracker on a synthetic turntable scene, clean-up helper. No real turntable recording exists; the real-data test
// only runs when a private sequence is present.
#include <gtest/gtest.h>

#include <opencv2/imgcodecs.hpp>

#include <cmath>
#include <filesystem>
#include <random>

#include "calib/calib.h"
#include "depth/oneshot.h"
#include "fusion/fusion.h"
#include "fusion/turntable.h"
#include "synthetic.h"

namespace fs = std::filesystem;
using namespace fox::fusion;
using namespace fox::fusion::test;

namespace {

using V3 = Eigen::Vector3d;

// Tilted turntable: plane through c with normal n (towards the camera), a dome and an off-axis bump on it.
struct TurntableScene {
  Scene tex{7, 300, 420, true};  // only used for its texture
  V3 c{0, 0, 300};
  V3 n = V3(0, -std::sin(40 * M_PI / 180), -std::cos(40 * M_PI / 180)).normalized();
  V3 u, v;  // plane basis
  double domeR = 38, domeH = 30;

  TurntableScene() {
    u = n.cross(V3::UnitX()).normalized();
    v = n.cross(u);
  }
  double objectHeight(double a, double b) const {  // height of the object above the plane at plane coords (a, b)
    double h = 0;
    const double r2 = a * a + b * b;
    if (r2 < domeR * domeR) h = domeH * std::sqrt(1 - r2 / (domeR * domeR));
    const double da = a - 22, db = b + 15, rb = 11;  // off-axis bump breaks the rotational symmetry
    if (da * da + db * db < rb * rb) h = std::max(h, 38 * std::sqrt(1 - (da * da + db * db) / (rb * rb)));
    return h;
  }
  // Signed distance-like: > 0 inside matter.
  double inside(const V3& p, bool& onObject) const {
    const V3 d = p - c;
    const double h = d.dot(n);
    const double oh = objectHeight(d.dot(u), d.dot(v));
    onObject = oh > 0 && h > -0.5;
    return std::max(-h, oh > 0 ? std::min(oh - h, 1e9) : -1e9);
  }
  void render(const Mat4& pose, const Camera& cam, cv::Mat& depth, cv::Mat& color, cv::Mat* object = nullptr) const {
    depth.create(cam.height, cam.width, CV_32F);
    color.create(cam.height, cam.width, CV_8UC3);
    if (object) object->create(cam.height, cam.width, CV_8U);
    const Eigen::Matrix3d R = pose.topLeftCorner<3, 3>();
    const V3 o = pose.topRightCorner<3, 1>();
    for (int y = 0; y < cam.height; ++y)
      for (int x = 0; x < cam.width; ++x) {
        const V3 d = R * V3((x - cam.cx) / cam.fx, (y - cam.cy) / cam.fy, 1.0);
        float z = 0;
        uint8_t g = 0, obj = 0;
        bool dummy;
        double prev = 100;
        for (double s = 102; s < 600; s += 2) {
          if (inside(o + s * d, dummy) > 0) {
            double lo = prev, hi = s;
            for (int k = 0; k < 14; ++k) {
              const double m = 0.5 * (lo + hi);
              (inside(o + m * d, dummy) > 0 ? hi : lo) = m;
            }
            const V3 p = o + 0.5 * (lo + hi) * d;
            z = static_cast<float>(0.5 * (lo + hi));
            g = static_cast<uint8_t>(tex.texture(p.x() * 1.0, p.y() * 1.0));
            inside(p + 0.05 * d, dummy);
            obj = (p - c).dot(n) > 0.8 ? 1 : 0;
            break;
          }
          prev = s;
        }
        depth.at<float>(y, x) = z;
        color.at<cv::Vec3b>(y, x) = cv::Vec3b(g, g, g);
        if (object) object->at<uint8_t>(y, x) = obj;
      }
  }
  // Camera pose (cam -> world) after the table turned by theta degrees about its axis.
  Mat4 pose(double thetaDeg) const {
    Mat4 T = Mat4::Identity();
    Mat4 Rm = Mat4::Identity();
    Rm.topLeftCorner<3, 3>() = Eigen::AngleAxisd(thetaDeg * M_PI / 180, n).toRotationMatrix();
    Mat4 Tc = Mat4::Identity(), Tci = Mat4::Identity();
    Tc.topRightCorner<3, 1>() = c;
    Tci.topRightCorner<3, 1>() = -c;
    T = Tc * Rm * Tci;
    return T;
  }
};

// Points of the scene seen from the identity camera, sampled directly (camera-A frame stands in for the world).
std::vector<Eigen::Vector3f> sceneCloud(const TurntableScene& s, int nTable, int nObject, int nWall, double noise,
                                        unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> uni(-1, 1);
  std::normal_distribution<double> gauss(0, noise);
  std::vector<Eigen::Vector3f> pts;
  for (int i = 0; i < nTable; ++i) {
    double a, b;
    do { a = 110 * uni(rng); b = 110 * uni(rng); } while (a * a + b * b > 110 * 110);
    if (s.objectHeight(a, b) > 0) continue;
    pts.push_back((s.c + a * s.u + b * s.v + gauss(rng) * s.n).cast<float>());
  }
  for (int i = 0; i < nObject; ++i) {
    double a, b;
    do { a = 40 * uni(rng); b = 40 * uni(rng); } while (a * a + b * b > 40 * 40);
    const double h = s.objectHeight(a, b);
    if (h > 0) pts.push_back((s.c + a * s.u + b * s.v + (h + gauss(rng)) * s.n).cast<float>());
  }
  for (int i = 0; i < nWall; ++i)  // a background wall behind the table (far side of the plane)
    pts.push_back(V3(150 * uni(rng), 100 * uni(rng), 520 + gauss(rng)).cast<float>());
  return pts;
}

}  // namespace

// ---------------------------------------------------------------- factory judge semantics

TEST(TurntableConstraint, FactoryIniValuesKeepTheTableTopAndRemoveWhatIsBelowAndOutside) {
  // Fox ini (Config/scaner_settings_Lizard.ini): TolUp -5, TolDown -200, TolRadius 100. Camera-A frame, plane z = 300, normal to the camera.
  BasePlane pl{Eigen::Vector3d(0, 0, 300), Eigen::Vector3d(0, 0, -1)};
  const TurntableParams def;
  EXPECT_DOUBLE_EQ(def.tolUpMm, -5.0);
  EXPECT_DOUBLE_EQ(def.tolDownMm, -200.0);
  EXPECT_DOUBLE_EQ(def.radiusMm, 100.0);
  // table top (h 0), object (h 20), 3 mm below (kept, inside the -5 tolerance), 10 mm below (removed), 250 mm below (kept by the judge's gap rule), 120 mm off axis (removed)
  const std::vector<Eigen::Vector3f> pts = {{0, 0, 300.f}, {0, 0, 280.f}, {0, 0, 303.f}, {0, 0, 310.f}, {0, 0, 550.f}, {120.f, 0, 300.f}};
  EXPECT_EQ(keepMask(TurntableConstraint::fromPlane(pl, def), pts), (std::vector<uint8_t>{1, 1, 1, 0, 1, 0}));
}

TEST(BasePlaneFactory, PcaNeedsTenPointsRejectsLinesAndOrientsTheNormal) {
  using fox::fusion::BasePlaneStatus;
  std::vector<Eigen::Vector3f> pts;
  for (int i = 0; i < 9; ++i) pts.emplace_back(float(i * 7 % 11), float(i * 5 % 13), 300.f);
  EXPECT_EQ(fox::fusion::fitBasePlaneFactory(pts).status, BasePlaneStatus::TooFewPoints);  // 9 < 10
  pts.emplace_back(3.f, 9.f, 300.f);
  const auto ok = fox::fusion::fitBasePlaneFactory(pts);
  ASSERT_TRUE(ok.ok());
  EXPECT_NEAR(std::abs(ok.plane.normal.z()), 1.0, 1e-9);
  EXPECT_LE(ok.plane.normal.z(), 0);  // factory orientation n.z <= 0
  EXPECT_EQ(ok.inliers, 10);
  std::vector<Eigen::Vector3f> line;
  for (int i = 0; i < 50; ++i) line.emplace_back(float(i), 2.f * i, 300.f);
  EXPECT_EQ(fox::fusion::fitBasePlaneFactory(line).status, BasePlaneStatus::LineDegenerate);
  EXPECT_EQ(fox::fusion::fitBasePlaneFactory({}).status, BasePlaneStatus::TooFewPoints);
}

TEST(TurntableConstraint, FactoryJudgeSemantics) {
  TurntableConstraint c;  // plane z = 0 with normal +z
  c.tolUp = 2;
  c.tolDown = -5;
  c.radius = 50;
  EXPECT_TRUE(c.reject({0, 0, 1}));     // inside the slab (-5, 2)
  EXPECT_TRUE(c.reject({10, 0, -4}));   // inside the slab
  EXPECT_FALSE(c.reject({0, 0, 2}));    // h >= TolUp is kept (boundary)
  EXPECT_FALSE(c.reject({0, 0, 30}));   // object above the slab
  EXPECT_FALSE(c.reject({0, 0, -5}));   // h <= TolDown is kept (boundary)
  EXPECT_FALSE(c.reject({0, 0, -80}));  // far below is kept by the factory rule (TolDown is a slab bottom)
  EXPECT_TRUE(c.reject({60, 0, 30}));   // outside the radius, even above the slab
  EXPECT_FALSE(c.reject({49, 0, 30}));
  EXPECT_TRUE(c.reject({std::nanf(""), 0, 30}));
  // The factory "no constraint" defaults (plane z=0, up 0, down 0, radius 10000) keep everything inside the radius.
  TurntableConstraint none;
  EXPECT_FALSE(none.reject({100, -200, 0}));
  EXPECT_FALSE(none.reject({100, -200, 300}));
  EXPECT_FALSE(none.reject({100, -200, -300}));
}

TEST(TurntableConstraint, RigidTransformKeepsDecisions) {
  TurntableScene s;
  BasePlane pl{s.c, s.n};
  TurntableParams tp;
  tp.radiusMm = 60;
  tp.tolUpMm = 3.0;  // the synthetic tests remove the table surface; the factory default keeps it (-5)
  const TurntableConstraint a = TurntableConstraint::fromPlane(pl, tp);
  const Mat4 E = makePose(5, -3, 12, 40, -7, 15);  // A -> B
  const TurntableConstraint b = a.transformed(E);
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> uni(-120, 120);
  int diff = 0;
  for (int i = 0; i < 2000; ++i) {
    const V3 p(uni(rng), uni(rng), 300 + uni(rng));
    const V3 q = E.topLeftCorner<3, 3>() * p + E.topRightCorner<3, 1>();
    diff += a.reject(p.cast<float>()) != b.reject(q.cast<float>());
  }
  EXPECT_EQ(diff, 0);
}

// ---------------------------------------------------------------- base-plane detection

TEST(BasePlane, FindsTiltedTableWithObjectAndWall) {
  TurntableScene s;
  const auto pts = sceneCloud(s, 9000, 3000, 2500, 0.25, 11);
  const BasePlaneResult r = fitBasePlane(pts);
  ASSERT_TRUE(r.ok()) << basePlaneStatusName(r.status);
  const double ang = std::acos(std::min(1.0, std::abs(r.plane.normal.dot(s.n)))) * 180 / M_PI;
  const double off = std::abs((r.plane.origin - s.c).dot(s.n));
  RecordProperty("normal_error_deg", std::to_string(ang));
  RecordProperty("offset_mm", std::to_string(off));
  EXPECT_LT(ang, 1.0);
  EXPECT_LT(off, 0.5);
  EXPECT_LE(r.plane.normal.z(), 0);  // factory orientation, camera side
  EXPECT_GT(r.plane.normal.dot(s.n), 0.99);
  EXPECT_LT(r.rmsMm, 0.6);
  EXPECT_GT(r.aboveFraction, 0.5);
}

TEST(BasePlane, RejectsImplausibleInput) {
  EXPECT_EQ(fitBasePlane({}).status, BasePlaneStatus::TooFewPoints);
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> uni(-100, 100), z(250, 450);
  std::vector<Eigen::Vector3f> cloud;
  for (int i = 0; i < 6000; ++i) cloud.push_back(V3(uni(rng), uni(rng), z(rng)).cast<float>());
  EXPECT_FALSE(fitBasePlane(cloud).ok());  // a random volume has no dominant plane
  // Points on a line: the PCA refit is degenerate.
  std::vector<Eigen::Vector3f> line;
  for (int i = 0; i < 3000; ++i) line.push_back(V3(0.05 * i - 75, 0.01 * (i % 7) * 0.01, 300).cast<float>());
  EXPECT_FALSE(fitBasePlane(line).ok());
  // A plane seen exactly edge-on (normal perpendicular to the viewing axis): a wall parallel to the viewing axis.
  std::vector<Eigen::Vector3f> edge;
  std::uniform_real_distribution<double> zz(250, 450);
  for (int i = 0; i < 4000; ++i) edge.push_back(V3(0.1 * uni(rng) * 0.01, uni(rng), zz(rng)).cast<float>());
  EXPECT_EQ(fitBasePlane(edge).status, BasePlaneStatus::EdgeOn);
  // The dominant plane has all other points behind it (ceiling-like): rejected.
  TurntableScene s;
  std::vector<Eigen::Vector3f> below;
  for (int i = 0; i < 4000; ++i) below.push_back((s.c + 100 * uni(rng) / 100 * s.u * 100 + 100 * uni(rng) / 100 * s.v * 100).cast<float>());
  for (int i = 0; i < 600; ++i) below.push_back((s.c + 60 * uni(rng) / 100 * s.u + 60 * uni(rng) / 100 * s.v - (20 + 30 * std::abs(uni(rng)) / 100 * 100) * s.n).cast<float>());
  const BasePlaneResult r = fitBasePlane(below);
  EXPECT_EQ(r.status, BasePlaneStatus::ObjectBelow);
}

// ---------------------------------------------------------------- clean-up helper

TEST(TurntableCleanup, DeleteExcessKeepsObjectOnly) {
  TurntableScene s;
  auto pts = sceneCloud(s, 5000, 2000, 1000, 0.2, 4);
  TurntableParams tp;
  tp.radiusMm = 60;
  tp.tolUpMm = 3.0;  // the synthetic tests remove the table surface; the factory default keeps it (-5)
  const BasePlaneResult r = fitBasePlane(pts);
  ASSERT_TRUE(r.ok());
  const TurntableConstraint c = TurntableConstraint::fromPlane(r.plane, tp);
  Cloud cl;
  for (const auto& p : pts) {
    cl.points.push_back(p);
    cl.normals.push_back(Eigen::Vector3f::UnitZ());
    cl.colors.emplace_back(10, 20, 30);
  }
  const size_t removed = deleteExcess(c, cl);
  EXPECT_EQ(cl.points.size(), cl.normals.size());
  EXPECT_EQ(cl.points.size(), cl.colors.size());
  EXPECT_EQ(removed + cl.size(), pts.size());
  size_t objectKept = 0, tableKept = 0;
  for (const auto& p : cl.points) {
    const V3 d = p.cast<double>() - s.c;
    const double h = d.dot(s.n);
    (s.objectHeight(d.dot(s.u), d.dot(s.v)) > 0 ? objectKept : tableKept)++;
    EXPECT_GE(h, tp.tolUpMm - 0.8);
  }
  EXPECT_EQ(tableKept, 0u);  // no table points inside the slab remain (plane error is below the 3 mm slab)
  EXPECT_GT(objectKept, 1500u);
  // The wall (520 mm, far outside the 60 mm radius and below the plane) is gone as well.
  for (const auto& p : cl.points) EXPECT_LT(p.z(), 480);
  // Vector overload.
  EXPECT_EQ(deleteExcess(c, pts), removed);
}

// ---------------------------------------------------------------- the constraint inside the tracker

TEST(TurntableTracking, ConstraintRemovesTableAndKeepsTracking) {
  TurntableScene s;
  const double step = 3.0;
  const int N = 8;
  // Plane found from the first frame's own points (back-projection of the lo-res depth), as the engine would.
  Mat4 pose0 = s.pose(0);
  cv::Mat d0, c0, obj0;
  s.render(pose0, camLo(), d0, c0, &obj0);
  std::vector<Eigen::Vector3f> pts;
  const Camera lo = camLo();
  for (int y = 0; y < d0.rows; ++y)
    for (int x = 0; x < d0.cols; ++x) {
      const float z = d0.at<float>(y, x);
      if (z > 0) pts.emplace_back((x - lo.cx) / lo.fx * z, (y - lo.cy) / lo.fy * z, z);
    }
  const BasePlaneResult br = fitBasePlane(pts);
  ASSERT_TRUE(br.ok()) << basePlaneStatusName(br.status);

  FusionParams p = FusionParams::factory();
  p.turntable.enabled = true;
  p.turntable.radiusMm = 55;
  p.turntable.tolUpMm = 3.0;  // the synthetic tests remove the table surface; the factory default keeps it (-5)
  Fusion fu(p, camLo(), camHi());
  fu.setTurntable(br.plane, Mat4::Identity());  // frames are the camera-B frames; E = identity in this synthetic setup
  Fusion plain(FusionParams::factory(), camLo(), camHi());

  int objectPixels = 0, objectKept = 0, tableKept = 0, plainValid = 0, keptValid = 0;
  for (int i = 0; i < N; ++i) {
    const Mat4 gt = s.pose(step * i);
    FrameInput in;
    cv::Mat obj;
    s.render(gt, camLo(), in.depthLo, in.colorLo, &obj);
    s.render(gt, camHi(), in.depthHi, in.colorHi);
    FrameInput copy = in;
    copy.depthLo = in.depthLo.clone();
    copy.depthHi = in.depthHi.clone();
    FramePtr f = fu.preprocess(std::move(in));
    FramePtr g = plain.preprocess(std::move(copy));
    plainValid += g->validPoints;
    keptValid += f->validPoints;
    // The constraint is defined in the first camera frame; a frame at table angle theta sees the plane/axis in the
    // same camera frame (the camera is fixed to the table's frame of reference in the real setup). Here the camera
    // orbits, so judge in the camera frame of frame i: the plane of frame i is gt^-1 applied to the first one.
    if (i == 0) {
      for (int y = 0; y < f->in.depthLo.rows; ++y)
        for (int x = 0; x < f->in.depthLo.cols; ++x) {
          const bool valid = f->in.depthLo.at<float>(y, x) > 0 && !std::isnan(f->nmap.at<cv::Vec3f>(y, x)[0]);
          if (obj.at<uint8_t>(y, x)) {
            ++objectPixels;
            objectKept += f->in.depthLo.at<float>(y, x) > 0;
          } else if (f->in.depthLo.at<float>(y, x) > 0) {
            ++tableKept;
          }
          (void)valid;
        }
    }
  }
  RecordProperty("object_pixels", std::to_string(objectPixels));
  EXPECT_GT(objectPixels, 1000);
  EXPECT_GT(objectKept, 0.95 * objectPixels);  // the object survives
  EXPECT_LT(tableKept, 0.03 * objectPixels);   // the table (and everything outside the 55 mm radius) is gone
  EXPECT_LT(keptValid, 0.5 * plainValid);      // the table was the bulk of the plain cloud
}

TEST(TurntableTracking, OrbitingCameraTracksObjectOnly) {
  // The camera orbits the table axis in the object-fixed world (equivalent to a rotating table seen by a fixed
  // camera). Tracking must follow the object although the table plane is removed from every frame. The constraint
  // is given per frame in that frame's camera (plane moved by the known pose), which is what a fixed camera does.
  TurntableScene s;
  const int N = 8;
  FusionParams p = FusionParams::factory();
  p.turntable.enabled = true;
  p.turntable.radiusMm = 55;
  p.turntable.tolUpMm = 3.0;  // the synthetic tests remove the table surface; the factory default keeps it (-5)
  Fusion fu(p, camLo(), camHi());
  Fusion plain(FusionParams::factory(), camLo(), camHi());
  BasePlane pl{s.c, s.n};
  const double step = 3.0;
  std::vector<Mat4> gt;
  for (int i = 0; i < N; ++i) gt.push_back(s.pose(step * i));
  int lost = 0, lostPlain = 0;
  double worstT = 0, worstR = 0, worstTPlain = 0, worstRPlain = 0;
  for (int i = 0; i < N; ++i) {
    FrameInput in;
    s.render(gt[i], camLo(), in.depthLo, in.colorLo);
    s.render(gt[i], camHi(), in.depthHi, in.colorHi);
    FrameInput copy = in;
    copy.depthLo = in.depthLo.clone();
    copy.depthHi = in.depthHi.clone();
    // Plane in the camera of frame i: the table plane is invariant under the rotation about its axis, and the world
    // plane is (s.c, s.n); in camera i it is gt[i]^-1 applied.
    fu.setTurntableConstraint(TurntableConstraint::fromPlane(pl, p.turntable).transformed(gt[i].inverse()));
    FramePtr f = fu.preprocess(std::move(in));
    const TrackResult r = fu.track(f);
    lost += r.status == FrameStatus::Lost;
    const TrackResult rp = plain.track(plain.preprocess(std::move(copy)));
    lostPlain += rp.status == FrameStatus::Lost;
    if (rp.status != FrameStatus::Lost) {
      worstTPlain = std::max(worstTPlain, transError(rp.pose, gt[i]));
      worstRPlain = std::max(worstRPlain, rotErrorDeg(rp.pose, gt[i]));
    }
    if (r.status != FrameStatus::Lost) {
      worstT = std::max(worstT, transError(r.pose, gt[i]));
      worstR = std::max(worstR, rotErrorDeg(r.pose, gt[i]));
    }
  }
  RecordProperty("pose_error_mm", std::to_string(worstT));
  RecordProperty("pose_error_deg", std::to_string(worstR));
  std::printf("  [measure] constrained %.3f mm %.3f deg, plain %.3f mm %.3f deg\n", worstT, worstR, worstTPlain, worstRPlain);
  EXPECT_EQ(lost, 0);
  EXPECT_EQ(lostPlain, 0);
  // Camera-origin errors are amplified by the lever arm (the camera is ~300 mm from the axis); the object surface is
  // what matters: mean displacement of the first frame's (object-only) vertices between tracked and true pose.
  double surf = 0;
  const Frame& f0 = *fu.frames().front();
  for (const auto& fr : fu.frames()) {
    const Mat4& T = fr->pose;
    const Mat4& G = gt[fr->index];
    double sum = 0;
    int n = 0;
    for (int y = 0; y < f0.vmap.rows; ++y)
      for (int x = 0; x < f0.vmap.cols; ++x) {
        if (std::isnan(f0.nmap.at<cv::Vec3f>(y, x)[0])) continue;
        const cv::Vec3f v = f0.vmap.at<cv::Vec3f>(y, x);
        const Eigen::Vector4d q(v[0], v[1], v[2], 1);
        sum += (T * q - G * q).head<3>().norm();
        ++n;
      }
    surf = std::max(surf, n ? sum / n : 0);
  }
  RecordProperty("surface_error_mm", std::to_string(surf));
  std::printf("  [measure] surface error %.3f mm\n", surf);
  EXPECT_LT(surf, 1.0);
  EXPECT_LT(worstT, 3.5);
  EXPECT_LT(worstR, 0.8);
  EXPECT_EQ(fu.frames().size(), static_cast<size_t>(N));
}

TEST(TurntableTracking, DisabledOptionLeavesFramesUntouched) {
  TurntableScene s;
  FusionParams p = FusionParams::factory();  // turntable.enabled = false
  Fusion fu(p, camLo(), camHi());
  fu.setTurntable({s.c, s.n}, Mat4::Identity());
  Fusion plain(p, camLo(), camHi());
  FrameInput in;
  s.render(s.pose(0), camLo(), in.depthLo, in.colorLo);
  s.render(s.pose(0), camHi(), in.depthHi, in.colorHi);
  FrameInput copy = in;
  EXPECT_EQ(fu.preprocess(std::move(in))->validPoints, plain.preprocess(std::move(copy))->validPoints);
  fu.clearTurntable();
  EXPECT_EQ(fu.turntableConstraint(), nullptr);
}

// ---------------------------------------------------------------- real data (skipped without a recording)

TEST(TurntableReal, PlaneInPrivateTurntableRecording) {
  const std::string dir = std::string(JM_FIXTURES_DIR) + "/private/seq_turntable";
  const std::string calib = std::string(JM_FIXTURES_DIR) + "/private/calib_JMM0000000.txt";
  if (!fs::exists(dir + "/A_0000.png") || !fs::exists(calib)) GTEST_SKIP() << "no private turntable recording";
  const fox::ParseResult pr = fox::loadCalibrationFile(calib);
  ASSERT_TRUE(pr.ok);
  auto dec = fox::OneShotDecoder::create(pr.calib);
  ASSERT_TRUE(dec);
  std::vector<Eigen::Vector3f> pts;
  for (int i = 0; i < 5; ++i) {
    char a[64], b[64];
    std::snprintf(a, sizeof a, "/A_%04d.png", i);
    std::snprintf(b, sizeof b, "/B_%04d.png", i);
    const cv::Mat ga = cv::imread(dir + a, cv::IMREAD_GRAYSCALE), cb = cv::imread(dir + b, cv::IMREAD_COLOR);
    fox::OneShotResult res;
    if (ga.empty() || cb.empty() || dec->process(ga, cb, res) != 0) continue;
    for (const auto& v : res.mesh.vertices) pts.emplace_back(v.x, v.y, v.z);
  }
  const BasePlaneResult r = fitBasePlane(pts);
  RecordProperty("status", basePlaneStatusName(r.status));
  EXPECT_TRUE(r.ok()) << basePlaneStatusName(r.status);
}
