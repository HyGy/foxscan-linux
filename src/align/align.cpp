#include "align/align.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <open3d/geometry/KDTreeFlann.h>
#include <open3d/geometry/PointCloud.h>
#include <open3d/pipelines/registration/CorrespondenceChecker.h>
#include <open3d/pipelines/registration/FastGlobalRegistration.h>
#include <open3d/pipelines/registration/Feature.h>
#include <open3d/pipelines/registration/GlobalOptimization.h>
#include <open3d/pipelines/registration/PoseGraph.h>
#include <open3d/pipelines/registration/Registration.h>
#include <open3d/pipelines/registration/TransformationEstimation.h>
#include <open3d/utility/Random.h>

#include "settings/log.h"

namespace fox::align {

namespace o3 = open3d::geometry;
namespace reg = open3d::pipelines::registration;

namespace {

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// Progress helper: reports (a sub-range of) [0,1]; returns false on cancellation.
struct Prog {
  const Progress* cb;
  double lo = 0, hi = 1;
  bool operator()(double f, const char* stage) const {
    if (!cb || !*cb) return true;
    return (*cb)(lo + (hi - lo) * f, stage);
  }
  Prog sub(double a, double b) const { return {cb, lo + (hi - lo) * a, lo + (hi - lo) * b}; }
};

std::shared_ptr<o3::PointCloud> toCloud(const PointSet& s) {
  auto pc = std::make_shared<o3::PointCloud>();
  pc->points_.reserve(s.points.size());
  for (const auto& p : s.points) pc->points_.emplace_back(p.cast<double>());
  if (s.normals.size() == s.points.size()) {
    pc->normals_.reserve(s.points.size());
    for (const auto& n : s.normals) pc->normals_.emplace_back(n.cast<double>());
  }
  return pc;
}

std::shared_ptr<o3::PointCloud> downsample(const o3::PointCloud& in, double voxel) {
  auto out = in.VoxelDownSample(voxel);
  for (auto& n : out->normals_) {
    const double l = n.norm();
    if (l > 1e-12) n /= l;
  }
  return out;
}

// Per-scan data shared by all pair registrations of that scan.
struct Prepared {
  std::shared_ptr<o3::PointCloud> coarse, mid, fine;
  std::shared_ptr<reg::Feature> fpfh;
};

Status checkScan(const PointSet& s, int idx, const AlignParams& p) {
  const std::string i = std::to_string(idx);
  if (s.points.empty()) return Status::error("align.error.emptyScan", {i});
  if (static_cast<int>(s.points.size()) < p.minPoints)
    return Status::error("align.error.tooFewPoints", {i, std::to_string(s.points.size()), std::to_string(p.minPoints)});
  if (s.normals.size() != s.points.size()) return Status::error("align.error.noNormals", {i});
  return Status::success();
}

Status checkParams(const AlignParams& p) {
  if (!(p.voxel > 0) || !(p.delta > 0) || !(p.ransacDistance > 0) || p.ransacIterations < 1 || p.ransacChunks < 1 ||
      !(p.minOverlap >= 0 && p.minOverlap <= 1))
    return Status::error("align.error.badParams");
  return Status::success();
}

Prepared prepare(const PointSet& s, const AlignParams& p) {
  Prepared r;
  auto full = toCloud(s);
  r.coarse = downsample(*full, p.voxel);
  r.mid = downsample(*full, p.voxel * 0.5);
  r.fine = downsample(*full, p.voxel * 0.2);
  r.fpfh = reg::ComputeFPFHFeature(*r.coarse, o3::KDTreeSearchParamHybrid(p.voxel * 5, 100));
  return r;
}

// Inlier statistics of T (src -> dst) at distance `delta`.
struct Eval {
  double fitness = 0, rmse = 0;
};
Eval evaluate(const o3::PointCloud& src, const o3::PointCloud& dst, double delta, const Mat4& T) {
  const auto r = reg::EvaluateRegistration(src, dst, delta, T);
  return {r.fitness_, r.inlier_rmse_};
}

// One point-to-plane ICP stage. The result is kept only if it is finite and does not lose more than 10 % of the
// inliers of the start (ICP on nearly planar overlaps can drift or degenerate); otherwise the start is returned.
// (A strict "no loss" rule was measured to cost accuracy: converging ICP may drop a few borderline inliers.)
Mat4 icpStage(const o3::PointCloud& src, const o3::PointCloud& dst, double dist, const Mat4& init, int iterations) {
  const Mat4 t = reg::RegistrationICP(src, dst, dist, init, reg::TransformationEstimationPointToPlane(),
                                      reg::ICPConvergenceCriteria(1e-7, 1e-7, iterations))
                     .transformation_;
  if (!t.allFinite()) return init;
  return evaluate(src, dst, dist, t).fitness >= 0.9 * evaluate(src, dst, dist, init).fitness ? t : init;
}

Status registerPrepared(const Prepared& s, const Prepared& d, const AlignParams& p, PairReport* out, const Prog& prog) {
  const auto t0 = Clock::now();
  PairReport rep;
  rep.ransacFitness = 0;
  if (s.coarse->points_.size() < 10 || d.coarse->points_.size() < 10)
    return Status::error("align.error.noMatch");
  open3d::utility::random::Seed(p.seed == 0 ? 12345 : p.seed);

  // Global stage: RANSAC on FPFH matches in chunks (progress, cancellation). Every chunk's best hypothesis is refined
  // with ICP and scored by the final overlap, so a RANSAC winner that only looked good at the coarse level cannot
  // beat a better one.
  const reg::CorrespondenceCheckerBasedOnEdgeLength edge(0.9);
  const reg::CorrespondenceCheckerBasedOnDistance dist(p.ransacDistance);
  std::vector<std::reference_wrapper<const reg::CorrespondenceChecker>> checkers{edge, dist};
  const double ev = p.delta * 0.5;  // acceptance distance: tighter than the ICP gate, rejects chance fits
  bool have = false;
  Mat4 T = Mat4::Identity();
  double bestScore = -1;
  for (int c = 0; c < p.ransacChunks; ++c) {
    if (!prog(0.9 * c / p.ransacChunks, "align.stage.global")) return Status::cancel();
    reg::RegistrationResult r;
    for (bool mutual : {true, false}) {
      r = reg::RegistrationRANSACBasedOnFeatureMatching(*s.coarse, *d.coarse, *s.fpfh, *d.fpfh, mutual,
                                                        p.ransacDistance,
                                                        reg::TransformationEstimationPointToPoint(false), 3, checkers,
                                                        reg::RANSACConvergenceCriteria(p.ransacIterations, 0.999));
      if (!r.correspondence_set_.empty()) break;
    }
    if (r.correspondence_set_.empty()) continue;
    rep.ransacFitness = std::max(rep.ransacFitness, r.fitness_);
    if (!prog(0.9 * (c + 0.5) / p.ransacChunks, "align.stage.refine")) return Status::cancel();
    Mat4 Tc = icpStage(*s.mid, *d.mid, p.ransacDistance, r.transformation_, p.icpIterations);
    Tc = icpStage(*s.fine, *d.fine, p.delta, Tc, p.icpIterations);
    const double score = std::max(evaluate(*s.fine, *d.fine, ev, Tc).fitness,
                                  evaluate(*d.fine, *s.fine, ev, Tc.inverse()).fitness);
    if (!have || score > bestScore) {
      have = true;
      bestScore = score;
      T = Tc;
    }
  }
  if (!have) return Status::error("align.error.noMatch");

  const Eval es = evaluate(*s.fine, *d.fine, ev, T);
  const Eval ed = evaluate(*d.fine, *s.fine, ev, T.inverse());
  rep.T = T;
  rep.fitnessSrc = es.fitness;
  rep.fitnessDst = ed.fitness;
  rep.overlap = std::max(es.fitness, ed.fitness);
  rep.rmse = es.fitness >= ed.fitness ? es.rmse : ed.rmse;
  rep.ms = msSince(t0);
  *out = rep;
  if (rep.overlap < p.minOverlap) {
    rep.ok = false;
    *out = rep;
    char a[32], b[32];
    std::snprintf(a, sizeof a, "%.0f", rep.overlap * 100);
    std::snprintf(b, sizeof b, "%.0f", p.minOverlap * 100);
    return Status::error("align.error.lowOverlap", {a, b});
  }
  out->ok = true;
  return Status::success();
}

Mat4 inv(const Mat4& T) { return T.inverse(); }

Status internalError(const char* what) {
  jm::log::error("align", std::string("failed: ") + what);
  return Status::error("align.error.internal", {what});
}

}  // namespace

PointSet transformPointSet(const PointSet& in, const Mat4& T) {
  PointSet out;
  const Eigen::Matrix3d R = T.topLeftCorner<3, 3>();
  const Eigen::Vector3d t = T.topRightCorner<3, 1>();
  out.points.reserve(in.points.size());
  for (const auto& p : in.points) out.points.emplace_back((R * p.cast<double>() + t).cast<float>());
  out.normals.reserve(in.normals.size());
  for (const auto& n : in.normals) out.normals.emplace_back((R * n.cast<double>()).cast<float>());
  return out;
}

static Status alignPairImpl(const PointSet& src, const PointSet& dst, const AlignParams& p, PairReport* out,
                            const Progress& progress) {
  if (!out) return Status::error("align.error.badParams");
  *out = PairReport{};
  if (Status s = checkParams(p); !s) return s;
  if (Status s = checkScan(src, 0, p); !s) return s;
  if (Status s = checkScan(dst, 1, p); !s) return s;
  Prog prog{&progress};
  if (!prog(0, "align.stage.prepare")) return Status::cancel();
  const Prepared a = prepare(src, p), b = prepare(dst, p);
  Status st = registerPrepared(a, b, p, out, prog.sub(0.05, 1));
  prog(1, "align.stage.done");
  return st;
}

Status landmarkTransform(const std::vector<MarkerPair>& pairs, Mat4* T, double* rms) {
  if (pairs.size() < 3) return Status::error("align.error.tooFewPairs", {std::to_string(pairs.size())});
  const double n = static_cast<double>(pairs.size());
  Eigen::Vector3d cs = Eigen::Vector3d::Zero(), cd = cs;
  for (const auto& m : pairs) {
    cs += m.src;
    cd += m.dst;
  }
  cs /= n;
  cd /= n;
  Eigen::Matrix3d H = Eigen::Matrix3d::Zero(), Cs = H, Cd = H;
  for (const auto& m : pairs) {
    const Eigen::Vector3d a = m.src - cs, b = m.dst - cd;
    H += a * b.transpose();
    Cs += a * a.transpose();
    Cd += b * b.transpose();
  }
  // Collinear / coincident markers: the second principal extent must be non-negligible on both sides.
  for (const Eigen::Matrix3d* C : {&Cs, &Cd}) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(*C);
    const Eigen::Vector3d ev = es.eigenvalues();  // ascending
    if (!(ev[2] > 1e-12) || ev[1] < 1e-6 * ev[2]) return Status::error("align.error.collinear");
  }
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d R = svd.matrixV() * svd.matrixU().transpose();
  if (R.determinant() < 0) {
    Eigen::Matrix3d V = svd.matrixV();
    V.col(2) *= -1;
    R = V * svd.matrixU().transpose();
  }
  Mat4 M = Mat4::Identity();
  M.topLeftCorner<3, 3>() = R;
  M.topRightCorner<3, 1>() = cd - R * cs;
  double ss = 0;
  for (const auto& m : pairs) ss += (R * m.src + M.topRightCorner<3, 1>() - m.dst).squaredNorm();
  if (T) *T = M;
  if (rms) *rms = std::sqrt(ss / n);
  return Status::success();
}

static double pairRms(const std::vector<MarkerPair>& pairs, const Mat4& T) {
  double ss = 0;
  for (const auto& m : pairs)
    ss += (T.topLeftCorner<3, 3>() * m.src + T.topRightCorner<3, 1>() - m.dst).squaredNorm();
  return std::sqrt(ss / std::max<size_t>(pairs.size(), 1));
}

static Status alignManualImpl(const PointSet& src, const PointSet& dst, const std::vector<MarkerPair>& pairs,
                              bool refine, const AlignParams& p, ManualResult* out, const Progress& progress) {
  if (!out) return Status::error("align.error.badParams");
  *out = ManualResult{};
  if (src.points.empty()) return Status::error("align.error.emptyScan", {"0"});
  if (dst.points.empty()) return Status::error("align.error.emptyScan", {"1"});
  Mat4 T;
  double rms = 0;
  if (Status s = landmarkTransform(pairs, &T, &rms); !s) return s;
  out->T = T;
  out->pairRms = out->pairRmsAfterIcp = rms;
  if (!refine) return Status::success();
  if (Status s = checkParams(p); !s) return s;
  if (src.normals.size() != src.points.size() || dst.normals.size() != dst.points.size())
    return Status::error("align.error.noNormals", {src.normals.size() != src.points.size() ? "0" : "1"});
  if (progress && !progress(0, "align.stage.refine")) return Status::cancel();
  const auto t0 = Clock::now();
  const auto s = downsample(*toCloud(src), p.voxel * 0.2), d = downsample(*toCloud(dst), p.voxel * 0.2);
  const Mat4 init = T;
  Mat4 R = icpStage(*s, *d, p.ransacDistance, init, p.icpIterations);
  if (progress && !progress(0.8, "align.stage.refine")) return Status::cancel();
  R = icpStage(*s, *d, p.delta, R, p.icpIterations);
  const Eval es = evaluate(*s, *d, p.delta * 0.5, R), ed = evaluate(*d, *s, p.delta * 0.5, R.inverse());
  PairReport& r = out->icp;
  r.T = R;
  r.fitnessSrc = es.fitness;
  r.fitnessDst = ed.fitness;
  r.overlap = std::max(es.fitness, ed.fitness);
  r.rmse = es.fitness >= ed.fitness ? es.rmse : ed.rmse;
  r.ms = msSince(t0);
  // A refinement that lost the cloud overlap compared with the landmark start is rejected (landmark T kept).
  const double base = std::max(evaluate(*s, *d, p.delta * 0.5, init).fitness, evaluate(*d, *s, p.delta * 0.5, init.inverse()).fitness);
  r.ok = r.overlap + 1e-9 >= base;
  if (r.ok) {
    out->T = R;
    out->pairRmsAfterIcp = pairRms(pairs, R);
  }
  if (progress) progress(1, "align.stage.done");
  return Status::success();
}

static Status alignScansImpl(const std::vector<PointSet>& scans, int reference, const AlignParams& p,
                             AlignResult* out, const Progress& progress) {
  if (!out) return Status::error("align.error.badParams");
  const auto t0 = Clock::now();
  const int n = static_cast<int>(scans.size());
  *out = AlignResult{};
  if (n < 2) return Status::error("align.error.tooFewScans", {std::to_string(n)});
  if (reference < 0 || reference >= n) return Status::error("align.error.reference", {std::to_string(reference)});
  if (Status s = checkParams(p); !s) return s;
  for (int i = 0; i < n; ++i)
    if (Status s = checkScan(scans[i], i, p); !s) return s;

  out->transforms.assign(n, Mat4::Identity());
  out->scans.assign(n, ScanReport{});
  Prog prog{&progress};
  std::vector<Prepared> prep(n);
  for (int i = 0; i < n; ++i) {
    if (!prog.sub(0, 0.1)(static_cast<double>(i) / n, "align.stage.prepare")) return Status::cancel();
    prep[i] = prepare(scans[i], p);
  }

  // pair cache: key (u, a) -> report of u registered onto a; failed attempts keep their status.
  struct Attempt {
    Status st;
    PairReport rep;
  };
  std::map<std::pair<int, int>, Attempt> tried;
  std::vector<char> aligned(n, 0), failed(n, 0);
  std::vector<int> order{reference};
  aligned[reference] = 1;
  std::vector<std::pair<int, int>> treeEdges;
  int pairsDone = 0;
  const int pairsEstimate = n * (n - 1) / 2;
  auto attempt = [&](int u, int a) -> Status {
    const auto key = std::make_pair(u, a);
    if (tried.count(key)) return Status::success();
    Attempt at;
    Prog sp = prog.sub(0.1 + 0.8 * pairsDone / pairsEstimate, 0.1 + 0.8 * (pairsDone + 1) / pairsEstimate);
    at.st = registerPrepared(prep[u], prep[a], p, &at.rep, sp);
    ++pairsDone;
    if (at.st.cancelled) return at.st;
    tried[key] = at;
    return Status::success();
  };

  int justJoined = reference;
  for (;;) {
    // try every unaligned scan against the newly aligned one
    for (int u = 0; u < n; ++u)
      if (!aligned[u] && !failed[u])
        if (Status s = attempt(u, justJoined); s.cancelled) return s;
    // best successful attachment
    int bu = -1, ba = -1;
    double bo = -1;
    for (const auto& [key, at] : tried) {
      const auto [u, a] = key;
      if (aligned[u] || !aligned[a] || !at.st.ok) continue;
      if (at.rep.overlap > bo) {
        bo = at.rep.overlap;
        bu = u;
        ba = a;
      }
    }
    if (bu < 0) break;
    const Attempt& at = tried[{bu, ba}];
    out->transforms[bu] = out->transforms[ba] * at.rep.T;
    out->scans[bu].parent = ba;
    out->scans[bu].pair = at.rep;
    aligned[bu] = 1;
    order.push_back(bu);
    treeEdges.emplace_back(bu, ba);
    justJoined = bu;
  }
  for (int u = 0; u < n; ++u) {
    if (aligned[u]) continue;
    // report the failure with the best overlap among its attempts
    const Attempt* worst = nullptr;
    for (const auto& [key, at] : tried)
      if (key.first == u && (!worst || at.rep.overlap > worst->rep.overlap)) worst = &at;
    out->scans[u].status = worst ? worst->st : Status::error("align.error.noMatch");
    if (worst) out->scans[u].pair = worst->rep;
    if (out->scans[u].status.ok) out->scans[u].status = Status::error("align.error.noMatch");
    jm::log::warn("align", "scan " + std::to_string(u) + " not aligned (" + out->scans[u].status.key + ")");
  }
  if (order.size() < 2) {
    for (int u = 0; u < n; ++u)
      if (u != reference) return out->scans[u].status;
  }

  // Optional pose graph over all successful pair edges.
  if (p.poseGraph && order.size() >= 3) {
    if (!prog(0.9, "align.stage.graph")) return Status::cancel();
    std::vector<int> nodeOf(n, -1);
    reg::PoseGraph pg;
    for (int i : order) {
      nodeOf[i] = static_cast<int>(pg.nodes_.size());
      pg.nodes_.emplace_back(out->transforms[i]);
    }
    for (const auto& [key, at] : tried) {
      const auto [u, a] = key;
      if (!at.st.ok || nodeOf[u] < 0 || nodeOf[a] < 0) continue;
      const bool tree = std::find(treeEdges.begin(), treeEdges.end(), key) != treeEdges.end();
      pg.edges_.emplace_back(nodeOf[u], nodeOf[a], at.rep.T,
                             reg::GetInformationMatrixFromPointClouds(*prep[u].fine, *prep[a].fine, p.delta, at.rep.T),
                             !tree);
    }
    reg::GlobalOptimization(pg, reg::GlobalOptimizationLevenbergMarquardt(),
                            reg::GlobalOptimizationConvergenceCriteria(),
                            reg::GlobalOptimizationOption(p.delta, 0.25, 1.0, nodeOf[reference]));
    const Mat4 anchor = inv(pg.nodes_[nodeOf[reference]].pose_);
    for (int i : order) out->transforms[i] = anchor * pg.nodes_[nodeOf[i]].pose_;
    out->poseGraphApplied = true;
  }

  // residual over all successful pairs under the final transforms
  {
    double ss = 0;
    int cnt = 0;
    for (const auto& [key, at] : tried) {
      const auto [u, a] = key;
      if (!at.st.ok || !aligned[u] || !aligned[a]) continue;
      const Eval e = evaluate(*prep[u].fine, *prep[a].fine, p.delta, inv(out->transforms[a]) * out->transforms[u]);
      if (e.fitness > 0) {
        ss += e.rmse * e.rmse;
        ++cnt;
      }
    }
    out->rmsAllEdges = cnt ? std::sqrt(ss / cnt) : 0;
  }

  // Merge.
  if (!prog(0.95, "align.stage.merge")) return Status::cancel();
  o3::PointCloud merged;
  for (int i : order) {
    o3::PointCloud pc = *toCloud(scans[i]);
    pc.Transform(out->transforms[i]);
    merged += pc;
  }
  std::shared_ptr<o3::PointCloud> m = p.mergeVoxel > 0 ? downsample(merged, p.mergeVoxel)
                                                      : std::make_shared<o3::PointCloud>(merged);
  out->merged.points.reserve(m->points_.size());
  for (const auto& v : m->points_) out->merged.points.emplace_back(v.cast<float>());
  for (const auto& v : m->normals_) out->merged.normals.emplace_back(v.cast<float>());
  out->ms = msSince(t0);
  prog(1, "align.stage.done");
  return Status::success();
}

Status alignPair(const PointSet& src, const PointSet& dst, const AlignParams& p, PairReport* out,
                 const Progress& progress) {
  try {
    return alignPairImpl(src, dst, p, out, progress);
  } catch (const std::exception& e) {
    return internalError(e.what());
  }
}

Status alignManual(const PointSet& src, const PointSet& dst, const std::vector<MarkerPair>& pairs, bool refine,
                   const AlignParams& p, ManualResult* out, const Progress& progress) {
  try {
    return alignManualImpl(src, dst, pairs, refine, p, out, progress);
  } catch (const std::exception& e) {
    return internalError(e.what());
  }
}

Status alignScans(const std::vector<PointSet>& scans, int reference, const AlignParams& p, AlignResult* out,
                  const Progress& progress) {
  try {
    return alignScansImpl(scans, reference, p, out, progress);
  } catch (const std::exception& e) {
    return internalError(e.what());
  }
}

}  // namespace fox::align
