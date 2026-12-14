#include "fusion/fusion.h"

#include <open3d/geometry/PointCloud.h>
#include <open3d/pipelines/registration/ColoredICP.h>
#include <open3d/pipelines/registration/Registration.h>
#include <open3d/pipelines/registration/TransformationEstimation.h>
#include <opencv2/core/utility.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>

namespace fox::fusion {

Fusion::Fusion(const FusionParams& params, const Camera& lo, const Camera& hi)
    : p_(params), lo_(lo), hi_(hi), sift_(params.sift), rng_(params.seed) {}

FramePtr Fusion::preprocess(FrameInput in) const {
  auto f = std::make_shared<Frame>();
  f->in = std::move(in);
  std::shared_ptr<const TurntableConstraint> tc;
  if (p_.turntable.enabled) tc = turntableConstraint();
  computeVertexNormalMaps(f->in.depthLo, lo_, f->vmap, f->nmap);
  if (tc) {  // factory: judge every vertex, NaN normal + depth 0 before features / clouds (rgbdfusion.c ~63960)
    f->in.depthLo = f->in.depthLo.clone();
    applyConstraintToMaps(*tc, f->vmap, f->nmap, f->in.depthLo);
  }
  f->validPoints = countValidNormals(f->nmap);
  if (p_.matchMode != MatchMode::Fpfh && !f->in.depthHi.empty() && !f->in.colorHi.empty()) {
    // SIFT mask: pixels with a valid high-res normal (ASSUMPTION: the decompiled _fdclass argument is lost; the
    // keypoint lift requires valid depth anyway).
    cv::Mat vHi, nHi;
    computeVertexNormalMaps(f->in.depthHi, hi_, vHi, nHi);
    if (tc) {
      f->in.depthHi = f->in.depthHi.clone();
      applyConstraintToMaps(*tc, vHi, nHi, f->in.depthHi);
    }
    cv::Mat mask(nHi.size(), CV_8U, cv::Scalar(0));
    for (int y = 0; y < nHi.rows; ++y) {
      const cv::Vec3f* n = nHi.ptr<cv::Vec3f>(y);
      uint8_t* m = mask.ptr<uint8_t>(y);
      for (int x = 0; x < nHi.cols; ++x) m[x] = std::isnan(n[x][0]) ? 0 : 255;
    }
    f->sift = sift_.extract(convertToGray(f->in.colorHi), mask, f->in.depthHi, hi_);
  }
  computeGradientImages(convertToGray(f->in.colorLo), p_.gradientSigma, f->gray, f->gradX, f->gradY);
  f->status = FrameStatus::Ready;
  return f;
}

void Fusion::setTurntable(const BasePlane& planeInCameraA, const Mat4& E_AB) {
  TurntableConstraint a = TurntableConstraint::fromPlane(planeInCameraA, p_.turntable);
  setTurntableConstraint(a.transformed(E_AB));
}

void Fusion::setTurntableConstraint(const TurntableConstraint& inCameraB) {
  auto c = std::make_shared<const TurntableConstraint>(inCameraB);
  std::lock_guard<std::mutex> lk(turntableMu_);
  turntable_ = std::move(c);
}

void Fusion::clearTurntable() {
  std::lock_guard<std::mutex> lk(turntableMu_);
  turntable_.reset();
}

std::shared_ptr<const TurntableConstraint> Fusion::turntableConstraint() const {
  std::lock_guard<std::mutex> lk(turntableMu_);
  return turntable_;
}

MatchResult Fusion::match(Frame& src, Frame& dst, MatchKind kind, bool noFallback, bool setB) {
  return matchWith(src, dst, kind, noFallback, setB, rng_);
}

MatchResult Fusion::matchWith(Frame& src, Frame& dst, MatchKind kind, bool noFallback, bool setB, std::mt19937& rng,
                              bool fastMatch) {
  (void)setB;  // FPFH sets A and B are not distinguished in this approximation (re/notes/fusion.md §11 Q2)
  MatchResult m;
  RansacParams rp;
  rp.maxIterations = p_.ransacIterations;
  rp.edgeRatio = kind == MatchKind::Odometry   ? p_.edgeRatioOdometry
                 : kind == MatchKind::Keyframe ? p_.edgeRatioKeyframe
                                               : p_.edgeRatioLoop;
  rp.maxDistance = p_.ransacDistance;
  rp.minNormalCos = p_.ransacNormalCos;
  bool ok = false;
  auto since = [](std::chrono::steady_clock::time_point a) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
  };
  // trackRansacRetries (deviation, off = factory): odometry / relocalisation matches rerun a failed RANSAC.
  const int runs = 1 + (kind == MatchKind::Odometry ? std::max(0, p_.trackRansacRetries) : 0);
  auto featureMatch = [&](const FeatureSet& a, const FeatureSet& b) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto mm = fastMatch ? mutualMatches(a.descriptors, b.descriptors) : mutualMatchesReference(a.descriptors, b.descriptors);
    m.msMatch += since(t0);
    const auto t1 = std::chrono::steady_clock::now();
    for (int k = 0; k < runs; ++k) {
      m.ransac = ransacRigid(a, b, mm, rp, rng);
      if (m.ransac.ok || static_cast<int>(mm.size()) < 6) break;
    }
    m.msRansac += since(t1);
  };
  if (p_.matchMode != MatchMode::Fpfh) {
    featureMatch(src.sift, dst.sift);
    ok = m.ransac.ok;
  }
  if (!ok && p_.matchMode != MatchMode::Sift) {
    if (!src.fpfh) src.fpfh = std::make_shared<FeatureSet>(computeFpfh(src.vmap, src.nmap, p_.fpfh));
    if (!dst.fpfh) dst.fpfh = std::make_shared<FeatureSet>(computeFpfh(dst.vmap, dst.nmap, p_.fpfh));
    featureMatch(*src.fpfh, *dst.fpfh);
    ok = m.ransac.ok;
    m.usedFpfh = ok;
  }
  Mat4 T = m.ransac.T;
  if (!ok) {
    if (noFallback || p_.matchMode != MatchMode::Fpfh) return m;
    // FPFH-only mode: identity fallback, and the vendor permanently widens the ICP distance (P+0x58 = 10).
    T = Mat4::Identity();
    p_.icpMaxDistance = 10.0;
    m.identityFallback = true;
  }
  IcpParams ip;
  ip.type = p_.icpType;
  ip.iterations = p_.icpIterations;
  ip.minInlierRatio = kind == MatchKind::Loop ? p_.icpMinRatioLoop : p_.icpMinRatioOdometry;
  ip.maxDistance = p_.icpMaxDistance;
  ip.minNormalCos = p_.icpNormalCos;
  ip.lambda = p_.photometricLambda;
  const auto ti = std::chrono::steady_clock::now();
  m.icpDistance = ip.maxDistance;
  m.icp = runIcp(src, dst, lo_, T, ip);
  if (!m.icp.ok) {
    m.msIcp = since(ti);
    return m;
  }
  m.T = T;
  m.information = informationMatrix(src, dst, lo_, T, p_.icpMaxDistance, p_.icpNormalCos);
  m.ok = true;
  m.msIcp = since(ti);
  return m;
}

void Fusion::addTracked(const FramePtr& f, FrameStatus st, const Mat4& pose) {
  f->index = static_cast<int>(frames_.size());
  f->status = st;
  f->pose = pose;
  frames_.push_back(f);
}

bool Fusion::relocalise(const FramePtr& f, TrackResult& r, std::mt19937& rng) {
  std::vector<FramePtr> cand = keyframes_;
  std::shuffle(cand.begin(), cand.end(), rng);
  const size_t n = std::min(cand.size(), static_cast<size_t>(std::max(0, p_.relocalisationCandidates)));
  for (size_t i = 0; i < n; ++i) {
    const FramePtr& kf = cand[i];
    ++stats_.relocTried;
    ++r.diag.relocTried;
    MatchResult m = matchWith(*f, *kf, MatchKind::Odometry, true, false, rng);
    if (!m.ok) continue;
    ++stats_.relocOk;
    ++stats_.kfByRelocalisation;
    addTracked(f, FrameStatus::Anchor, kf->pose * m.T);
    keyframes_.push_back(f);
    edges_.push_back({f->index, kf->index, m.T, m.information});
    r.relocalised = true;
    r.newKeyframe = true;
    return true;
  }
  return false;
}

namespace {
// Pair-id gap between two frames (1 when the ids are unknown or not increasing).
int idGap(const Frame& later, const Frame& earlier) {
  return later.in.id >= 0 && earlier.in.id >= 0 && later.in.id > earlier.in.id ? later.in.id - earlier.in.id : 1;
}

double meanDepth(const Frame& f) {
  double s = 0;
  long n = 0;
  for (int y = 0; y < f.vmap.rows; ++y) {
    const cv::Vec3f* v = f.vmap.ptr<cv::Vec3f>(y);
    const cv::Vec3f* nn = f.nmap.ptr<cv::Vec3f>(y);
    for (int x = 0; x < f.vmap.cols; ++x)
      if (!std::isnan(nn[x][0])) s += v[x][2], ++n;
  }
  return n ? s / n : 0;
}
}  // namespace

Mat4 Fusion::predictRelative(const Frame& f, size_t cand) const {
  const size_t n = frames_.size();
  const Frame& last = *frames_[n - 1];
  Mat4 P = last.pose;  // zero velocity
  const int g = idGap(f, last);
  if (n >= 2 && g <= p_.trackMaxPredictGap) {
    const Frame& prev = *frames_[n - 2];
    const int g0 = idGap(last, prev);
    if (g0 <= p_.trackMaxPredictGap) {
      // Constant velocity in the camera frame: P_f = P_last * D^(g / g0), D = inv(P_prev) P_last.
      const Mat4 D = prev.pose.inverse() * last.pose;
      const double s = static_cast<double>(g) / g0;
      const Eigen::AngleAxisd aa(Eigen::Matrix3d(D.topLeftCorner<3, 3>()));
      Mat4 Ds = Mat4::Identity();
      Ds.topLeftCorner<3, 3>() = Eigen::AngleAxisd(aa.angle() * s, aa.axis()).toRotationMatrix();
      Ds.topRightCorner<3, 1>() = D.topRightCorner<3, 1>() * s;
      P = last.pose * Ds;
    }
  }
  return frames_[cand]->pose.inverse() * P;
}

bool Fusion::trackIcp(const Frame& src, const Frame& dst, Mat4& T, TrackDiag& d) {
  IcpParams ip;
  ip.type = p_.icpType;
  ip.minNormalCos = p_.icpNormalCos;
  ip.lambda = p_.photometricLambda;
  for (double dist : p_.trackIcpSchedule) {  // coarse levels: no ratio gate
    ip.iterations = p_.icpIterations;
    ip.minInlierRatio = 0;
    ip.maxDistance = dist;
    runIcp(src, dst, lo_, T, ip);
    if (!T.allFinite()) return false;
  }
  ip.iterations = p_.trackFinalIterations;
  ip.minInlierRatio = p_.icpMinRatioOdometry;
  ip.maxDistance = p_.trackIcpFinalDistance;
  const IcpResult r = runIcp(src, dst, lo_, T, ip);
  d.priorFirstRatio = r.firstRatio;
  d.priorLastRatio = r.inlierRatio;
  d.lastStepMm = r.lastUpdate.tail<3>().norm() + r.lastUpdate.head<3>().norm() * meanDepth(src);
  if (r.ok && p_.trackMaxLastStepMm > 0 && d.lastStepMm > p_.trackMaxLastStepMm) {
    ++stats_.notConverged;
    return false;
  }
  // Stricter than the factory gate: a singular final system is not accepted on these paths.
  return r.ok && !r.singular && T.allFinite();
}

bool Fusion::icpRelocalise(const FramePtr& f, TrackResult& r) {
  const size_t nk = keyframes_.size();
  if (nk == 0 || frames_.empty()) return false;
  ++stats_.icpRelocTried;
  const Mat4& last = frames_.back()->pose;
  const size_t K = static_cast<size_t>(p_.trackIcpRelocalisation);
  // Candidates: (keyframe ordinal, start from the last pose?) - nearest keyframes first, then round-robin ones.
  std::vector<std::pair<size_t, bool>> cand;
  std::vector<std::pair<double, size_t>> near;
  for (size_t k = 0; k < nk; ++k) {
    const Mat4& P = keyframes_[k]->pose;
    const double c = P.block<3, 1>(0, 2).dot(last.block<3, 1>(0, 2));
    near.push_back({(1.0 - c) * 1000.0 + (P.block<3, 1>(0, 3) - last.block<3, 1>(0, 3)).norm(), k});
  }
  const size_t nNear = std::min(nk, (K + 1) / 2);
  std::partial_sort(near.begin(), near.begin() + nNear, near.end());
  for (size_t i = 0; i < nNear; ++i) cand.push_back({near[i].second, true});
  for (size_t i = 0; i < K - nNear && i < nk; ++i) cand.push_back({icpRelocCursor_++ % nk, false});
  double zMean = -1;
  for (const auto& [k, fromLast] : cand) {
    const FramePtr& kf = keyframes_[k];
    const Mat4 T0 = fromLast ? Mat4(kf->pose.inverse() * last) : Mat4::Identity();
    Mat4 T = T0;
    ++r.diag.relocTried;
    if (!trackIcp(*f, *kf, T, r.diag)) continue;
    if (zMean < 0) zMean = meanDepth(*f);
    const Mat4 E = T * T0.inverse();
    const double err = E.topRightCorner<3, 1>().norm() + Eigen::AngleAxisd(Eigen::Matrix3d(E.topLeftCorner<3, 3>())).angle() * zMean;
    if (p_.trackMaxPredictionErrorMm > 0 && err > p_.trackMaxPredictionErrorMm) {
      ++stats_.predictionRejected;
      continue;
    }
    r.diag.predErrorMm = err;
    ++stats_.icpRelocOk;
    ++stats_.kfByRelocalisation;
    addTracked(f, FrameStatus::Anchor, kf->pose * T);
    keyframes_.push_back(f);
    edges_.push_back({f->index, kf->index, T, informationMatrix(*f, *kf, lo_, T, p_.trackIcpFinalDistance, p_.icpNormalCos)});
    r.relocalised = true;
    r.newKeyframe = true;
    return true;
  }
  return false;
}

TrackResult Fusion::track(const FramePtr& f) {
  const auto t0 = std::chrono::steady_clock::now();
  TrackResult r;
  TrackDiag& d = r.diag;
  // trackPerFrameSeed (deviation): a per-frame engine instead of the running stream.
  std::mt19937 frameRng;
  if (p_.trackPerFrameSeed) frameRng.seed(p_.seed * 2654435761u + static_cast<uint32_t>(f->in.id) * 40503u + 17u);
  std::mt19937& rng = p_.trackPerFrameSeed ? frameRng : rng_;
  if (p_.reanchorWhenLost && !frames_.empty() && lostStreak_ >= p_.reanchorLostFrames &&
      static_cast<int>(frames_.size()) <= p_.reanchorMaxFrames) {
    // Deviation: the model is only a poor anchor (almost nothing tracked) and tracking was lost for a while, so
    // later good frames can never match it. Start again; this frame is judged by the first-frame rule below.
    frames_.clear();
    keyframes_.clear();
    edges_.clear();
    lostStreak_ = 0;
    restartPending_ = true;
    r.restarted = true;
  }
  if (frames_.empty()) {
    // Geometry mode (FPFH-only matching) never computes SIFT keypoints, so the SIFT gates only apply to the SIFT modes.
    const int minSift =
        p_.matchMode == MatchMode::Fpfh ? 0 : std::max(p_.minFirstFrameSift, restartPending_ ? p_.reanchorMinSift : 0);
    if (f->validPoints >= p_.minFirstFramePoints && static_cast<int>(f->sift.size()) >= minSift) {
      restartPending_ = false;
      addTracked(f, FrameStatus::Anchor, Mat4::Identity());
      keyframes_.push_back(f);
      ++stats_.kfFirst;
      r.newKeyframe = true;
      d.path = TrackPath::First;
    } else {
      f->status = FrameStatus::Lost;
      d.path = TrackPath::Lost;
    }
  } else {
    const FramePtr ref = frames_.back();
    const size_t n = frames_.size();
    d.refId = ref->in.id;
    d.gap = idGap(*f, *ref);
    bool ok = false;
    FramePtr base = ref;  // the frame the accepted relative pose refers to
    Mat4 Trel = Mat4::Identity();
    Mat6 info = Mat6::Zero();
    double zMean = -1;
    // Prior / retry path: ICP from the constant-velocity prediction against frames_[cand].
    auto tryPredicted = [&](size_t cand) {
      const Mat4 Tpred = predictRelative(*f, cand);
      Mat4 T = Tpred;
      const Frame& c = *frames_[cand];
      if (!trackIcp(*f, c, T, d)) return false;
      if (zMean < 0) zMean = meanDepth(*f);
      const Mat4 E = T * Tpred.inverse();
      d.predErrorMm = E.topRightCorner<3, 1>().norm() +
                      Eigen::AngleAxisd(Eigen::Matrix3d(E.topLeftCorner<3, 3>())).angle() * zMean;
      if (p_.trackMaxPredictionErrorMm > 0 && d.predErrorMm > p_.trackMaxPredictionErrorMm) {
        ++stats_.predictionRejected;
        return false;
      }
      Trel = T;
      info = informationMatrix(*f, c, lo_, T, p_.trackIcpFinalDistance, p_.icpNormalCos);
      base = frames_[cand];
      return true;
    };
    if (p_.trackMotionPrior) {
      ++stats_.priorTried;
      d.priorRun = true;
      ok = tryPredicted(n - 1);
      if (ok) {
        ++stats_.priorOk;
        d.priorOk = true;
        d.path = TrackPath::Prior;
      }
    }
    if (!ok) {  // factory odometry
      MatchResult m = matchWith(*f, *ref, MatchKind::Odometry, false, false, rng);
      ++stats_.odoTried;
      stats_.ransacCalls += m.ransac.matches > 0;
      stats_.ransacMatchesSum += m.ransac.matches;
      if (!m.ransac.ok) ++stats_.odoRansacFail;
      if (m.ok) ++stats_.odoOk;
      else if (m.ransac.ok || p_.matchMode == MatchMode::Fpfh) ++stats_.odoIcpFail;
      d.odoRun = true;
      d.matches = m.ransac.matches;
      d.inliers = m.ransac.inliers;
      d.ransacOk = m.ransac.ok;
      d.identityFallback = m.identityFallback;
      d.icpFirstRatio = m.icp.firstRatio;
      d.icpLastRatio = m.icp.inlierRatio;
      d.icpFailIteration = m.icp.failedAt;
      d.icpMaxDistance = m.icpDistance;
      d.transCond = m.icp.transCond;
      if (m.ok) {
        ok = true;
        Trel = m.T;
        info = m.information;
        d.path = TrackPath::Factory;
      }
    }
    if (!ok && p_.trackRetryFrames > 0) {
      ++stats_.retryTried;
      const size_t N = std::min(n, static_cast<size_t>(p_.trackRetryFrames));
      for (size_t k = 0; k < N && !ok; ++k) {
        if (k == 0 && p_.trackMotionPrior) continue;  // already tried from the same prediction
        ++d.retryTried;
        ok = tryPredicted(n - 1 - k);
      }
      if (ok) {
        ++stats_.retryOk;
        d.path = TrackPath::Retry;
      }
    }
    if (!ok) {
      if (p_.relocalisation && relocalise(f, r, rng)) {
        d.path = TrackPath::Relocalised;
      } else if (p_.relocalisation && p_.trackIcpRelocalisation > 0 && icpRelocalise(f, r)) {
        d.path = TrackPath::IcpRelocalised;
      } else {
        f->status = FrameStatus::Lost;
        d.path = TrackPath::Lost;
      }
    } else {
      addTracked(f, FrameStatus::Tracked, base->pose * Trel);
      edges_.push_back({f->index, base->index, Trel, info});
      const FramePtr kf = keyframes_.back();
      if (base != kf) {
        MatchResult m2 = matchWith(*f, *kf, MatchKind::Keyframe, true, true, rng);
        ++stats_.kfChecks;
        const bool featureFail = !m2.ok;
        if (featureFail) (m2.ransac.ok ? stats_.kfIcpFail : stats_.kfRansacFail)++;
        if (!m2.ok && p_.keyframeCheckIcp) {
          Mat4 T = kf->pose.inverse() * f->pose;  // frame -> keyframe through the odometry chain
          IcpParams ip;
          ip.type = p_.icpType;
          ip.iterations = p_.icpIterations;
          ip.minInlierRatio = p_.icpMinRatioLoop;
          ip.maxDistance = p_.icpMaxDistance;
          ip.minNormalCos = p_.icpNormalCos;
          ip.lambda = p_.photometricLambda;
          if (runIcp(*f, *kf, lo_, T, ip).ok) {
            m2.ok = true;
            m2.T = T;
            m2.information = informationMatrix(*f, *kf, lo_, T, p_.icpMaxDistance, p_.icpNormalCos);
            ++stats_.kfIcpSaved;
          }
        }
        if (m2.ok) edges_.push_back({f->index, kf->index, m2.T, m2.information});
        if (m2.ok && static_cast<int>(frames_.size()) != kf->index + p_.keyframeInterval) {
          if (base == ref) ref->releaseHeavy();
        } else {
          (m2.ok ? stats_.kfByInterval : stats_.kfByFailure)++;
          // Factory: the previous frame is promoted. After a retry against an older frame (whose heavy data may be
          // released already) the new frame itself is promoted instead.
          const FramePtr promote = base == ref ? ref : f;
          keyframes_.push_back(promote);
          promote->status = FrameStatus::Keyframe;
          r.newKeyframe = true;
        }
      }
      // A retry skipped the last tracked frame: it is no longer the odometry reference.
      if (base != ref && ref->status == FrameStatus::Tracked) ref->releaseHeavy();
    }
  }
  if (!frames_.empty()) lostStreak_ = f->status == FrameStatus::Lost ? lostStreak_ + 1 : 0;
  r.status = f->status;
  r.pose = f->pose;
  r.index = f->index;
  r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return r;
}

std::vector<PoseEdge> Fusion::frameEdges() const {
  std::vector<PoseEdge> out;
  out.reserve(edges_.size());
  for (const MatchEdge& e : edges_) out.push_back({e.src, e.dst, e.T, e.information, true});
  return out;
}

PoseGraphOptions Fusion::graphOptions(double distance) const {
  PoseGraphOptions o;
  o.maxIterations = p_.poseGraphIterations;
  o.maxCorrespondenceDistance = distance;
  o.preference = p_.poseGraphPreference;
  o.pruneThreshold = p_.poseGraphPrune;
  return o;
}

namespace {
double msSince(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

// Which keyframe pairs (ordinals into keyframes_) are worth a match. Exact rule: a match needs more than 5 RANSAC inliers,
// so a frame with at most 5 features can never succeed. Optional rules (loopMax*): pose prior and pair budget.
std::vector<std::pair<int, int>> Fusion::selectLoopPairs(std::vector<std::pair<int, int>> pairs) const {
  auto features = [&](const Frame& f) {  // best feature set the matcher can use
    size_t n = 0;
    if (p_.matchMode != MatchMode::Fpfh) n = f.sift.size();
    if (p_.matchMode != MatchMode::Sift) n = std::max(n, f.fpfh ? f.fpfh->size() : size_t(6));
    return n;
  };
  struct Scored {
    std::pair<int, int> pair;
    double score;
  };
  std::vector<Scored> kept;
  kept.reserve(pairs.size());
  const double cosLimit = p_.loopMaxAngleDeg > 0 ? std::cos(p_.loopMaxAngleDeg * M_PI / 180.0) : -2.0;
  for (const auto& pr : pairs) {
    const Frame& a = *keyframes_[pr.first];
    const Frame& b = *keyframes_[pr.second];
    if (features(a) <= 5 || features(b) <= 5) continue;
    double score = 0;
    if (p_.loopMaxAngleDeg > 0 || p_.loopMaxDistMm > 0 || p_.loopMaxPairs > 0) {
      // Viewing axis = third column of the camera-to-world rotation; position = translation column.
      const double c = a.pose.block<3, 1>(0, 2).dot(b.pose.block<3, 1>(0, 2));
      const double dist = (a.pose.block<3, 1>(0, 3) - b.pose.block<3, 1>(0, 3)).norm();
      if (c < cosLimit) continue;
      if (p_.loopMaxDistMm > 0 && dist > p_.loopMaxDistMm) continue;
      score = (1.0 - c) * 1000.0 + dist;  // smaller = more similar viewpoint
    }
    kept.push_back({pr, score});
  }
  if (p_.loopMaxPairs > 0 && static_cast<int>(kept.size()) > p_.loopMaxPairs) {
    std::nth_element(kept.begin(), kept.begin() + p_.loopMaxPairs, kept.end(),
                     [](const Scored& x, const Scored& y) { return x.score < y.score; });
    kept.resize(p_.loopMaxPairs);
    std::sort(kept.begin(), kept.end(), [](const Scored& x, const Scored& y) { return x.pair < y.pair; });
  }
  std::vector<std::pair<int, int>> out;
  out.reserve(kept.size());
  for (const Scored& k : kept) out.push_back(k.pair);
  return out;
}

PostScanReport Fusion::optimizePoses(const PostScanControl* ctl) {
  const auto t0 = std::chrono::steady_clock::now();
  PostScanReport rep;
  const int n = static_cast<int>(frames_.size());
  if (n == 0) return rep;
  auto loadPoses = [&] {
    std::vector<Mat4> P(n);
    for (int i = 0; i < n; ++i) P[i] = frames_[i]->pose;
    return P;
  };
  auto storePoses = [&](const std::vector<Mat4>& P) {
    for (int i = 0; i < n; ++i) frames_[i]->pose = P[i];
  };

  auto stop = [&] {
    if (ctl && ctl->cancelled()) rep.cancelled = true;
    return rep.cancelled;
  };
  if (ctl) ctl->report(0.0, "app.stage.optimiseGraph");
  // (1) FUN_180050bb0(impl, P+0xc8, false): all frames, all stored edges.
  std::vector<Mat4> P = loadPoses();
  rep.frameGraph = optimizePoseGraph(P, frameEdges(), graphOptions(p_.poseGraphDistanceFrames));
  storePoses(P);
  if (stop()) return rep;

  // (2) FUN_18004f190(impl, P+0xd0): keyframe graph with exhaustive loop pairs.
  const int nk = static_cast<int>(keyframes_.size());
  std::vector<int> ord(n, -1);
  for (int k = 0; k < nk; ++k) ord[keyframes_[k]->index] = k;
  std::vector<PoseEdge> kfEdges;
  for (const MatchEdge& e : edges_)
    if (ord[e.src] >= 0 && ord[e.dst] >= 0) kfEdges.push_back({ord[e.src], ord[e.dst], e.T, e.information, true});
  std::vector<std::pair<int, int>> pairs;
  for (int i = 0; i < nk; ++i)
    for (int j = i + 2; j < nk; ++j) pairs.emplace_back(i, j);
  rep.loopPairsTried = static_cast<int>(pairs.size());
  const auto tl = std::chrono::steady_clock::now();
  pairs = selectLoopPairs(std::move(pairs));
  rep.loopPairsSkipped = rep.loopPairsTried - static_cast<int>(pairs.size());
  if (!pairs.empty()) {
    // The FPFH cache is filled lazily by Match; fill it first so the parallel matches only read the frames.
    if (p_.matchMode != MatchMode::Sift)
      cv::parallel_for_(cv::Range(0, nk), [&](const cv::Range& r) {
        for (int k = r.start; k < r.end; ++k) {
          Frame& f = *keyframes_[k];
          if (!f.fpfh) f.fpfh = std::make_shared<FeatureSet>(computeFpfh(f.vmap, f.nmap, p_.fpfh));
        }
      });
    std::vector<MatchResult> res(pairs.size());
    std::atomic<int> done{0};
    const int total = static_cast<int>(pairs.size());
    if (ctl) ctl->report(0.03, "app.stage.optimiseLoops");
    cv::parallel_for_(cv::Range(0, total), [&](const cv::Range& r) {
      for (int q = r.start; q < r.end; ++q) {
        if (ctl && ctl->cancelled()) return;
        if (ctl && (++done & 63) == 0) ctl->report(0.03 + 0.92 * done / total, "app.stage.optimiseLoops");
        const auto [i, j] = pairs[q];
        // One engine per pair (the factory pool tasks share rand(); per-pair seeds keep the result reproducible).
        std::mt19937 rng(p_.seed * 1000003u + static_cast<uint32_t>(i) * 7919u + static_cast<uint32_t>(j));
        // FUN_1800496f0: Match(kf_j, kf_i, T, info, 0, kind 2, noFallback 2, setB 1).
        res[q] = matchWith(*keyframes_[j], *keyframes_[i], MatchKind::Loop, true, true, rng, p_.loopFastMatch);
      }
    });
    if (stop()) return rep;
    for (size_t q = 0; q < pairs.size(); ++q) {
      rep.loopCpuMatchMs += res[q].msMatch;
      rep.loopCpuRansacMs += res[q].msRansac;
      rep.loopCpuIcpMs += res[q].msIcp;
      if (!res[q].ok) continue;
      const auto [i, j] = pairs[q];
      ++rep.loopPairsMatched;
      kfEdges.push_back({j, i, res[q].T, res[q].information, true});
      loopEdges_.push_back({keyframes_[j]->index, keyframes_[i]->index, res[q].T, res[q].information});
    }
  }
  rep.loopMs = msSince(tl);
  if (ctl) ctl->report(0.96, "app.stage.optimiseGraph");
  if (nk > 0 && !kfEdges.empty()) {
    std::vector<Mat4> K(nk);
    for (int k = 0; k < nk; ++k) K[k] = keyframes_[k]->pose;
    rep.keyframeGraph = optimizePoseGraph(K, kfEdges, graphOptions(p_.poseGraphDistanceKeyframes));
    // As compiled, each keyframe gets its new pose and the correction new * inv(new) = I is applied to the frames
    // of its segment, i.e. the non-keyframes keep their pass-1 poses until pass 3 (VERIFIED, FUN_18004f190 tail).
    for (int k = 0; k < nk; ++k) keyframes_[k]->pose = K[k];
  }

  // (3) FUN_180050bb0(impl, P+0xc8, true): keyframes = group 0 (one rigid, fixed body), every other frame its own
  // group, through FUN_180093bc0.
  std::vector<int> group(n);
  int next = 1;
  for (int i = 0; i < n; ++i) group[i] = ord[i] >= 0 ? 0 : next++;
  if (stop()) return rep;
  P = loadPoses();
  rep.groupedGraph = optimizeGroupedPoseGraph(P, group, frameEdges(), graphOptions(p_.poseGraphDistanceFrames));
  storePoses(P);
  rep.totalMs = msSince(t0);
  return rep;
}

namespace {

std::shared_ptr<open3d::geometry::PointCloud> toOpen3d(const Cloud& c) {
  auto pc = std::make_shared<open3d::geometry::PointCloud>();
  pc->points_.reserve(c.size());
  pc->normals_.reserve(c.size());
  pc->colors_.reserve(c.size());
  for (size_t i = 0; i < c.size(); ++i) {
    pc->points_.push_back(c.points[i].cast<double>());
    pc->normals_.push_back(c.normals[i].cast<double>());
    const cv::Vec3b& b = c.colors[i];  // BGR -> RGB in [0, 1]
    pc->colors_.emplace_back(b[2] / 255.0, b[1] / 255.0, b[0] / 255.0);
  }
  return pc;
}

}  // namespace

OfflineReport Fusion::optimizeOffline(const PostScanControl* ctl) {
  namespace reg = open3d::pipelines::registration;
  const auto t0 = std::chrono::steady_clock::now();
  OfflineReport rep;
  groupClouds_.clear();
  const int n = static_cast<int>(frames_.size());
  if (n == 0) return rep;
  rep.ran = true;
  // optimize_offline: G = max(nKeyframes / P+0xc0, P+0x80).
  const int G = std::max(static_cast<int>(keyframes_.size()) / std::max(1, p_.offlineGroupDivisor), p_.offlineMinGroup);
  rep.groupSize = G;
  // FUN_1800519e0: a status-5 frame (first / relocalised) or a full group starts a new group.
  std::vector<std::vector<int>> groups;
  for (int i = 0; i < n; ++i) {
    if (groups.empty() || frames_[i]->status == FrameStatus::Anchor || static_cast<int>(groups.back().size()) == G)
      groups.emplace_back();
    groups.back().push_back(i);
  }
  rep.groups = static_cast<int>(groups.size());

  // Intra-group refinement. Factory: FUN_180099480, a joint projective multi-view ICP over all frame pairs of the
  // group (type P+0x70, 50 iterations, 0.001, 1.0 mm, cos 15) = refineMultiView. The alternative
  // (offlineIntraJoint = false) is the Open3D-style approximation: projective ICP per pair (same association, same
  // limits) -> edges with the point-to-point information -> optimizePoseGraph (distance 1.0); measured worse.
  const auto ti = std::chrono::steady_clock::now();
  IcpParams ip;
  ip.type = p_.icpType;
  ip.iterations = p_.offlineIntraIterations;
  ip.minInlierRatio = 0;
  ip.maxDistance = p_.offlineIntraDistance;
  ip.minNormalCos = p_.offlineIntraNormalCos;
  ip.lambda = p_.photometricLambda;  // ASSUMPTION: the literal 0.3 of the tracker; not passed to FUN_180099480
  ip.convergence = p_.offlineIntraConvergence;
  int groupsDone = 0;
  for (const auto& g : groups) {
    if (ctl && ctl->cancelled()) {
      rep.cancelled = true;
      return rep;
    }
    if (ctl) ctl->report(0.1 * groupsDone++ / std::max<size_t>(1, groups.size()), "app.stage.optimiseGroups");
    const int m = static_cast<int>(g.size());
    if (m >= 2 && p_.offlineIntraJoint) {
      std::vector<const Frame*> fs(m);
      std::vector<Mat4> P(m);
      for (int a = 0; a < m; ++a) {
        fs[a] = frames_[g[a]].get();
        P[a] = frames_[g[a]]->pose;
      }
      const MultiViewResult mv = refineMultiView(fs, P, lo_, ip);
      rep.intraPairs += m * (m - 1) / 2;
      rep.intraEdges += mv.pairsWithInliers;
      for (int a = 0; a < m; ++a) frames_[g[a]]->pose = P[a];
    } else if (m >= 2) {
      std::vector<std::pair<int, int>> pairs;
      for (int a = 0; a < m; ++a)
        for (int b = a + 1; b < m; ++b) pairs.emplace_back(a, b);
      std::vector<PoseEdge> pe(pairs.size());
      std::vector<char> use(pairs.size(), 0);
      cv::parallel_for_(cv::Range(0, static_cast<int>(pairs.size())), [&](const cv::Range& r) {
        for (int q = r.start; q < r.end; ++q) {
          const auto [a, b] = pairs[q];
          const Frame& fs = *frames_[g[a]];
          const Frame& fd = *frames_[g[b]];
          Mat4 T = fd.pose.inverse() * fs.pose;
          runIcp(fs, fd, lo_, T, ip);
          const Mat6 info = informationMatrix(fs, fd, lo_, T, ip.maxDistance, ip.minNormalCos);
          if (!T.allFinite() || info(5, 5) < p_.offlineMinPairCorrespondences) continue;
          pe[q] = {a, b, T, info, b != a + 1};
          use[q] = 1;
        }
      });
      std::vector<PoseEdge> edges;
      for (size_t q = 0; q < pe.size(); ++q)
        if (use[q]) edges.push_back(pe[q]);
      rep.intraPairs += static_cast<int>(pairs.size());
      rep.intraEdges += static_cast<int>(edges.size());
      std::vector<Mat4> P(m);
      for (int a = 0; a < m; ++a) P[a] = frames_[g[a]]->pose;
      optimizePoseGraph(P, edges, graphOptions(p_.offlineIntraDistance));
      for (int a = 0; a < m; ++a) frames_[g[a]]->pose = P[a];
    }
    // FUN_180040e30 + voxel_filter(P+0x78).
    Cloud merged;
    for (int i : g) merged.append(frameToCloud(*frames_[i], frames_[i]->pose));
    groupClouds_.push_back(voxelFilter(merged, p_.offlineVoxel, p_.voxelFactoryCentre));
    rep.cloudPoints += groupClouds_.back().size();
  }
  rep.intraMs = msSince(ti);

  // Inter-group alignment. Factory: OptimizeClouds(groups, type, 50, 0.001, 3.0 mm, cos 15) -> FUN_180095440, one
  // dense joint multi-view ICP = refineClouds (geometric term only). The alternative (offlineInterJoint = false) is
  // the Open3D multiway approximation: (coloured) ICP for every group pair (3.0 mm, 50 iterations; no normal-angle
  // test), GetInformationMatrixFromPointClouds, optimizePoseGraph; measured worse.
  const auto tg = std::chrono::steady_clock::now();
  const int ng = static_cast<int>(groups.size());
  std::vector<Mat4> C(ng, Mat4::Identity());
  if (ng >= 2 && p_.offlineInterJoint) {
    const CloudRefineResult cr = refineClouds(
        groupClouds_, C, p_.offlineInterDistance, p_.offlineInterNormalCos, p_.offlineInterIterations,
        p_.offlineInterConvergence, [&](int it, int total) {
          if (ctl && ctl->cancelled()) {
            rep.cancelled = true;
            return false;
          }
          if (ctl) ctl->report(0.1 + 0.9 * it / std::max(1, total), "app.stage.optimiseClouds");
          return true;
        },
        p_.offlineFastNN);
    if (rep.cancelled) return rep;
    rep.interPairs = cr.pairs;
    rep.interEdges = cr.pairs;
    rep.interIterations = cr.iterations;
  } else if (ng >= 2) {
    std::vector<std::shared_ptr<open3d::geometry::PointCloud>> pcs(ng);
    for (int a = 0; a < ng; ++a) pcs[a] = toOpen3d(groupClouds_[a]);
    std::vector<std::pair<int, int>> pairs;
    for (int a = 0; a < ng; ++a)
      for (int b = a + 1; b < ng; ++b) pairs.emplace_back(a, b);
    std::vector<PoseEdge> pe(pairs.size());
    std::vector<char> use(pairs.size(), 0);
    cv::parallel_for_(cv::Range(0, static_cast<int>(pairs.size())), [&](const cv::Range& r) {
      for (int q = r.start; q < r.end; ++q) {
        const auto [a, b] = pairs[q];
        if (pcs[a]->IsEmpty() || pcs[b]->IsEmpty()) continue;
        // Open3D throws when a pair has no correspondence at all; such a pair simply gives no edge.
        try {
          const reg::ICPConvergenceCriteria crit(1e-6, 1e-6, p_.offlineInterIterations);
          const auto res =
              p_.icpType == IcpType::PointToPlanePhotometric
                  ? reg::RegistrationColoredICP(*pcs[a], *pcs[b], p_.offlineInterDistance, Mat4::Identity(),
                                                reg::TransformationEstimationForColoredICP(1.0 - p_.photometricLambda),
                                                crit)
                  : reg::RegistrationICP(*pcs[a], *pcs[b], p_.offlineInterDistance, Mat4::Identity(),
                                         reg::TransformationEstimationPointToPlane(), crit);
          const Mat6 info =
              reg::GetInformationMatrixFromPointClouds(*pcs[a], *pcs[b], p_.offlineInterDistance, res.transformation_);
          if (!res.transformation_.allFinite() || info(5, 5) < p_.offlineMinPairCorrespondences) continue;
          pe[q] = {a, b, res.transformation_, info, b != a + 1};
          use[q] = 1;
        } catch (const std::exception&) {
          use[q] = 0;
        }
      }
    });
    std::vector<PoseEdge> edges;
    for (size_t q = 0; q < pe.size(); ++q)
      if (use[q]) edges.push_back(pe[q]);
    rep.interPairs = static_cast<int>(pairs.size());
    rep.interEdges = static_cast<int>(edges.size());
    optimizePoseGraph(C, edges, graphOptions(p_.offlineInterDistance));
  }
  if (ng >= 2) {
    for (int a = 0; a < ng; ++a) {
      for (int i : groups[a]) frames_[i]->pose = C[a] * frames_[i]->pose;
      const Eigen::Matrix3f R = C[a].topLeftCorner<3, 3>().cast<float>();
      const Eigen::Vector3f t = C[a].topRightCorner<3, 1>().cast<float>();
      Cloud& c = groupClouds_[a];
      for (size_t k = 0; k < c.size(); ++k) {
        c.points[k] = R * c.points[k] + t;
        c.normals[k] = R * c.normals[k];
      }
    }
  }
  rep.interMs = msSince(tg);
  rep.totalMs = msSince(t0);
  return rep;
}

std::unique_ptr<Fusion> Fusion::cloneForPostScan(const FusionParams* params) const {
  auto c = std::make_unique<Fusion>(params ? *params : p_, lo_, hi_);
  c->rng_ = rng_;
  c->stats_ = stats_;
  c->frames_.reserve(frames_.size());
  for (const FramePtr& f : frames_) c->frames_.push_back(std::make_shared<Frame>(*f));  // shallow: images are shared
  for (const FramePtr& k : keyframes_) c->keyframes_.push_back(c->frames_.at(static_cast<size_t>(k->index)));
  c->edges_ = edges_;
  c->loopEdges_ = loopEdges_;
  return c;
}

bool Fusion::adoptPostScan(Fusion& o) {
  if (o.frames_.size() != frames_.size()) return false;
  for (size_t i = 0; i < frames_.size(); ++i) frames_[i]->pose = o.frames_[i]->pose;
  loopEdges_ = std::move(o.loopEdges_);
  groupClouds_ = std::move(o.groupClouds_);
  return true;
}

Mat4 poseBtoA(const Mat4& poseB, const Mat4& E_AB) { return E_AB.inverse() * poseB * E_AB; }

}  // namespace fox::fusion
