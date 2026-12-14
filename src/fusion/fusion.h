// Factory keyframe RGB-D SLAM, live part (rgbdfusion::RGBDFusion, re/notes/fusion.md §2-3): preprocessing, frame
// matching (SIFT / FPFH + 3-point RANSAC, then projective point-to-plane + photometric ICP), keyframes and
// relocalisation; and the post-scan optimisation (§5): pose graphs, exhaustive keyframe loop pairs and the grouped
// refinement of optimize_offline.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <vector>

#include "fusion/features.h"
#include "fusion/frame.h"
#include "fusion/icp.h"
#include "fusion/posegraph.h"
#include "fusion/turntable.h"

namespace fox::fusion {

enum class MatchMode { Sift = 0, Fpfh = 1, SiftThenFpfh = 2 };

// rgbdfusion::RGBDParameter with the Fox live overrides (FUN_18002a5b0), re/notes/fusion.md §2.
struct FusionParams {
  bool relocalisation = true;          // P+0x00
  int keyframeInterval = 15;           // P+0x08
  MatchMode matchMode = MatchMode::SiftThenFpfh;  // P+0x0c
  SiftParams sift;                     // P+0x14 nfeatures + ctor literals
  int ransacIterations = 6000;         // P+0x18
  double edgeRatioOdometry = 0.9;      // P+0x20
  double edgeRatioLoop = 0.999;        // P+0x28 (loop pairs)
  double edgeRatioKeyframe = 0.999;    // P+0x28 as compiled for the keyframe match (kind 1); a separate knob only for experiments
  double ransacDistance = 3.0;         // P+0x30
  double ransacNormalCos = 0.8660254037844387;  // P+0x38
  FpfhParams fpfh;                     // P+0x40 / P+0x44 (approximation)
  int icpIterations = 3;               // P+0x48
  double icpMinRatioOdometry = 0.3;    // P+0x50
  double icpMaxDistance = 3.0;         // P+0x58
  double icpMinRatioLoop = 0.5;        // P+0x60
  double icpNormalCos = 0.9659258262890683;  // P+0x68
  IcpType icpType = IcpType::PointToPlanePhotometric;  // P+0x70
  double photometricLambda = 0.3;      // literal
  double gradientSigma = 2.0;          // literal
  int minFirstFramePoints = 501;       // literal (< 0x1f5 -> discard)
  int relocalisationCandidates = 20;   // literal
  // Deviations from the factory (all off by default; task 07 notes): the factory keeps the first frame as the
  // anchor even if it has almost no SIFT keypoints, and then loses every later frame for good.
  int minFirstFrameSift = 0;           // first-frame quality gate: also needs this many SIFT keypoints (0 = off)
  bool reanchorWhenLost = false;       // discard a nearly empty model after reanchorLostFrames lost frames
  int reanchorLostFrames = 15;         // consecutive lost frames that trigger the restart (1.5 s at 10 fps)
  int reanchorMaxFrames = 3;           // restart only if at most this many frames are tracked (else relocalise)
  int reanchorMinSift = 30;            // the new first frame needs this many SIFT keypoints
  uint32_t seed = 1;                   // our addition: the factory seeds rand() with time()

  // Post-scan loop-pair speedups (all off = the factory's exhaustive loop; measured in docs/tasks/06-fusion.md and 18-qt-gui.md).
  // loopFastMatch: descriptor matching by one matrix product instead of cv::BFMatcher (same matches up to float ties).
  // loopMaxAngleDeg / loopMaxDistMm: skip keyframe pairs whose current camera poses differ by more than this viewing
  // angle / camera-centre distance (0 = no limit): such views cannot share enough surface for the ICP ratio of 0.5.
  // loopMaxPairs: evaluate at most this many pairs, the ones with the most similar viewpoints first (0 = all).
  // offlineFastNN: the inter-group refinement (optimize_offline) finds nearest neighbours with a uniform grid instead of the
  // KD-tree (same correspondences, several times faster).
  bool offlineFastNN = false;
  // Keyframe check by geometry (deviation, off = factory): when the feature match of a new frame against the last
  // keyframe fails, try ICP from the chained pose (keyframe -> frame through the odometry); if it passes the loop ICP
  // inlier ratio the frame still matches the keyframe and no new keyframe is made. In Geometry mode (FPFH only) the
  // keyframe feature match fails almost always, so every frame becomes a keyframe (task 18 notes, 504 of 515 frames).
  bool keyframeCheckIcp = false;
  bool loopFastMatch = false;
  double loopMaxAngleDeg = 0;
  double loopMaxDistMm = 0;
  int loopMaxPairs = 0;

  // Tracking robustness (deviations, all off = factory; measured in docs/tasks/06-fusion.md "Tracking robustness").
  // The factory has no motion model: the odometry starts from the feature RANSAC pose or, in Geometry mode when the
  // RANSAC fails, from the identity. These options add a constant-velocity prediction (relative motion of the last two
  // tracked frames, scaled by the pair-id gap; identity when the gap exceeds trackMaxPredictGap) and track by ICP from
  // it. Every pose they produce passes the factory ICP gate at the factory distance (trackIcpFinalDistance, ratio
  // icpMinRatioOdometry at every final iteration), never the widened 10 mm of the Geometry fallback.
  // trackMotionPrior: before the feature match, ICP from the prediction against the last tracked frame.
  bool trackMotionPrior = false;
  // trackRetryFrames: when the odometry (and the prior) fail, ICP from the prediction against the last N tracked
  // frames (N = 1: the last frame only) before relocalisation.
  int trackRetryFrames = 0;
  // Coarse-to-fine schedule for the prior / retry ICP: one ungated level of icpIterations per entry (max distance,
  // mm), then the gated final level. Empty = only the final level.
  std::vector<double> trackIcpSchedule;
  double trackIcpFinalDistance = 3.0;  // = the factory P+0x58 before the Geometry fallback widens it
  int trackFinalIterations = 3;        // = P+0x48
  int trackMaxPredictGap = 5;          // pair-id gap beyond which the prediction is the identity (no extrapolation)
  // Reject a prior / retry pose that ends farther than this from the prediction (0 = no check; mm at the frame's
  // mean depth, i.e. translation + rotation x depth).
  double trackMaxPredictionErrorMm = 0;
  // Reject a prior / retry / ICP-relocalisation pose whose last ICP update is larger than this (not converged, e.g.
  // sliding along a smooth surface; 0 = no check; mm at the frame's mean depth).
  double trackMaxLastStepMm = 0;
  // ICP relocalisation: when the factory relocalisation fails, try this many keyframes by ICP (same levels and gate):
  // half of them the keyframes nearest to the last tracked pose, starting from that pose; the other half in turn
  // through all keyframes, starting from the keyframe's own pose. A success is a relocalisation (anchor + keyframe).
  int trackIcpRelocalisation = 0;
  // Extra RANSAC runs (fresh random triples, same matches) when an odometry / relocalisation RANSAC fails.
  int trackRansacRetries = 0;
  // Seed the odometry / relocalisation random engine per frame (seed, frame id) instead of one running stream, so a
  // frame's result does not depend on how many random numbers earlier frames used.
  bool trackPerFrameSeed = false;

  // Manual turntable / base-plane exclusion (task 16): enabled = apply the constraint set with setTurntable() in
  // preprocess (factory: only in table scan mode; the factory constraint filters tracking and the fused cloud alike).
  TurntableParams turntable;

  // Post-scan optimisation (re/notes/fusion.md §2 and §5).
  int poseGraphIterations = 1000;      // literal of FUN_180050bb0 / FUN_18004f190
  double poseGraphPreference = 1.0;    // literal
  double poseGraphPrune = 0.25;        // literal of FUN_180098f30
  double poseGraphDistanceFrames = 1.0;     // P+0xc8 (Fox live 1.0)
  double poseGraphDistanceKeyframes = 3.0;  // P+0xd0 (Fox live 3.0)
  bool optimizeOffline = true;         // SingleBuildAFScan=1 (factory default) runs optimize_offline
  double offlineVoxel = 1.0;           // P+0x78 (Fox live 1.0), voxel size of the merged group clouds, mm
  bool voxelFactoryCentre = true;      // voxel_filter reference point as compiled (see voxelFilter)
  int offlineMinGroup = 15;            // P+0x80
  int offlineIntraIterations = 50;     // P+0x84
  bool offlineIntraJoint = true;       // dense joint solve as the factory (false: pairwise ICP + pose graph)
  double offlineIntraConvergence = 0.001;  // P+0x88
  double offlineIntraDistance = 1.0;   // P+0x90 (Fox live 1.0)
  double offlineIntraNormalCos = 0.9659258262890683;  // P+0x98
  int offlineInterIterations = 50;     // P+0xa0
  bool offlineInterJoint = true;       // dense joint solve as the factory (false: pairwise ICP + pose graph)
  double offlineInterConvergence = 0.001;  // P+0xa8
  double offlineInterDistance = 3.0;   // P+0xb0 (Fox live 3.0)
  double offlineInterNormalCos = 0.9659258262890683;  // P+0xb8 (Fox live cos 15)
  int offlineGroupDivisor = 50;        // P+0xc0: group = max(nKeyframes / 50, 15) frames
  // Only for the pairwise approximation (offline*Joint = false): pairs with fewer correspondences give no edge.
  int offlineMinPairCorrespondences = 30;

  static FusionParams factory() { return {}; }
  // SLAM Mode "Geometry" (ScannerParams[0] == 0, rgbdfusionPlugin FUN_18002a5b0, re/notes/scan_settings.md section 1):
  // FPFH-only matching (P+0x0c = 1) and point-to-plane ICP without the photometric term (P+0x70 = 1). Everything else
  // is the factory table.
  static FusionParams factoryGeometry() {
    FusionParams p;
    p.matchMode = MatchMode::Fpfh;
    p.icpType = IcpType::PointToPlane;
    return p;
  }
};

// Which RANSAC edge ratio / ICP minimum ratio a match uses (Match `kind`, re/notes/fusion.md §3.5).
enum class MatchKind { Odometry = 0, Keyframe = 1, Loop = 2 };

// A stored match ("match info"): dst = T * src in the camera-B frames of the two frames, with the 6x6 point-to-point
// information matrix (Open3D convention) for the pose graph.
struct MatchEdge {
  int src = -1, dst = -1;  // frame indices (Frame::index)
  Mat4 T = Mat4::Identity();
  Mat6 information = Mat6::Zero();
};

struct MatchResult {
  bool ok = false;
  Mat4 T = Mat4::Identity();
  Mat6 information = Mat6::Zero();
  bool usedFpfh = false;
  bool identityFallback = false;  // Geometry mode: RANSAC failed, ICP started from the identity
  double icpDistance = 0;         // max correspondence distance the ICP used
  RansacResult ransac;
  IcpResult icp;
  double msMatch = 0, msRansac = 0, msIcp = 0;  // diagnostics: descriptor matching, RANSAC, ICP + information matrix
};

// Cooperative cancel + progress for the post-scan steps. `progress` may be called from worker threads (keep it cheap);
// fractions are local to the call (0..1), `stage` is an i18n key of the app layer.
struct PostScanControl {
  const std::atomic<bool>* cancel = nullptr;
  std::function<void(double fraction, const char* stage)> progress;
  bool cancelled() const { return cancel && cancel->load(); }
  void report(double fraction, const char* stage) const {
    if (progress) progress(fraction, stage);
  }
};

struct PostScanReport {
  bool cancelled = false;
  PoseGraphReport frameGraph, keyframeGraph, groupedGraph;
  int loopPairsTried = 0, loopPairsMatched = 0;
  int loopPairsSkipped = 0;  // not evaluated: too few features (exact), pose prior or pair budget (loopMax*)
  double loopMs = 0, totalMs = 0;
  double loopCpuMatchMs = 0, loopCpuRansacMs = 0, loopCpuIcpMs = 0;  // summed over all threads
};

struct OfflineReport {
  bool ran = false, cancelled = false;
  int groups = 0, groupSize = 0;
  int intraPairs = 0, intraEdges = 0;  // projective ICP pairs tried / used as edges
  int interPairs = 0, interEdges = 0;  // group-cloud ICP pairs tried / used as edges
  size_t cloudPoints = 0;              // points of the voxel-filtered group clouds
  int interIterations = 0;             // iterations the inter-group refinement ran (limit offlineInterIterations)
  double intraMs = 0, interMs = 0, totalMs = 0;
};

// Why keyframes exist and how the matches behave (diagnostics of the tracker, no influence on the result).
struct TrackStats {
  int odoTried = 0, odoOk = 0;
  int odoRansacFail = 0;           // feature RANSAC failed (Geometry mode: identity start + wider ICP, else lost)
  int odoIcpFail = 0;              // ICP failed after the RANSAC / fallback pose
  int kfChecks = 0;                // match of a new frame against the last keyframe (ref != keyframe)
  int kfRansacFail = 0, kfIcpFail = 0;  // causes of a failed keyframe check
  int kfIcpSaved = 0;              // failed feature checks rescued by the chained-pose ICP (keyframeCheckIcp)
  int kfByFailure = 0;             // keyframes created because that check failed
  int kfByInterval = 0;            // keyframes created because the interval was reached
  int kfByRelocalisation = 0;      // keyframes created by relocalisation
  int kfFirst = 0;                 // anchor frames (first frame / restart)
  int relocTried = 0, relocOk = 0;
  long ransacMatchesSum = 0, ransacCalls = 0;  // mean mutual matches per feature RANSAC call
  int priorTried = 0, priorOk = 0;  // trackMotionPrior
  int retryTried = 0, retryOk = 0;  // trackRetryFrames (frames that reached the retry / were saved by it)
  int predictionRejected = 0;       // prior / retry / ICP-relocalisation poses rejected by trackMaxPredictionErrorMm
  int icpRelocTried = 0, icpRelocOk = 0;  // trackIcpRelocalisation (frames)
  int notConverged = 0;             // prior / retry / ICP-relocalisation ICP rejected by trackMaxLastStepMm
};

// Per-frame diagnostics of track() (no influence on the result; fox-replay --diag writes them).
enum class TrackPath { None = 0, First, Prior, Factory, Retry, Relocalised, IcpRelocalised, Lost };
struct TrackDiag {
  TrackPath path = TrackPath::None;
  int refId = -1;              // pair id (FrameInput::id) of the last tracked frame when this frame arrived
  int gap = 0;                 // id gap to it
  // Factory odometry match against the last tracked frame.
  bool odoRun = false;
  int matches = 0, inliers = 0;  // mutual feature matches, best RANSAC inliers
  bool ransacOk = false, identityFallback = false;
  double icpFirstRatio = -1, icpLastRatio = -1;  // inlier ratio of the first / last ICP accumulation
  int icpFailIteration = -1;   // iteration whose ratio fell below the gate (-1: none)
  double icpMaxDistance = 0;   // distance the factory ICP used (Geometry fallback widens it to 10)
  double transCond = -1;       // min / max eigenvalue of the translational ICP normal matrix (sliding indicator)
  // Prior / retry ICP (options).
  bool priorRun = false, priorOk = false;
  double priorFirstRatio = -1, priorLastRatio = -1;
  double predErrorMm = -1;     // distance between the accepted pose and the prediction (prior / retry paths)
  double lastStepMm = -1;      // size of the last ICP update of the prior / retry ICP (mm at the mean depth)
  int retryTried = 0;
  int relocTried = 0;
};

struct TrackResult {
  FrameStatus status = FrameStatus::Lost;
  Mat4 pose = Mat4::Identity();
  int index = -1;           // Frame::index if tracked
  bool relocalised = false;
  bool restarted = false;   // the model was discarded and tracking restarts (reanchorWhenLost); frame indices restart
  bool newKeyframe = false;  // a keyframe was added while processing this frame (the previous frame or this one)
  double ms = 0;            // tracking time
  TrackDiag diag;
};

class Fusion {
 public:
  Fusion(const FusionParams& params, const Camera& lo, const Camera& hi);

  // RGBDFusion::preprocess (FUN_180053db0): vertex/normal maps, SIFT with 3-D lift, gradient images. Thread-safe;
  // frames may be preprocessed in parallel and then tracked in order.
  FramePtr preprocess(FrameInput in) const;

  // FUN_18004ed90 + FUN_180055500: track a preprocessed frame against the last tracked frame, maintain keyframes,
  // relocalise on failure. Frames must be passed in capture order (not thread-safe).
  TrackResult track(const FramePtr& f);

  // Turntable constraint (the factory set_constraint, applied inside preprocess when params().turntable.enabled).
  // The plane is given in the camera-A frame and moved to the camera-B frame with E_AB (X_B = E X_A). Thread-safe
  // against concurrent preprocess calls; applies to frames preprocessed afterwards.
  void setTurntable(const BasePlane& planeInCameraA, const Mat4& E_AB);
  void setTurntableConstraint(const TurntableConstraint& inCameraB);
  void clearTurntable();
  // The active constraint in the camera-B frame (null = none), also when `enabled` is false.
  std::shared_ptr<const TurntableConstraint> turntableConstraint() const;

  // Match (FUN_18004c620): feature RANSAC initial pose, then ICP; T maps src to dst. Not const: the FPFH fallback
  // caches features in the frames and the RANSAC engine advances.
  MatchResult match(Frame& src, Frame& dst, MatchKind kind, bool noFallback, bool setB);

  // RGBDFusion::optimize_poses (§5.1), run after the last frame: (1) pose graph over all tracked frames with the
  // stored edges (distance P+0xc8), (2) loop closure: Match(kf_j, kf_i, kind 2) for every keyframe pair j >= i + 2
  // in parallel, keyframe graph with the keyframe-to-keyframe edges and the loop edges (distance P+0xd0); only the
  // keyframe poses are updated (as compiled), (3) the frame graph again with all keyframes as one fixed rigid group.
  // Updates the frame poses; the loop edges are appended to loopEdges().
  PostScanReport optimizePoses(const PostScanControl* ctl = nullptr);

  // RGBDFusion::optimize_offline (§5.2, runs when SingleBuildAFScan=1): consecutive frame groups of
  // max(nKeyframes / 50, 15) frames (an anchor frame starts a new group); each group refined, merged and
  // voxel-filtered; the group clouds aligned to each other; the corrections applied to the frame poses.
  // Inside a group refineMultiView (FUN_180099480), between groups refineClouds (OptimizeClouds); with
  // offlineIntraJoint / offlineInterJoint = false the Open3D-style approximation (pairwise ICP edges +
  // optimizePoseGraph) is used instead (measured worse, task 06 notes). groupClouds() holds the voxel-filtered group
  // clouds afterwards (with the inter-group corrections applied).
  OfflineReport optimizeOffline(const PostScanControl* ctl = nullptr);

  // The post-scan steps rewrite the poses of every frame, which readers of the live model must not see half done. They
  // therefore run on a private copy (frames share their image data, the poses are separate) and the result is taken over
  // in one step. Cancelling just drops the copy: the tracking poses are untouched.
  // `params` (optional) replaces the parameters of the copy, e.g. to compare post-scan variants on the same tracking result.
  std::unique_ptr<Fusion> cloneForPostScan(const FusionParams* params = nullptr) const;
  // Takes the poses, loop edges and group clouds of `optimised` (a clone of this tracker, same frame count).
  bool adoptPostScan(Fusion& optimised);

  const TrackStats& trackStats() const { return stats_; }
  const std::vector<FramePtr>& frames() const { return frames_; }
  const std::vector<FramePtr>& keyframes() const { return keyframes_; }
  const std::vector<MatchEdge>& edges() const { return edges_; }
  const std::vector<MatchEdge>& loopEdges() const { return loopEdges_; }  // frame indices, from optimizePoses
  const std::vector<Cloud>& groupClouds() const { return groupClouds_; }
  const FusionParams& params() const { return p_; }
  const Camera& cameraLo() const { return lo_; }
  const Camera& cameraHi() const { return hi_; }

 private:
  void addTracked(const FramePtr& f, FrameStatus st, const Mat4& pose);
  bool relocalise(const FramePtr& f, TrackResult& r, std::mt19937& rng);
  // Constant-velocity prediction of the relative pose f -> frames_[cand] (see trackMotionPrior).
  Mat4 predictRelative(const Frame& f, size_t cand) const;
  // Prior / retry ICP: trackIcpSchedule levels, then the gated final level; T in/out (src -> dst).
  bool trackIcp(const Frame& src, const Frame& dst, Mat4& T, TrackDiag& d);
  bool icpRelocalise(const FramePtr& f, TrackResult& r);
  size_t icpRelocCursor_ = 0;  // round-robin position of trackIcpRelocalisation
  // Match with an explicit random engine (the loop pairs run in parallel, each with its own engine).
  MatchResult matchWith(Frame& src, Frame& dst, MatchKind kind, bool noFallback, bool setB, std::mt19937& rng,
                        bool fastMatch = false);
  std::vector<std::pair<int, int>> selectLoopPairs(std::vector<std::pair<int, int>> pairs) const;
  std::vector<PoseEdge> frameEdges() const;
  PoseGraphOptions graphOptions(double distance) const;

  FusionParams p_;
  TrackStats stats_;
  int lostStreak_ = 0;       // consecutive lost frames while a model exists
  bool restartPending_ = false;  // after a restart: the next anchor must also have reanchorMinSift keypoints
  Camera lo_, hi_;
  SiftExtractor sift_;
  std::mt19937 rng_;
  std::vector<FramePtr> frames_, keyframes_;
  std::vector<MatchEdge> edges_, loopEdges_;
  std::vector<Cloud> groupClouds_;
  mutable std::mutex turntableMu_;
  std::shared_ptr<const TurntableConstraint> turntable_;
};

// Camera-B pose -> camera-A pose as the plugin stores it (FUN_1800273a0): pose_A = inv(E) * pose_B * E, where E is
// the rigid transform A -> B (X_B = E X_A).
Mat4 poseBtoA(const Mat4& poseB, const Mat4& E_AB);

}  // namespace fox::fusion
