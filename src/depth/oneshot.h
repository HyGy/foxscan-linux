// Fox one-shot depth decoder: C++ port of rgbdfusion::OneShot as captured in tools/oneshot_proto.py and
// re/notes/oneshot_and_calib.md (sections 2-5). The mesh, normals, RGB-D rasters and colour maps that the prototype
// does not implement follow the decompiled factory functions (FUN_180026dd0 mesh branch, FUN_180028c60,
// FUN_1800285c0, FUN_18001f770); see docs/tasks/03-decoder.md.
//
// Frames: the decoded points and the mesh are in the camera-A frame (mm). The RGB-D images are in the camera-B frame
// at 1/8 (160x90) and 1/4 (320x180) resolution, with K_B scaled by 1/8 and 1/4.
#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <atomic>
#include <vector>

#include "calib/calib.h"

namespace fox {

struct OneShotParams {
  // Factory defaults (OneShot ctor arguments of the rgbdfusionPlugin for DeviceType 22).
  double sigma = 2.0;           // Steger Gaussian sigma
  float darkness = -0.05f;      // second-derivative threshold (cc <= darkness)
  float maxOffset = 1.5f;       // |sub-pixel offset| < maxOffset
  int margin = 20;              // border margin (px)
  int adjacencyGap = 20;        // next feature on the same scan line closer than this -> adjacent
  int smooth = 5;               // vertical Viterbi bonus ([Algo] smooth)
  int minComponent = 300;       // connected components must be larger than this
  double zMin = 250, zMax = 400;  // depth window (mm)
  double edgeZ = 0.018;         // mesh: maxEdge / minZ < edgeZ
  double edgeRatio = 10.0;      // mesh: maxEdge / minEdge < edgeRatio

  // Horizontal Viterbi direction. Vendor (factory, default): a run is extended while consecutive features are NOT
  // adjacent (as compiled at 0x180025e1b). Intuitive: extended while they are adjacent.
  enum class Horizontal { Vendor, Intuitive };
  Horizontal horizontal = Horizontal::Vendor;

  // Remap of camera A. Factory (default): the factory's own float bilinear with truncation (FUN_18001fb40).
  // OpenCV: cv::remap INTER_LINEAR as the reference prototype does (fixed-point weights, rounding). Neither gives
  // more points or better labels on the measured frames (task 11), so the factory behaviour is the default.
  enum class Remap { OpenCV, Factory };
  Remap remap = Remap::Factory;

  bool keepRectified = false;   // keep the rectified camera-A image in the result
};

// One ridge feature (the record of FUN_180026090, layout of the prototype's feature list).
struct OneShotFeature {
  int x = 0, y = 0;   // pixel in the rectified camera-A image
  int prev = -1;      // previous feature of the vertical chain (set by the consistency step)
  int next = -1;      // next feature on the following scan line (-1 if none)
  int group = -1;     // chain id during labelling; component id after the consistency step
  int line = 0;       // scan-line index L (calibration line table)
  int label = -1;     // stripe label s (0..nStripes-1)
  uint8_t bit = 0;    // symbol bit
  uint8_t adj = 0;    // adjacent to the next feature (after consistency: and label + 1)
};

struct OneShotPoint {
  cv::Point3d p;      // camera-A frame (mm)
  int line = 0, stripe = 0, feature = 0;
};

// The factory "SimpleTriMesh" output (FUN_180028c60): only the vertices used by a triangle.
struct OneShotMesh {
  std::vector<cv::Point3f> vertices;   // camera-A frame (mm)
  std::vector<cv::Point3f> normals;    // normalised sum of (v1-v0)x(v2-v0) of the incident triangles
  std::vector<cv::Vec3i> triangles;
  std::vector<cv::Point2f> texcoords;  // (u / w, 1 - v / h) in the 1/8 colour image
};

// Wall-clock time per stage (ms).
struct OneShotTimings {
  double remap = 0, derivatives = 0, ridges = 0, linking = 0, bits = 0, labelling = 0, consistency = 0,
         triangulation = 0, mesh = 0, rgbd = 0, color = 0, total = 0;
};

// Reusable buffers; pass the same result object to the next call to avoid re-allocation. Contents unspecified.
struct OneShotScratch {
  cv::Mat rect, rectF, c, cc, rr, rc, off, ids;
  std::vector<std::pair<int, int>> stack;
  std::vector<int32_t> hist;
};

struct OneShotResult {
  // Status as returned by the factory decoder: 0 ok (at least one triangle), 2 nothing decoded,
  // 3 image size does not match the calibration, 4 empty image.
  int status = 4;
  std::vector<OneShotFeature> features;  // final state (after the consistency step)
  int chains = 0;                        // vertical chains used by the labelling
  std::vector<int> componentSizes;       // indexed by OneShotFeature::group
  cv::Mat grid;                          // CV_32S nRows x nStripes: accepted feature per cell, -1 if none
  std::vector<OneShotPoint> points;      // triangulated cells inside the depth window, grid row-major order
  OneShotMesh mesh;
  cv::Mat depthLo, depthHi;              // CV_32F, camera-B frame, z in mm, 0 = no data (process() only)
  cv::Mat colorLo, colorHi;              // CV_8UC3 undistorted camera B (process() with a B image only)
  cv::Mat rectified;                     // CV_8U, only with OneShotParams::keepRectified
  OneShotTimings timings;
  OneShotScratch scratch;
};

class OneShotDecoder {
 public:
  // Builds all per-calibration tables (rectification, maps, stripe table, code lists, scan lines, colour maps).
  // Returns nullptr and sets *error if the calibration cannot be used.
  static std::unique_ptr<OneShotDecoder> create(const Calibration& calib, const OneShotParams& params = {},
                                                std::string* error = nullptr);

  // Camera A only: features, labels, points and mesh (camera-A frame). grayA is the camera-A image as JMStudio
  // passes it to the decoder, i.e. already flipped by 180 degrees (fox-capture delivers it that way), CV_8UC1.
  // Thread-safe for concurrent calls with different result objects. Returns result.status.
  int decode(const cv::Mat& grayA, OneShotResult& result) const;

  // decode() without the remap: rectA is the already rectified camera-A image (CV_8UC1, calibration size).
  int decodeRectified(const cv::Mat& rectA, OneShotResult& result) const;

  // The factory OneShot::process: decode, then (status 0 only) rasterise the mesh into the 1/8 and 1/4 camera-B
  // depth images, and undistort camera B (bgrB: flipped like grayA, CV_8UC3, may be empty) to the same sizes.
  int process(const cv::Mat& grayA, const cv::Mat& bgrB, OneShotResult& result) const;

  const Calibration& calibration() const { return calib_; }
  const DecoderTables& tables() const { return tables_; }
  const OneShotParams& params() const { return params_; }
  // Vertical Viterbi bonus ("Sensitivity" slider, factory 1..10, default 5). Takes effect from the next decode(); safe
  // to call while other threads decode.
  void setSmooth(int smooth) { smooth_.store(smooth, std::memory_order_relaxed); }
  int smooth() const { return smooth_.load(std::memory_order_relaxed); }
  // Pinhole cameras of the RGB-D outputs (K_B scaled by 1/8 and 1/4) and their sizes.
  const cv::Matx33d& cameraLo() const { return kLo_; }
  const cv::Matx33d& cameraHi() const { return kHi_; }
  cv::Size sizeLo() const { return sizeLo_; }
  cv::Size sizeHi() const { return sizeHi_; }
  // Rigid transform camera A -> camera B: X_B = R * X_A + t (mm).
  const cv::Matx33d& rotationAB() const { return rAB_; }
  const cv::Vec3d& translationAB() const { return tAB_; }

  // Steger Gaussian derivative mask (k = 0 smoothing, 1 first, 2 second derivative), as rgbdfusion::GaussConvolve.
  static std::vector<float> stegerMask(int k, double sigma);

 private:
  OneShotDecoder() = default;
  void rasterise(const OneShotMesh& mesh, const cv::Matx33d& k, cv::Size size, cv::Mat& depth) const;

  Calibration calib_;
  DecoderTables tables_;
  OneShotParams params_;
  std::atomic<int> smooth_{5};
  std::vector<std::vector<cv::Point>> scanPoints_;  // per line-table entry: (x, y) samples of the scan line
  std::vector<float> m0_, m1_, m2_;
  cv::Matx33d kLo_, kHi_;
  cv::Size sizeLo_, sizeHi_;
  cv::Mat mapLoX_, mapLoY_, mapHiX_, mapHiY_;
  cv::Matx33d rAB_;
  cv::Vec3d tAB_;
  cv::Matx33d r1Inv_;
};

// Writes points (and normals if given, same size) as binary little-endian PLY. Returns false on I/O error.
bool writePly(const std::string& path, const std::vector<cv::Point3f>& points,
              const std::vector<cv::Point3f>* normals = nullptr, const std::vector<cv::Vec3i>* triangles = nullptr);

}  // namespace fox
