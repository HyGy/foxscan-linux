// Fox calibration file (calib_<SN>.txt): parser and decoder tables.
// Mirrors rgbdfusion::OneShotDeviceParameter::load_wstring and OneShotImpl init (FUN_1800293a0), see
// re/notes/oneshot_and_calib.md and tools/fox_calib.py.
#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace fox {

// One device row: OpenCV intrinsics + distortion (k1 k2 p1 p2 k3) and the pose X_dev = R * X_A + t (mm).
struct CameraParams {
  cv::Matx33d K = cv::Matx33d::eye();
  cv::Vec<double, 5> dist = cv::Vec<double, 5>::zeros();
  cv::Vec3d rvec{0, 0, 0};
  cv::Matx33d R = cv::Matx33d::eye();
  cv::Vec3d t{0, 0, 0};
};

// Epipolar scan line of the rectified camera-A image: y = a * x + b.
struct ScanLine {
  int idx = 0;
  double a = 0, b = 0;
};

struct Calibration {
  int width = 0, height = 0;
  double stripePitch = 0, rowPitch = 0;  // projector px
  int nRows = 0, nStripes = 0;
  int rowPhase = 0, colOffset = 0;
  CameraParams camA, camB, proj;  // file rows 1, 2, 3
  std::vector<ScanLine> lines;
  std::vector<std::vector<int>> codes;  // code table, values 1..4
  int type = 1;                         // 2 = 6-row code (every code row has 6 ints), else 1 (4-row)
  // Footer (informational; the factory decoder ignores it).
  std::string footer, devId, calibDate, calibType, softVersion;
};

struct ParseResult {
  bool ok = false;
  std::string error;  // human readable, includes the offending line number
  Calibration calib;
};

// Never throws; malformed input yields ok == false with a message.
ParseResult parseCalibration(const std::string& text);
ParseResult loadCalibrationFile(const std::string& path);

// Rectification of camera A against the projector.
struct Rectification {
  cv::Matx33d R1, R2;
  cv::Matx34d P1, P2;
  cv::Matx44d Q;
};

// OpenCV 3.4 cvStereoRectify (flags=0, alpha=-1) as in rgbdfusion FUN_180001560. legacyFocal = false uses the
// OpenCV >= 4 focal rule (mean fy); it gives no decoded points on real data and exists for comparison only.
Rectification stereoRectify34(const cv::Matx33d& K1, const cv::Vec<double, 5>& D1, const cv::Matx33d& K2,
                              const cv::Vec<double, 5>& D2, cv::Size size, const cv::Matx33d& R,
                              const cv::Vec3d& T, bool legacyFocal = true);

// Everything the decoder derives from the calibration (OneShotImpl initialisation).
struct DecoderTables {
  Rectification rect;
  cv::Mat map1, map2;       // CV_32FC1, initUndistortRectifyMap(K_A, D_A, R1, P1) for remap of camera A
  cv::Mat stripeTable;      // CV_64F nStripes x height: rectified projector x of stripe s at rectified row y
  int ncyc = 6;             // rows per code cycle (6 if type == 2 else 4)
  cv::Mat bits;             // CV_8U ncyc x min(nStripes, cols): (code - 1) & 1, cropped at -colOffset
  // lists[rowType][code3] -> stripes s with bits[r][s] | bits[r][s+1] << 1 | bits[r][s+2] << 2
  std::vector<std::vector<std::vector<int>>> lists;
  std::vector<int> rowType;  // size nRows: (L - rowPhase + ncyc) % ncyc
};

struct TablesResult {
  bool ok = false;
  std::string error;
  DecoderTables tables;
};

TablesResult buildDecoderTables(const Calibration& c, bool legacyFocal = true);

}  // namespace fox
