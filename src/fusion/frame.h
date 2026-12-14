// Per-frame data of the factory keyframe RGB-D SLAM (rgbdfusion::RGBDFrame, re/notes/fusion.md §3.2-3.3).
//
// All geometry is in the camera-B frame (mm). The low-resolution maps (160x90, K_B/8) drive the ICP; the
// high-resolution images (320x180, K_B/4) are used only for SIFT keypoints.
#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <opencv2/core.hpp>

#include <memory>
#include <vector>

namespace fox::fusion {

// Pinhole camera (rgbdfusion::CameraPinhole: width, height, fx, fy, cx, cy).
struct Camera {
  int width = 0, height = 0;
  double fx = 0, fy = 0, cx = 0, cy = 0;
  static Camera fromK(const cv::Matx33d& k, cv::Size size) {
    return {size.width, size.height, k(0, 0), k(1, 1), k(0, 2), k(1, 2)};
  }
};

using Mat4 = Eigen::Matrix4d;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Vec6 = Eigen::Matrix<double, 6, 1>;

// Factory frame status (RGBDFrame+0x70).
enum class FrameStatus { Lost = 0, New = 1, Ready = 2, Tracked = 3, Keyframe = 4, Anchor = 5 };

// 3-D feature set of one frame: keypoint pixel, 3-D point, normal and descriptor row (same order).
struct FeatureSet {
  std::vector<cv::Point2f> pixels;
  std::vector<Eigen::Vector3f> points, normals;
  cv::Mat descriptors;  // CV_32F, one row per keypoint
  size_t size() const { return points.size(); }
};

// Raw RGB-D input of one frame, as fox_depth's OneShotDecoder::process produces it.
struct FrameInput {
  cv::Mat depthLo, colorLo;  // CV_32F mm (0 = no data) / CV_8UC3 BGR, low resolution
  cv::Mat depthHi, colorHi;  // same, high resolution
  double timestamp = 0;
  int id = -1;               // caller's id (e.g. recorded pair number)
};

struct Frame {
  FrameInput in;
  cv::Mat vmap, nmap;           // CV_32FC3, low resolution; nmap is NaN where no triangle touches the pixel
  cv::Mat gray;                 // CV_8U gradient magnitude of the low-res gray (photometric ICP intensity)
  cv::Mat gradX, gradY;         // CV_32F derivatives of `gray`
  FeatureSet sift;              // SIFT on the high-res gray
  std::shared_ptr<FeatureSet> fpfh;  // computed on demand (fallback matcher)
  int validPoints = 0;          // pixels with a valid low-res normal (RGBDFrame::to_cloud size)

  // Tracking state.
  FrameStatus status = FrameStatus::New;
  int index = -1;               // position in the tracked-frame list (RGBDFrame+0x120)
  Mat4 pose = Mat4::Identity(); // camera-B frame -> world (world = camera-B frame of the first frame)

  // Drops data no longer needed once the frame is neither the last tracked frame nor a keyframe (the factory releases
  // the same kind of data, FUN_18004ed90). Keeps vmap/nmap/gray/gradients for later refinement steps.
  void releaseHeavy();
};
using FramePtr = std::shared_ptr<Frame>;

// rgbdfusion::ComputeVmapAndNmap @0x1800409d0: back-projection of every pixel (z = 0 gives a zero vertex) and the
// normalised sum of the cross products (down - p) x (right - p) of the pixel triangles whose three depths are
// non-zero. Pixels without any triangle keep a NaN normal.
void computeVertexNormalMaps(const cv::Mat& depth, const Camera& cam, cv::Mat& vmap, cv::Mat& nmap);

// Gray conversion of rgbdfusion::ConvertRGBToGray (BGR pixels, int(0.114 B + 0.587 G + 0.299 R)).
cv::Mat convertToGray(const cv::Mat& bgr);

// The gradient step of RGBDFusion::preprocess (FUN_180053db0): Gaussian-derivative (sigma) dx, dy of `gray8`,
// magnitude written to u8 (int truncation), then dx, dy recomputed of the magnitude image.
void computeGradientImages(const cv::Mat& gray8, double sigma, cv::Mat& magnitude, cv::Mat& dx, cv::Mat& dy);

// Number of non-NaN normals.
int countValidNormals(const cv::Mat& nmap);

}  // namespace fox::fusion
