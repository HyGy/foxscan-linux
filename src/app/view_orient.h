// Display orientation and follow-camera maths of fox-scan (task 07). No GUI dependency; everything here is DISPLAY ONLY:
// the stored images, depth decoder, tracker and recorder are not affected by how the scanner is held.
//
// Conventions: the scan frame is the camera-A frame of the first tracked frame (x right, y down, z into the scene, mm).
// With the landscape (table) view the viewer stands behind the scanner with "up" = -y. For hand scanning the scanner
// is held upright, i.e. the sensor image is rotated by 90 deg against the object: the thumbnail is rotated and the 3D
// "up" vector follows (portrait rotation cw: up = -x, ccw: up = +x).
#pragma once
#include <string>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

namespace fox::app {

enum class DisplayOrientation { Landscape, Portrait };
enum class PortraitRotation { Cw, Ccw };

// setting: "auto" (hand -> portrait, table -> landscape) | "landscape" | "portrait"; an unknown value behaves like "auto".
DisplayOrientation selectOrientation(const std::string& setting, bool handMode);
// "cw" | "ccw"; anything else gives the default (cw).
PortraitRotation parsePortraitRotation(const std::string& s);

// Window of the portrait thumbnail: width / height of the factory camera-B thumbnail (about 160 x 290 px).
constexpr double kPortraitThumbAspect = 160.0 / 290.0;

// Landscape: the image unchanged. Portrait: rotated by 90 deg (cw / ccw) and centre-cropped to kPortraitThumbAspect.
// An empty input gives an empty output.
cv::Mat thumbnailForDisplay(const cv::Mat& img, DisplayOrientation o, PortraitRotation r);
// Centre crop to the given width / height ratio (never enlarges; an image that is narrower keeps its width and loses height).
cv::Mat cropToAspect(const cv::Mat& img, double aspectWOverH);

// The "up" direction of the viewer in the scan-frame axes of the camera (before the pose is applied).
Eigen::Vector3d upInCameraFrame(DisplayOrientation o, PortraitRotation r);

struct ViewParams {
  Eigen::Vector3d eye{0, 0, 0}, center{0, 0, 1}, up{0, -1, 0};
};

// View from the scanner's viewpoint: looks along the scanner's optical axis at `frameCentre`, with the eye `distance` mm
// behind that point; `worldFromCamera` is the pose of camera A (camera -> world, 4x4).
ViewParams followTarget(const Eigen::Matrix4d& worldFromCamera, const Eigen::Vector3d& frameCentre, double distance,
                        DisplayOrientation o, PortraitRotation r);

// Moves `cur` towards `target` by an exponential low-pass with time constant tauSec over dtSec seconds (centre and
// distance linearly, orientation by slerp). dt <= 0 returns `cur`, tau <= 0 returns `target`.
ViewParams smoothView(const ViewParams& cur, const ViewParams& target, double dtSec, double tauSec);

// Mean of the points (0,0,0 when empty).
Eigen::Vector3d meanPoint(const std::vector<Eigen::Vector3f>& pts);

}  // namespace fox::app
