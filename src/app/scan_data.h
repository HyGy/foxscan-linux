// Plain, serialisable scan data of a session (tasks 13/14/15): a session holds several scans; a scan holds tracked
// frames with their poses and clouds. No pointers, no tracker state: task 15 (save/load) writes exactly these fields
// and task 14 (alignment) sets `transform` per scan.
#pragma once
#include <string>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

namespace fox::app {

// One tracked frame. All geometry is in the camera-A frame of the frame; `pose` maps it into the scan frame (the
// camera-A frame of the scan's first frame).
struct ScanFrame {
  int pairId = -1;                                    // capture pair number (source id)
  Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();  // camera A -> scan frame
  bool keyframe = false;                              // keyframe / anchor of the tracker
  std::vector<Eigen::Vector3f> points, normals;       // mm
  std::vector<cv::Vec3b> colors;                      // BGR, same size as points
};

struct ScanData {
  int id = 0;           // unique in the session, never reused
  std::string name;     // user name; empty = default display name ("Scan <id>")
  bool visible = true;
  Eigen::Matrix4d transform = Eigen::Matrix4d::Identity();  // scan frame -> session frame (alignment, task 14)
  std::vector<ScanFrame> frames;
};

// Lightweight views for the UI (no cloud data).
struct FrameInfo {
  int index = 0;       // position in the scan
  int pairId = -1;
  bool keyframe = false;
  int points = 0;
};

struct ScanInfo {
  int id = 0;
  std::string name;
  bool visible = true;
  bool open = false;   // the scan that is being scanned (can be continued); others are closed
  int frames = 0, keyframes = 0;
  Eigen::Matrix4d transform = Eigen::Matrix4d::Identity();
  std::vector<FrameInfo> frameList;
};

struct ScanListing {
  std::vector<ScanInfo> scans;
  int totalFrames() const {
    int n = 0;
    for (const auto& s : scans) n += s.frames;
    return n;
  }
};

// The decoded cloud of one frame (camera-A frame) as stored with the frame.
struct FrameCloud {
  std::vector<Eigen::Vector3f> points, normals;
  std::vector<cv::Vec3b> colors;
};

}  // namespace fox::app
