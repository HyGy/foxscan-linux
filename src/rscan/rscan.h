// Reader for factory JMStudio (2.6.x) .rscan scan files. The container was reverse engineered from recordings
// (re/notes/rscan.md): 8-byte prefix, length-prefixed protobuf-wire header, then one length-prefixed record per tracked
// frame (meta + one-shot point set in WORLD coordinates + optional camera-B image), zero padded at the end.
// Nothing here throws; failures are returned as messages.
#pragma once
#include <cstdint>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

namespace fox::rscan {

struct Header {
  std::string version;  // "rscan_1_8"
  uint64_t field2 = 0, field3 = 0, field5 = 0;  // meaning unknown (0, 0, 1 in all samples)
  std::string name;     // scan name, e.g. "Handscan1"
  uint32_t items = 0;   // frame count (equals the number of records and the .scanproj Items attribute)
  std::vector<std::pair<std::string, std::string>> properties;  // LastModifyTime, Guid, HasSlamed, ...
};

struct Frame {
  std::string name;       // "Frame_<scan>_<n>", n = running index of the stored frames
  uint64_t imageFlag = 0;  // meta field 2: 1 exactly on the frames that carry an image
  uint32_t counter = 0;    // record field 6: factory camera-frame counter (gaps = frames not stored)
  Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();  // camera A -> world (row-major R, then t, mm)
  Eigen::Matrix4d pose2 = Eigen::Matrix4d::Identity();  // meta field 5, identity in all samples
  // One-shot point set, WORLD coordinates (mm). Camera-A frame point = R^T (p - t).
  std::vector<Eigen::Vector3f> points, normals;
  std::vector<Eigen::Matrix<uint8_t, 3, 1>> colors;  // channel order as stored (same order as the image)
  bool hasImage = false;
  cv::Mat image;  // CV_8UC3 1280x720, camera B after the factory 180 deg flip (same layout as fox-capture B_NNNN.png)
};

struct RecordIndex {
  uint64_t offset = 0;  // file offset of the u32 length prefix
  uint32_t length = 0;  // payload bytes
};

class RScan {
 public:
  // Reads the header and indexes all records (sequential seeks, no payload decoding).
  bool open(const std::string& path, std::string* error);
  const Header& header() const { return header_; }
  size_t size() const { return records_.size(); }
  const std::vector<RecordIndex>& records() const { return records_; }
  // Decodes record i. withImage = false skips the 2.7 MB image copy (hasImage is still set).
  bool readFrame(size_t i, Frame& out, bool withImage, std::string* error);

 private:
  std::string path_;
  std::ifstream file_;
  Header header_;
  std::vector<RecordIndex> records_;
};

// Trajectory / consistency summary over all frames.
struct Summary {
  size_t frames = 0, imageFrames = 0, counterGaps = 0;
  double trajectoryLength = 0;  // mm, sum of camera-centre steps
  double maxStep = 0, maxRotStepDeg = 0, totalRotDeg = 0;
  size_t minPoints = 0, maxPoints = 0;
  double meanPoints = 0;
  std::vector<size_t> gapAfter;  // frame indices after which counters jump
};
bool summarize(RScan& scan, Summary& out, std::string* error);

// Merged world-frame point cloud of all frames i with i % step == 0 as binary PLY (x y z nx ny nz red green blue).
bool writeMergedPly(RScan& scan, const std::string& path, size_t step, std::string* error);
// Writes B_<index:04d>.png (BGR) for every frame that carries an image into dir. Returns the number written.
// Camera A images are not stored in .rscan files, so no A_NNNN.png can be produced.
size_t writeImages(RScan& scan, const std::string& dir, std::string* error);
// poses.csv: index,name,counter,image,r00..r22,tx,ty,tz (camera A -> world).
bool writePosesCsv(RScan& scan, const std::string& path, std::string* error);

// Point set of a frame in the camera-A frame.
std::vector<Eigen::Vector3f> pointsInCameraFrame(const Frame& f);

}  // namespace fox::rscan
