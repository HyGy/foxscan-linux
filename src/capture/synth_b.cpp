#include "capture/synth_b.h"

#include <fstream>
#include <sstream>

#include <opencv2/imgproc.hpp>

namespace fox::capture {

cv::Mat synthesizeBFromA(const cv::Mat& a) {
  if (a.empty() || a.type() != CV_8UC1) return {};
  cv::Mat blur, edges, sharp, bgr;
  cv::GaussianBlur(a, blur, cv::Size(5, 5), 0);
  cv::Canny(blur, edges, 0.0, 30.0, 3, false);
  cv::addWeighted(a, 1.0, edges, -0.3, 1.0, sharp, -1);
  cv::cvtColor(sharp, bgr, cv::COLOR_GRAY2BGR);
  return bgr;
}

bool writeRecordingMeta(const std::string& dir, bool colorScanning, std::string* error) {
  const std::string path = dir + "/meta.json";
  std::ofstream f(path);
  if (!f) {
    if (error) *error = path + ": cannot create";
    return false;
  }
  f << "{\"colorScanning\": " << (colorScanning ? "true" : "false") << "}\n";
  if (!f) {
    if (error) *error = path + ": write failed";
    return false;
  }
  return true;
}

bool readRecordingColorScanning(const std::string& dir) {
  std::ifstream f(dir + "/meta.json");
  if (!f) return true;
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string s = ss.str();
  const size_t k = s.find("\"colorScanning\"");
  if (k == std::string::npos) return true;
  const size_t c = s.find(':', k);
  if (c == std::string::npos) return true;
  size_t v = s.find_first_not_of(" \t\r\n", c + 1);
  return !(v != std::string::npos && s.compare(v, 5, "false") == 0);
}

}  // namespace fox::capture
