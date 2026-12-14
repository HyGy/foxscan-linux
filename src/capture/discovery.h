#pragma once
// Finds the Fox cameras through sysfs (USB VID:PID 0c45:636a = A, 0c45:636b = B).
#include <string>
#include <vector>

namespace fox::capture {

struct UsbCamera {
  std::string devnode;  // /dev/videoN (capture node, V4L2 index 0)
  std::string serial;   // USB serial = device SN (e.g. JMM0000000)
  bool isA = false;     // PID 636a (A, NIR pattern); false = PID 636b (B, texture)
  int vid = 0, pid = 0;
};

// All KYT cameras (A and B) currently present. `sysRoot` is overridable for tests.
std::vector<UsbCamera> listFoxCameras(const std::string& sysRoot = "/sys/class/video4linux");

// Picks one A and the B with the same serial (or any B if none matches). false if one is missing.
bool pickFoxPair(const std::vector<UsbCamera>& cams, UsbCamera* a, UsbCamera* b);

}  // namespace fox::capture
