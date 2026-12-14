#include "capture/exposure.h"

#include <algorithm>

namespace fox::capture {

int dshowLog2ToV4l2Units(double log2Seconds, int minUnits, int maxUnits) {
  const double units = std::round(10000.0 * std::exp2(log2Seconds));
  const double clamped = std::clamp(units, static_cast<double>(minUnits), static_cast<double>(maxUnits));
  return static_cast<int>(clamped);
}

CameraSettings brightnessSettings(const CameraSettings& base, int level) {
  const int l = std::clamp(level, 1, 9);
  CameraSettings out = base;
  out.exposureLog2 = base.exposureLog2 + 0.5 * (l - 4);
  return out;
}

}  // namespace fox::capture
