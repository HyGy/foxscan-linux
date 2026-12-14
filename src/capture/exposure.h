#pragma once
// Factory camera settings and the DirectShow -> V4L2 exposure mapping.
#include <cmath>

namespace fox::capture {

// DirectShow CameraControl_Exposure is log2(seconds); UVC/V4L2 exposure_time_absolute is in 100 us units.
// units = round(10000 * 2^log2s). Factory: -9 -> 19.5 -> 20, -10 -> 9.77 -> 10 (documented in
// re/notes/JMDeviceCore.md, section 4). The result is clamped to [minUnits, maxUnits] (V4L2 range 1..5000).
int dshowLog2ToV4l2Units(double log2Seconds, int minUnits = 1, int maxUnits = 5000);

struct CameraSettings {
  double exposureLog2 = 0;  // DirectShow value (log2 seconds)
  int gain = 0;             // V4L2 gain (0..100)
};

// MooseLite_KYT_100W, brightness level 1 (the only level with explicit values).
constexpr CameraSettings kFactoryA{-9.0, 20};
constexpr CameraSettings kFactoryB{-10.0, 0};

// Brightness slider (1..9, factory default 4). OWN APPROXIMATION, not factory behaviour: the factory only defines an
// explicit camera profile for level 1 and the effect of the other levels on the Fox cannot be derived from the code
// (re/notes/scan_settings.md section 4). Here every level step moves the exposure by half a stop around the factory
// profile (log2 exposure + (level - 4) / 2), the gain is kept; level 4 returns `base` unchanged.
CameraSettings brightnessSettings(const CameraSettings& base, int level);

}  // namespace fox::capture
