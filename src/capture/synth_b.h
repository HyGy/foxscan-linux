#pragma once
// Colour Scanning off (factory Generic/CameraScanMode = 0): only camera A streams and the "B" image of every pair is
// derived from A. Factory JMDeviceCore SyncImagesThread mode 0 (re/notes/color_scanning.md): GaussianBlur 5x5 -> Canny(0, 30,
// aperture 3) -> addWeighted(A, 1.0, edges, -0.3, 1.0) -> cvtColor GRAY2BGR.
#include <string>

#include <opencv2/core.hpp>

namespace fox::capture {

// `a`: CV_8UC1 (already flipped). Returns CV_8UC3, same size. An empty or non-gray input returns an empty Mat.
// VERIFIED in re/JMDeviceCore.c FUN_180041350: the blur only feeds Canny; addWeighted takes the UNBLURRED copy of A
// (src1) and the edge map (src2): B = clip(A - 0.3 * edges + 1), edges in {0, 255}, so edges become dark outlines.
// ASSUMPTION: GaussianBlur sigma 0 (the decompilation shows kernel 5x5 and a 0 argument; a double argument could have
// been dropped by the decompiler).
cv::Mat synthesizeBFromA(const cv::Mat& a);

// Recording marker <dir>/meta.json: {"colorScanning": true|false}. Recordings without the file are colour scanning
// (true). Read errors fall back to true; write errors are returned (never thrown).
bool writeRecordingMeta(const std::string& dir, bool colorScanning, std::string* error = nullptr);
bool readRecordingColorScanning(const std::string& dir);

}  // namespace fox::capture
