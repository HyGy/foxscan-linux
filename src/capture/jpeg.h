#pragma once
// MJPEG decoding with libjpeg-turbo.
#include <cstddef>
#include <cstdint>
#include <string>

#include <opencv2/core.hpp>

namespace fox::capture {

// Decodes one JPEG into `out` (CV_8UC1 if gray, else CV_8UC3 BGR); if rotate180, applies cv::flip(-1).
// Returns false (and fills *error) on a corrupt frame. Thread safe (per-thread decoder).
bool decodeJpeg(const uint8_t* data, size_t size, bool gray, bool rotate180, cv::Mat& out,
                std::string* error = nullptr);

}  // namespace fox::capture
