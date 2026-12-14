#include "capture/jpeg.h"

#include <turbojpeg.h>

#include <opencv2/core.hpp>

namespace fox::capture {
namespace {
struct Decoder {
  tjhandle h = tjInitDecompress();
  ~Decoder() {
    if (h) tjDestroy(h);
  }
};
}  // namespace

bool decodeJpeg(const uint8_t* data, size_t size, bool gray, bool rotate180, cv::Mat& out, std::string* error) {
  thread_local Decoder dec;
  auto fail = [&](const char* what) {
    if (error) *error = std::string(what) + ": " + (dec.h ? tjGetErrorStr() : "no decoder");
    return false;
  };
  if (!dec.h) return fail("tjInitDecompress");
  if (!data || size == 0) return fail("empty frame");
  int w = 0, h = 0, subsamp = 0, cs = 0;
  if (tjDecompressHeader3(dec.h, data, static_cast<unsigned long>(size), &w, &h, &subsamp, &cs) != 0)
    return fail("tjDecompressHeader3");
  if (w <= 0 || h <= 0) return fail("bad size");
  cv::Mat tmp(h, w, gray ? CV_8UC1 : CV_8UC3);
  if (tjDecompress2(dec.h, data, static_cast<unsigned long>(size), tmp.data, w, static_cast<int>(tmp.step), h,
                    gray ? TJPF_GRAY : TJPF_BGR, TJFLAG_FASTDCT) != 0) {
    // A truncated frame still yields a (partial) image with a warning in libjpeg-turbo; treat any error as blank.
    return fail("tjDecompress2");
  }
  if (rotate180)
    cv::flip(tmp, out, -1);
  else
    out = tmp;
  return true;
}

}  // namespace fox::capture
