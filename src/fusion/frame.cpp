#include "fusion/frame.h"

#include <opencv2/imgproc.hpp>

#include <cmath>
#include <limits>

#include "depth/oneshot.h"

namespace fox::fusion {

void Frame::releaseHeavy() {
  in.depthHi.release();
  in.colorHi.release();
  sift = FeatureSet();
  fpfh.reset();
}

void computeVertexNormalMaps(const cv::Mat& depth, const Camera& cam, cv::Mat& vmap, cv::Mat& nmap) {
  CV_Assert(depth.type() == CV_32F && depth.cols == cam.width && depth.rows == cam.height);
  const int W = cam.width, H = cam.height;
  const float nanf = std::numeric_limits<float>::quiet_NaN();
  vmap.create(H, W, CV_32FC3);
  nmap.create(H, W, CV_32FC3);
  nmap.setTo(cv::Scalar::all(nanf));
  // Float arithmetic as in the factory: (u - cx) * z * (1 / fx).
  const float fx = static_cast<float>(cam.fx), fy = static_cast<float>(cam.fy);
  const float cx = static_cast<float>(cam.cx), cy = static_cast<float>(cam.cy);
  const float ifx = 1.0f / fx, ify = 1.0f / fy;
  for (int v = 0; v < H; ++v) {
    const float* d = depth.ptr<float>(v);
    cv::Vec3f* p = vmap.ptr<cv::Vec3f>(v);
    for (int u = 0; u < W; ++u) {
      const float z = d[u];
      p[u] = cv::Vec3f((static_cast<float>(u) - cx) * z * ifx, (static_cast<float>(v) - cy) * z * ify, z);
    }
  }
  auto add = [](cv::Vec3f& n, const cv::Vec3f& c) {
    if (std::isnan(n[0])) n = c;
    else n += c;
  };
  for (int v = 0; v + 1 < H; ++v) {
    const float* d = depth.ptr<float>(v);
    const float* dn = depth.ptr<float>(v + 1);
    const cv::Vec3f* p = vmap.ptr<cv::Vec3f>(v);
    const cv::Vec3f* pd = vmap.ptr<cv::Vec3f>(v + 1);
    cv::Vec3f* n = nmap.ptr<cv::Vec3f>(v);
    cv::Vec3f* nd = nmap.ptr<cv::Vec3f>(v + 1);
    for (int u = 0; u + 1 < W; ++u) {
      if (d[u] == 0.0f || d[u + 1] == 0.0f || dn[u] == 0.0f) continue;
      const cv::Vec3f r = p[u + 1] - p[u], dd = pd[u] - p[u];
      const cv::Vec3f c(dd[1] * r[2] - dd[2] * r[1], dd[2] * r[0] - dd[0] * r[2], dd[0] * r[1] - dd[1] * r[0]);
      add(n[u], c);
      add(n[u + 1], c);
      add(nd[u], c);
    }
  }
  for (int v = 0; v < H; ++v) {
    cv::Vec3f* n = nmap.ptr<cv::Vec3f>(v);
    for (int u = 0; u < W; ++u) {
      float len = std::sqrt(n[u].dot(n[u]));
      if (len == 0.0f) len = 1.0f;
      n[u] /= len;  // NaN stays NaN
    }
  }
}

cv::Mat convertToGray(const cv::Mat& bgr) {
  CV_Assert(bgr.type() == CV_8UC3);
  cv::Mat g(bgr.size(), CV_8U);
  for (int y = 0; y < bgr.rows; ++y) {
    const cv::Vec3b* s = bgr.ptr<cv::Vec3b>(y);
    uint8_t* o = g.ptr<uint8_t>(y);
    for (int x = 0; x < bgr.cols; ++x)
      o[x] = static_cast<uint8_t>(static_cast<int>(s[x][1] * 0.587 + s[x][2] * 0.299 + s[x][0] * 0.114));
  }
  return g;
}

namespace {
// GaussConvolve::convolve: separable correlation with the Steger masks, mirrored border (the same convention the
// decoder port verified against the factory, src/depth/oneshot.cpp). deriv 1 = d/dx, 0 = d/dy.
void gaussDerivatives(const cv::Mat& src8, double sigma, cv::Mat& dx, cv::Mat& dy) {
  const std::vector<float> m0 = OneShotDecoder::stegerMask(0, sigma), m1 = OneShotDecoder::stegerMask(1, sigma);
  const cv::Mat k0(1, static_cast<int>(m0.size()), CV_32F, const_cast<float*>(m0.data()));
  const cv::Mat k1(1, static_cast<int>(m1.size()), CV_32F, const_cast<float*>(m1.data()));
  cv::Mat f;
  src8.convertTo(f, CV_32F);
  cv::sepFilter2D(f, dx, CV_32F, k1, k0, cv::Point(-1, -1), 0, cv::BORDER_REFLECT);
  cv::sepFilter2D(f, dy, CV_32F, k0, k1, cv::Point(-1, -1), 0, cv::BORDER_REFLECT);
}
}  // namespace

void computeGradientImages(const cv::Mat& gray8, double sigma, cv::Mat& magnitude, cv::Mat& dx, cv::Mat& dy) {
  CV_Assert(gray8.type() == CV_8U);
  cv::Mat gx, gy;
  gaussDerivatives(gray8, sigma, gx, gy);
  magnitude.create(gray8.size(), CV_8U);
  for (int y = 0; y < gray8.rows; ++y) {
    const float* a = gx.ptr<float>(y);
    const float* b = gy.ptr<float>(y);
    uint8_t* m = magnitude.ptr<uint8_t>(y);
    // (uchar)(int)sqrt(...): the factory truncates and wraps modulo 256.
    for (int x = 0; x < gray8.cols; ++x)
      m[x] = static_cast<uint8_t>(static_cast<int>(std::sqrt(b[x] * b[x] + a[x] * a[x])) & 0xff);
  }
  gaussDerivatives(magnitude, sigma, dx, dy);
}

int countValidNormals(const cv::Mat& nmap) {
  int n = 0;
  for (int y = 0; y < nmap.rows; ++y) {
    const cv::Vec3f* p = nmap.ptr<cv::Vec3f>(y);
    for (int x = 0; x < nmap.cols; ++x) n += std::isnan(p[x][0]) ? 0 : 1;
  }
  return n;
}

}  // namespace fox::fusion
