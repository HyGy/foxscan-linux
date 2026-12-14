// Fox one-shot depth decoder, see oneshot.h. Stage comments name the factory functions (rgbdfusion.dll) and mirror
// tools/oneshot_proto.py statement by statement where the prototype covers the stage.
#include "depth/oneshot.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <numbers>

namespace fox {

namespace {

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point& t0) {
  const auto t1 = Clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  t0 = t1;
  return ms;
}

double phi0(double x, double s) { return 0.5 * std::erfc(-(x / s) / std::sqrt(2.0)); }
double phi1(double x, double s) { return std::exp(-0.5 * (x / s) * (x / s)) * 0.3989422804014327 / s; }
double phi2(double x, double s) {
  return -x * 0.3989422804014327 / (s * s * s) * std::exp(-0.5 * (x / s) * (x / s));
}

// First index of the maximum (numpy.argmax).
inline int argmax(const int32_t* d, int n) {
  int best = 0;
  for (int k = 1; k < n; ++k)
    if (d[k] > d[best]) best = k;
  return best;
}

// The factory's own bilinear remap (FUN_18001fb40 gray, FUN_18001f770 colour): float weights, truncation to uchar,
// special cases for the last column/row; output pixels whose source is outside the image are left untouched.
// FUN_18001f770 addresses the last source row with `iy * width` instead of `iy * width * 3` (a factory bug); it is
// reproduced here so that the colour images match the factory.
template <int CN>
void factoryRemap(const cv::Mat& src, const cv::Mat& mx, const cv::Mat& my, cv::Mat& dst) {
  const int W = src.cols, H = src.rows;
  const size_t step = src.step[0];
  cv::parallel_for_(cv::Range(0, mx.rows), [&](const cv::Range& r) {
    for (int oy = r.start; oy < r.end; ++oy) {
      const float* px = mx.ptr<float>(oy);
      const float* py = my.ptr<float>(oy);
      uchar* out = dst.ptr<uchar>(oy);
      for (int ox = 0; ox < mx.cols; ++ox, out += CN) {
        const float fx = px[ox], fy = py[ox];
        const int ix = static_cast<int>(fx), iy = static_cast<int>(fy);
        if (fx < 0.0f || fy < 0.0f || ix >= W - 1) {
          if (ix == W - 1 && !(fy < 0.0f) && iy < H - 1) {  // last column: vertical interpolation
            const float wy = fy - static_cast<float>(iy);
            const uchar* p = src.data + iy * step + ix * CN;
            for (int ch = 0; ch < CN; ++ch)
              out[ch] = static_cast<uchar>(static_cast<int>(static_cast<float>(p[step + ch]) * wy +
                                                            static_cast<float>(p[ch]) * (1.0f - wy)));
            continue;
          }
        } else if (iy < H - 1) {
          const float wx = fx - static_cast<float>(ix), wy = fy - static_cast<float>(iy);
          const uchar* p = src.data + iy * step + ix * CN;
          for (int ch = 0; ch < CN; ++ch) {
            const float bot = static_cast<float>(p[step + ch]) * (1.0f - wx) + static_cast<float>(p[step + CN + ch]) * wx;
            const float top = static_cast<float>(p[CN + ch]) * wx + static_cast<float>(p[ch]) * (1.0f - wx);
            out[ch] = static_cast<uchar>(static_cast<int>(bot * wy + top * (1.0f - wy)));
          }
          continue;
        }
        if (!(fx < 0.0f) && iy == H - 1 && ix < W - 1) {  // last row: horizontal interpolation
          const float wx = fx - static_cast<float>(ix);
          const uchar* p = src.data + static_cast<size_t>(iy) * (CN == 1 ? step : static_cast<size_t>(W)) + ix * CN;
          for (int ch = 0; ch < CN; ++ch)
            out[ch] = static_cast<uchar>(static_cast<int>(static_cast<float>(p[CN + ch]) * wx +
                                                          static_cast<float>(p[ch]) * (1.0f - wx)));
          continue;
        }
        for (int ch = 0; ch < CN; ++ch) out[ch] = 0;
      }
    }
  });
}

// Rigid transform of float points in double precision with a float result (FUN_180021750).
inline cv::Point3f transformPoint(const cv::Matx33d& R, const cv::Vec3d& t, const cv::Point3f& p) {
  const double x = p.x, y = p.y, z = p.z;
  return {static_cast<float>(x * R(0, 0) + y * R(0, 1) + z * R(0, 2) + t[0]),
          static_cast<float>(x * R(1, 0) + y * R(1, 1) + z * R(1, 2) + t[1]),
          static_cast<float>(x * R(2, 0) + y * R(2, 1) + z * R(2, 2) + t[2])};
}

// rgbdfusion::ReprojectPoint.
inline cv::Point2f projectPoint(const cv::Matx33d& K, const cv::Point3f& p) {
  return {static_cast<float>(static_cast<double>(p.x) * K(0, 0) / static_cast<double>(p.z) + K(0, 2)),
          static_cast<float>(static_cast<double>(p.y) * K(1, 1) / static_cast<double>(p.z) + K(1, 2))};
}

inline float dist(const cv::Point3f& a, const cv::Point3f& b) {
  const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

}  // namespace

std::vector<float> OneShotDecoder::stegerMask(int k, double s) {
  static const double kLimit[3] = {3.09023230616781, 3.46087178201605, 3.82922419517181};
  const int n = static_cast<int>(std::ceil(kLimit[k] * s));
  double (*f)(double, double) = k == 0 ? phi0 : (k == 1 ? phi1 : phi2);
  std::vector<double> m(2 * n + 1, 0.0);
  for (int i = -n + 1; i < n; ++i) m[i + n] = f(-i + 0.5, s) - f(-i - 0.5, s);
  if (k == 0) {
    m[0] = 1.0 - phi0(n - 0.5, s);
    m[2 * n] = phi0(-n + 0.5, s);
  } else {
    m[0] = -f(n - 0.5, s);
    m[2 * n] = f(-n + 0.5, s);
  }
  return std::vector<float>(m.begin(), m.end());
}

std::unique_ptr<OneShotDecoder> OneShotDecoder::create(const Calibration& calib, const OneShotParams& params,
                                                       std::string* error) {
  auto fail = [&](const std::string& e) -> std::unique_ptr<OneShotDecoder> {
    if (error) *error = e;
    return nullptr;
  };
  if (calib.width <= 2 * params.margin || calib.height <= 2 * params.margin) return fail("image too small");
  TablesResult tr = buildDecoderTables(calib, true);
  if (!tr.ok) return fail(tr.error);
  if (calib.nStripes < 3 || calib.nStripes > 32767) return fail("unsupported stripe count");

  std::unique_ptr<OneShotDecoder> d(new OneShotDecoder());
  d->calib_ = calib;
  d->tables_ = std::move(tr.tables);
  d->params_ = params;
  d->smooth_.store(params.smooth);
  for (const ScanLine& l : calib.lines)
    if (l.idx < 0 || l.idx >= calib.nRows) return fail("scan line index outside the row range");

  // Scan-line samples (OneShotLineSegment), exactly as the prototype: y = round-half-even(x * a + b) in double.
  for (const ScanLine& l : calib.lines) {
    std::vector<cv::Point> pts;
    for (int x = params.margin; x < calib.width - params.margin; ++x) {
      const int y = static_cast<int>(std::nearbyint(static_cast<double>(x) * l.a + l.b));
      if (y > params.margin && y < calib.height - params.margin) pts.emplace_back(x, y);
    }
    d->scanPoints_.push_back(std::move(pts));
  }
  d->m0_ = stegerMask(0, params.sigma);
  d->m1_ = stegerMask(1, params.sigma);
  d->m2_ = stegerMask(2, params.sigma);

  // RGB-D cameras: K_B scaled by 1/8 and 1/4 (OneShot ctor), integer-divided sizes.
  const cv::Matx33d& KB = calib.camB.K;
  auto scaled = [&](double s) {
    return cv::Matx33d(KB(0, 0) * s, 0, KB(0, 2) * s, 0, KB(1, 1) * s, KB(1, 2) * s, 0, 0, 1);
  };
  d->kLo_ = scaled(0.125);
  d->kHi_ = scaled(0.25);
  d->sizeLo_ = cv::Size(calib.width / 8, calib.height / 8);
  d->sizeHi_ = cv::Size(calib.width / 4, calib.height / 4);
  cv::initUndistortRectifyMap(KB, calib.camB.dist, cv::Matx33d::eye(), d->kLo_, d->sizeLo_, CV_32FC1, d->mapLoX_,
                              d->mapLoY_);
  cv::initUndistortRectifyMap(KB, calib.camB.dist, cv::Matx33d::eye(), d->kHi_, d->sizeHi_, CV_32FC1, d->mapHiX_,
                              d->mapHiY_);

  // A -> B: inverse(pose_A) * pose_B (OneShot::process); pose_A is the identity in real files.
  cv::Matx44d PA = cv::Matx44d::eye(), PB = cv::Matx44d::eye();
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      PA(r, c) = calib.camA.R(r, c);
      PB(r, c) = calib.camB.R(r, c);
    }
    PA(r, 3) = calib.camA.t[r];
    PB(r, 3) = calib.camB.t[r];
  }
  const cv::Matx44d T = PA.inv() * PB;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) d->rAB_(r, c) = T(r, c);
    d->tAB_[r] = T(r, 3);
  }
  d->r1Inv_ = d->tables_.rect.R1.inv();
  return d;
}

int OneShotDecoder::decode(const cv::Mat& grayA, OneShotResult& res) const {
  auto t0 = Clock::now();
  if (grayA.empty() || grayA.type() != CV_8UC1) return decodeRectified(cv::Mat(), res);
  if (grayA.cols != calib_.width || grayA.rows != calib_.height) return decodeRectified(grayA, res);
  // ---- FUN_18001fb40: remap camera A with the rectification maps.
  cv::Mat& rect = res.scratch.rect;
  rect.create(calib_.height, calib_.width, CV_8U);
  if (params_.remap == OneShotParams::Remap::OpenCV)
    cv::remap(grayA, rect, tables_.map1, tables_.map2, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));
  else
    factoryRemap<1>(grayA, tables_.map1, tables_.map2, rect);
  const double tRemap = msSince(t0);
  const int status = decodeRectified(rect, res);
  res.timings.remap = tRemap;
  res.timings.total += tRemap;
  return status;
}

int OneShotDecoder::decodeRectified(const cv::Mat& rectA, OneShotResult& res) const {
  const auto tStart = Clock::now();
  auto t0 = tStart;
  res.timings = {};
  res.features.clear();
  res.componentSizes.clear();
  res.points.clear();
  res.mesh = {};
  res.chains = 0;
  res.grid.create(calib_.nRows, calib_.nStripes, CV_32S);
  res.grid.setTo(-1);
  if (rectA.empty() || rectA.type() != CV_8UC1) return res.status = 4;
  if (rectA.cols != calib_.width || rectA.rows != calib_.height) return res.status = 3;

  const OneShotParams& P = params_;
  const int smooth = smooth_.load(std::memory_order_relaxed);
  const int W = calib_.width, H = calib_.height, S = calib_.nStripes;
  OneShotScratch& w = res.scratch;
  if (P.keepRectified) rectA.copyTo(res.rectified);

  // ---- FUN_180026090 part 1: Steger derivatives (correlation, mirrored border) and ridge candidates.
  // Horizontal bands are filtered in parallel; a band is a view into the full image, so OpenCV reads the real
  // neighbouring rows and the result equals one full-image call.
  rectA.convertTo(w.rectF, CV_32F);
  w.c.create(H, W, CV_32F);
  w.cc.create(H, W, CV_32F);
  w.rr.create(H, W, CV_32F);
  w.rc.create(H, W, CV_32F);
  w.off.create(H, W, CV_32F);
  w.ids.create(H, W, CV_32S);
  const cv::Mat k0(1, static_cast<int>(m0_.size()), CV_32F, const_cast<float*>(m0_.data()));
  const cv::Mat k1(1, static_cast<int>(m1_.size()), CV_32F, const_cast<float*>(m1_.data()));
  const cv::Mat k2(1, static_cast<int>(m2_.size()), CV_32F, const_cast<float*>(m2_.data()));
  const int bands = std::max(1, std::min(H / 16, 4 * std::max(1, cv::getNumThreads())));
  const float nanf = std::numeric_limits<float>::quiet_NaN();
  cv::parallel_for_(cv::Range(0, bands), [&](const cv::Range& r) {
    for (int b = r.start; b < r.end; ++b) {
      const int y0 = H * b / bands, y1 = H * (b + 1) / bands;
      const cv::Mat src = w.rectF.rowRange(y0, y1);
      cv::Mat dc = w.c.rowRange(y0, y1), dcc = w.cc.rowRange(y0, y1);
      cv::Mat drr = w.rr.rowRange(y0, y1), drc = w.rc.rowRange(y0, y1);
      cv::sepFilter2D(src, dc, CV_32F, k1, k0, cv::Point(-1, -1), 0, cv::BORDER_REFLECT);
      cv::sepFilter2D(src, dcc, CV_32F, k2, k0, cv::Point(-1, -1), 0, cv::BORDER_REFLECT);
      cv::sepFilter2D(src, drr, CV_32F, k0, k2, cv::Point(-1, -1), 0, cv::BORDER_REFLECT);
      cv::sepFilter2D(src, drc, CV_32F, k1, k1, cv::Point(-1, -1), 0, cv::BORDER_REFLECT);
      for (int y = y0; y < y1; ++y) {
        const float* pc = w.c.ptr<float>(y);
        const float* pcc = w.cc.ptr<float>(y);
        float* po = w.off.ptr<float>(y);
        int32_t* pi = w.ids.ptr<int32_t>(y);
        const bool rowOk = y >= P.margin && y < H - P.margin;
        for (int x = 0; x < W; ++x) {
          const float o = -pc[x] / pcc[x];
          const bool cand = rowOk && x >= P.margin && x < W - P.margin && pcc[x] <= P.darkness &&
                            std::abs(o) < P.maxOffset;
          po[x] = cand ? o : nanf;
          pi[x] = cand ? -2 : -1;
        }
      }
    }
  });
  res.timings.derivatives = msSince(t0);

  // ---- Ridge features along the scan lines (table order, x increasing): every candidate pixel of a run gets the
  // feature id; the feature is the run pixel with the smallest |offset| (first one on ties).
  std::vector<OneShotFeature>& F = res.features;
  for (size_t li = 0; li < scanPoints_.size(); ++li) {
    const int L = calib_.lines[li].idx;
    bool have = false;
    float bestAbs = 0;
    int bx = 0, by = 0;
    for (const cv::Point& p : scanPoints_[li]) {
      const float o = w.off.at<float>(p.y, p.x);
      if (!std::isnan(o)) {
        w.ids.at<int32_t>(p.y, p.x) = static_cast<int32_t>(F.size());
        if (!have || std::abs(o) < bestAbs) {
          bestAbs = std::abs(o);
          bx = p.x;
          by = p.y;
          have = true;
        }
      } else if (have) {
        OneShotFeature f;
        f.x = bx, f.y = by, f.line = L;
        F.push_back(f);
        have = false;
      }
    }
    if (have) {
      OneShotFeature f;
      f.x = bx, f.y = by, f.line = L;
      F.push_back(f);
    }
  }
  const int N = static_cast<int>(F.size());
  res.timings.ridges = msSince(t0);

  // ---- Vertical links: DFS over the candidate mask (5-neighbourhood, downwards) from every run pixel until a
  // feature of the next scan line is reached.
  auto& stack = w.stack;
  for (size_t li = 0; li < scanPoints_.size(); ++li) {
    for (const cv::Point& p : scanPoints_[li]) {
      const int fid = w.ids.at<int32_t>(p.y, p.x);
      if (fid < 0 || F[fid].next != -1) continue;
      stack.clear();
      auto push5 = [&](int y, int x) {
        stack.emplace_back(y, x - 1);
        stack.emplace_back(y, x + 1);
        stack.emplace_back(y + 1, x - 1);
        stack.emplace_back(y + 1, x + 1);
        stack.emplace_back(y + 1, x);
      };
      push5(p.y, p.x);
      const int wantLine = F[fid].line + 1;
      while (!stack.empty() && F[fid].next == -1) {
        const auto [yy, xx] = stack.back();
        stack.pop_back();
        if (yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
        int32_t& m = w.ids.at<int32_t>(yy, xx);
        int v = m;
        if (v == -2) {
          m = fid;
          v = fid;
          push5(yy, xx);
        }
        if (v >= 0 && v != fid && F[v].line == wantLine) F[fid].next = v;
      }
    }
  }

  // Adjacency and vertical chains (chains of length >= 2, walked from each unassigned feature).
  std::vector<int> chainStart, chainMembers;
  for (int i = 0; i + 1 < N; ++i) {
    F[i].adj = F[i].line == F[i + 1].line && F[i + 1].x < F[i].x + P.adjacencyGap;
    if (F[i].group == -1) {
      const int cid = static_cast<int>(chainStart.size());
      const size_t begin = chainMembers.size();
      chainMembers.push_back(i);
      for (int j = F[i].next; j != -1 && F[j].group == -1; j = F[j].next) {
        F[j].group = cid;
        chainMembers.push_back(j);
      }
      if (chainMembers.size() - begin > 1) {
        F[i].group = cid;
        chainStart.push_back(static_cast<int>(begin));
      } else {
        chainMembers.resize(begin);
      }
    }
  }
  if (N > 0) F[N - 1].adj = 0;
  chainStart.push_back(static_cast<int>(chainMembers.size()));
  res.chains = static_cast<int>(chainStart.size()) - 1;
  res.timings.linking = msSince(t0);

  // Symbol bit from the Hessian eigenvalues at the feature pixel.
  const double bitThreshold = 50.0;
  for (OneShotFeature& f : F) {
    const double a = w.rr.at<float>(f.y, f.x), b = w.rc.at<float>(f.y, f.x), dd = w.cc.at<float>(f.y, f.x);
    const double mean = 0.5 * (a + dd), rad = std::sqrt(0.25 * (a - dd) * (a - dd) + b * b);
    const double l0 = static_cast<float>(mean - rad), l1 = static_cast<float>(mean + rad);
    const double big = std::abs(l0) >= std::abs(l1) ? l0 : l1, small = std::abs(l0) >= std::abs(l1) ? l1 : l0;
    const double th = std::atan2(small, big);
    f.bit = (th + std::numbers::pi) * 255.0 / (2 * std::numbers::pi) >= bitThreshold;
  }
  res.timings.bits = msSince(t0);

  // ---- FUN_180025800: votes from the code, vertical Viterbi along chains, horizontal Viterbi.
  auto& hist = w.hist;
  hist.assign(static_cast<size_t>(N) * S, 0);
  auto H_ = [&](int i) { return hist.data() + static_cast<size_t>(i) * S; };
  for (int i = 0; i + 2 < N; ++i) {
    if (!(F[i].adj && F[i + 1].adj)) continue;
    const int code = (F[i + 2].bit * 2 + F[i + 1].bit) * 2 + F[i].bit;
    for (int s : tables_.lists[tables_.rowType[F[i].line]][code]) {
      ++H_(i)[s];
      ++H_(i + 1)[s + 1];
      ++H_(i + 2)[s + 2];
    }
  }
  {
    std::vector<int32_t> D(S), Dn(S);
    std::vector<int16_t> back;
    for (int c = 0; c < res.chains; ++c) {
      const int* ch = chainMembers.data() + chainStart[c];
      const int len = chainStart[c + 1] - chainStart[c];
      std::copy(H_(ch[0]), H_(ch[0]) + S, D.begin());
      back.resize(static_cast<size_t>(len - 1) * S);
      for (int j = 1; j < len; ++j) {
        const int best = argmax(D.data(), S);
        const int32_t vb = D[best];
        int16_t* bk = back.data() + static_cast<size_t>(j - 1) * S;
        const int32_t* h = H_(ch[j]);
        for (int k = 0; k < S; ++k) {
          const int32_t cand = D[k] + smooth;
          if (vb < cand) {
            bk[k] = static_cast<int16_t>(k);
            Dn[k] = cand + h[k];
          } else {
            bk[k] = static_cast<int16_t>(best);
            Dn[k] = vb + h[k];
          }
        }
        D.swap(Dn);
      }
      int best = argmax(D.data(), S);
      for (int j = len - 1; j >= 1; --j) {
        H_(ch[j])[best] += smooth;
        best = back[static_cast<size_t>(j - 1) * S + best];
      }
      H_(ch[0])[best] += smooth;
    }
    if (N > 0) {
      const bool vendor = P.horizontal == OneShotParams::Horizontal::Vendor;
      std::vector<int> run{0};
      back.clear();
      std::copy(H_(0), H_(0) + S, D.begin());
      auto finish = [&]() {
        int best = argmax(D.data(), S);
        F[run.back()].label = best;
        for (size_t k = run.size() - 1; k > 0; --k) {
          best = back[(k - 1) * S + best];
          F[run[k - 1]].label = best;
        }
      };
      for (int i = 1; i < N; ++i) {
        const bool cont = vendor ? F[i - 1].adj == 0 : F[i - 1].adj == 1;
        if (cont) {
          const int best = argmax(D.data(), S);
          const int32_t vb = D[best];
          const size_t off = back.size();
          back.resize(off + S);
          int16_t* bk = back.data() + off;
          const int32_t* h = H_(i);
          bk[0] = static_cast<int16_t>(best);
          Dn[0] = D[0] + h[0];
          for (int k = 1; k < S; ++k) {
            const int32_t c1 = D[k - 1] + 1;
            if (vb < c1) {
              bk[k] = static_cast<int16_t>(k - 1);
              Dn[k] = c1 + h[k];
            } else {
              bk[k] = static_cast<int16_t>(best);
              Dn[k] = vb + h[k];
            }
          }
          D.swap(Dn);
          run.push_back(i);
        } else {
          finish();
          std::copy(H_(i), H_(i) + S, D.begin());
          run.assign(1, i);
          back.clear();
        }
      }
      finish();
    }
  }
  res.timings.labelling = msSince(t0);

  // ---- FUN_180026dd0: consistency, connected components, grid.
  for (OneShotFeature& f : F) f.prev = f.group = -1;
  for (int i = 0; i + 1 < N; ++i) F[i].adj = F[i].adj && F[i + 1].label == F[i].label + 1;
  for (int i = 0; i < N; ++i) {
    const int n = F[i].next;
    if (n == -1) continue;
    if (F[n].label == F[i].label)
      F[n].prev = i;
    else
      F[i].next = -1;
  }
  std::vector<int>& comp = res.componentSizes;
  std::vector<int> st;
  for (int i = 0; i < N; ++i) {
    if (F[i].group != -1) continue;
    const int cid = static_cast<int>(comp.size());
    int cnt = 0;
    st.assign(1, i);
    F[i].group = cid;
    while (!st.empty()) {
      const int k = st.back();
      st.pop_back();
      ++cnt;
      int nb[4], nn = 0;
      if (F[k].adj) nb[nn++] = k + 1;
      if (k > 0 && F[k - 1].adj) nb[nn++] = k - 1;
      if (F[k].prev != -1) nb[nn++] = F[k].prev;
      if (F[k].next != -1) nb[nn++] = F[k].next;
      for (int q = 0; q < nn; ++q)
        if (F[nb[q]].group == -1) {
          F[nb[q]].group = cid;
          st.push_back(nb[q]);
        }
    }
    comp.push_back(cnt);
  }
  auto nlinks = [&](int k) { return int(F[k].prev != -1) + int(F[k].next != -1); };
  for (int i = 0; i < N; ++i) {
    const int cs = comp[F[i].group];
    if (F[i].label < 0 || cs <= P.minComponent) continue;
    int32_t& g = res.grid.at<int32_t>(F[i].line, F[i].label);
    if (g != -1) {
      const int cg = comp[F[g].group];
      if (cs < cg || (cs == cg && nlinks(i) <= nlinks(g))) continue;
    }
    g = i;
  }
  res.timings.consistency = msSince(t0);

  // ---- Triangulation against the stripe curves (disparity window from zMin/zMax), points in the camera-A frame.
  const cv::Matx44d& Q = tables_.rect.Q;
  const double f_ = Q(2, 3), q32 = Q(3, 2), q33 = Q(3, 3);
  auto dAt = [&](double z) { return (f_ / z - q33) / q32; };
  const double dlo = std::min(dAt(P.zMin), dAt(P.zMax)), dhi = std::max(dAt(P.zMin), dAt(P.zMax));
  cv::Mat vgrid(calib_.nRows, S, CV_32S, cv::Scalar(-1));  // vertex index per cell (factory reuses the grid)
  for (int L = 0; L < calib_.nRows; ++L) {
    for (int s = 0; s < S; ++s) {
      const int i = res.grid.at<int32_t>(L, s);
      if (i < 0) continue;
      const int x = F[i].x, y = F[i].y;
      const double xs = x + static_cast<double>(w.off.at<float>(y, x));
      const double d = xs - tables_.stripeTable.at<double>(s, y);
      if (!(dlo <= d && d <= dhi)) continue;
      const double wq = 1.0 / (d * q32 + q33);
      const cv::Vec3d X((xs + Q(0, 3)) * wq, (y + Q(1, 3)) * wq, f_ * wq);
      const cv::Vec3d pa = r1Inv_ * X;
      vgrid.at<int32_t>(L, s) = static_cast<int>(res.points.size());
      res.points.push_back({cv::Point3d(pa[0], pa[1], pa[2]), L, s, i});
    }
  }
  res.timings.triangulation = msSince(t0);

  // ---- Mesh (FUN_180026dd0, flag = true) and mesh output with normals and texcoords (FUN_180028c60).
  std::vector<cv::Point3f> V(res.points.size());
  for (size_t k = 0; k < V.size(); ++k)
    V[k] = cv::Point3f(static_cast<float>(res.points[k].p.x), static_cast<float>(res.points[k].p.y),
                       static_cast<float>(res.points[k].p.z));
  std::vector<cv::Vec3i> tris;
  auto tryTri = [&](int a, int b, int c) {
    if (a == -1 || b == -1 || c == -1) return;
    const double e0 = dist(V[a], V[b]), e2 = dist(V[a], V[c]), e1 = dist(V[b], V[c]);
    const double maxE = std::max({e0, e1, e2}), minE = std::min({e0, e1, e2});
    const double minZ = std::min({V[a].z, V[b].z, V[c].z});
    if (maxE / minZ < P.edgeZ && maxE / minE < P.edgeRatio) tris.emplace_back(a, b, c);
  };
  for (int r = 1; r < calib_.nRows - 1; ++r) {
    const int32_t* up = vgrid.ptr<int32_t>(r - 1);
    const int32_t* cur = vgrid.ptr<int32_t>(r);
    for (int c = r & 1; c < S; c += 2) {
      if (c != 0) {
        tryTri(cur[c], up[c], up[c - 1]);
        tryTri(cur[c], up[c - 1], cur[c - 1]);
      }
      if (c != S - 1) {
        tryTri(cur[c], cur[c + 1], up[c + 1]);
        tryTri(cur[c], up[c + 1], up[c]);
      }
    }
  }
  OneShotMesh& M = res.mesh;
  std::vector<int> remap(V.size(), -1);
  for (const cv::Vec3i& t : tris)
    for (int k = 0; k < 3; ++k) remap[t[k]] = 1;
  for (size_t k = 0; k < V.size(); ++k)
    if (remap[k] != -1) {
      remap[k] = static_cast<int>(M.vertices.size());
      M.vertices.push_back(V[k]);
    }
  M.normals.assign(M.vertices.size(), cv::Point3f(0, 0, 0));
  M.triangles.reserve(tris.size());
  for (const cv::Vec3i& t : tris) {
    const int a = remap[t[0]], b = remap[t[1]], c = remap[t[2]];
    M.triangles.emplace_back(a, b, c);
    const cv::Point3f e1 = M.vertices[b] - M.vertices[a], e2 = M.vertices[c] - M.vertices[a];
    const cv::Point3f n(e2.z * e1.y - e2.y * e1.z, e2.x * e1.z - e2.z * e1.x, e2.y * e1.x - e2.x * e1.y);
    M.normals[a] += n;
    M.normals[b] += n;
    M.normals[c] += n;
  }
  for (cv::Point3f& n : M.normals) {
    const float len = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
    const float inv = len == 0.0f ? 0.0f : 1.0f / len;
    n *= inv;
  }
  M.texcoords.resize(M.vertices.size());
  for (size_t k = 0; k < M.vertices.size(); ++k) {
    const cv::Point2f uv = projectPoint(kLo_, transformPoint(rAB_, tAB_, M.vertices[k]));
    M.texcoords[k] = cv::Point2f(uv.x / static_cast<float>(sizeLo_.width),
                                 1.0f - uv.y / static_cast<float>(sizeLo_.height));
  }
  res.timings.mesh = msSince(t0);
  res.status = M.triangles.empty() ? 2 : 0;
  res.timings.total = std::chrono::duration<double, std::milli>(Clock::now() - tStart).count();
  return res.status;
}

void OneShotDecoder::rasterise(const OneShotMesh& mesh, const cv::Matx33d& K, cv::Size size, cv::Mat& depth) const {
  depth.create(size, CV_32F);
  depth.setTo(0);
  std::vector<cv::Point3f> pb(mesh.vertices.size());
  std::vector<cv::Point2f> uv(mesh.vertices.size());
  for (size_t k = 0; k < pb.size(); ++k) {
    pb[k] = transformPoint(rAB_, tAB_, mesh.vertices[k]);
    uv[k] = projectPoint(K, pb[k]);
  }
  const int wMax = size.width - 1, hMax = size.height - 1;
  for (const cv::Vec3i& t : mesh.triangles) {
    const cv::Point2f &p0 = uv[t[0]], &p1 = uv[t[1]], &p2 = uv[t[2]];
    const double d16 = p2.y - p0.y, d17 = p2.x - p0.x;
    const double dot00 = d17 * d17 + d16 * d16;
    const double l160 = p1.y - p0.y, l170 = p1.x - p0.x;
    const double dot01 = l170 * d17 + l160 * d16, dot11 = l170 * l170 + l160 * l160;
    const int x0 = std::max(0, static_cast<int>(std::min({p0.x, p1.x, p2.x}) + 0.5));
    const int y0 = std::max(0, static_cast<int>(std::min({p0.y, p1.y, p2.y}) + 0.5));
    const int x1 = std::min(wMax, static_cast<int>(std::max({p0.x, p1.x, p2.x}) + 0.5));
    const int y1 = std::min(hMax, static_cast<int>(std::max({p0.y, p1.y, p2.y}) + 0.5));
    const float z0 = pb[t[0]].z, z1 = pb[t[1]].z, z2 = pb[t[2]].z;
    for (int x = x0; x <= x1; ++x) {
      for (int y = y0; y <= y1; ++y) {
        const double inv = 1.0 / (dot11 * dot00 - dot01 * dot01);
        const double dx = static_cast<float>(x) - p0.x, dy = static_cast<float>(y) - p0.y;
        const double dot02 = dx * d17 + dy * d16, dot12 = dx * l170 + dy * l160;
        const double u = (dot02 * dot11 - dot12 * dot01) * inv;
        const double v = (dot12 * dot00 - dot02 * dot01) * inv;
        if (u >= 0.0 && v >= 0.0 && u + v <= 1.0) {
          const float z = static_cast<float>(static_cast<double>(z1 - z0) * v + static_cast<double>(z2 - z0) * u +
                                             static_cast<double>(z0));
          float& cur = depth.at<float>(y, x);
          if (z > 0.0f && (cur == 0.0f || z < cur)) cur = z;
        }
      }
    }
  }
}

int OneShotDecoder::process(const cv::Mat& grayA, const cv::Mat& bgrB, OneShotResult& res) const {
  const int status = decode(grayA, res);
  auto t0 = Clock::now();
  if (status == 0) {
    rasterise(res.mesh, kLo_, sizeLo_, res.depthLo);
    rasterise(res.mesh, kHi_, sizeHi_, res.depthHi);
  } else {
    res.depthLo = cv::Mat::zeros(sizeLo_, CV_32F);
    res.depthHi = cv::Mat::zeros(sizeHi_, CV_32F);
  }
  res.timings.rgbd = msSince(t0);
  if (!bgrB.empty() && bgrB.type() == CV_8UC3 && bgrB.cols == calib_.width && bgrB.rows == calib_.height) {
    res.colorLo.create(sizeLo_, CV_8UC3);
    res.colorHi.create(sizeHi_, CV_8UC3);
    factoryRemap<3>(bgrB, mapLoX_, mapLoY_, res.colorLo);
    factoryRemap<3>(bgrB, mapHiX_, mapHiY_, res.colorHi);
  } else {
    res.colorLo.release();
    res.colorHi.release();
  }
  res.timings.color = msSince(t0);
  res.timings.total += res.timings.rgbd + res.timings.color;
  return status;
}

bool writePly(const std::string& path, const std::vector<cv::Point3f>& points, const std::vector<cv::Point3f>* normals,
              const std::vector<cv::Vec3i>* triangles) {
  static_assert(std::endian::native == std::endian::little, "writePly writes the host byte order");
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  const bool withN = normals && normals->size() == points.size();
  f << "ply\nformat binary_little_endian 1.0\nelement vertex " << points.size()
    << "\nproperty float x\nproperty float y\nproperty float z\n";
  if (withN) f << "property float nx\nproperty float ny\nproperty float nz\n";
  if (triangles) f << "element face " << triangles->size() << "\nproperty list uchar int vertex_indices\n";
  f << "end_header\n";
  for (size_t i = 0; i < points.size(); ++i) {
    f.write(reinterpret_cast<const char*>(&points[i]), sizeof(cv::Point3f));
    if (withN) f.write(reinterpret_cast<const char*>(&(*normals)[i]), sizeof(cv::Point3f));
  }
  if (triangles)
    for (const cv::Vec3i& t : *triangles) {
      const unsigned char n = 3;
      f.write(reinterpret_cast<const char*>(&n), 1);
      f.write(reinterpret_cast<const char*>(t.val), 3 * sizeof(int));
    }
  return static_cast<bool>(f);
}

}  // namespace fox
