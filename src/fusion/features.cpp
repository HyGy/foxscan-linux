#include "fusion/features.h"
#include "fusion/match_kernel.h"

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <limits>
#include <Eigen/SVD>
#include <opencv2/core.hpp>

#include <open3d/geometry/KDTreeSearchParam.h>
#include <open3d/geometry/PointCloud.h>
#include <open3d/pipelines/registration/Feature.h>

#include <algorithm>
#include <cmath>
#include <numeric>

namespace fox::fusion {

SiftExtractor::SiftExtractor(const SiftParams& p)
    : sift_(cv::SIFT::create(p.nFeatures, p.nOctaveLayers, p.contrastThreshold, p.edgeThreshold, p.sigma)) {}

FeatureSet SiftExtractor::extract(const cv::Mat& gray8, const cv::Mat& mask, const cv::Mat& depth,
                                  const Camera& cam) const {
  FeatureSet out;
  std::vector<cv::KeyPoint> kps;
  cv::Mat desc;
  sift_->detectAndCompute(gray8, mask, kps, desc);
  if (kps.empty()) return out;
  const float fx = static_cast<float>(cam.fx), fy = static_cast<float>(cam.fy);
  const float cx = static_cast<float>(cam.cx), cy = static_cast<float>(cam.cy);
  const float ifx = 1.0f / fx, ify = 1.0f / fy;
  const int W = depth.cols;
  std::vector<int> keep;
  for (size_t i = 0; i < kps.size(); ++i) {
    const float x = kps[i].pt.x, y = kps[i].pt.y;
    const int ix = static_cast<int>(x), iy = static_cast<int>(y);
    if (x < 0 || y < 0 || ix >= W - 1 || iy >= depth.rows - 1) continue;
    const float* d0 = depth.ptr<float>(iy);
    const float* d1 = depth.ptr<float>(iy + 1);
    const float z00 = d0[ix], z10 = d0[ix + 1], z01 = d1[ix], z11 = d1[ix + 1];
    if (!(z00 > 0 && z10 > 0 && z01 > 0 && z11 > 0)) continue;
    const float ax = x - static_cast<float>(ix), ay = y - static_cast<float>(iy);
    const float z = (z11 * ax + z01 * (1 - ax)) * ay + (z10 * ax + z00 * (1 - ax)) * (1 - ay);
    const Eigen::Vector3f p((x - cx) * z * ifx, (y - cy) * z * ify, z);
    auto vert = [&](int u, int v, float zz) {
      return Eigen::Vector3f((static_cast<float>(u) - cx) * zz * ifx, (static_cast<float>(v) - cy) * zz * ify, zz);
    };
    cv::Mat A(4, 3, CV_32F);
    const Eigen::Vector3f q[4] = {vert(ix, iy, z00), vert(ix + 1, iy, z10), vert(ix, iy + 1, z01),
                                  vert(ix + 1, iy + 1, z11)};
    for (int r = 0; r < 4; ++r)
      for (int c = 0; c < 3; ++c) A.at<float>(r, c) = q[r][c] - p[c];
    cv::Mat nz;
    cv::SVD::solveZ(A, nz);
    Eigen::Vector3f n(nz.at<float>(0), nz.at<float>(1), nz.at<float>(2));
    float len = n.norm();
    if (len == 0) len = 1;
    n /= len;
    if (!std::isfinite(n[0])) continue;
    if (n.dot(p) < 0) n = -n;
    out.pixels.push_back(kps[i].pt);
    out.points.push_back(p);
    out.normals.push_back(n);
    keep.push_back(static_cast<int>(i));
  }
  out.descriptors.create(static_cast<int>(keep.size()), desc.cols, CV_32F);
  for (size_t r = 0; r < keep.size(); ++r) desc.row(keep[r]).copyTo(out.descriptors.row(static_cast<int>(r)));
  return out;
}

std::vector<std::pair<int, int>> mutualMatchesReference(const cv::Mat& srcDesc, const cv::Mat& dstDesc) {
  std::vector<std::pair<int, int>> out;
  if (srcDesc.empty() || dstDesc.empty() || srcDesc.cols != dstDesc.cols) return out;
  cv::BFMatcher matcher(cv::NORM_L2, true);
  std::vector<std::vector<cv::DMatch>> knn;
  matcher.knnMatch(srcDesc, dstDesc, knn, 1);
  for (const auto& m : knn)
    if (!m.empty()) out.emplace_back(m[0].queryIdx, m[0].trainIdx);
  return out;
}

// Same result as the BFMatcher, much faster. One matrix product gives |a|^2 + |b|^2 - 2 a.b for every pair; that form is not
// accurate enough to order near-identical descriptors (FPFH histograms of flat regions differ by 1e-4 in squared distance,
// the rounding error of the product is larger), so every row / column minimum is re-evaluated exactly over all candidates
// within the rounding error of the smallest value. Ties resolve to the smaller index, as in the BFMatcher.
std::vector<std::pair<int, int>> mutualMatches(const cv::Mat& srcDesc, const cv::Mat& dstDesc) {
  std::vector<std::pair<int, int>> out;
  if (srcDesc.empty() || dstDesc.empty() || srcDesc.cols != dstDesc.cols) return out;
  if (srcDesc.type() != CV_32F || dstDesc.type() != CV_32F || !srcDesc.isContinuous() || !dstDesc.isContinuous())
    return mutualMatchesReference(srcDesc, dstDesc);
  using RowMat = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const Eigen::Map<const RowMat> A(srcDesc.ptr<float>(), srcDesc.rows, srcDesc.cols);
  const Eigen::Map<const RowMat> B(dstDesc.ptr<float>(), dstDesc.rows, dstDesc.cols);
  const int n = srcDesc.rows, m = dstDesc.rows, dims = srcDesc.cols;
  const Eigen::VectorXf na = A.rowwise().squaredNorm(), nb = B.rowwise().squaredNorm();
  const float nbMax = nb.maxCoeff(), naMax = na.maxCoeff();
  // D(i, :) = |a_i|^2 + |b|^2 - 2 sum_c a_ic * Bt(c, :): contiguous axpy loops the compiler vectorises (skinny product,
  // faster than a general matrix-matrix kernel for 33 / 128 columns).
  thread_local std::vector<float> bt, dbuf;  // reused between calls: a fresh 1.4 MB buffer per pair costs page faults
  bt.resize(static_cast<size_t>(dims) * m);
  for (int j = 0; j < m; ++j) {
    const float* y = dstDesc.ptr<float>(j);
    for (int c = 0; c < dims; ++c) bt[static_cast<size_t>(c) * m + j] = y[c];
  }
  dbuf.resize(static_cast<size_t>(n) * m);
  static const DistanceKernel avx2 = [] {
#if defined(JM_FUSION_AVX2) && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return avx2DistanceKernel();
#endif
    return DistanceKernel(nullptr);
  }();
  if (avx2) avx2(srcDesc.ptr<float>(), n, bt.data(), m, dims, na.data(), nb.data(), dbuf.data());
  else squaredDistances<GenericIsa>(srcDesc.ptr<float>(), n, bt.data(), m, dims, na.data(), nb.data(), dbuf.data());
  auto exact = [&](int i, int j) {
    double s = 0;
    const float* x = srcDesc.ptr<float>(i);
    const float* y = dstDesc.ptr<float>(j);
    for (int c = 0; c < dims; ++c) {
      const double d = static_cast<double>(x[c]) - static_cast<double>(y[c]);
      s += d * d;
    }
    return s;
  };
  // Rounding error of the product form (float, `dims` terms): a safe multiple of eps * (|a|^2 + |b|^2).
  const double eps = 8.0 * std::numeric_limits<float>::epsilon() * std::sqrt(static_cast<double>(dims));
  std::vector<int> bestOfRow(n, -1), bestOfCol(m, -1);
  std::vector<float> colMin(m, std::numeric_limits<float>::max());
  for (int i = 0; i < n; ++i) {
    const float* d = dbuf.data() + static_cast<size_t>(i) * m;
    float mn = std::numeric_limits<float>::max();
    for (int j = 0; j < m; ++j) {
      mn = std::min(mn, d[j]);
      colMin[j] = std::min(colMin[j], d[j]);
    }
    const double tol = eps * (na[i] + nbMax);
    double best = std::numeric_limits<double>::max();
    for (int j = 0; j < m; ++j) {
      if (d[j] > mn + tol) continue;
      const double e = exact(i, j);
      if (e < best) best = e, bestOfRow[i] = j;
    }
  }
  std::vector<double> colBest(m, std::numeric_limits<double>::max());
  std::vector<float> colTol(m);
  for (int j = 0; j < m; ++j) colTol[j] = colMin[j] + static_cast<float>(eps * (naMax + nb[j]));
  for (int i = 0; i < n; ++i) {
    const float* d = dbuf.data() + static_cast<size_t>(i) * m;
    for (int j = 0; j < m; ++j) {
      if (d[j] > colTol[j]) continue;
      const double e = exact(i, j);
      if (e < colBest[j]) colBest[j] = e, bestOfCol[j] = i;
    }
  }
  for (int i = 0; i < n; ++i)
    if (bestOfRow[i] >= 0 && bestOfCol[bestOfRow[i]] == i) out.emplace_back(i, bestOfRow[i]);
  return out;
}

Mat4 absoluteOrientation(const std::vector<Eigen::Vector3f>& src, const std::vector<Eigen::Vector3f>& dst) {
  const int n = static_cast<int>(src.size());
  Eigen::Matrix3Xd a(3, n), b(3, n);
  for (int i = 0; i < n; ++i) {
    a.col(i) = src[i].cast<double>();
    b.col(i) = dst[i].cast<double>();
  }
  return Eigen::umeyama(a, b, false);
}

RansacResult ransacRigid(const FeatureSet& src, const FeatureSet& dst, const std::vector<std::pair<int, int>>& matches,
                         const RansacParams& p, std::mt19937& rng) {
  RansacResult res;
  const int n = static_cast<int>(matches.size());
  res.matches = n;
  if (n < 4) return res;
  std::vector<Eigen::Vector3f> ps(n), ns(n), pd(n), nd(n);
  for (int i = 0; i < n; ++i) {
    ps[i] = src.points[matches[i].first];
    ns[i] = src.normals[matches[i].first];
    pd[i] = dst.points[matches[i].second];
    nd[i] = dst.normals[matches[i].second];
  }
  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  const int stopAt = std::max(static_cast<int>(n * 0.75), 6);
  const double r = p.edgeRatio, d2max = p.maxDistance * p.maxDistance;
  auto countInliers = [&](const Mat4& T, std::vector<char>* mask) {
    const Eigen::Matrix3d R = T.topLeftCorner<3, 3>();
    const Eigen::Vector3d t = T.topRightCorner<3, 1>();
    int c = 0;
    for (int i = 0; i < n; ++i) {
      const Eigen::Vector3d e = pd[i].cast<double>() - (R * ps[i].cast<double>() + t);
      const bool in = e.squaredNorm() < d2max && (R * ns[i].cast<double>()).dot(nd[i].cast<double>()) > p.minNormalCos;
      if (mask) (*mask)[i] = in;
      c += in;
    }
    return c;
  };
  int best = -1;
  Mat4 bestT = Mat4::Identity();
  int it = 0;
  do {
    // Partial Fisher-Yates: idx[k] <-> idx[k + rand() % (n - k)], k = 0..2.
    for (int k = 0; k < 3; ++k) {
      const int j = k + static_cast<int>(rng() % static_cast<uint32_t>(n - k));
      std::swap(idx[k], idx[j]);
    }
    const Eigen::Vector3f &s0 = ps[idx[0]], &s1 = ps[idx[1]], &s2 = ps[idx[2]];
    const Eigen::Vector3f &t0 = pd[idx[0]], &t1 = pd[idx[1]], &t2 = pd[idx[2]];
    const double es[3] = {(s0 - s1).squaredNorm(), (s0 - s2).squaredNorm(), (s1 - s2).squaredNorm()};
    const double ed[3] = {(t0 - t1).squaredNorm(), (t0 - t2).squaredNorm(), (t1 - t2).squaredNorm()};
    bool similar = true;
    for (int e = 0; e < 3 && similar; ++e) similar = ed[e] * r < es[e] && es[e] * r < ed[e];
    if (similar) {
      const Mat4 T = absoluteOrientation({s0, s1, s2}, {t0, t1, t2});
      if (T.allFinite()) {
        const int c = countInliers(T, nullptr);
        if (c > best) {
          best = c;
          bestT = T;
        }
      }
    }
    ++it;
  } while (best <= stopAt && it < p.maxIterations);
  res.iterations = it;
  if (best <= 5) return res;
  std::vector<char> mask(n);
  countInliers(bestT, &mask);
  std::vector<Eigen::Vector3f> a, b;
  for (int i = 0; i < n; ++i)
    if (mask[i]) {
      a.push_back(ps[i]);
      b.push_back(pd[i]);
    }
  res.T = absoluteOrientation(a, b);
  res.inliers = static_cast<int>(a.size());
  res.ok = res.T.allFinite();
  return res;
}

FeatureSet computeFpfh(const cv::Mat& vmap, const cv::Mat& nmap, const FpfhParams& p) {
  FeatureSet out;
  open3d::geometry::PointCloud pc;
  std::vector<cv::Point2f> pix;
  for (int y = 0; y < vmap.rows; ++y) {
    const cv::Vec3f* v = vmap.ptr<cv::Vec3f>(y);
    const cv::Vec3f* nn = nmap.ptr<cv::Vec3f>(y);
    for (int x = 0; x < vmap.cols; ++x) {
      if (std::isnan(nn[x][0])) continue;
      pc.points_.emplace_back(v[x][0], v[x][1], v[x][2]);
      pc.normals_.emplace_back(nn[x][0], nn[x][1], nn[x][2]);
      pix.emplace_back(static_cast<float>(x), static_cast<float>(y));
    }
  }
  if (pc.points_.size() < 10) return out;
  // Evenly spaced keypoint subset (deterministic).
  std::vector<size_t> sel;
  const size_t N = pc.points_.size(), K = std::min<size_t>(N, static_cast<size_t>(std::max(1, p.maxKeypoints)));
  for (size_t k = 0; k < K; ++k) sel.push_back(k * N / K);
  const auto feat = open3d::pipelines::registration::ComputeFPFHFeature(
      pc, open3d::geometry::KDTreeSearchParamHybrid(p.radius, p.maxNeighbours), sel);
  out.descriptors.create(static_cast<int>(feat->Num()), static_cast<int>(feat->Dimension()), CV_32F);
  for (size_t k = 0; k < feat->Num(); ++k) {
    const size_t i = sel[k];
    out.pixels.push_back(pix[i]);
    out.points.push_back(pc.points_[i].cast<float>());
    out.normals.push_back(pc.normals_[i].cast<float>());
    for (size_t d = 0; d < feat->Dimension(); ++d)
      out.descriptors.at<float>(static_cast<int>(k), static_cast<int>(d)) = static_cast<float>(feat->data_(d, k));
  }
  return out;
}

}  // namespace fox::fusion
