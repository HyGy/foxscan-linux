#include "fusion/icp.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

#include <opencv2/core/utility.hpp>

#include <cmath>

namespace fox::fusion {

Eigen::Matrix3d rotationFromEuler(double a, double b, double c) {
  return (Eigen::AngleAxisd(c, Eigen::Vector3d::UnitZ()) * Eigen::AngleAxisd(b, Eigen::Vector3d::UnitY()) *
          Eigen::AngleAxisd(a, Eigen::Vector3d::UnitX()))
      .toRotationMatrix();
}

IcpSystem accumulateIcp(const Frame& src, const Frame& dst, const Camera& cam, const Mat4& T, IcpType type,
                        double maxDistance, double minNormalCos, double lambda) {
  IcpSystem sys;
  Mat6 Hg = Mat6::Zero(), Hp = Mat6::Zero();
  Vec6 bg = Vec6::Zero(), bp = Vec6::Zero();
  double maxGeo2 = 0, maxPhoto2 = 0;
  const Eigen::Matrix3d R = T.topLeftCorner<3, 3>();
  const Eigen::Vector3d t = T.topRightCorner<3, 1>();
  const int W = cam.width, H = cam.height;
  const bool photo = type == IcpType::PointToPlanePhotometric;
  for (int v = 0; v < src.vmap.rows; ++v) {
    const cv::Vec3f* sv = src.vmap.ptr<cv::Vec3f>(v);
    const cv::Vec3f* sn = src.nmap.ptr<cv::Vec3f>(v);
    const uint8_t* sg = photo ? src.gray.ptr<uint8_t>(v) : nullptr;
    for (int u = 0; u < src.vmap.cols; ++u) {
      if (std::isnan(sn[u][0])) continue;
      ++sys.valid;
      const Eigen::Vector3d ps(sv[u][0], sv[u][1], sv[u][2]);
      const Eigen::Vector3f p = (R * ps + t).cast<float>();
      const double z = p.z();
      const int pu = static_cast<int>(cam.fx * p.x() / z + cam.cx + 0.5);
      if (pu < 0 || pu >= W) continue;
      const int pv = static_cast<int>(cam.fy * p.y() / z + cam.cy + 0.5);
      if (pv < 0 || pv >= H) continue;
      const cv::Vec3f& dn = dst.nmap.at<cv::Vec3f>(pv, pu);
      if (std::isnan(dn[0])) continue;
      const cv::Vec3f& dv = dst.vmap.at<cv::Vec3f>(pv, pu);
      const Eigen::Vector3f q(dv[0], dv[1], dv[2]), n(dn[0], dn[1], dn[2]);
      const Eigen::Vector3f e = q - p;
      if (static_cast<double>(e.norm()) >= maxDistance) continue;
      const Eigen::Vector3f rn = (R * Eigen::Vector3d(sn[u][0], sn[u][1], sn[u][2])).cast<float>();
      if (static_cast<double>(rn.dot(n)) <= minNormalCos) continue;
      ++sys.inliers;
      const double X = p.x(), Y = p.y(), Z = p.z();
      if (type == IcpType::PointToPoint) {
        // J = [[p]x, -I] for r = q - p'.
        Eigen::Matrix<double, 3, 6> J;
        J << 0, -Z, Y, -1, 0, 0,  //
            Z, 0, -X, 0, -1, 0,   //
            -Y, X, 0, 0, 0, -1;
        Hg.noalias() += J.transpose() * J;
        bg.noalias() += J.transpose() * e.cast<double>();
        continue;
      }
      Vec6 J;
      const Eigen::Vector3d nd = n.cast<double>(), pd = p.cast<double>();
      J.head<3>() = nd.cross(pd);
      J.tail<3>() = -nd;
      const double r = static_cast<double>(e.dot(n));
      Hg.noalias() += J * J.transpose();
      bg.noalias() += J * r;
      maxGeo2 = std::max(maxGeo2, r * r);
      if (photo) {
        const double gx = dst.gradX.at<float>(pv, pu), gy = dst.gradY.at<float>(pv, pu);
        const double a = gx * cam.fx, b = gy * cam.fy;
        const double s = a * X + b * Y, Z2 = Z * Z;
        Vec6 Jp;
        Jp << s * Y / Z2 + b, -a - s * X / Z2, -(X * b - Y * a) / Z, -a / Z, -b / Z, s / Z2;
        const double rp = static_cast<double>(static_cast<int>(sg[u]) - static_cast<int>(dst.gray.at<uint8_t>(pv, pu)));
        Hp.noalias() += Jp * Jp.transpose();
        bp.noalias() += Jp * rp;
        maxPhoto2 = std::max(maxPhoto2, rp * rp);
      }
    }
  }
  if (photo && maxPhoto2 > 0) {
    const double w = lambda * maxGeo2 / maxPhoto2;
    sys.H = (1 - lambda) * Hg + w * Hp;
    sys.b = (1 - lambda) * bg + w * bp;
  } else if (photo) {
    sys.H = (1 - lambda) * Hg;
    sys.b = (1 - lambda) * bg;
  } else {
    sys.H = Hg;
    sys.b = bg;
  }
  return sys;
}

IcpResult runIcp(const Frame& src, const Frame& dst, const Camera& cam, Mat4& T, const IcpParams& p) {
  IcpResult res;
  for (int it = 0; it < p.iterations; ++it) {
    const IcpSystem sys = accumulateIcp(src, dst, cam, T, p.type, p.maxDistance, p.minNormalCos, p.lambda);
    res.inlierRatio = sys.ratio();
    if (it == 0) res.firstRatio = res.inlierRatio;
    {
      const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(sys.H.bottomRightCorner<3, 3>(), Eigen::EigenvaluesOnly);
      const double hi = es.eigenvalues()(2);
      res.transCond = hi > 0 ? es.eigenvalues()(0) / hi : 0;
    }
    if (res.inlierRatio < p.minInlierRatio) {
      res.failedAt = it;
      return res;
    }
    const Eigen::LDLT<Mat6> ldlt(sys.H);
    const double det = ldlt.vectorD().prod();
    if (!(std::abs(det) > 1e-6) || !std::isfinite(det)) {
      res.singular = true;
      break;
    }
    const Vec6 x = ldlt.solve(-sys.b);
    if (!x.allFinite()) {
      res.singular = true;
      break;
    }
    Mat4 dT = Mat4::Identity();
    dT.topLeftCorner<3, 3>() = rotationFromEuler(x[0], x[1], x[2]);
    dT.topRightCorner<3, 1>() = x.tail<3>();
    T = dT * T;
    res.iterations = it + 1;
    res.lastUpdate = x;
    if (p.convergence > 0 && x.norm() < p.convergence) break;
  }
  res.ok = true;
  return res;
}

namespace {
Mat6 adjoint(const Mat4& T) {  // twist order [omega, v]
  const Eigen::Matrix3d R = T.topLeftCorner<3, 3>();
  const Eigen::Vector3d t = T.topRightCorner<3, 1>();
  Eigen::Matrix3d tx;
  tx << 0, -t.z(), t.y(), t.z(), 0, -t.x(), -t.y(), t.x(), 0;
  Mat6 A = Mat6::Zero();
  A.topLeftCorner<3, 3>() = R;
  A.bottomLeftCorner<3, 3>() = tx * R;
  A.bottomRightCorner<3, 3>() = R;
  return A;
}
}  // namespace

double solveJointStep(const std::vector<std::pair<int, int>>& pairs, const std::vector<IcpSystem>& sys,
                      std::vector<Mat4>& poses) {
  const int n = static_cast<int>(poses.size());
  if (n < 2) return 0;
  const int dim = 6 * (n - 1);
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(dim, dim);
  Eigen::VectorXd g = Eigen::VectorXd::Zero(dim);
  for (size_t q = 0; q < pairs.size(); ++q) {
    if (sys[q].inliers == 0) continue;
    const auto [a, b] = pairs[q];
    const Mat6 A = adjoint(poses[b].inverse());
    const Mat6 AHA = A.transpose() * sys[q].H * A;
    const Vec6 Ab = A.transpose() * sys[q].b;
    const int ia = 6 * (a - 1), ib = 6 * (b - 1);  // node 0 fixed
    if (a > 0) {
      H.block<6, 6>(ia, ia) += AHA;
      g.segment<6>(ia) += Ab;
    }
    if (b > 0) {
      H.block<6, 6>(ib, ib) += AHA;
      g.segment<6>(ib) -= Ab;
    }
    if (a > 0 && b > 0) {
      H.block<6, 6>(ia, ib) -= AHA;
      H.block<6, 6>(ib, ia) -= AHA;
    }
  }
  H.diagonal().array() += 1e-6;
  const Eigen::VectorXd xi = H.ldlt().solve(-g);
  if (!xi.allFinite()) return -1;
  for (int k = 1; k < n; ++k) {
    const Vec6 x = xi.segment<6>(6 * (k - 1));
    Mat4 dT = Mat4::Identity();
    dT.topLeftCorner<3, 3>() = rotationFromEuler(x[0], x[1], x[2]);
    dT.topRightCorner<3, 1>() = x.tail<3>();
    poses[k] = dT * poses[k];
  }
  return xi.cwiseAbs().maxCoeff();
}

MultiViewResult refineMultiView(const std::vector<const Frame*>& frames, std::vector<Mat4>& poses, const Camera& cam,
                                const IcpParams& p) {
  MultiViewResult res;
  const int n = static_cast<int>(frames.size());
  if (n < 2 || static_cast<int>(poses.size()) != n) return res;
  std::vector<std::pair<int, int>> pairs;
  for (int a = 0; a < n; ++a)
    for (int b = a + 1; b < n; ++b) pairs.emplace_back(a, b);
  std::vector<IcpSystem> sys(pairs.size());
  for (int it = 0; it < p.iterations; ++it) {
    cv::parallel_for_(cv::Range(0, static_cast<int>(pairs.size())), [&](const cv::Range& r) {
      for (int q = r.start; q < r.end; ++q) {
        const auto [a, b] = pairs[q];
        sys[q] = accumulateIcp(*frames[a], *frames[b], cam, poses[b].inverse() * poses[a], p.type, p.maxDistance,
                               p.minNormalCos, p.lambda);
      }
    });
    res.pairsWithInliers = 0;
    for (const IcpSystem& s : sys) res.pairsWithInliers += s.inliers > 0;
    const double step = solveJointStep(pairs, sys, poses);
    if (step < 0) break;
    res.iterations = it + 1;
    if (p.convergence > 0 && step < p.convergence) {
      res.converged = true;
      break;
    }
  }
  return res;
}

Mat6 informationMatrix(const Frame& src, const Frame& dst, const Camera& cam, const Mat4& T, double maxDistance,
                       double minNormalCos) {
  return accumulateIcp(src, dst, cam, T, IcpType::PointToPoint, maxDistance, minNormalCos, 0).H;
}

}  // namespace fox::fusion
