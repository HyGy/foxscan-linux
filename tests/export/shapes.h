// Analytic test shapes: oriented point clouds with Gaussian noise and distance-to-surface functions.
#pragma once
#include <cmath>
#include <functional>
#include <random>

#include "export/mesh.h"

namespace fox::exp::testing {

using DistFn = std::function<double(const Eigen::Vector3d&)>;  // unsigned distance to the true surface

struct Shape {
  PointSet cloud;
  DistFn distance;
  double extent = 0;
  double area = 0, volume = 0;
  std::vector<Eigen::Vector3d> surfaceSamples;  // exact surface points for the surface->mesh direction
};

inline Eigen::Vector3d randUnit(std::mt19937& g) {
  std::normal_distribution<double> n;
  Eigen::Vector3d v(n(g), n(g), n(g));
  return v.normalized();
}

// Sphere of radius r centred at c, `n` points, normal noise sigma (mm) along the normal direction.
inline Shape makeSphere(double r, const Eigen::Vector3d& c, size_t n, double sigma, unsigned seed = 1) {
  std::mt19937 g(seed);
  std::normal_distribution<double> nd(0, sigma);
  Shape s;
  for (size_t i = 0; i < n; ++i) {
    const Eigen::Vector3d u = randUnit(g);
    s.cloud.points.push_back((c + u * (r + nd(g))).cast<float>());
    s.cloud.normals.push_back(u.cast<float>());
  }
  for (size_t i = 0; i < 200000; ++i) s.surfaceSamples.push_back(c + randUnit(g) * r);
  s.distance = [r, c](const Eigen::Vector3d& p) { return std::abs((p - c).norm() - r); };
  s.extent = 2 * r;
  s.area = 4 * M_PI * r * r;
  s.volume = 4.0 / 3.0 * M_PI * r * r * r;
  return s;
}

// Axis-aligned box [-h, h]^3 + centre; points uniform on the faces, noise along the face normal.
inline Shape makeBox(const Eigen::Vector3d& h, const Eigen::Vector3d& c, size_t n, double sigma, unsigned seed = 2) {
  std::mt19937 g(seed);
  std::normal_distribution<double> nd(0, sigma);
  std::uniform_real_distribution<double> ud(-1, 1);
  const double aXY = h.x() * h.y(), aXZ = h.x() * h.z(), aYZ = h.y() * h.z();
  const double tot = aXY + aXZ + aYZ;
  Shape s;
  auto gen = [&](bool noisy, Eigen::Vector3d& p, Eigen::Vector3d& nrm) {
    const double r = std::uniform_real_distribution<double>(0, tot)(g);
    const int axis = r < aYZ ? 0 : (r < aYZ + aXZ ? 1 : 2);
    const double sign = ud(g) > 0 ? 1 : -1;
    p = Eigen::Vector3d(ud(g) * h.x(), ud(g) * h.y(), ud(g) * h.z());
    p[axis] = sign * h[axis];
    nrm = Eigen::Vector3d::Zero();
    nrm[axis] = sign;
    if (noisy) p += nrm * nd(g);
    p += c;
  };
  for (size_t i = 0; i < n; ++i) {
    Eigen::Vector3d p, nr;
    gen(true, p, nr);
    s.cloud.points.push_back(p.cast<float>());
    s.cloud.normals.push_back(nr.cast<float>());
  }
  for (size_t i = 0; i < 200000; ++i) {
    Eigen::Vector3d p, nr;
    gen(false, p, nr);
    s.surfaceSamples.push_back(p);
  }
  s.distance = [h, c](const Eigen::Vector3d& p) {
    const Eigen::Vector3d q = (p - c).cwiseAbs() - h;
    return std::abs(q.cwiseMax(0.0).norm() + std::min(q.maxCoeff(), 0.0));
  };
  s.extent = 2 * h.maxCoeff();
  s.area = 8 * tot;
  s.volume = 8 * h.x() * h.y() * h.z();
  return s;
}

}  // namespace fox::exp::testing
