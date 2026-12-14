#include "calib/calib.h"

#include <Eigen/Dense>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>

namespace fox {
namespace {

constexpr int kMaxImageDim = 16384;
constexpr int kMaxCount = 100000;  // sanity limit for table sizes

std::string trim(const std::string& s) {
  size_t b = s.find_first_not_of(" \t\r\n"), e = s.find_last_not_of(" \t\r\n");
  return b == std::string::npos ? std::string() : s.substr(b, e - b + 1);
}

std::vector<std::string> splitWs(const std::string& s) {
  std::vector<std::string> out;
  std::istringstream is(s);
  std::string t;
  while (is >> t) out.push_back(t);
  return out;
}

bool toInt(const std::string& s, int& v) {
  auto r = std::from_chars(s.data(), s.data() + s.size(), v);
  return r.ec == std::errc() && r.ptr == s.data() + s.size();
}

bool toDouble(const std::string& s, double& v) {
  char* end = nullptr;
  errno = 0;
  v = std::strtod(s.c_str(), &end);
  return end == s.c_str() + s.size() && errno != ERANGE && std::isfinite(v);
}

// Sequential reader over the non-blank lines, remembering the original line number for messages.
class Lines {
 public:
  explicit Lines(const std::string& text) {
    std::istringstream is(text);
    std::string l;
    for (int n = 1; std::getline(is, l); ++n) {
      std::string t = trim(l);
      if (!t.empty()) lines_.push_back({n, t});
    }
  }
  bool next(std::string& out) {
    if (pos_ >= lines_.size()) return false;
    cur_ = lines_[pos_].first;
    out = lines_[pos_++].second;
    return true;
  }
  bool peek(std::string& out) const {
    if (pos_ >= lines_.size()) return false;
    out = lines_[pos_].second;
    return true;
  }
  int lineNo() const { return cur_; }

 private:
  std::vector<std::pair<int, std::string>> lines_;
  size_t pos_ = 0;
  int cur_ = 0;
};

struct Fail {
  std::string msg;
};

std::string at(const Lines& L, const std::string& what) {
  return "line " + std::to_string(L.lineNo()) + ": " + what;
}

std::string needLine(Lines& L, const char* what) {
  std::string s;
  if (!L.next(s)) throw Fail{std::string("unexpected end of file, expected ") + what};
  return s;
}

std::vector<int> intsOf(Lines& L, const char* what, size_t count) {
  auto tok = splitWs(needLine(L, what));
  if (tok.size() != count) throw Fail{at(L, std::string(what) + ": expected " + std::to_string(count) + " integers")};
  std::vector<int> v(count);
  for (size_t i = 0; i < count; ++i)
    if (!toInt(tok[i], v[i])) throw Fail{at(L, std::string(what) + ": invalid integer '" + tok[i] + "'")};
  return v;
}

std::vector<double> doublesOf(Lines& L, const char* what, size_t count) {
  auto tok = splitWs(needLine(L, what));
  if (tok.size() != count) throw Fail{at(L, std::string(what) + ": expected " + std::to_string(count) + " numbers")};
  std::vector<double> v(count);
  for (size_t i = 0; i < count; ++i)
    if (!toDouble(tok[i], v[i])) throw Fail{at(L, std::string(what) + ": invalid number '" + tok[i] + "'")};
  return v;
}

CameraParams readCamera(Lines& L, const char* what) {
  auto v = doublesOf(L, what, 15);
  CameraParams c;
  c.K = cv::Matx33d(v[0], 0, v[2], 0, v[1], v[3], 0, 0, 1);
  if (!(v[0] > 0 && v[1] > 0)) throw Fail{at(L, std::string(what) + ": focal lengths must be positive")};
  for (int i = 0; i < 5; ++i) c.dist[i] = v[4 + i];
  c.rvec = cv::Vec3d(v[9], v[10], v[11]);
  cv::Rodrigues(c.rvec, c.R);
  c.t = cv::Vec3d(v[12], v[13], v[14]);
  return c;
}

void parseFooter(Calibration& c, const std::string& line) {
  c.footer = line;
  size_t pos = 0;
  while ((pos = line.find("***", pos)) != std::string::npos) {
    size_t end = line.find("***", pos + 3);
    std::string item = line.substr(pos + 3, end == std::string::npos ? std::string::npos : end - pos - 3);
    pos = end == std::string::npos ? line.size() : end;
    size_t colon = item.find(':');
    if (colon == std::string::npos) continue;
    std::string k = item.substr(0, colon), v = trim(item.substr(colon + 1));
    if (k == "DevID") c.devId = v;
    else if (k == "CalibrateDate") c.calibDate = v;
    else if (k == "Type") c.calibType = v;
    else if (k == "SoftVersion") c.softVersion = v;
  }
}

Calibration parseOrThrow(const std::string& text) {
  Lines L(text);
  Calibration c;
  auto wh = intsOf(L, "image size", 2);
  c.width = wh[0], c.height = wh[1];
  if (c.width <= 0 || c.height <= 0 || c.width > kMaxImageDim || c.height > kMaxImageDim)
    throw Fail{at(L, "image size out of range")};
  auto pitch = doublesOf(L, "stripe/row pitch", 2);
  c.stripePitch = pitch[0], c.rowPitch = pitch[1];
  if (!(c.stripePitch > 0 && c.rowPitch > 0)) throw Fail{at(L, "pitches must be positive")};
  auto nr = intsOf(L, "row/stripe counts", 2);
  c.nRows = nr[0], c.nStripes = nr[1];
  if (c.nRows <= 0 || c.nStripes <= 0 || c.nRows > kMaxCount || c.nStripes > kMaxCount)
    throw Fail{at(L, "row/stripe counts out of range")};
  auto ph = intsOf(L, "row phase / column offset", 2);
  c.rowPhase = ph[0], c.colOffset = ph[1];
  c.camA = readCamera(L, "camera A row");
  c.camB = readCamera(L, "camera B row");
  c.proj = readCamera(L, "projector row");

  int n = intsOf(L, "scan line count", 1)[0];
  if (n < 0 || n > kMaxCount) throw Fail{at(L, "scan line count out of range")};
  for (int i = 0; i < n; ++i) {
    auto tok = splitWs(needLine(L, "scan line"));
    ScanLine s;
    if (tok.size() != 3 || !toInt(tok[0], s.idx) || !toDouble(tok[1], s.a) || !toDouble(tok[2], s.b))
      throw Fail{at(L, "scan line must be 'idx a b'")};
    c.lines.push_back(s);
  }

  int nc = intsOf(L, "code table size", 1)[0];
  if (nc <= 0 || nc > kMaxCount) throw Fail{at(L, "code table size out of range")};
  bool all6 = true;
  for (int i = 0; i < nc; ++i) {
    auto tok = splitWs(needLine(L, "code row"));
    std::vector<int> row(tok.size());
    if (tok.empty()) throw Fail{at(L, "empty code row")};
    for (size_t j = 0; j < tok.size(); ++j)
      if (!toInt(tok[j], row[j])) throw Fail{at(L, "invalid code value '" + tok[j] + "'")};
    all6 = all6 && row.size() == 6;
    c.codes.push_back(std::move(row));
  }
  c.type = all6 ? 2 : 1;
  const size_t ncyc = c.type == 2 ? 6 : 4;
  for (const auto& r : c.codes)
    if (r.size() < ncyc) throw Fail{"code table row shorter than " + std::to_string(ncyc) + " values"};
  if (c.colOffset > 0 || -static_cast<long>(c.colOffset) >= nc)
    throw Fail{"column offset " + std::to_string(c.colOffset) + " does not fit the code table"};

  std::string s;
  while (L.next(s))
    if (s.rfind("***", 0) == 0) {
      parseFooter(c, s);
      break;
    }
  return c;
}

}  // namespace

ParseResult parseCalibration(const std::string& text) {
  ParseResult r;
  try {
    r.calib = parseOrThrow(text);
    r.ok = true;
  } catch (const Fail& f) {
    r.error = f.msg;
  } catch (const std::exception& e) {
    r.error = std::string("internal error: ") + e.what();
  }
  return r;
}

ParseResult loadCalibrationFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    ParseResult r;
    r.error = "cannot open calibration file: " + path;
    return r;
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  ParseResult r = parseCalibration(ss.str());
  if (!r.ok) r.error = path + ": " + r.error;
  return r;
}

Rectification stereoRectify34(const cv::Matx33d& K1, const cv::Vec<double, 5>& D1, const cv::Matx33d& K2,
                              const cv::Vec<double, 5>& D2, cv::Size size, const cv::Matx33d& R,
                              const cv::Vec3d& T, bool legacyFocal) {
  const cv::Mat d1(D1.t()), d2(D2.t());
  cv::Mat R1m, R2m, P1m, P2m, Qm;
  cv::stereoRectify(K1, d1, K2, d2, size, R, T, R1m, R2m, P1m, P2m, Qm, 0, -1);
  Rectification out;
  out.R1 = cv::Matx33d(R1m);
  out.R2 = cv::Matx33d(R2m);
  if (!legacyFocal) {
    out.P1 = cv::Matx34d(P1m);
    out.P2 = cv::Matx34d(P2m);
    out.Q = cv::Matx44d(Qm);
    return out;
  }
  const double nx = size.width, ny = size.height;
  cv::Vec3d om;
  cv::Rodrigues(R, om);
  cv::Matx33d rr;
  cv::Rodrigues(om * -0.5, rr);
  const cv::Vec3d t = rr * T;
  const int idx = std::abs(t[0]) > std::abs(t[1]) ? 0 : 1;
  const cv::Vec3d t2 = out.R2 * T;

  double fcNew = std::numeric_limits<double>::infinity();
  const cv::Matx33d* Ks[2] = {&K1, &K2};
  const cv::Vec<double, 5>* Ds[2] = {&D1, &D2};
  for (int k = 0; k < 2; ++k) {
    double fc = (*Ks[k])(idx ^ 1, idx ^ 1);
    const double dk1 = (*Ds[k])[0];
    if (dk1 < 0) fc *= 1 + dk1 * (nx * nx + ny * ny) / (4 * fc * fc);
    fcNew = std::min(fcNew, fc);
  }

  double cc[2][2];
  const cv::Matx33d* Rk[2] = {&out.R1, &out.R2};
  const cv::Matx33d Ak(fcNew, 0, 0, 0, fcNew, 0, 0, 0, 1);
  for (int k = 0; k < 2; ++k) {
    std::vector<cv::Point2f> pts = {{0.f, 0.f}, {float(nx - 1), 0.f}, {0.f, float(ny - 1)},
                                    {float(nx - 1), float(ny - 1)}};
    std::vector<cv::Point2f> u;
    cv::undistortPoints(pts, u, *Ks[k], cv::Mat(Ds[k]->t()));
    std::vector<cv::Point3d> X;
    for (const auto& p : u) X.emplace_back(p.x, p.y, 1.0);
    cv::Vec3d rv;
    cv::Rodrigues(*Rk[k], rv);
    std::vector<cv::Point2d> pr;
    cv::projectPoints(X, rv, cv::Vec3d(0, 0, 0), Ak, cv::noArray(), pr);
    cv::Point2d avg(0, 0);
    for (const auto& p : pr) avg += p;
    avg *= 0.25;
    cc[k][0] = (nx - 1) / 2 - avg.x;
    cc[k][1] = (ny - 1) / 2 - avg.y;
  }
  if (idx == 0) cc[0][1] = cc[1][1] = (cc[0][1] + cc[1][1]) / 2;
  else cc[0][0] = cc[1][0] = (cc[0][0] + cc[1][0]) / 2;

  out.P1 = cv::Matx34d(fcNew, 0, cc[0][0], 0, 0, fcNew, cc[0][1], 0, 0, 0, 1, 0);
  out.P2 = cv::Matx34d(fcNew, 0, cc[1][0], 0, 0, fcNew, cc[1][1], 0, 0, 0, 1, 0);
  out.P2(idx, 3) = t2[idx] * fcNew;
  out.Q = cv::Matx44d::eye();
  out.Q(0, 3) = -cc[0][0];
  out.Q(1, 3) = -cc[0][1];
  out.Q(2, 2) = 0;
  out.Q(2, 3) = fcNew;
  out.Q(3, 2) = -1.0 / t2[idx];
  out.Q(3, 3) = ((idx == 0) ? (cc[0][0] - cc[1][0]) : (cc[0][1] - cc[1][1])) / t2[idx];
  return out;
}

namespace {

// Least-squares polynomial fit x = poly(v) of the given degree; evaluated at the integer rows 0..h-1.
// Works in a normalised variable for conditioning (numpy.polyfit does the equivalent column scaling).
void fitAndTabulate(const std::vector<cv::Point2d>& vx, int degree, int h, double* out) {
  const double scale = std::max(1, h - 1);
  Eigen::MatrixXd V(vx.size(), degree + 1);
  Eigen::VectorXd y(vx.size());
  for (size_t i = 0; i < vx.size(); ++i) {
    const double v = vx[i].x / scale;
    double p = 1;
    for (int d = 0; d <= degree; ++d, p *= v) V(i, d) = p;
    y[i] = vx[i].y;
  }
  const Eigen::VectorXd coef = V.completeOrthogonalDecomposition().solve(y);
  for (int r = 0; r < h; ++r) {
    const double v = r / scale;
    double acc = 0;
    for (int d = degree; d >= 0; --d) acc = acc * v + coef[d];
    out[r] = acc;
  }
}

}  // namespace

TablesResult buildDecoderTables(const Calibration& c, bool legacyFocal) {
  TablesResult res;
  try {
    if (c.width <= 0 || c.height <= 0 || c.nStripes <= 0 || c.nRows <= 0) {
      res.error = "calibration is empty";
      return res;
    }
    DecoderTables& t = res.tables;
    const cv::Size size(c.width, c.height);
    t.rect = stereoRectify34(c.camA.K, c.camA.dist, c.proj.K, c.proj.dist, size, c.proj.R, c.proj.t, legacyFocal);
    cv::Matx33d P1(t.rect.P1.get_minor<3, 3>(0, 0));
    cv::initUndistortRectifyMap(c.camA.K, cv::Mat(c.camA.dist.t()), t.rect.R1, P1, size, CV_32FC1, t.map1, t.map2);

    // Stripe model: undistort + rectify projector points (pitch * s, y_p) and fit x = poly5(y) (FUN_1800245c0).
    const int h = c.height;
    t.stripeTable = cv::Mat::zeros(c.nStripes, h, CV_64F);
    const cv::Mat dP(c.proj.dist.t());
    const cv::Matx33d P2(t.rect.P2.get_minor<3, 3>(0, 0));
    for (int s = 0; s < c.nStripes; ++s) {
      std::vector<cv::Point2d> pts(h), r;
      for (int y = 0; y < h; ++y) pts[y] = {c.stripePitch * s, double(y)};
      cv::undistortPoints(pts, r, c.proj.K, dP, t.rect.R2, P2);
      std::vector<cv::Point2d> vx(h);
      for (int y = 0; y < h; ++y) vx[y] = {r[y].y, r[y].x};
      fitAndTabulate(vx, 5, h, t.stripeTable.ptr<double>(s));
    }

    // Code tables (FUN_180024d40).
    t.ncyc = c.type == 2 ? 6 : 4;
    const int c0 = -c.colOffset;
    const int ncols = std::min<int>(c.nStripes, static_cast<int>(c.codes.size()) - c0);
    if (ncols < 3 || c0 < 0) {
      res.error = "code table too small for the stripe count and column offset";
      return res;
    }
    t.bits = cv::Mat(t.ncyc, ncols, CV_8U);
    for (int r = 0; r < t.ncyc; ++r)
      for (int s = 0; s < ncols; ++s) {
        const auto& row = c.codes[c0 + s];
        if (static_cast<int>(row.size()) < t.ncyc) {
          res.error = "code row too short";
          return res;
        }
        t.bits.at<uchar>(r, s) = static_cast<uchar>((row[r] - 1) & 1);
      }
    t.lists.assign(t.ncyc, std::vector<std::vector<int>>(8));
    for (int s = 0; s < ncols - 2; ++s)
      for (int r = 0; r < t.ncyc; ++r) {
        const int code = (t.bits.at<uchar>(r, s + 2) * 2 + t.bits.at<uchar>(r, s + 1)) * 2 + t.bits.at<uchar>(r, s);
        t.lists[r][code].push_back(s);
      }
    t.rowType.resize(c.nRows);
    for (int L = 0; L < c.nRows; ++L) t.rowType[L] = ((L - c.rowPhase) % t.ncyc + t.ncyc) % t.ncyc;
    res.ok = true;
  } catch (const std::exception& e) {
    res.error = std::string("building decoder tables failed: ") + e.what();
  }
  return res;
}

}  // namespace fox
