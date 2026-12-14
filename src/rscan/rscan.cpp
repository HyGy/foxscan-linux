#include "rscan/rscan.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

#include <opencv2/imgcodecs.hpp>

namespace fox::rscan {
namespace {

constexpr uint32_t kMaxRecord = 256u << 20;  // sanity limit for one record
constexpr uint32_t kMaxHeader = 1u << 20;

// Minimal protobuf wire-format reader over a byte range.
class Wire {
 public:
  Wire(const uint8_t* p, size_t n) : p_(p), e_(p + n) {}
  bool done() const { return p_ >= e_; }
  // Reads the next tag. Returns false at the end or on malformed data (ok() tells which).
  bool next(uint32_t& field, int& wt) {
    uint64_t k;
    if (done() || !varint(k)) return false;
    field = static_cast<uint32_t>(k >> 3);
    wt = static_cast<int>(k & 7);
    return field != 0 && (wt == 0 || wt == 1 || wt == 2 || wt == 5) ? true : fail();
  }
  bool varint(uint64_t& v) {
    v = 0;
    for (int s = 0; s < 70; s += 7) {
      if (p_ >= e_) return fail();
      const uint8_t c = *p_++;
      v |= static_cast<uint64_t>(c & 0x7f) << s;
      if (!(c & 0x80)) return true;
    }
    return fail();
  }
  bool fixed32(uint32_t& v) {
    if (e_ - p_ < 4) return fail();
    std::memcpy(&v, p_, 4);
    p_ += 4;
    return true;
  }
  bool fixedFloat(float& f) {
    uint32_t u;
    if (!fixed32(u)) return false;
    std::memcpy(&f, &u, 4);
    return true;
  }
  bool bytes(const uint8_t*& d, size_t& n) {
    uint64_t l;
    if (!varint(l) || l > static_cast<uint64_t>(e_ - p_)) return fail();
    d = p_;
    n = static_cast<size_t>(l);
    p_ += l;
    return true;
  }
  bool skip(int wt) {
    uint64_t v;
    const uint8_t* d;
    size_t n;
    switch (wt) {
      case 0: return varint(v);
      case 1:
        if (e_ - p_ < 8) return fail();
        p_ += 8;
        return true;
      case 2: return bytes(d, n);
      case 5:
        if (e_ - p_ < 4) return fail();
        p_ += 4;
        return true;
    }
    return fail();
  }
  bool ok() const { return ok_; }

 private:
  bool fail() {
    ok_ = false;
    return false;
  }
  const uint8_t* p_;
  const uint8_t* e_;
  bool ok_ = true;
};

std::string str(const uint8_t* d, size_t n) { return std::string(reinterpret_cast<const char*>(d), n); }

bool parseVec3(const uint8_t* d, size_t n, float v[3]) {
  Wire w(d, n);
  uint32_t f;
  int wt;
  int got = 0;
  while (w.next(f, wt)) {
    if (wt == 5 && f >= 1 && f <= 3) {
      if (!w.fixedFloat(v[f - 1])) return false;
      got |= 1 << (f - 1);
    } else if (!w.skip(wt)) {
      return false;
    }
  }
  return w.ok() && got == 7;
}

// 3x4 pose: 12 fixed32 floats, fields 1..9 = row-major R, 10..12 = t.
bool parsePose(const uint8_t* d, size_t n, Eigen::Matrix4d& m) {
  Wire w(d, n);
  uint32_t f;
  int wt;
  double v[12] = {};
  int got = 0;
  while (w.next(f, wt)) {
    if (wt == 5 && f >= 1 && f <= 12) {
      float x;
      if (!w.fixedFloat(x)) return false;
      v[f - 1] = x;
      got |= 1 << (f - 1);
    } else if (!w.skip(wt)) {
      return false;
    }
  }
  if (!w.ok() || got != 0xfff) return false;
  m.setIdentity();
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) m(r, c) = v[3 * r + c];
    m(r, 3) = v[9 + r];
  }
  return true;
}

template <class F>
bool forEachRepeated(const uint8_t* d, size_t n, uint32_t field, F&& fn) {
  Wire w(d, n);
  uint32_t f;
  int wt;
  while (w.next(f, wt)) {
    if (f == field && wt == 2) {
      const uint8_t* s;
      size_t sn;
      if (!w.bytes(s, sn) || !fn(s, sn)) return false;
    } else if (!w.skip(wt)) {
      return false;
    }
  }
  return w.ok();
}

bool parseColor(const uint8_t* d, size_t n, Eigen::Matrix<uint8_t, 3, 1>& c) {
  Wire w(d, n);
  uint32_t f;
  int wt;
  c.setZero();
  while (w.next(f, wt)) {
    if (wt == 0 && f >= 1 && f <= 3) {
      uint64_t v;
      if (!w.varint(v)) return false;
      c[f - 1] = static_cast<uint8_t>(std::min<uint64_t>(v, 255));
    } else if (!w.skip(wt)) {
      return false;
    }
  }
  return w.ok();
}

bool parseCloud(const uint8_t* d, size_t n, Frame& fr) {
  Wire w(d, n);
  uint32_t f;
  int wt;
  while (w.next(f, wt)) {
    const uint8_t* s;
    size_t sn;
    if (wt == 2 && (f == 2 || f == 3 || f == 6)) {
      if (!w.bytes(s, sn)) return false;
      bool ok = true;
      if (f == 2 || f == 3) {
        auto& out = f == 2 ? fr.points : fr.normals;
        ok = forEachRepeated(s, sn, 1, [&](const uint8_t* e, size_t en) {
          float v[3];
          if (!parseVec3(e, en, v)) return false;
          out.emplace_back(v[0], v[1], v[2]);
          return true;
        });
      } else {
        ok = forEachRepeated(s, sn, 1, [&](const uint8_t* e, size_t en) {
          Eigen::Matrix<uint8_t, 3, 1> c;
          if (!parseColor(e, en, c)) return false;
          fr.colors.push_back(c);
          return true;
        });
      }
      if (!ok) return false;
    } else if (!w.skip(wt)) {
      return false;
    }
  }
  return w.ok();
}

bool parseImage(const uint8_t* d, size_t n, Frame& fr, bool withImage) {
  Wire w(d, n);
  uint32_t f;
  int wt;
  uint32_t ch = 0, width = 0, height = 0;
  const uint8_t* data = nullptr;
  size_t dn = 0;
  while (w.next(f, wt)) {
    if (wt == 5 && f >= 1 && f <= 3) {
      uint32_t v;
      if (!w.fixed32(v)) return false;
      (f == 1 ? ch : f == 2 ? width : height) = v;
    } else if (wt == 2 && f == 4) {
      if (!w.bytes(data, dn)) return false;
    } else if (!w.skip(wt)) {
      return false;
    }
  }
  if (!w.ok() || ch != 3 || width == 0 || height == 0 || data == nullptr ||
      dn != static_cast<size_t>(ch) * width * height || width > 16384 || height > 16384)
    return false;
  fr.hasImage = true;
  if (withImage) cv::Mat(static_cast<int>(height), static_cast<int>(width), CV_8UC3, const_cast<uint8_t*>(data)).copyTo(fr.image);
  return true;
}

bool parseMeta(const uint8_t* d, size_t n, Frame& fr) {
  Wire w(d, n);
  uint32_t f;
  int wt;
  bool pose = false;
  while (w.next(f, wt)) {
    const uint8_t* s;
    size_t sn;
    if (wt == 2 && f == 1) {
      if (!w.bytes(s, sn)) return false;
      fr.name = str(s, sn);
    } else if (wt == 0 && f == 2) {
      if (!w.varint(fr.imageFlag)) return false;
    } else if (wt == 2 && (f == 4 || f == 5)) {
      if (!w.bytes(s, sn) || !parsePose(s, sn, f == 4 ? fr.pose : fr.pose2)) return false;
      pose = pose || f == 4;
    } else if (!w.skip(wt)) {
      return false;
    }
  }
  return w.ok() && pose;
}

bool parseRecord(const uint8_t* d, size_t n, Frame& fr, bool withImage) {
  Wire w(d, n);
  uint32_t f;
  int wt;
  bool meta = false;
  while (w.next(f, wt)) {
    const uint8_t* s;
    size_t sn;
    if (wt == 2 && f >= 1 && f <= 3) {
      if (!w.bytes(s, sn)) return false;
      bool ok = f == 1 ? parseMeta(s, sn, fr) : f == 2 ? parseCloud(s, sn, fr) : parseImage(s, sn, fr, withImage);
      if (!ok) return false;
      meta = meta || f == 1;
    } else if (wt == 5 && f == 6) {
      if (!w.fixed32(fr.counter)) return false;
    } else if (!w.skip(wt)) {
      return false;
    }
  }
  return w.ok() && meta;
}

bool parseHeader(const uint8_t* d, size_t n, Header& h) {
  Wire w(d, n);
  uint32_t f;
  int wt;
  while (w.next(f, wt)) {
    const uint8_t* s;
    size_t sn;
    if (wt == 2 && (f == 1 || f == 4)) {
      if (!w.bytes(s, sn)) return false;
      (f == 1 ? h.version : h.name) = str(s, sn);
    } else if (wt == 0 && (f == 2 || f == 3 || f == 5)) {
      if (!w.varint(f == 2 ? h.field2 : f == 3 ? h.field3 : h.field5)) return false;
    } else if (wt == 5 && f == 6) {
      if (!w.fixed32(h.items)) return false;
    } else if (wt == 2 && f == 7) {
      if (!w.bytes(s, sn)) return false;
      bool ok = forEachRepeated(s, sn, 1, [&](const uint8_t* e, size_t en) {
        Wire kv(e, en);
        uint32_t kf;
        int kw;
        std::string key, val;
        while (kv.next(kf, kw)) {
          const uint8_t* x;
          size_t xn;
          if (kw == 2 && (kf == 1 || kf == 2)) {
            if (!kv.bytes(x, xn)) return false;
            (kf == 1 ? key : val) = str(x, xn);
          } else if (!kv.skip(kw)) {
            return false;
          }
        }
        h.properties.emplace_back(key, val);
        return kv.ok();
      });
      if (!ok) return false;
    } else if (!w.skip(wt)) {
      return false;
    }
  }
  return w.ok();
}

void setErr(std::string* e, const std::string& m) {
  if (e) *e = m;
}

double rotAngleDeg(const Eigen::Matrix3d& R) {
  return std::acos(std::clamp((R.trace() - 1.0) / 2.0, -1.0, 1.0)) * 180.0 / M_PI;
}

}  // namespace

bool RScan::open(const std::string& path, std::string* error) {
  path_ = path;
  header_ = Header{};
  records_.clear();
  file_.close();
  file_.clear();
  file_.open(path, std::ios::binary);
  if (!file_) {
    setErr(error, "cannot open " + path);
    return false;
  }
  file_.seekg(0, std::ios::end);
  const uint64_t size = static_cast<uint64_t>(file_.tellg());
  file_.seekg(0);
  uint8_t pre[12];
  if (!file_.read(reinterpret_cast<char*>(pre), 12)) {
    setErr(error, "file too short");
    return false;
  }
  uint64_t prefix;
  uint32_t hl;
  std::memcpy(&prefix, pre, 8);
  std::memcpy(&hl, pre + 8, 4);
  if (prefix != 8 || hl == 0 || hl > kMaxHeader || 12ull + hl > size) {
    setErr(error, "not an rscan file (bad prefix or header length)");
    return false;
  }
  std::vector<uint8_t> hb(hl);
  if (!file_.read(reinterpret_cast<char*>(hb.data()), hl) || !parseHeader(hb.data(), hb.size(), header_) ||
      header_.version.rfind("rscan_", 0) != 0) {
    setErr(error, "malformed header");
    return false;
  }
  uint64_t off = 12ull + hl;
  while (off + 4 <= size) {
    uint32_t l;
    file_.seekg(static_cast<std::streamoff>(off));
    if (!file_.read(reinterpret_cast<char*>(&l), 4)) break;
    if (l == 0) break;  // zero padding
    if (l > kMaxRecord || off + 4 + l > size) {
      setErr(error, "record " + std::to_string(records_.size()) + " is truncated or has an invalid length");
      return false;
    }
    records_.push_back({off, l});
    off += 4ull + l;
  }
  file_.clear();
  if (records_.size() != header_.items) {
    setErr(error, "header says " + std::to_string(header_.items) + " items but the file holds " +
                      std::to_string(records_.size()) + " records");
    return false;
  }
  return true;
}

bool RScan::readFrame(size_t i, Frame& out, bool withImage, std::string* error) {
  if (i >= records_.size()) {
    setErr(error, "frame index out of range");
    return false;
  }
  out = Frame{};
  std::vector<uint8_t> buf(records_[i].length);
  file_.clear();
  file_.seekg(static_cast<std::streamoff>(records_[i].offset + 4));
  if (!file_.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()))) {
    setErr(error, "read error in record " + std::to_string(i));
    return false;
  }
  if (!parseRecord(buf.data(), buf.size(), out, withImage)) {
    setErr(error, "malformed record " + std::to_string(i));
    return false;
  }
  if (out.normals.size() != out.points.size() || out.colors.size() != out.points.size()) {
    setErr(error, "record " + std::to_string(i) + ": point/normal/colour counts differ");
    return false;
  }
  return true;
}

std::vector<Eigen::Vector3f> pointsInCameraFrame(const Frame& f) {
  const Eigen::Matrix3f R = f.pose.topLeftCorner<3, 3>().cast<float>();
  const Eigen::Vector3f t = f.pose.topRightCorner<3, 1>().cast<float>();
  std::vector<Eigen::Vector3f> out;
  out.reserve(f.points.size());
  for (const auto& p : f.points) out.push_back(R.transpose() * (p - t));
  return out;
}

bool summarize(RScan& scan, Summary& s, std::string* error) {
  s = Summary{};
  s.frames = scan.size();
  Frame prev, cur;
  Eigen::Matrix3d R0;
  double sumPts = 0;
  s.minPoints = SIZE_MAX;
  for (size_t i = 0; i < scan.size(); ++i) {
    if (!scan.readFrame(i, cur, false, error)) return false;
    s.imageFrames += cur.hasImage;
    s.minPoints = std::min(s.minPoints, cur.points.size());
    s.maxPoints = std::max(s.maxPoints, cur.points.size());
    sumPts += static_cast<double>(cur.points.size());
    const Eigen::Matrix3d R = cur.pose.topLeftCorner<3, 3>();
    if (i == 0) R0 = R;
    if (i > 0) {
      const double step = (cur.pose.topRightCorner<3, 1>() - prev.pose.topRightCorner<3, 1>()).norm();
      s.trajectoryLength += step;
      s.maxStep = std::max(s.maxStep, step);
      s.maxRotStepDeg = std::max(s.maxRotStepDeg, rotAngleDeg(prev.pose.topLeftCorner<3, 3>().transpose() * R));
      if (cur.counter != prev.counter + 1) {
        ++s.counterGaps;
        s.gapAfter.push_back(i - 1);
      }
    }
    s.totalRotDeg = rotAngleDeg(R0.transpose() * R);
    std::swap(prev, cur);
  }
  if (s.frames == 0) s.minPoints = 0;
  s.meanPoints = s.frames ? sumPts / static_cast<double>(s.frames) : 0;
  return true;
}

bool writeMergedPly(RScan& scan, const std::string& path, size_t step, std::string* error) {
  if (step == 0) step = 1;
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    setErr(error, "cannot write " + path);
    return false;
  }
  // The vertex count is unknown until all frames are read; write a fixed-width placeholder and patch it afterwards.
  const std::string head1 = "ply\nformat binary_little_endian 1.0\ncomment rscan merged world-frame cloud, mm\nelement vertex ";
  const std::string head2 =
      "\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\n"
      "property float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
  char num[16];
  std::snprintf(num, sizeof num, "%012d", 0);
  out << head1 << num << head2;
  uint64_t count = 0;
  Frame fr;
  std::vector<char> buf;
  for (size_t i = 0; i < scan.size(); i += step) {
    if (!scan.readFrame(i, fr, false, error)) return false;
    buf.resize(fr.points.size() * 27);
    char* p = buf.data();
    for (size_t k = 0; k < fr.points.size(); ++k) {
      std::memcpy(p, fr.points[k].data(), 12);
      std::memcpy(p + 12, fr.normals[k].data(), 12);
      std::memcpy(p + 24, fr.colors[k].data(), 3);
      p += 27;
    }
    out.write(buf.data(), static_cast<std::streamsize>(buf.size()));
    count += fr.points.size();
  }
  if (count > 999999999999ull) {
    setErr(error, "too many points");
    return false;
  }
  std::snprintf(num, sizeof num, "%012llu", static_cast<unsigned long long>(count));
  out.seekp(static_cast<std::streamoff>(head1.size()));
  out.write(num, 12);
  out.flush();
  if (!out) {
    setErr(error, "write error on " + path);
    return false;
  }
  return true;
}

size_t writeImages(RScan& scan, const std::string& dir, std::string* error) {
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  size_t n = 0;
  Frame fr;
  for (size_t i = 0; i < scan.size(); ++i) {
    if (!scan.readFrame(i, fr, true, error)) return n;
    if (!fr.hasImage) continue;
    char name[32];
    std::snprintf(name, sizeof name, "B_%04zu.png", i);
    if (!cv::imwrite((std::filesystem::path(dir) / name).string(), fr.image)) {
      setErr(error, std::string("cannot write ") + name);
      return n;
    }
    ++n;
  }
  return n;
}

bool writePosesCsv(RScan& scan, const std::string& path, std::string* error) {
  std::ofstream out(path);
  if (!out) {
    setErr(error, "cannot write " + path);
    return false;
  }
  out << "index,name,counter,image,r00,r01,r02,r10,r11,r12,r20,r21,r22,tx,ty,tz\n";
  Frame fr;
  char line[512];
  for (size_t i = 0; i < scan.size(); ++i) {
    if (!scan.readFrame(i, fr, false, error)) return false;
    const auto& m = fr.pose;
    std::snprintf(line, sizeof line, "%zu,%s,%u,%d,%.7g,%.7g,%.7g,%.7g,%.7g,%.7g,%.7g,%.7g,%.7g,%.7g,%.7g,%.7g\n", i,
                  fr.name.c_str(), fr.counter, fr.hasImage ? 1 : 0, m(0, 0), m(0, 1), m(0, 2), m(1, 0), m(1, 1),
                  m(1, 2), m(2, 0), m(2, 1), m(2, 2), m(0, 3), m(1, 3), m(2, 3));
    out << line;
  }
  return static_cast<bool>(out);
}

}  // namespace fox::rscan
