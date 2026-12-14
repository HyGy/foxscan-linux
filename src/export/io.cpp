#include "export/io.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

static_assert(std::endian::native == std::endian::little, "binary writers use the host (little endian) byte order");

namespace fox::exp {

namespace {

namespace fs = std::filesystem;

Status ioError(const std::string& path) { return Status::error("export.error.io", {path}); }

// Calls progress every ~64k items. Returns false when the operation was cancelled.
struct Ticker {
  const Progress& cb;
  const char* stage;
  size_t total;
  bool operator()(size_t i) const {
    if (!cb || (i & 0xFFFF) != 0) return true;
    return cb(total ? static_cast<double>(i) / static_cast<double>(total) : 1.0, stage);
  }
};

Status finish(std::ofstream& f, const std::string& path, bool cancelled) {
  f.close();
  if (cancelled) {
    std::error_code ec;
    fs::remove(path, ec);
    return Status::cancel();
  }
  return f.fail() ? ioError(path) : Status::success();
}

template <class T>
void put(std::ofstream& f, const T& v) {
  f.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

Status writePlyImpl(const std::string& path, const std::vector<Eigen::Vector3f>& v,
                    const std::vector<Eigen::Vector3f>& n, const std::vector<std::array<int, 3>>* tri,
                    const Progress& progress) {
  std::ofstream f(path, std::ios::binary);
  if (!f) return ioError(path);
  const bool withN = n.size() == v.size() && !v.empty();
  f << "ply\nformat binary_little_endian 1.0\nelement vertex " << v.size()
    << "\nproperty float x\nproperty float y\nproperty float z\n";
  if (withN) f << "property float nx\nproperty float ny\nproperty float nz\n";
  if (tri) f << "element face " << tri->size() << "\nproperty list uchar int vertex_indices\n";
  f << "end_header\n";
  const size_t total = v.size() + (tri ? tri->size() : 0);
  Ticker tick{progress, "export.stage.write", total};
  for (size_t i = 0; i < v.size(); ++i) {
    if (!tick(i)) return finish(f, path, true);
    f.write(reinterpret_cast<const char*>(v[i].data()), 12);
    if (withN) f.write(reinterpret_cast<const char*>(n[i].data()), 12);
  }
  if (tri)
    for (size_t i = 0; i < tri->size(); ++i) {
      if (!tick(v.size() + i)) return finish(f, path, true);
      put<uint8_t>(f, 3);
      f.write(reinterpret_cast<const char*>((*tri)[i].data()), 12);
    }
  return finish(f, path, false);
}

bool validTriangles(const TriMesh& m) {
  const int n = static_cast<int>(m.vertices.size());
  for (const auto& t : m.triangles)
    for (int k = 0; k < 3; ++k)
      if (t[k] < 0 || t[k] >= n) return false;
  return true;
}

}  // namespace

bool formatFromExtension(const std::string& ext, Format& out) {
  std::string e = ext;
  if (!e.empty() && e[0] == '.') e.erase(0, 1);
  for (char& c : e) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (e == "ply") out = Format::Ply;
  else if (e == "stl") out = Format::Stl;
  else if (e == "obj") out = Format::Obj;
  else if (e == "asc") out = Format::Asc;
  else return false;
  return true;
}

Status writePly(const std::string& path, const PointSet& pts, const Progress& progress) {
  return writePlyImpl(path, pts.points, pts.normals, nullptr, progress);
}

Status writePly(const std::string& path, const TriMesh& m, const Progress& progress) {
  if (!validTriangles(m)) return Status::error("export.error.badMesh");
  return writePlyImpl(path, m.vertices, m.normals, &m.triangles, progress);
}

Status writeStl(const std::string& path, const TriMesh& m, const Progress& progress) {
  if (!validTriangles(m)) return Status::error("export.error.badMesh");
  std::ofstream f(path, std::ios::binary);
  if (!f) return ioError(path);
  char header[80] = {};
  std::snprintf(header, sizeof header, "binary STL, millimetres, foxscan-linux");
  f.write(header, 80);
  put<uint32_t>(f, static_cast<uint32_t>(m.triangles.size()));
  Ticker tick{progress, "export.stage.write", m.triangles.size()};
  for (size_t i = 0; i < m.triangles.size(); ++i) {
    if (!tick(i)) return finish(f, path, true);
    const auto& t = m.triangles[i];
    Eigen::Vector3f n = (m.vertices[t[1]] - m.vertices[t[0]]).cross(m.vertices[t[2]] - m.vertices[t[0]]);
    const float l = n.norm();
    if (l > 0) n /= l;
    f.write(reinterpret_cast<const char*>(n.data()), 12);
    for (int k = 0; k < 3; ++k) f.write(reinterpret_cast<const char*>(m.vertices[t[k]].data()), 12);
    put<uint16_t>(f, 0);
  }
  return finish(f, path, false);
}

Status writeObj(const std::string& path, const TriMesh& m, const Progress& progress) {
  if (!validTriangles(m)) return Status::error("export.error.badMesh");
  std::ofstream f(path);
  if (!f) return ioError(path);
  const bool withN = m.normals.size() == m.vertices.size() && !m.vertices.empty();
  f << "# foxscan-linux, millimetres\n";
  char buf[160];
  Ticker tick{progress, "export.stage.write", m.vertices.size() + m.triangles.size()};
  for (size_t i = 0; i < m.vertices.size(); ++i) {
    if (!tick(i)) return finish(f, path, true);
    std::snprintf(buf, sizeof buf, "v %.6g %.6g %.6g\n", m.vertices[i].x(), m.vertices[i].y(), m.vertices[i].z());
    f << buf;
  }
  if (withN)
    for (const auto& n : m.normals) {
      std::snprintf(buf, sizeof buf, "vn %.6g %.6g %.6g\n", n.x(), n.y(), n.z());
      f << buf;
    }
  for (size_t i = 0; i < m.triangles.size(); ++i) {
    if (!tick(m.vertices.size() + i)) return finish(f, path, true);
    const auto& t = m.triangles[i];
    if (withN)
      std::snprintf(buf, sizeof buf, "f %d//%d %d//%d %d//%d\n", t[0] + 1, t[0] + 1, t[1] + 1, t[1] + 1, t[2] + 1,
                    t[2] + 1);
    else
      std::snprintf(buf, sizeof buf, "f %d %d %d\n", t[0] + 1, t[1] + 1, t[2] + 1);
    f << buf;
  }
  return finish(f, path, false);
}

Status writeAsc(const std::string& path, const PointSet& p, const Progress& progress) {
  std::ofstream f(path);
  if (!f) return ioError(path);
  const bool withN = p.normals.size() == p.points.size() && !p.points.empty();
  char buf[160];
  Ticker tick{progress, "export.stage.write", p.points.size()};
  for (size_t i = 0; i < p.points.size(); ++i) {
    if (!tick(i)) return finish(f, path, true);
    const auto& v = p.points[i];
    if (withN)
      std::snprintf(buf, sizeof buf, "%.6g %.6g %.6g %.6g %.6g %.6g\n", v.x(), v.y(), v.z(), p.normals[i].x(),
                    p.normals[i].y(), p.normals[i].z());
    else
      std::snprintf(buf, sizeof buf, "%.6g %.6g %.6g\n", v.x(), v.y(), v.z());
    f << buf;
  }
  return finish(f, path, false);
}

Status writeMesh(const std::string& path, const TriMesh& mesh, const Progress& progress) {
  Format fmt;
  if (!formatFromExtension(fs::path(path).extension().string(), fmt)) return Status::error("export.error.format", {path});
  switch (fmt) {
    case Format::Ply: return writePly(path, mesh, progress);
    case Format::Stl: return writeStl(path, mesh, progress);
    case Format::Obj: return writeObj(path, mesh, progress);
    case Format::Asc: break;
  }
  return Status::error("export.error.format", {path});
}

Status writeCloud(const std::string& path, const PointSet& pts, const Progress& progress) {
  Format fmt;
  if (!formatFromExtension(fs::path(path).extension().string(), fmt)) return Status::error("export.error.format", {path});
  if (fmt == Format::Ply) return writePly(path, pts, progress);
  if (fmt == Format::Asc) return writeAsc(path, pts, progress);
  return Status::error("export.error.format", {path});
}

// ---------------------------------------------------------------------------------------------------- readers

namespace {

struct PlyProp {
  std::string name, type;       // scalar property
  std::string countType, item;  // list property (item non-empty)
};
struct PlyElement {
  std::string name;
  size_t count = 0;
  std::vector<PlyProp> props;
};

int typeSize(const std::string& t) {
  if (t == "char" || t == "uchar" || t == "int8" || t == "uint8") return 1;
  if (t == "short" || t == "ushort" || t == "int16" || t == "uint16") return 2;
  if (t == "int" || t == "uint" || t == "float" || t == "int32" || t == "uint32" || t == "float32") return 4;
  if (t == "double" || t == "float64") return 8;
  return 0;
}

double decode(const unsigned char* p, const std::string& t) {
  if (t == "char" || t == "int8") return static_cast<int8_t>(*p);
  if (t == "uchar" || t == "uint8") return *p;
  auto rd = [&](auto v) { std::memcpy(&v, p, sizeof v); return static_cast<double>(v); };
  if (t == "short" || t == "int16") return rd(int16_t{});
  if (t == "ushort" || t == "uint16") return rd(uint16_t{});
  if (t == "int" || t == "int32") return rd(int32_t{});
  if (t == "uint" || t == "uint32") return rd(uint32_t{});
  if (t == "float" || t == "float32") return rd(float{});
  return rd(double{});
}

}  // namespace

Status readPly(const std::string& path, PointSet* pts, TriMesh* mesh) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return ioError(path);
  std::string line;
  std::getline(f, line);
  if (line.rfind("ply", 0) != 0) return Status::error("export.error.parse", {path});
  bool binary = false;
  std::vector<PlyElement> els;
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::istringstream ss(line);
    std::string w;
    ss >> w;
    if (w == "format") {
      std::string fm;
      ss >> fm;
      if (fm == "binary_little_endian") binary = true;
      else if (fm != "ascii") return Status::error("export.error.parse", {path});
    } else if (w == "element") {
      PlyElement e;
      ss >> e.name >> e.count;
      els.push_back(e);
    } else if (w == "property" && !els.empty()) {
      PlyProp p;
      std::string a;
      ss >> a;
      if (a == "list") ss >> p.countType >> p.item >> p.name;
      else { p.type = a; ss >> p.name; }
      els.back().props.push_back(p);
    } else if (w == "end_header") {
      break;
    }
  }
  if (els.empty() || els[0].name != "vertex") return Status::error("export.error.parse", {path});

  std::vector<Eigen::Vector3f> v, n;
  std::vector<std::array<int, 3>> tri;
  std::vector<unsigned char> buf;
  for (const PlyElement& e : els) {
    const bool isVertex = e.name == "vertex", isFace = e.name == "face";
    for (size_t i = 0; i < e.count; ++i) {
      Eigen::Vector3f pos = Eigen::Vector3f::Zero(), nor = Eigen::Vector3f::Zero();
      bool hasN = false;
      std::vector<int> idx;
      std::istringstream ls;
      if (!binary) {
        if (!std::getline(f, line)) return Status::error("export.error.parse", {path});
        ls.str(line);
      }
      for (const PlyProp& p : e.props) {
        auto readScalar = [&](const std::string& type, double& out) {
          if (binary) {
            const int sz = typeSize(type);
            if (sz == 0) return false;
            buf.resize(8);
            if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) return false;
            out = decode(buf.data(), type);
            return true;
          }
          return static_cast<bool>(ls >> out);
        };
        double x = 0;
        if (!p.item.empty()) {
          double cnt = 0;
          if (!readScalar(p.countType, cnt)) return Status::error("export.error.parse", {path});
          for (int k = 0; k < static_cast<int>(cnt); ++k) {
            if (!readScalar(p.item, x)) return Status::error("export.error.parse", {path});
            if (isFace && p.name.find("vertex_ind") == 0) idx.push_back(static_cast<int>(x));
          }
        } else {
          if (!readScalar(p.type, x)) return Status::error("export.error.parse", {path});
          if (isVertex) {
            if (p.name == "x") pos.x() = static_cast<float>(x);
            else if (p.name == "y") pos.y() = static_cast<float>(x);
            else if (p.name == "z") pos.z() = static_cast<float>(x);
            else if (p.name == "nx") { nor.x() = static_cast<float>(x); hasN = true; }
            else if (p.name == "ny") nor.y() = static_cast<float>(x);
            else if (p.name == "nz") nor.z() = static_cast<float>(x);
          }
        }
      }
      if (isVertex) {
        v.push_back(pos);
        if (hasN) n.push_back(nor);
      } else if (isFace && idx.size() >= 3) {
        for (size_t k = 1; k + 1 < idx.size(); ++k) tri.push_back({idx[0], idx[k], idx[k + 1]});
      }
    }
  }
  if (!n.empty() && n.size() != v.size()) n.clear();
  for (const auto& t : tri)
    for (int k = 0; k < 3; ++k)
      if (t[k] < 0 || t[k] >= static_cast<int>(v.size())) return Status::error("export.error.parse", {path});
  if (pts) { pts->points = v; pts->normals = n; }
  if (mesh) { mesh->vertices = v; mesh->normals = n; mesh->triangles = tri; }
  return Status::success();
}

Status readStl(const std::string& path, TriMesh& m) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return ioError(path);
  char header[80];
  uint32_t cnt = 0;
  if (!f.read(header, 80) || !f.read(reinterpret_cast<char*>(&cnt), 4)) return Status::error("export.error.parse", {path});
  m = {};
  std::map<std::array<float, 3>, int> index;
  for (uint32_t i = 0; i < cnt; ++i) {
    float rec[12];
    uint16_t attr;
    if (!f.read(reinterpret_cast<char*>(rec), 48) || !f.read(reinterpret_cast<char*>(&attr), 2))
      return Status::error("export.error.parse", {path});
    std::array<int, 3> t;
    for (int k = 0; k < 3; ++k) {
      const std::array<float, 3> key{rec[3 + 3 * k], rec[4 + 3 * k], rec[5 + 3 * k]};
      const auto [it, fresh] = index.emplace(key, static_cast<int>(m.vertices.size()));
      if (fresh) m.vertices.emplace_back(key[0], key[1], key[2]);
      t[k] = it->second;
    }
    m.triangles.push_back(t);
  }
  return Status::success();
}

Status readObj(const std::string& path, TriMesh& m) {
  std::ifstream f(path);
  if (!f) return ioError(path);
  m = {};
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream ss(line);
    std::string w;
    ss >> w;
    if (w == "v") {
      float x, y, z;
      if (ss >> x >> y >> z) m.vertices.emplace_back(x, y, z);
    } else if (w == "vn") {
      float x, y, z;
      if (ss >> x >> y >> z) m.normals.emplace_back(x, y, z);
    } else if (w == "f") {
      std::vector<int> idx;
      std::string tok;
      while (ss >> tok) idx.push_back(std::atoi(tok.c_str()) - 1);
      for (size_t k = 1; k + 1 < idx.size(); ++k) m.triangles.push_back({idx[0], idx[k], idx[k + 1]});
    }
  }
  if (m.normals.size() != m.vertices.size()) m.normals.clear();
  if (!validTriangles(m)) return Status::error("export.error.parse", {path});
  return Status::success();
}

Status readAsc(const std::string& path, PointSet& p) {
  std::ifstream f(path);
  if (!f) return ioError(path);
  p = {};
  std::string line;
  bool anyN = false;
  while (std::getline(f, line)) {
    std::istringstream ss(line);
    float a[6];
    int got = 0;
    while (got < 6 && ss >> a[got]) ++got;
    if (got < 3) continue;
    p.points.emplace_back(a[0], a[1], a[2]);
    if (got >= 6) { p.normals.emplace_back(a[3], a[4], a[5]); anyN = true; }
  }
  if (!anyN || p.normals.size() != p.points.size()) p.normals.clear();
  return Status::success();
}

}  // namespace fox::exp
