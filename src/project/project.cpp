#include "project/project.h"

#include <fcntl.h>
#include <stdio.h>  // renameat2
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>

#include <nlohmann/json.hpp>

#include "export/io.h"

static_assert(std::endian::native == std::endian::little, "binary project files use the host (little endian) order");

namespace fox::project {
namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using fox::app::ScanData;
using fox::app::ScanFrame;

constexpr const char* kFormatName = "foxscan-project";
constexpr char kMagic[4] = {'F', 'X', 'S', 'C'};
constexpr uint32_t kScanFileVersion = 1;
constexpr uintmax_t kMaxManifestBytes = 512ull << 20;

Status ioError(const std::string& path) { return Status::error("project.error.io", {path}); }
Status manifestError(const std::string& why) { return Status::error("project.error.manifest", {why}); }
Status corruptError(const std::string& file) { return Status::error("project.error.corrupt", {file}); }

// ---------------------------------------------------------------- CRC32

const std::array<uint32_t, 256>& crcTable() {
  static const std::array<uint32_t, 256> t = [] {
    std::array<uint32_t, 256> a{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      a[i] = c;
    }
    return a;
  }();
  return t;
}

struct Crc {
  uint32_t v = 0xFFFFFFFFu;
  void add(const void* data, size_t n) {
    const auto& t = crcTable();
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) v = t[(v ^ p[i]) & 0xFF] ^ (v >> 8);
  }
  template <class T>
  void addValue(const T& x) {
    add(&x, sizeof x);
  }
  uint32_t value() const { return v ^ 0xFFFFFFFFu; }
};

std::string hex8(uint32_t v) {
  char b[16];
  std::snprintf(b, sizeof b, "%08x", v);
  return b;
}

bool fileCrc(const std::string& path, uint64_t* bytes, uint32_t* crc) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  Crc c;
  uint64_t n = 0;
  std::vector<char> buf(1 << 20);
  while (f) {
    f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const auto got = static_cast<size_t>(f.gcount());
    c.add(buf.data(), got);
    n += got;
  }
  if (f.bad()) return false;
  *bytes = n;
  *crc = c.value();
  return true;
}

// ---------------------------------------------------------------- JSON helpers

json matToJson(const Eigen::Matrix4d& m) {
  json a = json::array();
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) a.push_back(m(r, c));
  return a;
}

bool matFromJson(const json& a, Eigen::Matrix4d& m) {
  if (!a.is_array() || a.size() != 16) return false;
  for (int i = 0; i < 16; ++i) {
    if (!a[i].is_number()) return false;
    const double v = a[i].get<double>();
    if (!std::isfinite(v)) return false;
    m(i / 4, i % 4) = v;
  }
  return true;
}

bool finite(const Eigen::Matrix4d& m) { return m.allFinite(); }

// Typed member access with a clear error (throws std::runtime_error, caught by load()).
[[noreturn]] void bad(const std::string& what) { throw std::runtime_error(what); }
const json& need(const json& o, const char* key) {
  if (!o.is_object() || !o.contains(key)) bad(std::string("missing \"") + key + "\"");
  return o[key];
}
int64_t needInt(const json& o, const char* key) {
  const json& v = need(o, key);
  if (!v.is_number_integer()) bad(std::string("\"") + key + "\" is not an integer");
  return v.get<int64_t>();
}
std::string needStr(const json& o, const char* key) {
  const json& v = need(o, key);
  if (!v.is_string()) bad(std::string("\"") + key + "\" is not a string");
  return v.get<std::string>();
}
bool needBool(const json& o, const char* key) {
  const json& v = need(o, key);
  if (!v.is_boolean()) bad(std::string("\"") + key + "\" is not a boolean");
  return v.get<bool>();
}

// ---------------------------------------------------------------- migration

struct Step {
  int from;
  void (*apply)(json&);
};

// v0 -> v1 (synthetic first schema, kept as the template for later steps): the transform was called "matrix" and the
// manifest had no "nextScanId".
void migrate0to1(json& j) {
  int64_t maxId = 0;
  if (j.contains("scans") && j["scans"].is_array()) {
    for (json& s : j["scans"]) {
      if (!s.is_object()) continue;
      if (s.contains("matrix") && !s.contains("transform")) {
        s["transform"] = s["matrix"];
        s.erase("matrix");
      }
      if (s.contains("id") && s["id"].is_number_integer()) maxId = std::max<int64_t>(maxId, s["id"].get<int64_t>());
    }
  }
  if (!j.contains("nextScanId")) j["nextScanId"] = maxId + 1;
  j["version"] = 1;
}

const Step kSteps[] = {{0, migrate0to1}};

// ---------------------------------------------------------------- scan data files

struct Writer {
  FILE* f = nullptr;
  Crc crc;
  uint64_t bytes = 0;
  bool ok = true;
  ~Writer() {
    if (f) std::fclose(f);
  }
  void put(const void* d, size_t n) {
    if (!ok || n == 0) return;
    if (std::fwrite(d, 1, n, f) != n) ok = false;
    crc.add(d, n);
    bytes += n;
  }
  bool finish() {
    if (!f) return false;
    if (ok && std::fflush(f) != 0) ok = false;
    if (ok && ::fsync(::fileno(f)) != 0) ok = false;
    const bool closed = std::fclose(f) == 0;
    f = nullptr;
    return ok && closed;
  }
};

bool consistent(const ScanFrame& f) {
  return (f.normals.empty() || f.normals.size() == f.points.size()) &&
         (f.colors.empty() || f.colors.size() == f.points.size());
}

std::string scanFileName(int id) { return "scans/scan_" + std::to_string(id) + ".bin"; }

// Removes a leftover/own temporary folder; errors are ignored (best effort).
void removeQuiet(const fs::path& p) {
  std::error_code ec;
  fs::remove_all(p, ec);
}

struct TempGuard {
  fs::path path;
  bool armed = true;
  ~TempGuard() {
    if (armed) removeQuiet(path);
  }
};

Status swapIn(const fs::path& tmp, const fs::path& dir) {
  std::error_code ec;
  if (!fs::exists(dir, ec)) {
    fs::rename(tmp, dir, ec);
    return ec ? ioError(dir.string()) : Status::success();
  }
  if (fs::is_empty(dir, ec) && !ec) {
    fs::rename(tmp, dir, ec);  // replaces an empty directory
    return ec ? ioError(dir.string()) : Status::success();
  }
  // Atomic exchange of the two folders (Linux 3.15+, same filesystem); the old project ends up at `tmp`.
  if (::renameat2(AT_FDCWD, tmp.c_str(), AT_FDCWD, dir.c_str(), RENAME_EXCHANGE) == 0) {
    removeQuiet(tmp);
    return Status::success();
  }
  // Fallback: move the old project aside, put the new one in place, restore the old one if that fails.
  const fs::path old = fs::path(dir.string() + ".old-" + std::to_string(::getpid()));
  removeQuiet(old);
  fs::rename(dir, old, ec);
  if (ec) return ioError(dir.string());
  fs::rename(tmp, dir, ec);
  if (ec) {
    std::error_code ec2;
    fs::rename(old, dir, ec2);
    return ioError(dir.string());
  }
  removeQuiet(old);
  return Status::success();
}

}  // namespace

// ---------------------------------------------------------------- public API

std::string signature(const std::vector<ScanData>& scans) {
  Crc c;
  c.addValue(static_cast<uint64_t>(scans.size()));
  for (const ScanData& s : scans) {
    c.addValue(static_cast<int32_t>(s.id));
    c.add(s.name.data(), s.name.size());
    c.addValue(static_cast<uint8_t>(s.visible));
    c.add(s.transform.data(), sizeof(double) * 16);
    c.addValue(static_cast<uint64_t>(s.frames.size()));
    for (const ScanFrame& f : s.frames) {
      c.addValue(static_cast<int32_t>(f.pairId));
      c.add(f.pose.data(), sizeof(double) * 16);
      c.addValue(static_cast<uint64_t>(f.points.size()));
    }
  }
  return hex8(c.value());
}

bool isProject(const std::string& dir) {
  std::error_code ec;
  return fs::is_regular_file(fs::path(dir) / kManifestName, ec);
}

Status migrateManifest(const std::string& jsonIn, std::string& jsonOut, int* fromVersion) {
  try {
    json j = json::parse(jsonIn);
    if (!j.is_object() || !j.contains("version") || !j["version"].is_number_integer())
      return manifestError("no version");
    const int v = j["version"].get<int>();
    if (fromVersion) *fromVersion = v;
    if (v > kFormatVersion) return Status::error("project.error.newer", {std::to_string(v), std::to_string(kFormatVersion)});
    if (v < 0) return manifestError("bad version");
    int cur = v;
    while (cur < kFormatVersion) {
      const Step* step = nullptr;
      for (const Step& s : kSteps)
        if (s.from == cur) step = &s;
      if (!step) return manifestError("no migration from version " + std::to_string(cur));
      step->apply(j);
      ++cur;
    }
    jsonOut = j.dump(1, ' ', false, json::error_handler_t::replace);
    return Status::success();
  } catch (const std::exception& e) {
    return manifestError(e.what());
  }
}

Status save(const std::string& dirIn, const Project& p, const Progress& progress) {
  try {
    if (dirIn.empty()) return ioError(dirIn);
    const fs::path dir = fs::absolute(fs::path(dirIn)).lexically_normal();
    std::error_code ec;
    // Never overwrite a folder that is not a project (or an empty one).
    if (fs::exists(dir, ec)) {
      if (!fs::is_directory(dir, ec)) return Status::error("project.error.notProject", {dir.string()});
      if (!fs::is_empty(dir, ec) && !isProject(dir.string())) return Status::error("project.error.notProject", {dir.string()});
    }
    // Validate before touching the disk.
    std::set<int> ids;
    size_t totalFrames = 0;
    for (const ScanData& s : p.scans) {
      if (!ids.insert(s.id).second) return Status::error("project.error.invalid", {"duplicate scan id " + std::to_string(s.id)});
      if (!finite(s.transform)) return Status::error("project.error.invalid", {"scan transform"});
      for (const ScanFrame& f : s.frames) {
        if (!consistent(f) || !finite(f.pose)) return Status::error("project.error.invalid", {"frame data"});
      }
      totalFrames += s.frames.size();
    }
    auto report = [&](double frac, const char* stage) { return !progress || progress(frac, stage); };
    if (!report(0.0, "project.stage.prepare")) return Status::cancel();

    fs::create_directories(dir.parent_path(), ec);
    const fs::path tmp = fs::path(dir.string() + ".tmp-" + std::to_string(::getpid()));
    removeQuiet(tmp);
    TempGuard guard{tmp};
    fs::create_directories(tmp / "scans", ec);
    if (ec) return ioError(tmp.string());

    json man;
    man["format"] = kFormatName;
    man["version"] = kFormatVersion;
    man["name"] = p.name;
    man["settings"] = {{"scanMode", p.settings.scanMode}, {"calibrationFile", p.settings.calibrationFile}};
    int maxId = 0;
    for (const ScanData& s : p.scans) maxId = std::max(maxId, s.id);
    man["nextScanId"] = std::max(p.nextScanId, maxId + 1);
    json scans = json::array();
    size_t doneFrames = 0;
    for (const ScanData& s : p.scans) {
      const std::string rel = scanFileName(s.id);
      const std::string path = (tmp / rel).string();
      Writer w;
      w.f = std::fopen(path.c_str(), "wb");
      if (!w.f) return ioError(path);
      w.put(kMagic, 4);
      const uint32_t ver = kScanFileVersion;
      w.put(&ver, 4);
      json frames = json::array();
      for (const ScanFrame& f : s.frames) {
        if (!report(0.05 + 0.85 * static_cast<double>(doneFrames) / static_cast<double>(std::max<size_t>(1, totalFrames)),
                    "project.stage.frames"))
          return Status::cancel();
        json fj;
        fj["pairId"] = f.pairId;
        fj["keyframe"] = f.keyframe;
        fj["pose"] = matToJson(f.pose);
        fj["points"] = f.points.size();
        fj["normals"] = f.normals.size();
        fj["colors"] = f.colors.size();
        fj["offset"] = w.bytes;
        w.put(f.points.data(), f.points.size() * sizeof(Eigen::Vector3f));
        w.put(f.normals.data(), f.normals.size() * sizeof(Eigen::Vector3f));
        w.put(f.colors.data(), f.colors.size() * sizeof(cv::Vec3b));
        frames.push_back(std::move(fj));
        ++doneFrames;
      }
      const uint64_t bytes = w.bytes;
      const uint32_t crc = w.crc.value();
      if (!w.finish()) return ioError(path);
      json sj;
      sj["id"] = s.id;
      sj["name"] = s.name;
      sj["visible"] = s.visible;
      sj["transform"] = matToJson(s.transform);
      sj["file"] = {{"path", rel}, {"bytes", bytes}, {"crc32", hex8(crc)}};
      sj["frames"] = std::move(frames);
      scans.push_back(std::move(sj));
    }
    man["scans"] = std::move(scans);

    if (!p.meshes.empty()) {
      fs::create_directories(tmp / "meshes", ec);
      if (ec) return ioError((tmp / "meshes").string());
      json meshes = json::array();
      int maxMeshId = 0;
      std::set<int> meshIds;
      size_t meshDone = 0;
      for (const fox::app::MeshObject& m : p.meshes) {
        if (!m.mesh || !meshIds.insert(m.id).second) return Status::error("project.error.invalid", {"mesh " + std::to_string(m.id)});
        maxMeshId = std::max(maxMeshId, m.id);
        const std::string rel = "meshes/mesh_" + std::to_string(m.id) + ".ply";
        const std::string path = (tmp / rel).string();
        const double base = 0.9 + 0.02 * static_cast<double>(meshDone) / static_cast<double>(p.meshes.size());
        const Status st = fox::exp::writePly(path, *m.mesh, [&](double f, const char*) { return report(base + 0.02 * f / static_cast<double>(p.meshes.size()), "project.stage.meshes"); });
        if (!st) return st.cancelled ? st : (st.key == "export.error.badMesh" ? Status::error("project.error.invalid", {"mesh " + std::to_string(m.id)}) : ioError(path));
        uint64_t bytes = 0;
        uint32_t crc = 0;
        if (!fileCrc(path, &bytes, &crc)) return ioError(path);
        meshes.push_back({{"id", m.id}, {"name", m.name}, {"visible", m.visible}, {"colorIndex", m.colorIndex},
                          {"vertices", m.mesh->vertices.size()}, {"triangles", m.mesh->triangles.size()},
                          {"file", {{"path", rel}, {"bytes", bytes}, {"crc32", hex8(crc)}}}});
        ++meshDone;
      }
      man["meshes"] = std::move(meshes);
      man["nextMeshId"] = std::max(p.nextMeshId, maxMeshId + 1);
    }

    if (p.hasCache) {
      if (!report(0.92, "project.stage.cache")) return Status::cancel();
      fs::create_directories(tmp / "cache", ec);
      const std::string cpath = (tmp / "cache" / "merged.ply").string();
      const Status st = fox::exp::writePly(cpath, p.cache.cloud, [&](double f, const char*) { return report(0.92 + 0.05 * f, "project.stage.cache"); });
      if (!st) return st.cancelled ? st : ioError(cpath);
      uint64_t bytes = 0;
      uint32_t crc = 0;
      if (!fileCrc(cpath, &bytes, &crc)) return ioError(cpath);
      man["mergedCache"] = {{"path", "cache/merged.ply"}, {"bytes", bytes}, {"crc32", hex8(crc)},
                            {"voxelMm", p.cache.voxelMm}, {"signature", p.cache.signature}};
    }

    if (!p.calibrationText.empty()) {
      const std::string cpath = (tmp / kCalibrationName).string();
      Writer w;
      w.f = std::fopen(cpath.c_str(), "wb");
      if (!w.f) return ioError(cpath);
      w.put(p.calibrationText.data(), p.calibrationText.size());
      if (!w.finish()) return ioError(cpath);
      uint64_t bytes = 0;
      uint32_t crc = 0;
      if (!fileCrc(cpath, &bytes, &crc)) return ioError(cpath);
      man["calibration"] = {{"file", kCalibrationName}, {"sn", p.calibrationSn}, {"bytes", bytes}, {"crc32", hex8(crc)}};
    }

    if (!report(0.97, "project.stage.manifest")) return Status::cancel();
    {
      const std::string mpath = (tmp / kManifestName).string();
      Writer w;
      w.f = std::fopen(mpath.c_str(), "wb");
      if (!w.f) return ioError(mpath);
      const std::string text = man.dump(1, ' ', false, json::error_handler_t::replace);
      w.put(text.data(), text.size());
      if (!w.finish()) return ioError(mpath);
    }
    if (!report(0.99, "project.stage.finish")) return Status::cancel();
    const Status sw = swapIn(tmp, dir);
    if (!sw) return sw;
    guard.armed = false;
    report(1.0, "project.stage.finish");
    return Status::success();
  } catch (const std::exception& e) {
    return Status::error("project.error.internal", {e.what()});
  }
}

Status load(const std::string& dirIn, Project& out, const Progress& progress) {
  out = Project{};
  try {
    const fs::path dir = fs::path(dirIn);
    auto report = [&](double frac, const char* stage) { return !progress || progress(frac, stage); };
    if (!report(0.0, "project.stage.manifest")) return Status::cancel();
    const fs::path mpath = dir / kManifestName;
    std::error_code ec;
    if (!fs::is_regular_file(mpath, ec)) return Status::error("project.error.notProject", {dir.string()});
    const uintmax_t msize = fs::file_size(mpath, ec);
    if (ec || msize > kMaxManifestBytes) return ioError(mpath.string());
    std::string text(msize, '\0');
    {
      std::ifstream f(mpath, std::ios::binary);
      if (!f || !f.read(text.data(), static_cast<std::streamsize>(msize))) return ioError(mpath.string());
    }
    std::string migrated;
    if (Status st = migrateManifest(text, migrated); !st) return st;
    const json j = json::parse(migrated);
    if (needStr(j, "format") != kFormatName) return manifestError("not a project manifest");

    Project p;
    p.name = j.contains("name") && j["name"].is_string() ? j["name"].get<std::string>() : std::string();
    if (p.name.empty()) p.name = dir.filename().stem().string();
    if (j.contains("settings") && j["settings"].is_object()) {
      const json& s = j["settings"];
      if (s.contains("scanMode") && s["scanMode"].is_string()) p.settings.scanMode = s["scanMode"].get<std::string>();
      if (s.contains("calibrationFile") && s["calibrationFile"].is_string())
        p.settings.calibrationFile = s["calibrationFile"].get<std::string>();
    }
    if (j.contains("calibration") && j["calibration"].is_object()) {
      const json& cj = j["calibration"];
      // The calibration copy is optional data: a damaged or missing file is reported, never fatal.
      const std::string rel = cj.contains("file") && cj["file"].is_string() ? cj["file"].get<std::string>() : std::string();
      uint64_t bytes = 0;
      uint32_t crc = 0;
      bool good = !rel.empty() && !fs::path(rel).is_absolute() && rel.find("..") == std::string::npos;
      const std::string path = (dir / rel).string();
      good = good && fileCrc(path, &bytes, &crc) && bytes > 0 && bytes < (64u << 20) &&
             cj.contains("bytes") && cj["bytes"].is_number_integer() && bytes == cj["bytes"].get<uint64_t>() &&
             cj.contains("crc32") && cj["crc32"].is_string() && hex8(crc) == cj["crc32"].get<std::string>();
      if (good) {
        std::ifstream f(path, std::ios::binary);
        std::string t(bytes, '\0');
        if (f && f.read(t.data(), static_cast<std::streamsize>(bytes))) {
          p.calibrationText = std::move(t);
          if (cj.contains("sn") && cj["sn"].is_string()) p.calibrationSn = cj["sn"].get<std::string>();
        } else {
          good = false;
        }
      }
      if (!good) p.calibrationWarning = rel.empty() ? std::string(kCalibrationName) : rel;
    }
    const json& scans = need(j, "scans");
    if (!scans.is_array()) return manifestError("\"scans\" is not a list");
    size_t totalFrames = 0;
    for (const json& s : scans) totalFrames += need(s, "frames").is_array() ? need(s, "frames").size() : 0;
    size_t doneFrames = 0;
    std::set<int> ids;
    int maxId = 0;
    for (const json& sj : scans) {
      ScanData s;
      const int64_t id = needInt(sj, "id");
      if (id < 0 || id > 1000000000 || !ids.insert(static_cast<int>(id)).second) return manifestError("bad scan id");
      s.id = static_cast<int>(id);
      maxId = std::max(maxId, s.id);
      s.name = needStr(sj, "name");
      s.visible = needBool(sj, "visible");
      if (!matFromJson(need(sj, "transform"), s.transform)) return manifestError("bad scan transform");
      const json& fileJ = need(sj, "file");
      const std::string rel = needStr(fileJ, "path");
      const fs::path rp = fs::path(rel);
      if (rp.is_absolute() || rel.find("..") != std::string::npos) return manifestError("bad file path");
      const std::string path = (dir / rp).string();
      const uint64_t wantBytes = static_cast<uint64_t>(needInt(fileJ, "bytes"));
      const std::string wantCrc = needStr(fileJ, "crc32");
      uint64_t bytes = 0;
      uint32_t crc = 0;
      if (!fs::is_regular_file(path, ec)) return corruptError(rel);
      if (!report(0.02 + 0.9 * static_cast<double>(doneFrames) / static_cast<double>(std::max<size_t>(1, totalFrames)),
                  "project.stage.verify"))
        return Status::cancel();
      if (!fileCrc(path, &bytes, &crc)) return ioError(path);
      if (bytes != wantBytes || hex8(crc) != wantCrc) return corruptError(rel);
      if (bytes < 8) return corruptError(rel);

      std::ifstream f(path, std::ios::binary);
      if (!f) return ioError(path);
      char magic[4];
      uint32_t ver = 0;
      f.read(magic, 4);
      f.read(reinterpret_cast<char*>(&ver), 4);
      if (!f || std::memcmp(magic, kMagic, 4) != 0) return corruptError(rel);
      if (ver > kScanFileVersion) return Status::error("project.error.newer", {std::to_string(ver), std::to_string(kScanFileVersion)});
      const json& frames = need(sj, "frames");
      if (!frames.is_array()) return manifestError("\"frames\" is not a list");
      uint64_t pos = 8;
      s.frames.reserve(frames.size());
      for (const json& fj : frames) {
        if (!report(0.02 + 0.9 * static_cast<double>(doneFrames) / static_cast<double>(std::max<size_t>(1, totalFrames)),
                    "project.stage.frames"))
          return Status::cancel();
        ScanFrame fr;
        fr.pairId = static_cast<int>(needInt(fj, "pairId"));
        fr.keyframe = needBool(fj, "keyframe");
        if (!matFromJson(need(fj, "pose"), fr.pose)) return manifestError("bad frame pose");
        const int64_t np = needInt(fj, "points"), nn = needInt(fj, "normals"), nc = needInt(fj, "colors");
        if (np < 0 || nn < 0 || nc < 0 || np > (1ll << 31) || nn > (1ll << 31) || nc > (1ll << 31)) return manifestError("bad frame size");
        if ((nn != 0 && nn != np) || (nc != 0 && nc != np)) return manifestError("bad frame size");
        if (static_cast<uint64_t>(needInt(fj, "offset")) != pos) return corruptError(rel);
        const uint64_t span = static_cast<uint64_t>(np) * 12 + static_cast<uint64_t>(nn) * 12 + static_cast<uint64_t>(nc) * 3;
        if (span > bytes - pos) return corruptError(rel);  // checked before any allocation
        fr.points.resize(static_cast<size_t>(np));
        fr.normals.resize(static_cast<size_t>(nn));
        fr.colors.resize(static_cast<size_t>(nc));
        f.read(reinterpret_cast<char*>(fr.points.data()), static_cast<std::streamsize>(np * 12));
        f.read(reinterpret_cast<char*>(fr.normals.data()), static_cast<std::streamsize>(nn * 12));
        f.read(reinterpret_cast<char*>(fr.colors.data()), static_cast<std::streamsize>(nc * 3));
        if (!f) return corruptError(rel);
        pos += span;
        s.frames.push_back(std::move(fr));
        ++doneFrames;
      }
      if (pos != bytes) return corruptError(rel);  // trailing bytes the manifest does not describe
      p.scans.push_back(std::move(s));
    }
    const int64_t next = j.contains("nextScanId") && j["nextScanId"].is_number_integer() ? j["nextScanId"].get<int64_t>() : 0;
    p.nextScanId = static_cast<int>(std::max<int64_t>(next, maxId + 1));

    if (j.contains("meshes") && j["meshes"].is_array()) {
      int maxMeshId = 0;
      std::set<int> meshIds;
      for (const json& mj : j["meshes"]) {
        if (!report(0.93, "project.stage.meshes")) return Status::cancel();
        fox::app::MeshObject mo;
        const int64_t id = needInt(mj, "id");
        if (id < 0 || id > 1000000000 || !meshIds.insert(static_cast<int>(id)).second) return manifestError("bad mesh id");
        mo.id = static_cast<int>(id);
        maxMeshId = std::max(maxMeshId, mo.id);
        mo.name = needStr(mj, "name");
        mo.visible = mj.contains("visible") && mj["visible"].is_boolean() ? mj["visible"].get<bool>() : true;
        mo.colorIndex = mj.contains("colorIndex") && mj["colorIndex"].is_number_integer() ? mj["colorIndex"].get<int>() : 0;
        const json& fileJ = need(mj, "file");
        const std::string rel = needStr(fileJ, "path");
        if (fs::path(rel).is_absolute() || rel.find("..") != std::string::npos) return manifestError("bad file path");
        const std::string path = (dir / rel).string();
        uint64_t bytes = 0;
        uint32_t crc = 0;
        auto mesh = std::make_shared<fox::exp::TriMesh>();
        const bool good = fileCrc(path, &bytes, &crc) && bytes == static_cast<uint64_t>(needInt(fileJ, "bytes")) && hex8(crc) == needStr(fileJ, "crc32") &&
                          fox::exp::readPly(path, nullptr, mesh.get()).ok && !mesh->triangles.empty();
        if (!good) {
          p.meshWarnings.push_back(rel);
          continue;
        }
        if (mesh->normals.size() != mesh->vertices.size()) fox::exp::computeNormals(*mesh);
        mo.mesh = std::move(mesh);
        p.meshes.push_back(std::move(mo));
      }
      const int64_t nextMesh = j.contains("nextMeshId") && j["nextMeshId"].is_number_integer() ? j["nextMeshId"].get<int64_t>() : 0;
      p.nextMeshId = static_cast<int>(std::max<int64_t>(nextMesh, maxMeshId + 1));
    }

    if (j.contains("mergedCache") && j["mergedCache"].is_object()) {
      const json& cj = j["mergedCache"];
      if (!report(0.95, "project.stage.cache")) return Status::cancel();
      const std::string rel = needStr(cj, "path");
      if (fs::path(rel).is_absolute() || rel.find("..") != std::string::npos) return manifestError("bad file path");
      const std::string path = (dir / rel).string();
      uint64_t bytes = 0;
      uint32_t crc = 0;
      // The cache is derived data: a damaged cache is dropped (rebuilt on demand), it never fails the load.
      if (fileCrc(path, &bytes, &crc) && bytes == static_cast<uint64_t>(needInt(cj, "bytes")) && hex8(crc) == needStr(cj, "crc32")) {
        fox::exp::PointSet ps;
        if (fox::exp::readPly(path, &ps)) {
          p.hasCache = true;
          p.cache.cloud = std::move(ps);
          p.cache.voxelMm = cj.contains("voxelMm") && cj["voxelMm"].is_number() ? cj["voxelMm"].get<double>() : 0.0;
          p.cache.signature = needStr(cj, "signature");
          p.cacheFresh = p.cache.signature == signature(p.scans);
        }
      }
    }
    report(1.0, "project.stage.finish");
    out = std::move(p);
    return Status::success();
  } catch (const std::bad_alloc&) {
    out = Project{};
    return Status::error("project.error.memory");
  } catch (const std::exception& e) {
    out = Project{};
    return manifestError(e.what());
  }
}

}  // namespace fox::project
