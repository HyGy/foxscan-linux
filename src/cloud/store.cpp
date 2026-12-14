#include "cloud/store.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "calib/calib.h"
#include "settings/paths.h"

namespace fs = std::filesystem;

namespace jm::cloud {
namespace {

Error err(std::string key, std::vector<std::string> args, std::string detail) {
  return Error{std::move(key), std::move(args), std::move(detail)};
}

bool readFile(const std::string& path, std::string& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return true;
}

}  // namespace

std::string defaultCalibDir() {
  const char* x = std::getenv("XDG_DATA_HOME");
  if (x && *x) return jm::paths::appSubdir(x) + "/calib";
  const char* h = std::getenv("HOME");
  return jm::paths::appSubdir(std::string(h && *h ? h : ".") + "/.local/share") + "/calib";
}

std::string calibPath(const std::string& dir, const std::string& sn) { return dir + "/calib_" + sn + ".txt"; }

bool hasValidCached(const std::string& dir, const std::string& sn) {
  if (!isValidSn(sn)) return false;
  std::string text;
  if (!readFile(calibPath(dir, sn), text)) return false;
  return fox::parseCalibration(text).ok;
}

Error storeCalibration(const std::string& dir, const std::string& sn, const std::string& text) {
  if (!isValidSn(sn)) return err("error.cloud.badSn", {}, "invalid serial number");
  auto parsed = fox::parseCalibration(text);
  if (!parsed.ok) return err("error.cloud.invalidCalib", {parsed.error}, "calibration invalid: " + parsed.error);
  try {
    fs::create_directories(dir);
    const std::string dst = calibPath(dir, sn), tmp = dst + ".tmp";
    {
      std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
      f.write(text.data(), std::streamsize(text.size()));
      f.flush();
      if (!f) {
        std::error_code ec;
        fs::remove(tmp, ec);
        return err("error.cloud.writeFailed", {dst}, "write failed: " + tmp);
      }
    }
    fs::rename(tmp, dst);
  } catch (const std::exception& e) {
    return err("error.cloud.writeFailed", {dir}, std::string("filesystem error: ") + e.what());
  }
  return {};
}

ImportResult importCalibrationFile(const std::string& srcPath, const std::string& dir,
                                   const std::string& expectedSn, bool overwrite) {
  ImportResult r;
  std::string text;
  if (!readFile(srcPath, text)) {
    r.error = err("error.cloud.readFailed", {srcPath}, "cannot read " + srcPath);
    return r;
  }
  auto parsed = fox::parseCalibration(text);
  if (!parsed.ok) {
    r.error = err("error.cloud.invalidCalib", {parsed.error}, "calibration invalid: " + parsed.error);
    return r;
  }
  const std::string& dev = parsed.calib.devId;
  std::string sn = expectedSn.empty() ? dev : expectedSn;
  if (!expectedSn.empty() && !dev.empty() && dev != expectedSn) {
    r.error = err("error.cloud.snMismatch", {dev, expectedSn}, "file DevID differs from expected SN");
    return r;
  }
  if (!isValidSn(sn)) {
    r.error = err("error.cloud.badSn", {}, "no usable serial number (footer DevID missing or invalid)");
    return r;
  }
  r.sn = sn;
  r.path = calibPath(dir, sn);
  std::error_code ec;
  if (!overwrite && fs::exists(r.path, ec)) {
    r.error = err("error.cloud.exists", {r.path}, "destination exists: " + r.path);
    return r;
  }
  r.error = storeCalibration(dir, sn, text);
  return r;
}

namespace {

// Value of attribute `name` in the first element of an XML text (no general XML parser needed for DevSN).
std::string xmlAttr(const std::string& xml, const std::string& name) {
  const std::string key = name + "=\"";
  size_t i = 0;
  while ((i = xml.find(key, i)) != std::string::npos) {
    if (i == 0 || xml[i - 1] == ' ' || xml[i - 1] == '\t' || xml[i - 1] == '\n') {
      const size_t b = i + key.size(), e = xml.find('"', b);
      return e == std::string::npos ? std::string() : xml.substr(b, e - b);
    }
    i += key.size();
  }
  return {};
}

bool readSmall(const fs::path& p, std::string& out) {
  std::error_code ec;
  if (!fs::is_regular_file(p, ec) || fs::file_size(p, ec) > (64u << 20)) return false;
  return readFile(p.string(), out);
}

}  // namespace

CalibSource readCalibrationSource(const std::string& path, const std::string& expectedSn) {
  CalibSource r;
  try {
    fs::path calibFile, scanproj;
    std::error_code ec;
    const fs::path in(path);
    if (fs::is_directory(in, ec)) {
      if (fs::is_regular_file(in / "calib.txt", ec)) calibFile = in / "calib.txt";
      std::vector<fs::path> named;
      for (const auto& e : fs::directory_iterator(in, ec)) {
        const std::string n = e.path().filename().string();
        if (e.path().extension() == ".scanproj" && scanproj.empty()) scanproj = e.path();
        if (n.rfind("calib_", 0) == 0 && e.path().extension() == ".txt") named.push_back(e.path());
      }
      if (calibFile.empty() && named.size() == 1) calibFile = named[0];
      if (calibFile.empty()) {
        r.error = err("error.cloud.noCalibSource", {path},
                      named.size() > 1 ? "folder holds several calib_<SN>.txt files, pick one" : "no calib.txt in folder");
        return r;
      }
    } else if (in.extension() == ".scanproj") {
      scanproj = in;
      calibFile = in.parent_path() / "calib.txt";
    } else {
      calibFile = in;
    }
    std::string xml;
    std::string projSn;
    if (!scanproj.empty() && readSmall(scanproj, xml)) projSn = xmlAttr(xml, "DevSN");
    if (!readFile(calibFile.string(), r.text)) {
      r.error = err("error.cloud.readFailed", {calibFile.string()}, "cannot read " + calibFile.string());
      return r;
    }
    const auto parsed = fox::parseCalibration(r.text);
    if (!parsed.ok) {
      r.error = err("error.cloud.invalidCalib", {parsed.error}, "calibration invalid: " + parsed.error);
      return r;
    }
    const std::string& dev = parsed.calib.devId;
    if (!dev.empty() && !projSn.empty() && dev != projSn) {
      r.error = err("error.cloud.snMismatch", {dev, projSn}, "calibration footer DevID differs from the project DevSN");
      return r;
    }
    r.sn = dev.empty() ? projSn : dev;
    if (!expectedSn.empty() && !r.sn.empty() && r.sn != expectedSn) {
      r.error = err("error.cloud.snMismatch", {r.sn, expectedSn}, "file belongs to another device than the connected one");
      return r;
    }
    if (r.sn.empty() && !expectedSn.empty()) r.sn = expectedSn;
    if (!isValidSn(r.sn)) {
      r.error = err("error.cloud.badSn", {}, "no usable serial number (footer DevID / DevSN missing or invalid)");
      return r;
    }
    r.calibDate = parsed.calib.calibDate;
    r.file = calibFile.string();
  } catch (const std::exception& e) {
    r.error = err("error.cloud.internal", {e.what()}, e.what());
  }
  return r;
}

ImportResult importCalibrationSource(const std::string& path, const std::string& dir, const std::string& expectedSn,
                                     bool overwrite) {
  ImportResult r;
  CalibSource src = readCalibrationSource(path, expectedSn);
  if (src.error) {
    r.error = std::move(src.error);
    return r;
  }
  r.sn = src.sn;
  r.path = calibPath(dir, src.sn);
  const CalibStatus st = calibrationStatus(dir, src.sn);
  if (st.state == CalibState::Valid && !overwrite) {
    std::string cur;
    if (readFile(r.path, cur) && cur == src.text) return r;  // already stored, identical
    r.error = err("error.cloud.exists", {r.path}, "destination exists: " + r.path);
    return r;
  }
  r.error = storeCalibration(dir, src.sn, src.text);
  return r;
}

EnsureResult ensureStoredFromText(const std::string& dir, const std::string& text, const std::string& snIn) {
  EnsureResult r;
  const auto parsed = fox::parseCalibration(text);
  if (!parsed.ok) {
    r.error = err("error.cloud.invalidCalib", {parsed.error}, "calibration invalid: " + parsed.error);
    return r;
  }
  const std::string sn = parsed.calib.devId.empty() ? snIn : parsed.calib.devId;
  if (!isValidSn(sn)) {
    r.error = err("error.cloud.badSn", {}, "no usable serial number");
    return r;
  }
  r.path = calibPath(dir, sn);
  if (hasValidCached(dir, sn)) return r;
  r.error = storeCalibration(dir, sn, text);
  r.stored = !r.error;
  return r;
}

CalibStatus calibrationStatus(const std::string& dir, const std::string& sn) {
  CalibStatus s;
  s.sn = sn;
  if (!isValidSn(sn)) return s;
  s.path = calibPath(dir, sn);
  std::string text;
  if (!readFile(s.path, text)) return s;
  const auto p = fox::parseCalibration(text);
  s.state = p.ok ? CalibState::Valid : CalibState::Corrupt;
  if (p.ok) s.calibDate = p.calib.calibDate;
  return s;
}

std::vector<CalibStatus> listStoredCalibrations(const std::string& dir) {
  std::vector<CalibStatus> out;
  std::error_code ec;
  for (const auto& e : fs::directory_iterator(dir, ec)) {
    const std::string n = e.path().filename().string();
    if (n.size() <= 10 || n.rfind("calib_", 0) != 0 || e.path().extension() != ".txt") continue;
    const std::string sn = n.substr(6, n.size() - 10);
    if (isValidSn(sn)) out.push_back(calibrationStatus(dir, sn));
  }
  std::sort(out.begin(), out.end(), [](const CalibStatus& a, const CalibStatus& b) { return a.sn < b.sn; });
  return out;
}

std::string selectStoredCalibration(const std::string& dir, const std::string& sn) {
  if (!sn.empty()) {
    const CalibStatus s = calibrationStatus(dir, sn);
    return s.state == CalibState::Valid ? s.path : std::string();
  }
  for (const auto& s : listStoredCalibrations(dir))
    if (s.state == CalibState::Valid) return s.path;
  return {};
}

}  // namespace jm::cloud
