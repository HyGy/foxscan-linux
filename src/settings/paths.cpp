#include "settings/paths.h"

#include <filesystem>
#include <system_error>

namespace jm::paths {
namespace fs = std::filesystem;

std::string appSubdir(const std::string& base) {
  std::error_code ec;
  const fs::path cur = fs::path(base) / kAppDirName, old = fs::path(base) / kLegacyAppDirName;
  if (!fs::exists(cur, ec) && fs::is_directory(old, ec)) return old.string();
  return cur.string();
}

AppPaths resolve(const std::string& sourceDir, const std::string& exeDir, const char* xdgConfigHome, const char* home) {
  AppPaths p;
  std::error_code ec;
  const fs::path shared = fs::path(exeDir) / ".." / "share" / kAppDirName / "i18n";
  if (!exeDir.empty() && fs::is_directory(shared, ec)) {
    p.packaged = true;
    p.i18nDir = shared.lexically_normal().string();
    fs::path cfg;
    if (xdgConfigHome && *xdgConfigHome) cfg = fs::path(xdgConfigHome);
    else if (home && *home) cfg = fs::path(home) / ".config";
    else cfg = fs::temp_directory_path();
    cfg = appSubdir(cfg.string());
    p.settingsPath = (cfg / "settings.json").string();
    p.localConfig = (cfg / "local.json").string();
    return p;
  }
  p.i18nDir = (fs::path(sourceDir) / "i18n").string();
  p.settingsPath = (fs::path(sourceDir) / "config" / "settings.json").string();
  p.localConfig = (fs::path(sourceDir) / "config" / "local.json").string();
  return p;
}

std::string executableDir() {
  std::error_code ec;
  const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
  return ec ? std::string() : exe.parent_path().string();
}

}  // namespace jm::paths
