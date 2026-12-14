#pragma once

#include <string>

namespace jm::paths {

inline constexpr const char* kAppDirName = "foxscan-linux";
inline constexpr const char* kLegacyAppDirName = "jmstudio-linux";  // the project's earlier name (before 2026-12-14)

// <base>/foxscan-linux, except when only the legacy <base>/jmstudio-linux exists: then that one, so the user's existing
// data (calibration store, recordings, settings) stays where it is and is never moved.
std::string appSubdir(const std::string& base);

// Where an app finds its translations and settings.
// Packaged (AppImage, install): <exeDir>/../share/foxscan-linux/i18n exists -> translations from there, settings and the
// local config in appSubdir($XDG_CONFIG_HOME) (default ~/.config/foxscan-linux).
// Development build: the repository (<sourceDir>/i18n, <sourceDir>/config/settings.json, <sourceDir>/config/local.json).
struct AppPaths {
  bool packaged = false;
  std::string i18nDir, settingsPath, localConfig;
};

AppPaths resolve(const std::string& sourceDir, const std::string& exeDir, const char* xdgConfigHome, const char* home);

// Directory of the running executable (/proc/self/exe); empty when it cannot be read.
std::string executableDir();

}  // namespace jm::paths
