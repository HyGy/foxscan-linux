#include "settings/paths.h"

#include <gtest/gtest.h>

#include <atomic>
#include <filesystem>
#include <string>

#include <unistd.h>

namespace fs = std::filesystem;

namespace {
struct Tmp {
  fs::path p;
  Tmp() {
    static std::atomic<int> n{0};
    p = fs::temp_directory_path() / ("jm_paths_test_" + std::to_string(::getpid()) + "_" + std::to_string(n++));
    fs::create_directories(p);
  }
  ~Tmp() { std::error_code ec; fs::remove_all(p, ec); }
};
}  // namespace

TEST(AppPaths, DevelopmentBuildUsesTheRepository) {
  Tmp t;
  fs::create_directories(t.p / "build" / "apps");
  const auto p = jm::paths::resolve("/src/repo", (t.p / "build" / "apps").string(), "/xdg", "/home/u");
  EXPECT_FALSE(p.packaged);
  EXPECT_EQ(p.i18nDir, "/src/repo/i18n");
  EXPECT_EQ(p.settingsPath, "/src/repo/config/settings.json");
  EXPECT_EQ(p.localConfig, "/src/repo/config/local.json");
}

TEST(AppPaths, PackagedLayoutUsesSharedTranslationsAndUserConfig) {
  Tmp t;
  fs::create_directories(t.p / "usr" / "bin");
  fs::create_directories(t.p / "usr" / "share" / "foxscan-linux" / "i18n");
  const std::string bin = (t.p / "usr" / "bin").string();
  auto p = jm::paths::resolve("/src/repo", bin, "/xdg", "/home/u");
  EXPECT_TRUE(p.packaged);
  EXPECT_EQ(p.i18nDir, (t.p / "usr" / "share" / "foxscan-linux" / "i18n").string());
  EXPECT_EQ(p.settingsPath, "/xdg/foxscan-linux/settings.json");
  EXPECT_EQ(p.localConfig, "/xdg/foxscan-linux/local.json");
  p = jm::paths::resolve("/src/repo", bin, "", "/home/u");  // empty XDG_CONFIG_HOME -> ~/.config
  EXPECT_EQ(p.settingsPath, "/home/u/.config/foxscan-linux/settings.json");
  p = jm::paths::resolve("/src/repo", bin, nullptr, "/home/u");
  EXPECT_EQ(p.settingsPath, "/home/u/.config/foxscan-linux/settings.json");
}

TEST(AppPaths, ExecutableDirIsReadable) { EXPECT_FALSE(jm::paths::executableDir().empty()); }

TEST(AppPaths, AppSubdirKeepsTheLegacyFolderWhenOnlyThatExists) {
  Tmp t;
  const std::string base = t.p.string();
  EXPECT_EQ(jm::paths::appSubdir(base), (t.p / "foxscan-linux").string());  // neither exists: the new name
  fs::create_directories(t.p / "jmstudio-linux");
  EXPECT_EQ(jm::paths::appSubdir(base), (t.p / "jmstudio-linux").string());  // only the legacy one: keep using it
  fs::create_directories(t.p / "foxscan-linux");
  EXPECT_EQ(jm::paths::appSubdir(base), (t.p / "foxscan-linux").string());  // both: the new one
}

TEST(AppPaths, PackagedSettingsStayInTheLegacyConfigFolder) {
  Tmp t;
  fs::create_directories(t.p / "usr" / "bin");
  fs::create_directories(t.p / "usr" / "share" / "foxscan-linux" / "i18n");
  fs::create_directories(t.p / "cfg" / "jmstudio-linux");
  const auto p = jm::paths::resolve("/src/repo", (t.p / "usr" / "bin").string(), (t.p / "cfg").string().c_str(), "/home/u");
  EXPECT_EQ(p.settingsPath, (t.p / "cfg" / "jmstudio-linux" / "settings.json").string());
}
