// fox-scan: scanning application with live view (task 07). Open3D GUI; the logic is in src/app.
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

#include "app/gpu.h"
#include "open3d/visualization/gui/Application.h"
#include "scan_window.h"
#include "settings/i18n.h"
#include "settings/log.h"
#include "settings/settings.h"

namespace fs = std::filesystem;

namespace {

int usage(int rc) {
  std::fputs(
      "usage: fox-scan [--settings FILE] [--i18n DIR] [--lang en|hu] [--calib FILE]\n"
      "                [--replay DIR [--replay-fps N] [--loop]] [--min-first-points N] [--smoke OUT.ply|stl|obj [--smoke-hold S]]\n"
      "Scanning application. Without --replay the Fox is used (Connect button). --replay feeds a recorded sequence\n"
      "(fox-capture output A_NNNN.png/B_NNNN.png) instead of the camera. --min-first-points overrides\n"
      "fusion.minFirstFramePoints (experiments only). --smoke runs connect, scan, stop, optimise and export without\n"
      "user input, writes OUT and exits with code 0 on success (used for automated checks); --smoke-hold keeps the\n"
      "window open S more seconds.\n"
      "Default settings file: <project>/config/settings.json; the log goes to the default log directory.\n",
      rc == 0 ? stdout : stderr);
  return rc;
}

// The render GPU is chosen when the process starts (PRIME offload variables are read when the GL stack loads), so the
// variables are set and the process re-executes itself once before any GL use. JM_GPU_APPLIED marks the second run.
void applyGpuChoice(const std::string& choice, char** argv) {
  const fox::app::GpuEnv env = fox::app::gpuEnvironment(choice);
  if (env.set.empty() && env.unset.empty()) return;
  if (std::getenv("JM_GPU_APPLIED")) return;
  for (const auto& [k, v] : env.set) setenv(k.c_str(), v.c_str(), 1);
  for (const auto& k : env.unset) unsetenv(k.c_str());
  setenv("JM_GPU_APPLIED", choice.c_str(), 1);
  execv("/proc/self/exe", argv);
  jm::log::warn("app", std::string("could not re-execute to apply the render GPU choice: ") + std::strerror(errno));
}

}  // namespace

int main(int argc, char** argv) {
  fox::scan::Options opt;
  std::string i18nDir = std::string(JM_SOURCE_DIR) + "/i18n", lang;
  opt.settingsPath = std::string(JM_SOURCE_DIR) + "/config/settings.json";
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) std::exit(usage(2));
      return argv[++i];
    };
    if (a == "--settings") opt.settingsPath = next();
    else if (a == "--i18n") i18nDir = next();
    else if (a == "--lang") lang = next();
    else if (a == "--calib") opt.calibOverride = next();
    else if (a == "--replay") opt.replayDir = next();
    else if (a == "--replay-fps") opt.replayFps = std::atof(next().c_str());
    else if (a == "--loop") opt.replayLoop = true;
    else if (a == "--min-first-points") opt.minFirstPoints = std::atoi(next().c_str());
    else if (a == "--smoke") opt.smokeOutput = next();
    else if (a == "--smoke-hold") opt.smokeHold = std::atof(next().c_str());
    else if (a == "-h" || a == "--help") return usage(0);
    else return usage(2);
  }

  const jm::settings::LoadResult lr = jm::settings::load(opt.settingsPath);
  jm::settings::Settings settings = lr.settings;
  if (!lang.empty()) settings.general.language = lang;
  applyGpuChoice(settings.scan.renderGpu, argv);

  jm::log::Level lv = jm::log::Level::Info;
  jm::log::parseLevel(settings.general.logLevel, lv);
  jm::log::setLevel(lv);
  const std::string logFile = jm::log::setFileSink(settings.general.logDir);
  jm::log::info("app", "fox-scan starting, settings " + opt.settingsPath + ", log " + logFile);

  jm::i18n::Translator ui, en;
  for (const auto& p : ui.load(i18nDir, settings.general.language)) jm::log::warn("i18n", p);
  en.load(i18nDir, "en");

  fox::app::MessageBoard board;
  board.setTranslators(&ui, &en);
  board.attachToLog();
  for (const auto& w : lr.warnings) board.addRaw(jm::log::Level::Warn, "[settings] " + w);

  int rc = 0;
  try {
    auto& app = open3d::visualization::gui::Application::GetInstance();
    app.Initialize(JM_OPEN3D_RESOURCES);
    opt.smokeResultOut = &rc;
    // The application owns the window: it must be destroyed while the Open3D engine still exists (Filament refuses to
    // shut down with a scene alive), so main keeps no reference.
    app.AddWindow(std::make_shared<fox::scan::ScanWindow>(opt, settings, ui, en, board));
    app.Run();
  } catch (const std::exception& e) {
    jm::log::error("app", std::string("fatal GUI error: ") + e.what());
    std::fprintf(stderr, "fox-scan: %s\n", e.what());
    rc = 1;
  }
  board.detachFromLog();
  jm::log::closeFileSink();
  return rc;
}
