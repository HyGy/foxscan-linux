// fox-studio: Qt 6 scanning application in the look of the factory JMStudio (task 18). The logic is in src/app.
#include <QApplication>
#include <QSurfaceFormat>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "main_window.h"
#include "settings/i18n.h"
#include "settings/paths.h"
#include "settings/log.h"
#include "settings/settings.h"
#include "theme.h"

namespace {
int usage(int rc) {
  std::fputs(
      "usage: fox-studio [--settings FILE] [--i18n DIR] [--lang en|hu] [--calib FILE]\n"
      "                  [--replay DIR [--replay-fps N] [--loop]] [--min-first-points N]\n"
      "                  [--smoke OUT.ply|stl|obj] [--open PROJECT.foxproj] [--export-preset factory|detailed] [--shot FILE.png] [--hold S]\n"
      "                  [--key-frames] [--perf] [--perf-raw] [--point-budget N] [--edit-smoke DIR]\n"
      "--latency-test (with --smoke) measures the Qt event-loop latency (10 ms timer lateness) through stop, optimisation and disconnect; exit code 1 above --latency-max-ms (default 200). --latency-scenario finish|cancel|disconnect picks what is done during the optimisation.\n"
      "--mesh-smoke DIR (with --open, optional --mesh-res MM and --shot BASE.png) runs the mesh view and measure tool checks headlessly: Fusion, display modes, save / reopen, export, delete / undo, measure with synthetic mouse events (writes only below DIR).\n"
      "--align-smoke DIR (with --open, optional --align-with PROJECT2 and --shot BASE.png) checks the alignment tool headlessly: synthetic split of the project into two scans with a known transform (auto and manual with synthetic clicks), and with --align-with the real alignment of both projects (writes only below DIR).\n"
      "--table-smoke DIR (with --replay and a settings file with scan.scanMode table + turntable.enabled) runs the Table Scan flow headlessly: Initial, Initialing, ready, Scan, Stop, one-click table removal and undo, with screenshots (writes only below DIR).\n"
      "--calib-smoke DIR (with --open PROJECT --calib-src COPY_OF_FACTORY_PROJECT_FOLDER --fake-sn SN) checks the calibration workflow headlessly: empty store, import, save, reopen from another empty store (writes only below DIR, no network).\n"
      "--local-config FILE overrides config/local.json (vendor key for the optional calibration download).\n"
      "--process-smoke DIR (with --open PROJECT, optional --mesh-res MM and --shot BASE.png) checks the Process panel headlessly: noise removal + undo, Fusion with all mesh steps, cancel, refusals, save / reopen, undo (writes only below DIR).\n"
      "--plane-smoke DIR (with --open PROJECT, optional --shot BASE.png) checks the base-plane tool headlessly: candidate planes, the background choice, preview, removal + undo, three picked points, flip and orient (writes only below DIR).\n"
      "--edit-smoke DIR (with --smoke or --open) additionally saves the project under DIR, reopens it, deletes a lasso region, undoes it and removes the base plane (writes only below DIR).\n"
      "Scanning application (Qt 6). Without --replay the Fox is used (Connect). --replay feeds a recorded sequence (fox-capture\n"
      "output) instead of the camera. --smoke runs connect, scan, stop, optimise and export without user input (exit code 0 = ok).\n"
      "--open loads a saved project read-only into the viewport and stays open (with --shot or --perf it is a headless check and exits; --perf measures GL upload and frame time, --key-frames starts with the\n"
      "key-frame view (every 5th frame; default: all frames), --perf-raw draws every stored point, --point-budget N decimates each display layer). --shot saves window screenshots (also after --smoke /\n"
      "--open). Use QT_QPA_PLATFORM=offscreen or xvfb-run for headless runs.\n"
      "Default settings file: <project>/config/settings.json (packaged: ~/.config/foxscan-linux/settings.json).\n",
      rc == 0 ? stdout : stderr);
  return rc;
}
}  // namespace

int main(int argc, char** argv) {
  fox::studio::Options opt;
  const jm::paths::AppPaths paths = jm::paths::resolve(JM_SOURCE_DIR, jm::paths::executableDir(), std::getenv("XDG_CONFIG_HOME"), std::getenv("HOME"));
  std::string i18nDir = paths.i18nDir, lang;
  opt.settingsPath = paths.settingsPath;
  opt.localConfig = paths.localConfig;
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
    else if (a == "--export-preset") opt.exportPreset = next();
    else if (a == "--smoke") opt.smokeOutput = next();
    else if (a == "--open") opt.openProject = next();
    else if (a == "--shot") opt.shotPath = next();
    else if (a == "--resize-test") opt.resizeTest = true;
    else if (a == "--edit-smoke") opt.editSmokeDir = next();
    else if (a == "--mesh-smoke") opt.meshSmokeDir = next();
    else if (a == "--align-smoke") opt.alignSmokeDir = next();
    else if (a == "--process-smoke") opt.processSmokeDir = next();
    else if (a == "--plane-smoke") opt.planeSmokeDir = next();
    else if (a == "--table-smoke") opt.tableSmokeDir = next();
    else if (a == "--calib-smoke") opt.calibSmokeDir = next();
    else if (a == "--calib-src") opt.calibSrc = next();
    else if (a == "--fake-sn") opt.fakeSn = next();
    else if (a == "--local-config") opt.localConfig = next();
    else if (a == "--align-with") opt.alignWith = next();
    else if (a == "--mesh-res") opt.meshRes = std::atof(next().c_str());
    else if (a == "--hold") opt.hold = std::atof(next().c_str());
    else if (a == "--key-frames") opt.keyFrames = true;
    else if (a == "--latency-test") opt.latencyTest = true;
    else if (a == "--latency-scenario") opt.latencyScenario = next();
    else if (a == "--latency-max-ms") opt.latencyMaxMs = std::atof(next().c_str());
    else if (a == "--perf") opt.perf = true;
    else if (a == "--perf-raw") opt.perf = opt.perfRaw = true;
    else if (a == "--point-budget") opt.pointBudget = static_cast<size_t>(std::atoll(next().c_str()));
    else if (a == "-h" || a == "--help") return usage(0);
    else return usage(2);
  }

  const jm::settings::LoadResult lr = jm::settings::load(opt.settingsPath);
  jm::settings::Settings settings = lr.settings;
  if (!lang.empty()) settings.general.language = lang;
  jm::log::Level lv = jm::log::Level::Info;
  jm::log::parseLevel(settings.general.logLevel, lv);
  jm::log::setLevel(lv);
  const std::string logFile = jm::log::setFileSink(settings.general.logDir);
  jm::log::info("app", "fox-studio starting, settings " + opt.settingsPath + ", log " + logFile);

  jm::i18n::Translator ui, en;
  for (const auto& p : ui.load(i18nDir, settings.general.language)) jm::log::warn("i18n", p);
  en.load(i18nDir, "en");
  fox::app::MessageBoard board;
  board.setTranslators(&ui, &en);
  board.attachToLog();
  for (const auto& w : lr.warnings) board.addRaw(jm::log::Level::Warn, "[settings] " + w);

  QSurfaceFormat fmt;
  fmt.setVersion(3, 3);
  fmt.setProfile(QSurfaceFormat::CoreProfile);
  fmt.setDepthBufferSize(24);
  QSurfaceFormat::setDefaultFormat(fmt);

  int rc = 0;
  opt.resultOut = &rc;
  QApplication app(argc, argv);
  // QApplication adopts the environment locale (e.g. a decimal comma), which breaks the C parsers of the calibration and
  // settings files (strtod): numbers must stay locale independent.
  std::setlocale(LC_NUMERIC, "C");
  app.setStyle("Fusion");
  app.setStyleSheet(fox::studio::darkStyleSheet());
  try {
    fox::studio::MainWindow win(opt, settings, ui, en, board);
    win.show();
    const int er = app.exec();
    if (rc == 0) rc = er;
  } catch (const std::exception& e) {
    jm::log::error("app", std::string("fatal GUI error: ") + e.what());
    std::fprintf(stderr, "fox-studio: %s\n", e.what());
    rc = 1;
  }
  board.detachFromLog();
  jm::log::closeFileSink();
  return rc;
}
