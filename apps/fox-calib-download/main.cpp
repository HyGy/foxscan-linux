// fox-calib-download: fetch (or import) calib_<SN>.txt.
//   --sn SN            device serial number (required)
//   --dry-run          default: show the request with secrets masked, send nothing
//   --send             actually contact the vendor server (one request per step; use only deliberately)
//   --import FILE      copy + validate a calibration file into the store instead (no network)
//   --cache-dir DIR    calibration store (default $XDG_DATA_HOME/foxscan-linux/calib)
//   --config FILE      local config with the sign key (default config/local.json)
//   --chinese          use the Chinese server (swcn)
//   --lang en|hu       message language
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>

#include "cloud/downloader.h"
#include "cloud/store.h"
#include "settings/i18n.h"
#include "settings/log.h"
#include "settings/settings.h"

namespace {
std::atomic<bool> gCancel{false};
void onSignal(int) { gCancel = true; }
}  // namespace

int main(int argc, char** argv) {
  using namespace jm::cloud;
  std::string sn, importFile, cacheDir, config = JM_DEFAULT_LOCAL_CONFIG, lang = "en";
  bool send = false, chinese = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto val = [&](std::string& dst) {
      if (i + 1 < argc) dst = argv[++i];
    };
    if (a == "--sn") val(sn);
    else if (a == "--import") val(importFile);
    else if (a == "--cache-dir") val(cacheDir);
    else if (a == "--config") val(config);
    else if (a == "--lang") val(lang);
    else if (a == "--send") send = true;
    else if (a == "--dry-run") send = false;
    else if (a == "--chinese") chinese = true;
    else {
      std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
      return 2;
    }
  }
  jm::i18n::Translator tr;
  tr.load(JM_I18N_DIR, lang);
  if (cacheDir.empty()) cacheDir = defaultCalibDir();
  auto print = [&](const Error& e) { std::fprintf(stderr, "%s\n", tr.tr(e.key, e.args).c_str()); };

  if (!importFile.empty()) {
    ImportResult r = importCalibrationFile(importFile, cacheDir, sn, false);
    if (r.error) {
      print(r.error);
      return 1;
    }
    std::printf("%s\n", tr.tr("cloud.imported", {r.sn, r.path}).c_str());
    return 0;
  }
  if (!isValidSn(sn)) {
    print(Error{"error.cloud.badSn", {}, {}});
    return 2;
  }

  auto secrets = jm::settings::loadSecrets(config);
  const std::string base = chinese ? kChineseBaseUrl : kDefaultBaseUrl;
  if (!send) {
    if (hasValidCached(cacheDir, sn)) {
      std::printf("%s\n", tr.tr("cloud.cached", {calibPath(cacheDir, sn)}).c_str());
      return 0;
    }
    if (!secrets.secrets.hasCalibSignKey()) {
      print(Error{"error.cloud.noKey", {}, {}});
      return 1;
    }
    std::printf("%s\n%s\n", tr.tr("cloud.dryRun").c_str(),
                describeRequest(buildFindRequest(sn, secrets.secrets.calibSignKey, base)).c_str());
    return 0;
  }

  std::signal(SIGINT, onSignal);
  CurlTransport transport;
  DownloadOptions opt;
  opt.sn = sn;
  opt.key = secrets.secrets.calibSignKey;
  opt.cacheDir = cacheDir;
  opt.baseUrl = base;
  opt.cancelled = [] { return gCancel.load(); };
  opt.progress = [&](Stage s, double f) {
    static const char* names[] = {"cloud.stage.cache", "cloud.stage.find", "cloud.stage.download",
                                  "cloud.stage.validate", "cloud.stage.done"};
    std::fprintf(stderr, "\r%s %3d%%   ", tr.tr(names[int(s)]).c_str(), f < 0 ? 0 : int(f * 100));
  };
  DownloadResult r = ensureCalibration(opt, transport);
  std::fprintf(stderr, "\n");
  if (!r.ok()) {
    print(r.error);
    return 1;
  }
  std::printf("%s\n", tr.tr(r.fromCache ? "cloud.cached" : "cloud.downloaded", {r.path}).c_str());
  return 0;
}
