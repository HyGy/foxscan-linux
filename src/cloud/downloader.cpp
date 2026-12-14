#include "cloud/downloader.h"

#include <thread>

#include "cloud/store.h"
#include "settings/log.h"

namespace jm::cloud {
namespace {

constexpr const char* kLog = "cloud";
constexpr uint64_t kFindMaxBytes = 256u << 10;
constexpr uint64_t kCalibMaxBytes = 16u << 20;

bool transient(const HttpResponse& r) { return r.status == 0 || r.status == 429 || r.status >= 500; }

struct Runner {
  const DownloadOptions& o;
  IHttpTransport& t;

  bool isCancelled() const { return o.cancelled && o.cancelled(); }
  void report(Stage s, double f) const {
    if (o.progress) o.progress(s, f);
  }
  void pause(std::chrono::milliseconds d) const {
    if (o.sleep) return o.sleep(d);
    for (auto left = d; left.count() > 0 && !isCancelled(); left -= std::chrono::milliseconds(50))
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }

  // One step with bounded retries. `what` is for the log only.
  HttpResponse step(const HttpRequest& req, Stage stage, uint64_t maxBytes, const char* what) const {
    HttpResponse resp;
    for (int attempt = 0; attempt <= o.maxRetries; ++attempt) {
      if (attempt > 0) {
        auto wait = o.backoff * (1 << (attempt - 1));
        jm::log::warn(kLog, std::string(what) + ": retry " + std::to_string(attempt) + " after " +
                                std::to_string(wait.count()) + " ms");
        pause(wait);
      }
      if (isCancelled()) {
        resp = {};
        resp.cancelled = true;
        return resp;
      }
      TransferControl ctl;
      ctl.timeoutSec = o.timeoutSec;
      ctl.maxBodyBytes = maxBytes;
      ctl.cancelled = o.cancelled;
      ctl.progress = [&](uint64_t done, uint64_t total) {
        report(stage, total ? double(done) / double(total) : -1.0);
      };
      resp = t.perform(req, ctl);
      if (resp.cancelled || !transient(resp)) return resp;
      jm::log::warn(kLog, std::string(what) + ": transient failure (" +
                              (resp.status ? "HTTP " + std::to_string(resp.status) : resp.transportError) + ")");
    }
    return resp;
  }

  static Error cancelledError() { return Error{"error.cloud.cancelled", {}, "cancelled"}; }
  static Error netError(const HttpResponse& r, const char* what) {
    if (r.status) return Error{"error.cloud.http", {std::to_string(r.status)}, std::string(what) + ": HTTP " + std::to_string(r.status)};
    return Error{"error.cloud.network", {}, std::string(what) + ": " + r.transportError};
  }
};

DownloadResult fail(Error e) {
  DownloadResult r;
  r.cancelled = e.key == "error.cloud.cancelled";
  jm::log::warn(kLog, e.detail.empty() ? e.key : e.detail);
  r.error = std::move(e);
  return r;
}

}  // namespace

DownloadResult ensureCalibration(const DownloadOptions& opt, IHttpTransport& transport) {
  try {
    if (!isValidSn(opt.sn)) return fail({"error.cloud.badSn", {}, "invalid serial number"});
    const std::string dir = opt.cacheDir.empty() ? defaultCalibDir() : opt.cacheDir;
    Runner run{opt, transport};

    run.report(Stage::Cache, -1);
    if (hasValidCached(dir, opt.sn)) {
      jm::log::info(kLog, "calibration for " + opt.sn + " found in cache, no download");
      run.report(Stage::Done, 1);
      DownloadResult r;
      r.fromCache = true;
      r.path = calibPath(dir, opt.sn);
      return r;
    }
    if (opt.key.empty()) return fail({"error.cloud.noKey", {}, "vendor.calibSignKey is not configured"});
    if (run.isCancelled()) return fail(Runner::cancelledError());

    run.report(Stage::Find, -1);
    jm::log::info(kLog, "requesting calibration location for " + opt.sn);
    HttpResponse r1 = run.step(buildFindRequest(opt.sn, opt.key, opt.baseUrl), Stage::Find, kFindMaxBytes, "find");
    if (r1.cancelled) return fail(Runner::cancelledError());
    if (r1.status == 0) return fail(Runner::netError(r1, "find"));
    FindResponse found = parseFindResponse(r1.status, r1.body);
    if (found.error) return fail(found.error);

    run.report(Stage::Download, 0);
    jm::log::info(kLog, "downloading calibration file");
    HttpResponse r2 = run.step(buildDownloadRequest(found.uploadUrl, opt.key), Stage::Download, kCalibMaxBytes, "download");
    if (r2.cancelled) return fail(Runner::cancelledError());
    if (r2.status != 200) return fail(Runner::netError(r2, "download"));

    run.report(Stage::Validate, -1);
    if (run.isCancelled()) return fail(Runner::cancelledError());
    if (Error e = storeCalibration(dir, opt.sn, r2.body)) return fail(e);
    jm::log::info(kLog, "calibration for " + opt.sn + " stored");
    run.report(Stage::Done, 1);
    DownloadResult ok;
    ok.path = calibPath(dir, opt.sn);
    return ok;
  } catch (const std::exception& e) {
    return fail({"error.cloud.internal", {e.what()}, std::string("unexpected exception: ") + e.what()});
  }
}

}  // namespace jm::cloud
