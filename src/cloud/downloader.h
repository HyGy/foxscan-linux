// Calibration downloader: cache check, step 1 (find), step 2 (download), validation, atomic store.
// Polite use: one request per step (plus at most `maxRetries` retries of transient failures with backoff),
// timeouts, cache first (a valid cached file is never re-downloaded), cancellable. Never throws.
// Secrets: the key is only used to compute the sign headers; neither it nor a sign value is logged or returned.
#pragma once
#include <chrono>
#include <functional>
#include <string>

#include "cloud/request.h"
#include "cloud/transport.h"

namespace jm::cloud {

enum class Stage { Cache, Find, Download, Validate, Done };

struct DownloadOptions {
  std::string sn;
  std::string key;  // vendor.calibSignKey (jm::settings::loadSecrets)
  std::string cacheDir;  // empty -> defaultCalibDir()
  std::string baseUrl = kDefaultBaseUrl;  // kChineseBaseUrl for the Chinese server
  int timeoutSec = 30;
  int maxRetries = 2;  // retries per step on transport errors, HTTP 429 and 5xx
  std::chrono::milliseconds backoff{1000};  // before retry n: backoff * 2^(n-1)
  std::function<bool()> cancelled;  // polled; true aborts as soon as possible
  std::function<void(Stage, double fraction)> progress;  // fraction 0..1 within the stage, -1 unknown
  // Test hook; default sleeps in short slices polling `cancelled`.
  std::function<void(std::chrono::milliseconds)> sleep;
};

struct DownloadResult {
  Error error;  // empty key == success
  bool cancelled = false;  // error.key == "error.cloud.cancelled" too
  bool fromCache = false;
  std::string path;  // the calibration file (also when served from the cache)
  bool ok() const { return !error; }
};

// Runs the whole flow synchronously (call it from a worker thread; the UI shows progress and offers cancel).
DownloadResult ensureCalibration(const DownloadOptions& opt, IHttpTransport& transport);

}  // namespace jm::cloud
