#include "app/raw_recorder.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>

#include <opencv2/imgcodecs.hpp>

#include "capture/synth_b.h"
#include "settings/paths.h"

namespace fs = std::filesystem;

namespace fox::app {

std::string defaultRecordDir() {
  const char* x = std::getenv("XDG_DATA_HOME");
  if (x && *x) return jm::paths::appSubdir(x) + "/recordings";
  const char* h = std::getenv("HOME");
  return jm::paths::appSubdir(std::string(h && *h ? h : ".") + "/.local/share") + "/recordings";
}

std::string effectiveRecordDir(const std::string& configured) { return configured.empty() ? defaultRecordDir() : configured; }

RawRecorder::RawRecorder(size_t queueCapacity, int pngLevel)
    : cap_(queueCapacity ? queueCapacity : 1), level_(pngLevel < 0 ? 0 : pngLevel > 9 ? 9 : pngLevel) {}

RawRecorder::~RawRecorder() {
  finish();
  if (th_.joinable()) th_.join();
}

bool RawRecorder::start(const std::string& root, std::string* error, ErrorFn onError, bool colorScanning) {
  if (th_.joinable()) {
    if (error) *error = "recorder already started";
    return false;
  }
  char stamp[32];
  const std::time_t t = std::time(nullptr);
  std::tm tmv{};
  localtime_r(&t, &tmv);
  std::strftime(stamp, sizeof stamp, "rec_%Y%m%d_%H%M%S", &tmv);
  fs::path dir = fs::path(root) / stamp;
  std::error_code ec;
  for (int n = 2; fs::exists(dir, ec); ++n) dir = fs::path(root) / (std::string(stamp) + "_" + std::to_string(n));
  fs::create_directories(dir, ec);
  if (ec || !fs::is_directory(dir)) {
    if (error) *error = dir.string() + ": " + (ec ? ec.message() : "not a directory");
    return false;
  }
  csvPath_ = (dir / "timestamps.csv").string();
  {
    std::ofstream csv(csvPath_);
    if (!csv) {
      if (error) *error = csvPath_ + ": cannot create";
      return false;
    }
    csv << "idx,id,a_host_ms,b_host_ms,delta_ms,a_v4l2_us,b_v4l2_us,a_seq,b_seq,a_v4l2_minus_host_us,b_v4l2_minus_host_us\n";
  }
  if (!fox::capture::writeRecordingMeta(dir.string(), colorScanning, error)) return false;
  dir_ = dir.string();
  onError_ = std::move(onError);
  written_ = dropped_ = errors_ = 0;
  done_ = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    closed_ = false;
    q_.clear();
  }
  th_ = std::thread([this] { run(); });
  return true;
}

bool RawRecorder::push(const SourcePair& p) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (closed_) return false;
    if (q_.size() >= cap_) {
      ++dropped_;
      return false;
    }
    q_.push_back(p);
  }
  cv_.notify_one();
  return true;
}

void RawRecorder::finish() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    closed_ = true;
  }
  cv_.notify_all();
}

void RawRecorder::wait() {
  finish();
  if (th_.joinable()) th_.join();
}

RecorderStats RawRecorder::stats() const {
  RecorderStats s;
  s.written = written_;
  s.dropped = dropped_;
  s.errors = errors_;
  s.dir = dir_;
  return s;
}

bool RawRecorder::writePair(const SourcePair& p, uint64_t idx, std::string* error) {
  char name[48];
  const std::vector<int> params = {cv::IMWRITE_PNG_COMPRESSION, level_};
  std::snprintf(name, sizeof name, "A_%04llu.png", (unsigned long long)idx);
  const std::string pa = (fs::path(dir_) / name).string();
  std::snprintf(name, sizeof name, "B_%04llu.png", (unsigned long long)idx);
  const std::string pb = (fs::path(dir_) / name).string();
  try {
    if (!cv::imwrite(pa, p.a, params)) {
      *error = "cannot write " + pa;
      return false;
    }
    if (!cv::imwrite(pb, p.b, params)) {
      std::error_code ec;
      fs::remove(pa, ec);
      *error = "cannot write " + pb;
      return false;
    }
  } catch (const std::exception& e) {
    std::error_code ec;
    fs::remove(pa, ec);
    fs::remove(pb, ec);
    *error = std::string("cannot write ") + pa + ": " + e.what();
    return false;
  }
  const PairTimes& t = p.times;
  std::ofstream csv(csvPath_, std::ios::app);
  csv << idx << ',' << p.id << ',' << t.aHostMs << ',' << t.bHostMs << ',' << t.bHostMs - t.aHostMs << ',' << t.aV4l2Us << ','
      << t.bV4l2Us << ',' << t.aSeq << ',' << t.bSeq << ',' << t.aV4l2Us - t.aMonoUs << ',' << t.bV4l2Us - t.bMonoUs << '\n';
  return true;
}

void RawRecorder::run() {
  uint64_t idx = 0;  // pairs on disk are numbered without gaps (the replay stops at the first missing file)
  for (;;) {
    SourcePair p;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return !q_.empty() || closed_; });
      if (q_.empty()) break;
      p = std::move(q_.front());
      q_.pop_front();
    }
    std::string err;
    bool ok = false;
    try {
      ok = writePair(p, idx, &err);
    } catch (const std::exception& e) {
      err = e.what();
    } catch (...) {
      err = "unknown error";
    }
    if (ok) {
      ++idx;
      ++written_;
    } else {
      const uint64_t n = ++errors_;
      if ((n == 1 || n % 100 == 0) && onError_) {
        try {
          onError_(err);
        } catch (...) {
        }
      }
    }
  }
  done_ = true;
}

}  // namespace fox::app
