// Optional raw-pair recording while scanning (settings scan.recordRaw / scan.recordDir).
//
// Every pair is written exactly as the source delivered it (A gray, B BGR, already flipped like the factory) into
// <root>/rec_YYYYMMDD_HHMMSS/ as A_NNNN.png / B_NNNN.png / timestamps.csv, the format of fox-capture, so that
// `fox-scan --replay <folder>` and `fox-replay` can play it back. Writing happens on an own thread behind a bounded
// queue: push() never blocks; when the disk cannot keep up the newest pair is dropped and counted. Write errors are
// reported through the error callback (rate limited) and counted; they never stop the recording or the caller.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

#include "app/frame_source.h"

namespace fox::app {

// Default recording root: $XDG_DATA_HOME/foxscan-linux/recordings (or the legacy jmstudio-linux one when only that exists) (never inside the repository).
std::string defaultRecordDir();
// The root to use for a settings value (empty = default).
std::string effectiveRecordDir(const std::string& configured);

struct RecorderStats {
  uint64_t written = 0;   // pairs fully on disk
  uint64_t dropped = 0;   // pairs refused because the queue was full
  uint64_t errors = 0;    // pairs that could not be written
  std::string dir;        // the rec_* folder
};

class RawRecorder {
 public:
  using ErrorFn = std::function<void(const std::string&)>;  // called from the writer thread
  // `queueCapacity` pairs may wait; `pngLevel` 0..9 (1 = fast, still lossless).
  RawRecorder(size_t queueCapacity = 16, int pngLevel = 1);
  ~RawRecorder();  // finishes the queue (everything accepted is written) and joins
  RawRecorder(const RawRecorder&) = delete;
  RawRecorder& operator=(const RawRecorder&) = delete;

  // Creates <root>/rec_<stamp>/ and starts the writer. Returns false with *error when the folder cannot be created.
  // `colorScanning` is stored in <dir>/meta.json (false = camera A only, B is synthesised; replays read it back).
  bool start(const std::string& root, std::string* error, ErrorFn onError = {}, bool colorScanning = true);
  // Queues a pair (shares the image buffers, no copy). False when dropped.
  bool push(const SourcePair& p);
  // Stops accepting; the writer thread drains the queue and exits on its own. Non-blocking.
  void finish();
  void wait();  // finish() and join the writer (blocks until everything accepted is written)
  bool finished() const { return done_.load(); }  // writer thread has drained and exited (safe to destroy quickly)
  RecorderStats stats() const;

 private:
  void run();
  bool writePair(const SourcePair& p, uint64_t idx, std::string* error);

  size_t cap_;
  int level_;
  std::string dir_;
  ErrorFn onError_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<SourcePair> q_;
  bool closed_ = true;
  std::atomic<uint64_t> written_{0}, dropped_{0}, errors_{0};
  std::atomic<bool> done_{true};
  std::thread th_;
  std::string csvPath_;
};

}  // namespace fox::app
