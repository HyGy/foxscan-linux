#include "app/task_runner.h"

#include <exception>

#include "settings/log.h"

namespace fox::app {

void TaskContext::progress(double fraction, const std::string& stageKey) {
  if (observer) observer(fraction, stageKey);
  if (!mu_ || !info_) return;
  std::lock_guard<std::mutex> lk(*mu_);
  info_->fraction = fraction;
  info_->stageKey = stageKey;
}

TaskRunner::~TaskRunner() {
  cancel();
  wait();
}

bool TaskRunner::start(const std::string& nameKey, Fn fn, DoneFn done) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (info_.busy) return false;
    info_ = TaskInfo{};
    info_.busy = true;
    info_.nameKey = nameKey;
    info_.fraction = -1;
  }
  if (th_.joinable()) th_.join();  // previous task already finished (busy == false)
  ctx_.cancel_ = false;
  ctx_.mu_ = &mu_;
  ctx_.info_ = &info_;
  th_ = std::thread([this, nameKey, fn = std::move(fn), done = std::move(done)] {
    TaskOutcome out;
    try {
      out = fn(ctx_);
    } catch (const std::exception& e) {
      jm::log::error("app", std::string("task ") + nameKey + " failed: " + e.what());
      out = TaskOutcome::error("app.error.internal", {e.what()});
    } catch (...) {
      jm::log::error("app", "task " + nameKey + " failed with an unknown exception");
      out = TaskOutcome::error("app.error.internal", {"unknown"});
    }
    if (done) {
      try {
        done(nameKey, out);
      } catch (...) {
        jm::log::error("app", "completion handler of " + nameKey + " threw");
      }
    }
    std::lock_guard<std::mutex> lk(mu_);
    info_.busy = false;
    info_.cancelling = false;
  });
  return true;
}

void TaskRunner::cancel() {
  std::lock_guard<std::mutex> lk(mu_);
  if (!info_.busy) return;
  info_.cancelling = true;
  ctx_.cancel_ = true;
}

bool TaskRunner::busy() const {
  std::lock_guard<std::mutex> lk(mu_);
  return info_.busy;
}

TaskInfo TaskRunner::info() const {
  std::lock_guard<std::mutex> lk(mu_);
  return info_;
}

void TaskRunner::wait() {
  if (th_.joinable()) th_.join();
}

}  // namespace fox::app
