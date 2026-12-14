// One background task at a time (post-scan optimisation, export, connect): progress, cooperative cancel, errors
// caught and reported as an outcome - a failing task never takes the application down.
#pragma once
#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fox::app {

struct TaskOutcome {
  bool ok = true;
  bool cancelled = false;
  std::string key;                // i18n key of the error (or of the success message), empty = none
  std::vector<std::string> args;  // "{0}", "{1}" values
  static TaskOutcome success() { return {}; }
  static TaskOutcome cancel() { return {false, true, "app.task.cancelled", {}}; }
  static TaskOutcome error(std::string key, std::vector<std::string> args = {}) {
    return {false, false, std::move(key), std::move(args)};
  }
};

struct TaskInfo {
  bool busy = false;
  bool cancelling = false;
  std::string nameKey;   // i18n key naming the task ("app.task.*")
  std::string stageKey;  // i18n key of the current stage
  double fraction = 0;   // 0..1, -1 = unknown
};

class TaskContext {
 public:
  void progress(double fraction, const std::string& stageKey);
  bool cancelled() const { return cancel_.load(); }
  const std::atomic<bool>* cancelFlag() const { return &cancel_; }
  // Tests: called by every progress() report (on the reporting thread, before the runner state is updated).
  std::function<void(double, const std::string&)> observer;
  void requestCancel() { cancel_ = true; }  // normally via TaskRunner::cancel(); direct use in tests

 private:
  friend class TaskRunner;
  std::atomic<bool> cancel_{false};
  std::mutex* mu_ = nullptr;
  TaskInfo* info_ = nullptr;
};

class TaskRunner {
 public:
  using Fn = std::function<TaskOutcome(TaskContext&)>;
  using DoneFn = std::function<void(const std::string& nameKey, const TaskOutcome&)>;  // runs on the task thread

  TaskRunner() = default;
  ~TaskRunner();
  TaskRunner(const TaskRunner&) = delete;
  TaskRunner& operator=(const TaskRunner&) = delete;

  // Returns false if a task is already running.
  bool start(const std::string& nameKey, Fn fn, DoneFn done = {});
  void cancel();
  bool busy() const;
  TaskInfo info() const;
  // Blocks until the running task (if any) ended. Used by tests and at shutdown.
  void wait();

 private:
  mutable std::mutex mu_;
  TaskInfo info_;
  TaskContext ctx_;
  std::thread th_;
};

}  // namespace fox::app
