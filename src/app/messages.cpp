#include "app/messages.h"

namespace fox::app {

MessageBoard::~MessageBoard() { detachFromLog(); }

void MessageBoard::attachToLog(jm::log::Level minLevel) {
  detachFromLog();
  hook_ = jm::log::addHook([this, minLevel](const jm::log::Record& r) {
    if (r.level < minLevel || r.component == "app.ui") return;
    addRaw(r.level, "[" + r.component + "] " + r.message);
  });
}

void MessageBoard::detachFromLog() {
  if (hook_ >= 0) jm::log::removeHook(hook_);
  hook_ = -1;
}

void MessageBoard::report(jm::log::Level l, const std::string& key, const std::vector<std::string>& args) {
  const std::string ui = ui_ ? ui_->tr(key, args) : key;
  const std::string en = en_ ? en_->tr(key, args) : ui;
  jm::log::write(l, "app.ui", en);
  addRaw(l, ui);
}

void MessageBoard::addRaw(jm::log::Level l, std::string text) {
  std::lock_guard<std::mutex> lk(mu_);
  items_.push_back({l, std::move(text), std::chrono::system_clock::now()});
  while (items_.size() > cap_) items_.pop_front();
  ++version_;
}

std::vector<Message> MessageBoard::snapshot() const {
  std::lock_guard<std::mutex> lk(mu_);
  return {items_.begin(), items_.end()};
}

uint64_t MessageBoard::version() const {
  std::lock_guard<std::mutex> lk(mu_);
  return version_;
}

void MessageBoard::clear() {
  std::lock_guard<std::mutex> lk(mu_);
  items_.clear();
  ++version_;
}

}  // namespace fox::app
