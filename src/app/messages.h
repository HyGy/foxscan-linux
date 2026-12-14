// Message area of the UI: errors/warnings from any module end up here and in the log. Thread-safe.
#pragma once
#include <chrono>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

#include "settings/i18n.h"
#include "settings/log.h"

namespace fox::app {

struct Message {
  jm::log::Level level = jm::log::Level::Info;
  std::string text;  // already translated for the UI
  std::chrono::system_clock::time_point time;
};

class MessageBoard {
 public:
  explicit MessageBoard(size_t capacity = 200) : cap_(capacity) {}
  ~MessageBoard();

  // Translators used for the UI text and for the (English) log line. Must outlive the board (or call attach(nullptr)).
  void setTranslators(const jm::i18n::Translator* ui, const jm::i18n::Translator* en) { ui_ = ui; en_ = en; }
  // Registers a log hook: module records of level >= Warn (any component except the board's own) appear in the board.
  void attachToLog(jm::log::Level minLevel = jm::log::Level::Warn);
  void detachFromLog();

  // Application message by i18n key: shown in the UI language, logged in English (component "app.ui").
  void report(jm::log::Level l, const std::string& key, const std::vector<std::string>& args = {});
  void addRaw(jm::log::Level l, std::string text);

  std::vector<Message> snapshot() const;
  uint64_t version() const;
  void clear();

 private:
  const size_t cap_;
  mutable std::mutex mu_;
  std::deque<Message> items_;
  uint64_t version_ = 0;
  const jm::i18n::Translator* ui_ = nullptr;
  const jm::i18n::Translator* en_ = nullptr;
  int hook_ = -1;
};

}  // namespace fox::app
