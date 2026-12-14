#include "settings/log.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <vector>

namespace jm::log {
namespace {

std::mutex g_mutex;
Level g_level = Level::Info;
std::ofstream g_file;
std::string g_filePath;
std::map<int, Hook> g_hooks;
int g_nextHookId = 1;

std::string formatTime(std::chrono::system_clock::time_point t) {
  std::time_t tt = std::chrono::system_clock::to_time_t(t);
  std::tm tm{};
  localtime_r(&tt, &tm);
  char buf[32];
  std::strftime(buf, sizeof buf, "%Y-%m-%d %H:%M:%S", &tm);
  return buf;
}

}  // namespace

const char* levelName(Level l) {
  switch (l) {
    case Level::Debug: return "DEBUG";
    case Level::Info: return "INFO";
    case Level::Warn: return "WARN";
    case Level::Error: return "ERROR";
  }
  return "?";
}

bool parseLevel(std::string_view s, Level& out) {
  std::string t(s);
  std::transform(t.begin(), t.end(), t.begin(), [](unsigned char c) { return std::tolower(c); });
  if (t == "debug") out = Level::Debug;
  else if (t == "info") out = Level::Info;
  else if (t == "warn" || t == "warning") out = Level::Warn;
  else if (t == "error") out = Level::Error;
  else return false;
  return true;
}

std::string defaultLogDir() {
  namespace fs = std::filesystem;
  const char* state = std::getenv("XDG_STATE_HOME");
  if (state && *state) return (fs::path(state) / "foxscan-linux" / "logs").string();
  const char* home = std::getenv("HOME");
  if (home && *home) return (fs::path(home) / ".local" / "state" / "foxscan-linux" / "logs").string();
  return (fs::temp_directory_path() / "foxscan-linux" / "logs").string();
}

void setLevel(Level l) {
  std::lock_guard lk(g_mutex);
  g_level = l;
}

Level level() {
  std::lock_guard lk(g_mutex);
  return g_level;
}

std::string setFileSink(const std::string& dir) {
  namespace fs = std::filesystem;
  std::string failure;
  std::string path;
  {
    std::lock_guard lk(g_mutex);
    if (g_file.is_open()) g_file.close();
    g_filePath.clear();
    try {
      fs::path d = dir.empty() ? fs::path(defaultLogDir()) : fs::path(dir);
      fs::create_directories(d);
      char day[16];
      std::time_t tt = std::time(nullptr);
      std::tm tm{};
      localtime_r(&tt, &tm);
      std::strftime(day, sizeof day, "%Y%m%d", &tm);
      path = (d / (std::string("foxscan-") + day + ".log")).string();
      g_file.open(path, std::ios::app);
      if (!g_file.is_open()) failure = "cannot open log file " + path;
      else g_filePath = path;
    } catch (const std::exception& e) {
      failure = std::string("cannot create log directory: ") + e.what();
    }
  }
  if (!failure.empty()) {
    write(Level::Error, "log", failure);
    return {};
  }
  return path;
}

void closeFileSink() {
  std::lock_guard lk(g_mutex);
  if (g_file.is_open()) g_file.close();
  g_filePath.clear();
}

std::string currentLogFile() {
  std::lock_guard lk(g_mutex);
  return g_filePath;
}

int addHook(Hook h) {
  std::lock_guard lk(g_mutex);
  int id = g_nextHookId++;
  g_hooks[id] = std::move(h);
  return id;
}

void removeHook(int id) {
  std::lock_guard lk(g_mutex);
  g_hooks.erase(id);
}

void write(Level l, std::string_view component, std::string_view message) {
  Record rec{l, std::chrono::system_clock::now(), std::string(component), std::string(message)};
  std::vector<Hook> hooks;
  {
    std::lock_guard lk(g_mutex);
    if (l < g_level) return;
    std::string line = formatTime(rec.time) + " [" + levelName(l) + "] " + rec.component + ": " + rec.message + "\n";
    if (g_file.is_open()) {
      g_file << line;
      g_file.flush();
    }
    if (l >= Level::Warn || !g_file.is_open()) std::fputs(line.c_str(), stderr);
    for (auto& [id, h] : g_hooks) hooks.push_back(h);
  }
  for (auto& h : hooks) {
    try {
      if (h) h(rec);
    } catch (...) {
      // A failing UI hook must never break the caller (error isolation).
    }
  }
}

}  // namespace jm::log
