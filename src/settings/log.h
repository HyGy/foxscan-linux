// Small thread-safe logging facility: levels, optional file sink, and hooks so the UI can show errors.
#pragma once
#include <chrono>
#include <functional>
#include <string>
#include <string_view>

namespace jm::log {

enum class Level { Debug = 0, Info = 1, Warn = 2, Error = 3 };

const char* levelName(Level l);
// Parses "debug|info|warn|error" (case-insensitive); returns false and leaves `out` unchanged otherwise.
bool parseLevel(std::string_view s, Level& out);

struct Record {
  Level level;
  std::chrono::system_clock::time_point time;
  std::string component;  // e.g. "settings", "capture"
  std::string message;
};

// Default log directory: $XDG_STATE_HOME/foxscan-linux/logs, else $HOME/.local/state/foxscan-linux/logs.
std::string defaultLogDir();

// Records below the level are dropped (default Info).
void setLevel(Level l);
Level level();

// Appends to <dir>/foxscan-YYYYMMDD.log (created on demand). Empty dir -> defaultLogDir().
// Returns the file path, or an empty string if the sink could not be opened (the failure itself is
// reported through the hooks and stderr; logging never throws).
std::string setFileSink(const std::string& dir = {});
void closeFileSink();
std::string currentLogFile();

// Hooks receive every record that passes the level filter (called on the logging thread, outside the internal
// lock, so a hook may log itself). A UI registers one to display errors. Returns an id for removeHook().
using Hook = std::function<void(const Record&)>;
int addHook(Hook h);
void removeHook(int id);

void write(Level l, std::string_view component, std::string_view message);
inline void debug(std::string_view c, std::string_view m) { write(Level::Debug, c, m); }
inline void info(std::string_view c, std::string_view m) { write(Level::Info, c, m); }
inline void warn(std::string_view c, std::string_view m) { write(Level::Warn, c, m); }
inline void error(std::string_view c, std::string_view m) { write(Level::Error, c, m); }

}  // namespace jm::log
