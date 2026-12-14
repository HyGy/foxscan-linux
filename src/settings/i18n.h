// Minimal i18n: flat (or nested, flattened with '.') JSON string tables in i18n/<lang>.json, English fallback.
#pragma once
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace jm::i18n {

class Translator {
 public:
  // Loads <dir>/en.json (fallback) and <dir>/<lang>.json. Problems (missing/invalid file) are logged and
  // returned; the translator stays usable (unknown keys then resolve to the key itself).
  // Returns the list of problems (empty on success).
  std::vector<std::string> load(const std::string& dir, const std::string& lang);

  const std::string& language() const { return lang_; }

  // lang -> English -> the key itself. "{0}", "{1}", ... in the text are replaced by args.
  std::string tr(std::string_view key, const std::vector<std::string>& args = {}) const;
  bool has(std::string_view key) const;  // present in the selected language or in English

 private:
  std::string lang_ = "en";
  std::unordered_map<std::string, std::string> en_, cur_;
};

}  // namespace jm::i18n
