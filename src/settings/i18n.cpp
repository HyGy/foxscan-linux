#include "settings/i18n.h"

#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>

#include "settings/log.h"

namespace jm::i18n {
namespace {

using nlohmann::json;

void flatten(const std::string& prefix, const json& j, std::unordered_map<std::string, std::string>& out) {
  if (j.is_string()) out[prefix] = j.get<std::string>();
  else if (j.is_object())
    for (auto it = j.begin(); it != j.end(); ++it) flatten(prefix.empty() ? it.key() : prefix + "." + it.key(), it.value(), out);
}

bool loadTable(const std::filesystem::path& p, std::unordered_map<std::string, std::string>& out, std::string& problem) {
  std::ifstream f(p);
  if (!f) {
    problem = "translation file not found: " + p.string();
    return false;
  }
  try {
    json j = json::parse(f);
    out.clear();
    flatten("", j, out);
    return true;
  } catch (const std::exception& e) {
    problem = "invalid translation file " + p.string() + ": " + e.what();
    return false;
  }
}

}  // namespace

std::vector<std::string> Translator::load(const std::string& dir, const std::string& lang) {
  std::vector<std::string> problems;
  std::string p;
  en_.clear();
  cur_.clear();
  lang_ = lang.empty() ? "en" : lang;
  if (!loadTable(std::filesystem::path(dir) / "en.json", en_, p)) problems.push_back(p);
  if (lang_ != "en" && !loadTable(std::filesystem::path(dir) / (lang_ + ".json"), cur_, p)) problems.push_back(p);
  if (lang_ == "en") cur_ = en_;
  for (auto& m : problems) log::warn("i18n", m);
  return problems;
}

bool Translator::has(std::string_view key) const {
  std::string k(key);
  return cur_.count(k) || en_.count(k);
}

std::string Translator::tr(std::string_view key, const std::vector<std::string>& args) const {
  std::string k(key);
  std::string text;
  if (auto it = cur_.find(k); it != cur_.end()) text = it->second;
  else if (auto e = en_.find(k); e != en_.end()) text = e->second;
  else return k;
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string ph = "{" + std::to_string(i) + "}";
    for (size_t pos = text.find(ph); pos != std::string::npos; pos = text.find(ph, pos + args[i].size()))
      text.replace(pos, ph.size(), args[i]);
  }
  return text;
}

}  // namespace jm::i18n
