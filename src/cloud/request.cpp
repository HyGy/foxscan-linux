#include "cloud/request.h"

#include <cctype>

#include <nlohmann/json.hpp>

#include "cloud/md5.h"

namespace jm::cloud {

bool isValidSn(const std::string& sn) {
  if (sn.empty() || sn.size() > 32) return false;
  for (unsigned char c : sn)
    if (!(std::isalnum(c) || c == '_' || c == '-')) return false;
  return true;
}

std::string computeSign(const std::string& sn, const std::string& key) { return md5Hex(md5Hex(sn + key)); }

HttpRequest buildFindRequest(const std::string& sn, const std::string& key, const std::string& baseUrl) {
  std::string base = baseUrl;
  while (!base.empty() && base.back() == '/') base.pop_back();
  HttpRequest r;
  r.method = "POST";
  r.url = base + "/v2/swift/calibration/find";
  // Same bytes as QJsonDocument::toJson(Indented): 4-space indent and a trailing newline.
  r.body = nlohmann::json{{"sn", sn}}.dump(4) + "\n";
  r.headers = {{"Content-Type", "application/json"}, {"sn", sn}, {"sign", computeSign(sn, key)}};
  return r;
}

HttpRequest buildDownloadRequest(const std::string& uploadUrl, const std::string& key) {
  HttpRequest r;
  r.method = "GET";
  r.url = uploadUrl;
  r.headers = {{"Content-Type", "application/octet-stream"}, {"sn", "1"}, {"sign", computeSign("1", key)}};
  return r;
}

std::string describeRequest(const HttpRequest& r) {
  std::string s = r.method + " " + r.url + "\n";
  for (const auto& [k, v] : r.headers) s += k + ": " + (k == "sign" ? std::string("***") : v) + "\n";
  if (!r.body.empty()) s += "\n" + r.body;
  return s;
}

namespace {
Error err(std::string key, std::vector<std::string> args, std::string detail) {
  return Error{std::move(key), std::move(args), std::move(detail)};
}
std::string clip(std::string s) {
  if (s.size() > 200) s.resize(200);
  return s;
}
}  // namespace

FindResponse parseFindResponse(int httpStatus, const std::string& body) {
  FindResponse out;
  if (httpStatus != 200) {
    out.error = err("error.cloud.http", {std::to_string(httpStatus)}, "find: HTTP " + std::to_string(httpStatus));
    return out;
  }
  nlohmann::json j = nlohmann::json::parse(body, nullptr, false);
  if (j.is_discarded() || !j.is_object()) {
    out.error = err("error.cloud.badResponse", {}, "find: response is not a JSON object");
    return out;
  }
  // The server sends code as the string "200"; accept a number too.
  std::string code;
  if (j.contains("code")) {
    if (j["code"].is_string()) code = j["code"].get<std::string>();
    else if (j["code"].is_number_integer()) code = std::to_string(j["code"].get<long long>());
  }
  if (code != "200") {
    std::string msg = j.contains("msg") && j["msg"].is_string() ? clip(j["msg"].get<std::string>()) : "";
    out.error = err("error.cloud.serverCode", {code.empty() ? "?" : clip(code), msg}, "find: server code " + code);
    return out;
  }
  const auto data = j.contains("data") ? j["data"] : nlohmann::json();
  if (!data.is_object() || !data.contains("uploadUrl") || !data["uploadUrl"].is_string() ||
      data["uploadUrl"].get<std::string>().empty()) {
    out.error = err("error.cloud.notFound", {}, "find: no uploadUrl in response");
    return out;
  }
  out.uploadUrl = data["uploadUrl"].get<std::string>();
  if (out.uploadUrl.rfind("https://", 0) != 0) {
    out.uploadUrl.clear();
    out.error = err("error.cloud.badResponse", {}, "find: uploadUrl is not https");
    return out;
  }
  if (data.contains("sn") && data["sn"].is_string()) out.sn = clip(data["sn"].get<std::string>());
  return out;
}

}  // namespace jm::cloud
