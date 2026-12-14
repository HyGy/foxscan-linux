// Pure request building / response parsing for the vendor calibration service
// (scheme: re/notes/calibration_download.md, reference: tools/fetch_calib.py).
//
// Step 1: POST <base>/v2/swift/calibration/find, JSON {"sn": SN}, headers sn + sign.
// Step 2: GET data.uploadUrl, headers sn="1" + sign computed from "1".
// sign = md5hex(md5hex(sn + KEY)); only the SN is ever sent. The key is never stored in a request description.
#pragma once
#include <string>
#include <utility>
#include <vector>

namespace jm::cloud {

inline constexpr const char* kDefaultBaseUrl = "https://sw.3dyunzhan.com";
inline constexpr const char* kChineseBaseUrl = "https://swcn.3dyunzhan.com";  // official "ChineseServer" setting

struct HttpRequest {
  std::string method;  // "GET" | "POST"
  std::string url;
  std::vector<std::pair<std::string, std::string>> headers;
  std::string body;
};

// Common error value: empty key == success. `key` is an i18n key (i18n/<lang>.json) with positional `args`;
// `detail` is English text for the log only.
struct Error {
  std::string key;
  std::vector<std::string> args;
  std::string detail;
  explicit operator bool() const { return !key.empty(); }
};

// A serial number is used in file names and sent to the server: only [A-Za-z0-9_-], 1..32 characters.
bool isValidSn(const std::string& sn);

// md5hex(md5hex(sn + key)).
std::string computeSign(const std::string& sn, const std::string& key);

// The two requests. The base URL must not end with '/' (a trailing one is stripped; the official client's
// resulting "//v2/..." answers 404). Preconditions (valid SN, non-empty key) are checked by the caller.
HttpRequest buildFindRequest(const std::string& sn, const std::string& key, const std::string& baseUrl);
HttpRequest buildDownloadRequest(const std::string& uploadUrl, const std::string& key);

// Human-readable description for dry-run/log output: the `sign` header value is replaced by "***".
std::string describeRequest(const HttpRequest& r);

struct FindResponse {
  Error error;
  std::string uploadUrl;
  std::string sn;  // data.sn echoed by the server (informational)
};
// Parses the step-1 answer. A non-200 HTTP status, an unparsable body, a code other than 200 or a missing /
// non-https uploadUrl yield an error.
FindResponse parseFindResponse(int httpStatus, const std::string& body);

}  // namespace jm::cloud
