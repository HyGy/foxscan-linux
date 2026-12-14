// HTTP transport abstraction (injectable; the real one is libcurl, tests use a fake).
#pragma once
#include <cstdint>
#include <functional>
#include <string>

#include "cloud/request.h"

namespace jm::cloud {

struct TransferControl {
  int timeoutSec = 30;                // whole transfer
  uint64_t maxBodyBytes = 16u << 20;  // larger answers abort the transfer
  std::function<bool()> cancelled;    // polled during the transfer; true aborts it
  std::function<void(uint64_t done, uint64_t total)> progress;  // total 0 = unknown
};

struct HttpResponse {
  int status = 0;  // 0 = no HTTP answer (see transportError / cancelled)
  std::string body;
  std::string transportError;  // English, for the log (connect/timeout/TLS/size problems)
  bool cancelled = false;
};

class IHttpTransport {
 public:
  virtual ~IHttpTransport() = default;
  // Must not throw. Redirects are not followed; only https is allowed.
  virtual HttpResponse perform(const HttpRequest& req, const TransferControl& ctl) = 0;
};

// libcurl implementation (TLS peer verification on).
class CurlTransport : public IHttpTransport {
 public:
  HttpResponse perform(const HttpRequest& req, const TransferControl& ctl) override;
};

}  // namespace jm::cloud
