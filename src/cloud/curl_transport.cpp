#include <curl/curl.h>

#include <mutex>

#include "cloud/transport.h"

namespace jm::cloud {
namespace {

struct Ctx {
  const TransferControl* ctl;
  HttpResponse* out;
  bool tooBig = false;
};

size_t onWrite(char* p, size_t sz, size_t n, void* user) {
  auto* c = static_cast<Ctx*>(user);
  size_t bytes = sz * n;
  if (c->out->body.size() + bytes > c->ctl->maxBodyBytes) {
    c->tooBig = true;
    return 0;  // aborts the transfer
  }
  c->out->body.append(p, bytes);
  return bytes;
}

int onProgress(void* user, curl_off_t total, curl_off_t now, curl_off_t, curl_off_t) {
  auto* c = static_cast<Ctx*>(user);
  if (c->ctl->progress) c->ctl->progress(uint64_t(now), uint64_t(total));
  if (c->ctl->cancelled && c->ctl->cancelled()) {
    c->out->cancelled = true;
    return 1;
  }
  return 0;
}

}  // namespace

HttpResponse CurlTransport::perform(const HttpRequest& req, const TransferControl& ctl) {
  HttpResponse out;
  static std::once_flag once;
  std::call_once(once, [] { curl_global_init(CURL_GLOBAL_DEFAULT); });
  CURL* h = curl_easy_init();
  if (!h) {
    out.transportError = "curl_easy_init failed";
    return out;
  }
  curl_slist* hdrs = nullptr;
  for (const auto& [k, v] : req.headers) hdrs = curl_slist_append(hdrs, (k + ": " + v).c_str());
  Ctx ctx{&ctl, &out};
  curl_easy_setopt(h, CURLOPT_URL, req.url.c_str());
  curl_easy_setopt(h, CURLOPT_HTTPHEADER, hdrs);
  curl_easy_setopt(h, CURLOPT_USERAGENT, "foxscan-linux");
  curl_easy_setopt(h, CURLOPT_PROTOCOLS_STR, "https");
  curl_easy_setopt(h, CURLOPT_FOLLOWLOCATION, 0L);
  curl_easy_setopt(h, CURLOPT_CONNECTTIMEOUT, 10L);
  curl_easy_setopt(h, CURLOPT_TIMEOUT, long(ctl.timeoutSec));
  curl_easy_setopt(h, CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(h, CURLOPT_WRITEFUNCTION, onWrite);
  curl_easy_setopt(h, CURLOPT_WRITEDATA, &ctx);
  curl_easy_setopt(h, CURLOPT_NOPROGRESS, 0L);
  curl_easy_setopt(h, CURLOPT_XFERINFOFUNCTION, onProgress);
  curl_easy_setopt(h, CURLOPT_XFERINFODATA, &ctx);
  if (req.method == "POST") {
    curl_easy_setopt(h, CURLOPT_POST, 1L);
    curl_easy_setopt(h, CURLOPT_POSTFIELDS, req.body.c_str());
    curl_easy_setopt(h, CURLOPT_POSTFIELDSIZE_LARGE, curl_off_t(req.body.size()));
  }
  CURLcode rc = curl_easy_perform(h);
  if (rc == CURLE_OK) {
    long st = 0;
    curl_easy_getinfo(h, CURLINFO_RESPONSE_CODE, &st);
    out.status = int(st);
  } else if (out.cancelled) {
    out.transportError = "cancelled";
  } else if (ctx.tooBig) {
    out.transportError = "response too large";
  } else {
    out.transportError = curl_easy_strerror(rc);
  }
  curl_slist_free_all(hdrs);
  curl_easy_cleanup(h);
  return out;
}

}  // namespace jm::cloud
