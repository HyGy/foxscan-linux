// MD5 (RFC 1321). Used only for the vendor request signature; not for security purposes.
#pragma once
#include <string>
#include <string_view>

namespace jm::cloud {

// Lower-case hex digest (32 characters).
std::string md5Hex(std::string_view data);

}  // namespace jm::cloud
