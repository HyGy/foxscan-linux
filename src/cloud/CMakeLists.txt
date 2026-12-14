# Calibration download (task 09): request building/signing, response parsing, HTTP transport (libcurl), cache.
# nlohmann/json is vendored (see src/settings/CMakeLists.txt) and used privately.
set(JM_NLOHMANN_DIR "${JM_THIRD_PARTY}/nlohmann")
if(NOT EXISTS "${JM_NLOHMANN_DIR}/json.hpp")
  message(FATAL_ERROR "nlohmann/json ${JM_NLOHMANN_JSON_VERSION} missing: run scripts/third_party.sh")
endif()
find_package(CURL REQUIRED)  # system libcurl4-openssl-dev
add_library(fox_cloud STATIC md5.cpp request.cpp store.cpp downloader.cpp curl_transport.cpp)
target_include_directories(fox_cloud PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_include_directories(fox_cloud SYSTEM PRIVATE "${JM_THIRD_PARTY}")  # <nlohmann/json.hpp>
target_link_libraries(fox_cloud PUBLIC fox_calib jm_settings PRIVATE CURL::libcurl)
target_compile_features(fox_cloud PUBLIC cxx_std_20)
