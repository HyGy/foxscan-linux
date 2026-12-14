# Settings, logging and i18n. nlohmann/json (single header, see JM_NLOHMANN_JSON_VERSION in the root CMakeLists.txt)
# is vendored by scripts/third_party.sh and used privately; no public header exposes it.
set(JM_NLOHMANN_DIR "${JM_THIRD_PARTY}/nlohmann")
if(NOT EXISTS "${JM_NLOHMANN_DIR}/json.hpp")
  message(FATAL_ERROR "nlohmann/json ${JM_NLOHMANN_JSON_VERSION} missing: run scripts/third_party.sh")
endif()
add_library(jm_settings STATIC settings.cpp log.cpp i18n.cpp paths.cpp)
# Headers are included as "settings/<name>.h" (the parent src/ directory is exported like for jm_core).
target_include_directories(jm_settings PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_include_directories(jm_settings SYSTEM PRIVATE "${JM_THIRD_PARTY}")  # <nlohmann/json.hpp>
target_compile_features(jm_settings PUBLIC cxx_std_20)
