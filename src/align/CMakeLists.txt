# Alignment of several scans (task 14): FPFH + RANSAC global registration, point-to-plane ICP, landmark alignment,
# optional pose graph. GUI-independent, CPU only.
add_library(fox_align STATIC align.cpp)
target_include_directories(fox_align PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(fox_align PUBLIC fox_export Eigen3::Eigen PRIVATE Open3D::Open3D jm_settings)
