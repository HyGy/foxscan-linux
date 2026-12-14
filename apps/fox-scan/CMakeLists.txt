# fox-scan: the scanning application (Open3D GUI, task 07). The logic lives in src/app (fox_app).
add_executable(fox-scan main.cpp scan_window.cpp)
target_link_libraries(fox-scan PRIVATE fox_app jm_settings Open3D::Open3D)
target_compile_definitions(fox-scan PRIVATE JM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
                           JM_OPEN3D_RESOURCES="${JM_THIRD_PARTY}/open3d/share/resources")
