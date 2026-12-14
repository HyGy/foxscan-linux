set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
add_subdirectory("${JM_THIRD_PARTY}/src-gtest" "${CMAKE_BINARY_DIR}/gtest" EXCLUDE_FROM_ALL)
include(GoogleTest)

# OpenCV + Eigen only (no Open3D, so it stays fast and independent).
add_executable(test_deps test_deps.cpp)
target_link_libraries(test_deps PRIVATE jm_core opencv_imgcodecs opencv_imgproc opencv_calib3d GTest::gtest_main)
target_compile_definitions(test_deps PRIVATE JM_FIXTURES_DIR="${CMAKE_SOURCE_DIR}/fixtures")
gtest_discover_tests(test_deps)

# Open3D (CUDA) smoke test.
add_executable(test_open3d test_open3d.cpp)
target_link_libraries(test_open3d PRIVATE Open3D::Open3D GTest::gtest_main)
gtest_discover_tests(test_open3d)

# Module tests (tests/<module>/CMakeLists.txt) are picked up automatically.
file(GLOB JM_SUB_LISTS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*/CMakeLists.txt")
foreach(list ${JM_SUB_LISTS})
  get_filename_component(dir "${list}" DIRECTORY)
  add_subdirectory("${dir}")
endforeach()
