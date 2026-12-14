add_executable(test_fusion test_fusion.cpp test_postscan.cpp test_turntable.cpp)
target_link_libraries(test_fusion PRIVATE fox_fusion fox_depth fox_calib opencv_imgcodecs opencv_imgproc GTest::gtest_main)
target_compile_definitions(test_fusion PRIVATE JM_FIXTURES_DIR="${CMAKE_SOURCE_DIR}/fixtures")
gtest_discover_tests(test_fusion DISCOVERY_TIMEOUT 60)
