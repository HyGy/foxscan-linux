add_executable(test_cloud test_cloud.cpp)
target_link_libraries(test_cloud PRIVATE fox_cloud GTest::gtest_main)
gtest_discover_tests(test_cloud)
target_compile_definitions(test_cloud PRIVATE JM_ORIG_DATA_DIR="${CMAKE_SOURCE_DIR}/docs/origjmstudio_data")
