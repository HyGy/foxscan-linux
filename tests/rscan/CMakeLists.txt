add_executable(test_rscan test_rscan.cpp)
target_link_libraries(test_rscan PRIVATE fox_rscan GTest::gtest_main)
target_compile_definitions(test_rscan PRIVATE
  JM_TEST_TMP_DIR="${CMAKE_BINARY_DIR}/test-tmp/rscan"
  JM_ORIG_DATA_DIR="${CMAKE_SOURCE_DIR}/docs/origjmstudio_data")
gtest_discover_tests(test_rscan DISCOVERY_TIMEOUT 60)
