add_executable(test_live test_live.cpp)
target_link_libraries(test_live PRIVATE fox_live_core GTest::gtest_main)
gtest_discover_tests(test_live)
