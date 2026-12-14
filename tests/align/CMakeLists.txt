add_executable(test_align test_align.cpp)
target_link_libraries(test_align PRIVATE fox_align jm_settings GTest::gtest_main)
target_compile_definitions(test_align PRIVATE JM_I18N_DIR="${CMAKE_SOURCE_DIR}/i18n"
                           JM_ROOT_DIR="${CMAKE_SOURCE_DIR}")
gtest_discover_tests(test_align DISCOVERY_TIMEOUT 60)

# Measurement tool (not run by ctest): success rate / accuracy / time on synthetic views.
add_executable(align_bench bench.cpp)
target_link_libraries(align_bench PRIVATE fox_align jm_settings)
