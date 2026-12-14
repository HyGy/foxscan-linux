add_executable(test_settings test_settings.cpp test_paths.cpp)
target_link_libraries(test_settings PRIVATE jm_settings GTest::gtest_main)
target_compile_definitions(test_settings PRIVATE JM_I18N_DIR="${CMAKE_SOURCE_DIR}/i18n")
gtest_discover_tests(test_settings)
