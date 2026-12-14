add_executable(test_export test_export.cpp test_mesh_ops.cpp)
target_link_libraries(test_export PRIVATE fox_export jm_settings Open3D::Open3D GTest::gtest_main)
target_compile_definitions(test_export PRIVATE JM_I18N_DIR="${CMAKE_SOURCE_DIR}/i18n"
                           JM_TEST_TMP_DIR="${CMAKE_BINARY_DIR}/test-tmp/export")
gtest_discover_tests(test_export DISCOVERY_TIMEOUT 60)

# Measurement tool (not run by ctest): Poisson meshing against analytic shapes.
add_executable(export_bench bench.cpp)
target_link_libraries(export_bench PRIVATE fox_export jm_settings Open3D::Open3D)
