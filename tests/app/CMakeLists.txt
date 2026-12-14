add_executable(test_app test_app.cpp test_integration.cpp test_recorder.cpp test_view.cpp test_scan_options.cpp test_depth_histogram.cpp test_edit.cpp test_color_scanning.cpp test_pick_mesh.cpp test_plane_tool.cpp test_process.cpp)
target_link_libraries(test_app PRIVATE fox_app opencv_imgcodecs opencv_imgproc GTest::gtest_main)
target_include_directories(test_app PRIVATE ${CMAKE_SOURCE_DIR}/tests/fusion ${CMAKE_SOURCE_DIR}/tests/align)  # synthetic.h (ray-cast test scenes), synth.h (blob views)
target_compile_definitions(test_app PRIVATE JM_FIXTURES_DIR="${CMAKE_SOURCE_DIR}/fixtures" JM_I18N_DIR="${CMAKE_SOURCE_DIR}/i18n"
                           JM_TEST_TMP_DIR="${CMAKE_BINARY_DIR}/test-tmp/app")
gtest_discover_tests(test_app DISCOVERY_TIMEOUT 60)
