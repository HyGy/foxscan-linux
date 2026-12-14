# Application logic of fox-scan (task 07): session state machine, worker pipeline, background tasks, messages.
# No GUI dependency, so it is testable without a display.
add_library(fox_app STATIC session.cpp task_runner.cpp messages.cpp frame_source.cpp engine.cpp engine_edit.cpp engine_noise.cpp engine_table.cpp table_flow.cpp edit_ops.cpp live_view.cpp view_orient.cpp raw_recorder.cpp export_task.cpp mesh_set.cpp pick.cpp plane_tool.cpp gpu.cpp align_task.cpp depth_histogram.cpp process_task.cpp)
target_include_directories(fox_app PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(fox_app PUBLIC fox_capture fox_depth fox_fusion fox_export fox_project fox_align fox_cloud jm_settings fox_live_core
                      opencv_imgcodecs opencv_imgproc Eigen3::Eigen)
target_compile_features(fox_app PUBLIC cxx_std_20)
