add_executable(fox-replay main.cpp)
target_link_libraries(fox-replay PRIVATE fox_capture fox_fusion fox_depth fox_calib fox_cloud fox_live_core jm_settings fox_capture
                      opencv_imgcodecs)
