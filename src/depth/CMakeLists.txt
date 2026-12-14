add_library(fox_depth STATIC oneshot.cpp)
target_include_directories(fox_depth PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(fox_depth PUBLIC fox_calib opencv_core PRIVATE opencv_imgproc opencv_calib3d)
