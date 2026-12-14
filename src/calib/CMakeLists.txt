add_library(fox_calib STATIC calib.cpp)
target_include_directories(fox_calib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(fox_calib PUBLIC jm_core opencv_core PRIVATE opencv_calib3d opencv_imgproc)
