add_executable(fox-depth-coverage main.cpp)
target_link_libraries(fox-depth-coverage PRIVATE fox_depth fox_fusion opencv_imgcodecs)
