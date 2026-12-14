# Reader for factory JMStudio .rscan scan files (protobuf-style container, reverse engineered; see re/notes/rscan.md).
add_library(fox_rscan STATIC rscan.cpp)
target_include_directories(fox_rscan PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(fox_rscan PUBLIC jm_core opencv_core opencv_imgcodecs Eigen3::Eigen)
target_compile_features(fox_rscan PUBLIC cxx_std_20)
