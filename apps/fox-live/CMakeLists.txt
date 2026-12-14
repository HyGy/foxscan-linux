add_library(fox_live_core INTERFACE)
target_include_directories(fox_live_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(fox_live_core INTERFACE cxx_std_20)

add_executable(fox-live main.cpp)
target_link_libraries(fox-live PRIVATE fox_live_core fox_capture fox_depth fox_cloud jm_settings opencv_imgcodecs)
