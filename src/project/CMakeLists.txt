# Project save / load (task 15): JSON manifest (nlohmann/json, private) + binary frame files. GUI independent.
add_library(fox_project STATIC project.cpp)
target_include_directories(fox_project PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_include_directories(fox_project SYSTEM PRIVATE "${JM_THIRD_PARTY}")  # <nlohmann/json.hpp>
target_link_libraries(fox_project PUBLIC fox_export jm_core opencv_core Eigen3::Eigen)
target_compile_features(fox_project PUBLIC cxx_std_20)
