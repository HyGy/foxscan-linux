# Each module lives in its own subdirectory with its own CMakeLists.txt (one static library per module);
# they are picked up automatically, so parallel tasks never need to edit this file.
add_library(jm_core STATIC core/version.cpp)
target_include_directories(jm_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(jm_core PUBLIC opencv_core Eigen3::Eigen)

file(GLOB JM_MODULE_LISTS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*/CMakeLists.txt")
foreach(list ${JM_MODULE_LISTS})
  get_filename_component(dir "${list}" DIRECTORY)
  add_subdirectory("${dir}")
endforeach()
