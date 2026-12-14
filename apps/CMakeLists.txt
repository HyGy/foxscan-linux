
# Applications (apps/<app>/CMakeLists.txt) are picked up automatically.
file(GLOB JM_SUB_LISTS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*/CMakeLists.txt")
foreach(list ${JM_SUB_LISTS})
  get_filename_component(dir "${list}" DIRECTORY)
  add_subdirectory("${dir}")
endforeach()
