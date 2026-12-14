# fox_capture: V4L2 capture of the two Fox cameras (MJPEG decode via libjpeg-turbo, factory pairing).
find_package(PkgConfig REQUIRED)
pkg_check_modules(TURBOJPEG REQUIRED IMPORTED_TARGET libturbojpeg)
find_package(Threads REQUIRED)

add_library(fox_capture STATIC
  exposure.cpp pairing.cpp jpeg.cpp discovery.cpp v4l2_camera.cpp synth_b.cpp fox_capture.cpp)
# Include as <capture/xxx.h> (the src/ directory is the include root).
target_include_directories(fox_capture PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(fox_capture PUBLIC opencv_core PRIVATE opencv_imgproc PkgConfig::TURBOJPEG ${CMAKE_THREAD_LIBS_INIT})
