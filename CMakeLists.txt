cmake_minimum_required(VERSION 3.24)

# ---- Pinned third-party versions (single place; bump here only) ----
set(JM_OPENCV_VERSION  "4.14.0")
set(JM_OPEN3D_VERSION  "0.20.0")
set(JM_GTEST_VERSION   "1.18.0")
set(JM_NLOHMANN_JSON_VERSION "3.12.0")
set(JM_QT_MIN_VERSION  "6.4")  # system Qt 6 (apps/fox-studio); optional: the app is skipped when Qt is not found

project(jmstudio LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)

set(JM_THIRD_PARTY "${CMAKE_SOURCE_DIR}/third_party")

# OpenCV: built locally by scripts/third_party.sh (core, imgproc, calib3d, imgcodecs; static).
find_package(OpenCV ${JM_OPENCV_VERSION} EXACT REQUIRED CONFIG
  COMPONENTS core imgproc calib3d imgcodecs
  PATHS "${JM_THIRD_PARTY}/opencv" PATH_SUFFIXES lib/cmake/opencv4 NO_DEFAULT_PATH)

# Open3D: official prebuilt C++ package (CUDA, cxx11 ABI); CUDA libraries are linked statically inside it.
find_package(Open3D ${JM_OPEN3D_VERSION} EXACT REQUIRED CONFIG
  PATHS "${JM_THIRD_PARTY}/open3d" PATH_SUFFIXES lib/cmake/Open3D NO_DEFAULT_PATH)

# Eigen: the system package is used for our own code.
find_package(Eigen3 REQUIRED NO_MODULE)

# Qt 6 (system package): only apps/fox-studio uses it; without Qt that app is skipped.
find_package(Qt6 ${JM_QT_MIN_VERSION} QUIET COMPONENTS Widgets OpenGLWidgets)

enable_testing()
add_subdirectory(src)
add_subdirectory(apps)
add_subdirectory(tests)
