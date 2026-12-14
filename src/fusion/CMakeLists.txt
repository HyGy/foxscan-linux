add_library(fox_fusion STATIC frame.cpp features.cpp icp.cpp fusion.cpp posegraph.cpp turntable.cpp)
target_include_directories(fox_fusion PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(fox_fusion PUBLIC opencv_core opencv_features2d Eigen3::Eigen PRIVATE fox_depth opencv_imgproc
                      Open3D::Open3D)

# AVX2 + FMA build of the descriptor distance kernel, chosen at run time after a CPU check (generic code otherwise).
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-mavx2 -mfma" JM_COMPILER_HAS_AVX2)
if(JM_COMPILER_HAS_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_sources(fox_fusion PRIVATE match_kernel_avx2.cpp)
  set_source_files_properties(match_kernel_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  target_compile_definitions(fox_fusion PRIVATE JM_FUSION_AVX2)
endif()
