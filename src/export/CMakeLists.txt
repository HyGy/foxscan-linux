# Mesh/point-cloud export (PLY, STL, OBJ, ASC) and Poisson meshing (task 08). The writers depend on Eigen only;
# meshing uses Open3D (CPU).
add_library(fox_export STATIC mesh.cpp io.cpp meshing.cpp mesh_ops.cpp factory_level.cpp)
target_include_directories(fox_export PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(fox_export PUBLIC jm_core Eigen3::Eigen PRIVATE Open3D::Open3D jm_settings)
