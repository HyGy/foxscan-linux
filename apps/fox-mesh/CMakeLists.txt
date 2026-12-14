add_executable(fox-mesh main.cpp)
target_link_libraries(fox-mesh PRIVATE fox_export fox_fusion jm_settings)
