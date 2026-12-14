add_executable(fox-calib-download main.cpp)
target_link_libraries(fox-calib-download PRIVATE fox_cloud)
target_compile_definitions(fox-calib-download PRIVATE JM_I18N_DIR="${CMAKE_SOURCE_DIR}/i18n"
                           JM_DEFAULT_LOCAL_CONFIG="${CMAKE_SOURCE_DIR}/config/local.json")
