# fox-studio: Qt 6 scanning application in the look of the factory JMStudio (task 18). Logic lives in src/app (fox_app).
if(NOT Qt6_FOUND)
  message(STATUS "Qt6 Widgets/OpenGLWidgets not found: fox-studio is skipped")
  return()
endif()
set(CMAKE_AUTOMOC ON)
add_executable(fox-studio main.cpp main_window.cpp main_window_project.cpp main_window_edit.cpp main_window_mesh.cpp main_window_process.cpp main_window_processsmoke.cpp main_window_measure.cpp main_window_align.cpp main_window_alignsmoke.cpp align_panel.cpp main_window_meshsmoke.cpp main_window_table.cpp main_window_tablesmoke.cpp main_window_calib.cpp calib_dialog.cpp dialogs.cpp plane_panel.cpp main_window_planesmoke.cpp viewport.cpp overlays.cpp theme.cpp studio_scene.cpp)
target_link_libraries(fox-studio PRIVATE fox_app jm_settings Qt6::Widgets Qt6::OpenGLWidgets)
target_compile_definitions(fox-studio PRIVATE JM_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
