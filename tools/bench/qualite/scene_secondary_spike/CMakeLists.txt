# Essais CPU autonomes ; aucun backend GPU ni défaut du lecteur n'est activé.
cmake_minimum_required(VERSION 3.24)
project(scene_secondary_spike LANGUAGES CXX)
set(KIRARI_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../../../../src")
add_library(scene_secondary_ref STATIC
  "${KIRARI_SRC}/kernels/ref/scene_flow.cpp"
  "${KIRARI_SRC}/kernels/ref/scene_fit.cpp"
  "${KIRARI_SRC}/kernels/ref/scene_camera.cpp"
  "${KIRARI_SRC}/kernels/ref/scene_secondary.cpp"
  "${KIRARI_SRC}/kernels/ref/color.cpp"
  "${KIRARI_SRC}/kernels/ref/resample.cpp")
target_compile_features(scene_secondary_ref PUBLIC cxx_std_23)
target_include_directories(scene_secondary_ref PUBLIC "${KIRARI_SRC}")
add_executable(scene_secondary_spike spike.cpp)
target_link_libraries(scene_secondary_spike PRIVATE scene_secondary_ref)
add_executable(scene_secondary_replay ref_replay.cpp "${KIRARI_SRC}/app/play/layer_plan.cpp")
target_link_libraries(scene_secondary_replay PRIVATE scene_secondary_ref)
