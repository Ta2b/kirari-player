# tiles_replay: the player's SPAN tiles (chain/run/upscale_tiles.cpp) and its whole-frame reuse
# (upscale_reuse.cpp) replayed on the processor, on the scene map drawn from carte_rejeu's NVOF flows. Outside
# the player, without a GPU or dependencies: the historical oracle of the flow in oracle/, no link to the
# product (the NVOF scene map and carte_rejeu are retired: oracle/ is a frozen copy, not the player's code).
#
#   cmake -S tools/bench/quality/tiles_replay -B build/tiles_replay -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/tiles_replay
cmake_minimum_required(VERSION 3.24)
project(tiles_replay LANGUAGES CXX)
set(KIRARI_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../../../../src")
add_executable(tiles_replay tiles_replay.cpp tile_anchor.cpp
               "${KIRARI_SRC}/chain/run/upscale_tiles.cpp" "${KIRARI_SRC}/chain/run/upscale_reuse.cpp"
               oracle/kernels/ref/scene_flow.cpp oracle/kernels/ref/scene_camera.cpp
               oracle/kernels/ref/scene_fit.cpp "${KIRARI_SRC}/kernels/ref/color.cpp"
               "${KIRARI_SRC}/kernels/ref/resample.cpp")
target_compile_features(tiles_replay PRIVATE cxx_std_23)
target_include_directories(tiles_replay PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/oracle" "${KIRARI_SRC}")
# upscale_reuse.h goes through gpu/backend.h, which requires the boundary fingerprint: nothing crosses a
# backend boundary here, a null value is enough.
target_compile_definitions(tiles_replay PRIVATE KIRARI_BOUNDARY_HASH=0ULL)
