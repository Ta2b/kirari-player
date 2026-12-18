# tuiles_rejeu: the player's SPAN tiles (chain/run/upscale_tiles.cpp) and its whole-frame reuse
# (upscale_reuse.cpp) replayed on the processor, on the scene map drawn from carte_rejeu's NVOF flows. Outside
# the player, without a GPU or dependencies: the historical oracle of the flow in oracle/, no link to the
# product.
#
#   cmake -S tools/bench/qualite/tuiles_rejeu -B build/tuiles_rejeu -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/tuiles_rejeu
cmake_minimum_required(VERSION 3.24)
project(tuiles_rejeu LANGUAGES CXX)
set(KIRARI_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../../../../src")
add_executable(tuiles_rejeu tuiles_rejeu.cpp ancre_tuiles.cpp
               "${KIRARI_SRC}/chain/run/upscale_tiles.cpp" "${KIRARI_SRC}/chain/run/upscale_reuse.cpp"
               oracle/kernels/ref/scene_flow.cpp oracle/kernels/ref/scene_camera.cpp
               oracle/kernels/ref/scene_fit.cpp "${KIRARI_SRC}/kernels/ref/color.cpp"
               "${KIRARI_SRC}/kernels/ref/resample.cpp")
target_compile_features(tuiles_rejeu PRIVATE cxx_std_23)
target_include_directories(tuiles_rejeu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/oracle" "${KIRARI_SRC}")
# upscale_reuse.h goes through gpu/backend.h, which requires the boundary fingerprint: nothing crosses a
# backend boundary here, a null value is enough.
target_compile_definitions(tuiles_rejeu PRIVATE KIRARI_BOUNDARY_HASH=0ULL)
