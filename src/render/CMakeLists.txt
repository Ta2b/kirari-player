# render: libplacebo composition, grade, subtitles, OSD; offscreen for export. In the vertical slice: the HDR
# grade (embedded mpv hooks, decide_grade), which the app/play display puts on OUTPUT.
kirari_add_module(render
  SOURCES cube_lut.cpp display_model.cpp anime4k.cpp film_grain.cpp flash_dim.cpp grade.cpp grade_curve.cpp grade_params.cpp graded_scale.cpp look_table.cpp output_tune.cpp sharpen.cpp "${CMAKE_CURRENT_BINARY_DIR}/render_shaders.cpp"
          "${CMAKE_CURRENT_BINARY_DIR}/anime4k_shaders.cpp"
  DEPS kirari::core kirari::dep::placebo)

# The grade's mpv hooks are embedded in the library, byte for byte. The grade: its parameters
# (anime-hdr-params.hook), then its per-pixel pass (anime-hdr-anime.hook); then the look and the true black.
set(render_hooks
  "${CMAKE_CURRENT_SOURCE_DIR}/shaders/anime-hdr-params.hook"
  "${CMAKE_CURRENT_SOURCE_DIR}/shaders/anime-hdr-anime.hook"
  "${CMAKE_CURRENT_SOURCE_DIR}/shaders/anime-hdr-look.hook"
  "${CMAKE_CURRENT_SOURCE_DIR}/shaders/anime-hdr-black.hook"
  "${CMAKE_CURRENT_SOURCE_DIR}/shaders/sharpen.hook")
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/render_shaders.cpp"
  COMMAND "${CMAKE_COMMAND}" "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/render_shaders.cpp"
          "-DINPUTS=${render_hooks}" -P "${CMAKE_CURRENT_SOURCE_DIR}/embed_shaders.cmake"
  DEPENDS ${render_hooks} "${CMAKE_CURRENT_SOURCE_DIR}/embed_shaders.cmake"
  COMMENT "Embeds the grade hooks"
  VERBATIM)

# Anime4K's shaders (render/anime4k.h), copied as is from upstream into third_party/anime4k: embedded
# separately, with their header (render/anime4k_shaders.h).
set(anime4k_dir "${CMAKE_SOURCE_DIR}/third_party/anime4k/glsl")
set(anime4k_shaders
  "${anime4k_dir}/Restore/Anime4K_Clamp_Highlights.glsl"
  "${anime4k_dir}/Restore/Anime4K_Restore_CNN_M.glsl"
  "${anime4k_dir}/Restore/Anime4K_Restore_CNN_Soft_M.glsl"
  "${anime4k_dir}/Restore/Anime4K_Restore_CNN_VL.glsl"
  "${anime4k_dir}/Restore/Anime4K_Restore_CNN_Soft_VL.glsl"
  "${anime4k_dir}/Upscale/Anime4K_Upscale_CNN_x2_M.glsl"
  "${anime4k_dir}/Upscale/Anime4K_Upscale_CNN_x2_VL.glsl"
  "${anime4k_dir}/Upscale+Denoise/Anime4K_Upscale_Denoise_CNN_x2_M.glsl"
  "${anime4k_dir}/Upscale+Denoise/Anime4K_Upscale_Denoise_CNN_x2_VL.glsl")
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/anime4k_shaders.cpp"
  COMMAND "${CMAKE_COMMAND}" "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/anime4k_shaders.cpp"
          "-DINPUTS=${anime4k_shaders}" "-DHEADER=render/anime4k_shaders.h"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/embed_shaders.cmake"
  DEPENDS ${anime4k_shaders} "${CMAKE_CURRENT_SOURCE_DIR}/embed_shaders.cmake"
  COMMENT "Embeds the Anime4K shaders"
  VERBATIM)
