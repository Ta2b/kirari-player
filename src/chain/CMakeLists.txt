# chain_plan: the chain plan: engines, models, sizes and choices according to the source and the card. Pure
# rules, without the player: neither play.toml settings (ChainSettings only) nor interface texts
# (app/play/ui/chain_labels.h).
kirari_add_module(chain_plan
  SOURCES
    plan/anime4k_choice.cpp plan/anime_shots.cpp plan/auto_config.cpp plan/chain_shape.cpp plan/cut_book.cpp
    plan/factor.cpp plan/fused_choice.cpp plan/gpu_facts.cpp plan/gpu_tier.cpp plan/hdr_output.cpp
    plan/interp_retired.cpp plan/model_choice.cpp plan/shot_plan.cpp plan/work_size.cpp "${CMAKE_CURRENT_BINARY_DIR}/gpu_tiers_data.cpp"
  DEPS kirari::core kirari::core_types kirari::kernels kirari::media kirari::render
  PRIVATE_DEPS kirari::core_log kirari::dep::toml)
# data/gpu_tiers.toml, embedded byte for byte (gpu_tier.h).
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/gpu_tiers_data.cpp"
  COMMAND "${CMAKE_COMMAND}" "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/gpu_tiers_data.cpp"
          "-DINPUT=${PROJECT_SOURCE_DIR}/data/gpu_tiers.toml" -DNAME=kGpuTiersToml -DNAMESPACE=kirari::app::play
          "-DHEADER=chain/plan/gpu_tier.h" -P "${PROJECT_SOURCE_DIR}/src/app/play/embed_text.cmake"
  DEPENDS "${PROJECT_SOURCE_DIR}/data/gpu_tiers.toml" "${PROJECT_SOURCE_DIR}/src/app/play/embed_text.cmake"
  COMMENT "Embeds data/gpu_tiers.toml"
  VERBATIM)

# chain_run: the per-frame stages (upscaling, stabilization, interpolation, ring), without the player: what
# they exchange with it goes through the types of chain/ and core/.
kirari_add_module(chain_run
  SOURCES
    run/host_waits.cpp run/pair_marks.cpp run/rife_plan.cpp run/ring_stage.cpp run/slot_writer.cpp run/temporal_window.cpp
    run/upscale_ahead.cpp run/upscale_analysis.cpp run/upscale_pairs.cpp run/upscale_drba.cpp run/upscale_early.cpp run/upscale_fate.cpp
    run/upscale_gmfss.cpp run/upscale_grid.cpp run/upscale_motion.cpp
    run/upscale_reuse.cpp run/upscale_rife.cpp run/upscale_shot.cpp run/upscale_smooth.cpp run/upscale_span.cpp
    run/upscale_stage.cpp run/upscale_start.cpp run/upscale_temporal.cpp run/upscale_tiles.cpp run/upscale_warp.cpp
  DEPS kirari::chain_plan kirari::core kirari::core_types kirari::gpu kirari::kernels kirari::onnx
  PRIVATE_DEPS kirari::core_log kirari::core_os)
