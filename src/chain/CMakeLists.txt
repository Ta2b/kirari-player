# chain_plan : le plan de la chaîne (ADR 0017) : moteurs, modèles, tailles et choix selon la source et la carte.
# Des règles pures, sans le lecteur : ni réglages de play.toml (ChainSettings seulement), ni textes de
# l'interface (app/play/ui/chain_labels.h).
kirari_add_module(chain_plan
  SOURCES
    plan/anime4k_choice.cpp plan/anime_shots.cpp plan/auto_config.cpp plan/chain_shape.cpp plan/cut_book.cpp
    plan/factor.cpp plan/fused_choice.cpp plan/gpu_facts.cpp plan/gpu_tier.cpp plan/hdr_output.cpp
    plan/interp_retired.cpp plan/model_choice.cpp plan/reserve_policy.cpp plan/shot_plan.cpp plan/work_size.cpp "${CMAKE_CURRENT_BINARY_DIR}/gpu_tiers_data.cpp"
  DEPS kirari::core kirari::core_types kirari::gpu kirari::kernels kirari::media kirari::render
  PRIVATE_DEPS kirari::core_log kirari::dep::toml)
# data/gpu_tiers.toml, embarqué octet pour octet (gpu_tier.h).
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/gpu_tiers_data.cpp"
  COMMAND "${CMAKE_COMMAND}" "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/gpu_tiers_data.cpp"
          "-DINPUT=${PROJECT_SOURCE_DIR}/data/gpu_tiers.toml" -DNAME=kGpuTiersToml -DNAMESPACE=kirari::app::play
          "-DHEADER=chain/plan/gpu_tier.h" -P "${PROJECT_SOURCE_DIR}/src/app/play/embed_text.cmake"
  DEPENDS "${PROJECT_SOURCE_DIR}/data/gpu_tiers.toml" "${PROJECT_SOURCE_DIR}/src/app/play/embed_text.cmake"
  COMMENT "Embarque data/gpu_tiers.toml"
  VERBATIM)

# chain_run : les étages image par image (agrandissement, stabilisation, interpolation, anneau), sans le
# lecteur : ce qu'ils échangent avec lui passe par les types de chain/ et core/.
kirari_add_module(chain_run
  SOURCES
    run/pair_marks.cpp run/rife_plan.cpp run/ring_stage.cpp run/ring_watcher.cpp run/temporal_window.cpp
    run/upscale_ahead.cpp run/upscale_drba.cpp run/upscale_early.cpp run/upscale_fate.cpp
    run/upscale_gmfss.cpp run/upscale_half.cpp run/upscale_late.cpp run/upscale_motion.cpp
    run/upscale_reuse.cpp run/upscale_shot.cpp run/upscale_smooth.cpp run/upscale_span.cpp
    run/upscale_stage.cpp run/upscale_start.cpp run/upscale_temporal.cpp run/upscale_tiles.cpp
  DEPS kirari::chain_plan kirari::core kirari::core_types kirari::gpu kirari::kernels kirari::prepare
  PRIVATE_DEPS kirari::core_log kirari::core_os)
