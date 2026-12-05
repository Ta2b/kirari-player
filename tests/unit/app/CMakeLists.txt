# La session se teste avec des doublures (écran, boîtes, horloge, thread gpu) ; la boucle
# complète avec les vrais threads source, audio (pilote SDL « dummy ») et subs, sur un
# clip généré à l'exécution par l'écrivain de clips des tests de media.
kirari_add_unit_tests(app
  SOURCES live_settings_test.cpp cadence_watch_test.cpp settings_persist_test.cpp settings_schema_test.cpp settings_rules_test.cpp chain_stats_test.cpp free_pacing_test.cpp look_loader_test.cpp present_stats_test.cpp tally_test.cpp config_home_test.cpp vrr_watch_test.cpp chain_shots_test.cpp chain_setup_test.cpp odd_geometry_test.cpp gmfss_fallback_test.cpp motion_cut_test.cpp episodes_test.cpp gpu_telemetry_test.cpp build_progress_test.cpp build_history_test.cpp chapters_test.cpp controls_test.cpp crash_dump_test.cpp problem_report_test.cpp overlay_hold_test.cpp interaction_yield_test.cpp aniskip_test.cpp discord_presence_test.cpp list_sync_test.cpp list_login_test.cpp motion_test.cpp next_card_test.cpp screenshot_files_test.cpp skip_offer_test.cpp theme_cache_test.cpp windows_hdr_test.cpp input_test.cpp home_idle_test.cpp logo_test.cpp recent_list_test.cpp close_watch_test.cpp single_instance_test.cpp pumped_task_test.cpp e2e_play_test.cpp decoder_options_test.cpp default_player_test.cpp legacy_dirs_test.cpp display_edid_test.cpp external_subtitles_test.cpp ed25519_test.cpp updater_test.cpp engine_switch_test.cpp engine_tools_test.cpp cuda_arch_test.cpp export_job_test.cpp export_sink_test.cpp first_run_test.cpp wizard_test.cpp machine_calibration_test.cpp machine_calibration_finer_test.cpp gpu_tier_test.cpp panel_size_test.cpp auto_bench_test.cpp bench_steps_test.cpp auto_config_test.cpp frame_latency_test.cpp model_choice_test.cpp anime4k_choice_test.cpp osd_text_test.cpp motion_model_test.cpp resume_test.cpp settings_test.cpp settings_gmfss_test.cpp interp_retired_test.cpp settings_applied_test.cpp settings_pages_test.cpp settings_history_test.cpp paths_test.cpp i18n_test.cpp span_variants_test.cpp fused_choice_test.cpp reserve_policy_test.cpp stage_rig.cpp tracks_test.cpp system_language_test.cpp upscale_stage_test.cpp measure_lane_stage_test.cpp span_early_stage_test.cpp upscale_reuse_test.cpp upscale_tiles_test.cpp upscale_stage_blame_test.cpp upscale_stage_drba_test.cpp upscale_stage_branches_test.cpp upscale_stage_gmfss_test.cpp upscale_stage_passes_test.cpp late_fate_stage_test.cpp temporal_stage_test.cpp temporal_fix_test.cpp smooth_stage_test.cpp span_warp_stage_test.cpp source_grade_stage_test.cpp present_level_test.cpp placebo_feedback_test.cpp window_size_test.cpp doubles.cpp options_test.cpp frame_queue_test.cpp pipeline_test.cpp rife_plan_test.cpp pair_marks_test.cpp ring_stage_test.cpp ring_watcher_test.cpp ring_interop_test.cpp compose_key_test.cpp session_period_test.cpp session_start_test.cpp session_test.cpp session_refusal_test.cpp stage_fallback_test.cpp sleep_watch_test.cpp after_gap_test.cpp session_seek_test.cpp session_watch_test.cpp loop_wait_test.cpp e2e_chain_test.cpp session_steps_test.cpp session_clock_test.cpp display_probe_test.cpp sleep_notice_test.cpp imgui_dirty_test.cpp panel_controls_test.cpp upscale_engine_test.cpp resource_usage_test.cpp update_state_unreadable_test.cpp relaunch_test.cpp kernel_verdict_test.cpp theme_middle_test.cpp

    anime_shots_test.cpp wayland_stamp_test.cpp look_v2_test.cpp cut_book_test.cpp shot_plan_test.cpp subtitle_queue_test.cpp sample_demand_test.cpp ui_fonts_test.cpp session_subtitles_test.cpp latest_writer_test.cpp video_rate_test.cpp wiring_test.cpp attached_fonts_test.cpp subtitle_lead_test.cpp edition_plan_test.cpp ../media/clip_writer.cpp bridges_test.cpp engine_space_test.cpp
  DEPS kirari::dep::ffmpeg kirari::dep::sdl3 kirari::dep::toml kirari::dep::imgui)
target_include_directories(kirari_app_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../media" "${CMAKE_CURRENT_SOURCE_DIR}/../lower")
target_sources(kirari_app_tests PRIVATE)
if(TARGET kirari_backend_cuda)
  target_compile_definitions(kirari_app_tests PRIVATE KIRARI_BACKEND_CUDA="$<TARGET_FILE:kirari_backend_cuda>")
  add_dependencies(kirari_app_tests kirari_backend_cuda)
else()
  target_compile_definitions(kirari_app_tests PRIVATE KIRARI_BACKEND_CUDA="")
endif()
if(TARGET kirari_backend_vulkan)
  target_compile_definitions(kirari_app_tests PRIVATE KIRARI_BACKEND_VULKAN="$<TARGET_FILE:kirari_backend_vulkan>")
  add_dependencies(kirari_app_tests kirari_backend_vulkan)
else()
  target_compile_definitions(kirari_app_tests PRIVATE KIRARI_BACKEND_VULKAN="")
endif()
target_compile_definitions(kirari_app_tests PRIVATE KIRARI_APP_SOURCE_DIR="${CMAKE_SOURCE_DIR}/src/app"
                                                    KIRARI_CHAIN_SOURCE_DIR="${CMAKE_SOURCE_DIR}/src/chain")
target_compile_definitions(kirari_app_tests PRIVATE KIRARI_MEDIA_CLIP_DIR="${CMAKE_CURRENT_BINARY_DIR}/clips")

# De bout en bout (P2.38) : le vrai lecteur, sous Vulkan logiciel et Xvfb (job lavapipe). Le cas Catch est caché
# ([.e2e]) : seul ce test le lance, hors des préréglages filtrés (Windows, macOS sans GPU).
target_compile_definitions(kirari_app_tests PRIVATE KIRARI_PLAYER_EXE="$<TARGET_FILE:kirari>")
add_dependencies(kirari_app_tests kirari)
# Le lecteur du build a déjà ses modules à côté de lui (kirari_local_modules).
add_test(NAME "app: ressources locales exactes du lecteur et des modules"
  COMMAND "${CMAKE_COMMAND}" "-Dstage_script=${PROJECT_SOURCE_DIR}/cmake/StageLocalAsset.cmake"
    "-Dwork=${CMAKE_CURRENT_BINARY_DIR}/stage-local-asset" -P "${CMAKE_CURRENT_SOURCE_DIR}/stage_local_asset_test.cmake")
add_test(NAME "e2e: lecture de bout en bout et scénarios de recette" COMMAND kirari_app_tests "[e2e]")
set_tests_properties("e2e: lecture de bout en bout et scénarios de recette" PROPERTIES TIMEOUT 400 RUN_SERIAL TRUE)


# L'anneau CUDA vers Vulkan et la dérivation du SPAN FP8 sur la vraie carte, cachés dans leur binaire (B40-02) :
# `ctest -L nvidia` (voir tests/CMakeLists.txt). Sans backend TensorRT construit, il n'y a rien à lancer.
if(TARGET kirari_backend_cuda)
  kirari_add_hardware_tests(kirari_app_tests nvidia 1800 ring_interop span_compat span_prepare span_prepare_reject)
endif()
