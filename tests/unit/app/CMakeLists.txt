# The session is tested with doubles (screen, boxes, clock, gpu thread); the full loop with the real source,
# audio (SDL "dummy" driver) and subs threads, on a clip generated at run time by the media tests' clip
# writer.
kirari_add_unit_tests(app
  # One file per line, sorted: two branches that each add a test rarely meet on the same line.
  SOURCES
    ../media/clip_writer.cpp
    after_gap_test.cpp
    anime4k_choice_test.cpp
    anime_shots_test.cpp
    aniskip_test.cpp
    attached_fonts_test.cpp
    auto_bench_test.cpp
    auto_config_test.cpp
    bar_layout_test.cpp
    bench_steps_test.cpp
    bridges_test.cpp
    build_history_test.cpp
    build_progress_test.cpp
    cadence_watch_test.cpp
    calibration_offer_test.cpp
    card_advice_test.cpp
    chain_end_test.cpp
    chain_setup_test.cpp
    chain_shots_test.cpp
    chain_stats_test.cpp
    chapters_test.cpp
    close_watch_test.cpp
    compose_key_test.cpp
    config_home_test.cpp
    console_test.cpp
    controls_test.cpp
    crash_dump_test.cpp
    cuda_arch_test.cpp
    cuda_loss_test.cpp
    decoder_options_test.cpp
    default_player_test.cpp
    discord_presence_test.cpp
    display_edid_test.cpp
    display_probe_test.cpp
    doubles.cpp
    disk_question_test.cpp
    drop_check_test.cpp
    e2e_chain_test.cpp
    e2e_play_test.cpp
    ed25519_test.cpp
    edition_plan_test.cpp
    ellipsis_test.cpp
    engine_build_test.cpp
    engine_queue_test.cpp
    engine_space_test.cpp
    engine_switch_test.cpp
    engine_tools_test.cpp
    episode_name_test.cpp
    episode_search_test.cpp
    episodes_test.cpp
    export_checks_test.cpp
    export_events_test.cpp
    export_grade_test.cpp
    export_job_test.cpp
    export_sink_test.cpp
    external_subtitles_test.cpp
    first_run_test.cpp
    font_families_test.cpp
    frame_area_test.cpp
    frame_latency_test.cpp
    frame_queue_test.cpp
    free_pacing_test.cpp
    fused_choice_test.cpp
    gpu_telemetry_test.cpp
    gpu_tier_test.cpp
    graded_outputs_test.cpp
    home_display_test.cpp
    glass_plan_test.cpp
    home_idle_test.cpp
    hover_ink_test.cpp
    i18n_test.cpp
    imgui_dirty_test.cpp
    input_test.cpp
    interaction_yield_test.cpp
    interp_retired_test.cpp
    kernel_verdict_test.cpp
    late_fate_stage_test.cpp
    latest_writer_test.cpp
    launch_data_test.cpp
    linux_hdr_test.cpp
    list_login_test.cpp
    list_sync_test.cpp
    list_queue_store_test.cpp
    list_tracker_test.cpp
    list_numbering_test.cpp
    live_settings_test.cpp
    loading_settings_test.cpp
    log_console_test.cpp
    logo_test.cpp
    look_v2_test.cpp
    loop_wait_test.cpp
    machine_calibration_finer_test.cpp
    machine_calibration_test.cpp
    model_choice_test.cpp
    loop_watch_test.cpp
    motion_cut_test.cpp bar_trim_test.cpp
    motion_model_test.cpp
    motion_test.cpp
    next_card_test.cpp
    next_preview_test.cpp
    odd_geometry_test.cpp
    opened_together_test.cpp
    options_test.cpp
    osd_text_test.cpp
    output_announcement_test.cpp
    overlay_hold_test.cpp
    pair_marks_test.cpp
    panel_controls_test.cpp
    panel_size_test.cpp
    paths_test.cpp
    pipeline_test.cpp
    placebo_color_test.cpp
    placebo_feedback_test.cpp
    placebo_peak_test.cpp
    placebo_ring_test.cpp
    placebo_screen_test.cpp
    playback_hdr_test.cpp
    played_time_test.cpp
    player_ui_test.cpp
    present_level_test.cpp
    present_stats_test.cpp
    present_watch_test.cpp
    private_file_test.cpp
    problem_report_test.cpp
    published_files_test.cpp
    pumped_task_test.cpp
    recent_list_test.cpp
    relaunch_test.cpp
    render_faults_test.cpp
    resource_usage_test.cpp
    resume_test.cpp
    rife_plan_test.cpp
    ring_interop_test.cpp
    ring_stage_test.cpp
    ring_watcher_test.cpp
    sample_demand_test.cpp
    screenshot_files_test.cpp
    screenshot_saver_test.cpp
    semaphore_wait_test.cpp
    series_card_test.cpp
    series_match_test.cpp
    session_clock_test.cpp
    session_period_test.cpp
    session_refusal_test.cpp
    session_seek_test.cpp
    session_start_test.cpp
    session_steps_test.cpp
    session_subtitles_test.cpp
    session_end_test.cpp
    session_test.cpp
    session_watch_test.cpp
    settings_applied_test.cpp
    settings_clicks_test.cpp
    settings_export_test.cpp
    settings_gmfss_test.cpp
    settings_history_test.cpp
    settings_layout_test.cpp
    settings_pages_test.cpp
    settings_panel_test.cpp
    settings_persist_test.cpp
    settings_rules_test.cpp
    settings_schema_test.cpp
    settings_test.cpp
    show_errors_test.cpp
    single_instance_test.cpp
    skip_offer_test.cpp
    sleep_notice_test.cpp
    sleep_watch_test.cpp
    smooth_stage_test.cpp
    source_grade_stage_test.cpp
    source_resize_test.cpp
    span_early_stage_test.cpp
    span_variants_test.cpp
    span_warp_stage_test.cpp
    stage_fallback_test.cpp
    stage_rig.cpp
    subtitle_lead_test.cpp
    subtitle_link_test.cpp
    subtitle_queue_test.cpp
    subtitle_sync_test.cpp
    system_language_test.cpp
    tally_test.cpp
    temporal_fix_test.cpp
    temporal_stage_test.cpp
    theme_cache_test.cpp
    theme_middle_test.cpp
    told_once_test.cpp
    tracks_test.cpp
    tsv_store_test.cpp
    ui_fonts_test.cpp
    ui_theme_test.cpp
    unix_socket_test.cpp
    update_install_test.cpp
    update_outcome_test.cpp
    update_state_unreadable_test.cpp
    update_swap_test.cpp
    updater_test.cpp
    upscale_engine_test.cpp
    upscale_grain_test.cpp
    upscale_reuse_test.cpp
    upscale_stage_blame_test.cpp
    upscale_stage_branches_test.cpp
    upscale_stage_drba_test.cpp
    upscale_stage_gmfss_test.cpp
    upscale_stage_passes_test.cpp
    upscale_stage_test.cpp
    upscale_tiles_test.cpp
    user_keys_test.cpp
    verdict_judge_test.cpp
    vrr_watch_test.cpp
    wayland_stamp_test.cpp
    web_query_test.cpp
    window_size_test.cpp
    wiring_test.cpp
    wizard_screens_test.cpp
    wizard_test.cpp
  DEPS kirari::dep::ffmpeg kirari::dep::sdl3 kirari::dep::toml kirari::dep::imgui)
target_include_directories(kirari_app_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../media" "${CMAKE_CURRENT_SOURCE_DIR}/../lower")
target_sources(kirari_app_tests PRIVATE verdict_key_test.cpp chain_verdict_test.cpp verdict_probes_test.cpp)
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
                                                    KIRARI_CHAIN_SOURCE_DIR="${CMAKE_SOURCE_DIR}/src/chain"
                                                    KIRARI_PUBLISHED_FILES="${CMAKE_CURRENT_SOURCE_DIR}/published")
target_sources(kirari_app_tests PRIVATE theme_finder_test.cpp)  # on clips, like the pipeline
target_compile_definitions(kirari_app_tests PRIVATE KIRARI_MEDIA_CLIP_DIR="${CMAKE_CURRENT_BINARY_DIR}/clips")

# End to end: the real player, under software Vulkan and Xvfb (lavapipe job). The Catch case is hidden
# ([.e2e]): only the "e2e: " tests below run it, outside the filtered presets (Windows, macOS without a GPU).
target_compile_definitions(kirari_app_tests PRIVATE KIRARI_PLAYER_EXE="$<TARGET_FILE:kirari>")
add_dependencies(kirari_app_tests kirari)
# The build's player already has its modules next to it (kirari_local_modules).
add_test(NAME "app: exact local resources of the player and modules"
  COMMAND "${CMAKE_COMMAND}" "-Dstage_script=${PROJECT_SOURCE_DIR}/cmake/StageLocalAsset.cmake"
    "-Dwork=${CMAKE_CURRENT_BINARY_DIR}/stage-local-asset" -P "${CMAKE_CURRENT_SOURCE_DIR}/stage_local_asset_test.cmake")
# One ctest test per scenario: a single test for all of them hid every failure after the first in the summary.
catch_discover_tests(kirari_app_tests TEST_SPEC "[e2e]" TEST_PREFIX "e2e: " DISCOVERY_MODE PRE_TEST
                     PROPERTIES TIMEOUT 400 RUN_SERIAL TRUE)


# The CUDA to Vulkan ring on the real card, hidden in its binary: `ctest -L nvidia` (see
# tests/CMakeLists.txt). Without a built CUDA backend, there is nothing to run.
if(TARGET kirari_backend_cuda)
  kirari_add_hardware_tests(kirari_app_tests nvidia 1800 ring_interop)
endif()
