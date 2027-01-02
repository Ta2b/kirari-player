# app: SDL3 loop, commands, interface state. Creates the threads and depends on all the modules, never the
# reverse. core_log: app alone installs the log sinks (install_log_sinks), from main.
#
# play/: the "kirari play" vertical slice (main thread session, wiring of the source, gpu, audio and subs
# threads, master audio clock).
kirari_add_module(app
  SOURCES
    # player/: the process and its threads (launch, options, wiring, loop)
    play/player/after_gap.cpp play/player/bench_env.cpp play/player/bridges.cpp play/player/crash_dump.cpp play/player/drop_check.cpp play/player/episode_search.cpp play/player/gpu_profile_out.cpp
    play/player/card_clock.cpp play/player/gpu_telemetry.cpp play/player/gpu_counters.cpp play/player/latest_writer.cpp play/player/launch_data.cpp
    play/player/mapped_file.cpp play/player/opened_together.cpp play/player/options.cpp play/player/options_usage.cpp play/player/pipeline.cpp
    play/player/player.cpp play/player/player_after.cpp play/player/list_notices.cpp play/player/player_engines.cpp
    play/player/player_machine.cpp play/player/player_notices.cpp play/player/player_probe.cpp
    play/player/chain_teardown.cpp play/player/loop_watch.cpp play/player/player_run.cpp play/player/player_screenshots.cpp play/player/problem_report.cpp play/player/pumped_task.cpp
    play/player/relaunch_args.cpp play/player/relaunch_target.cpp play/player/resource_usage.cpp
    play/player/modal_repaint.cpp play/player/session_end.cpp play/player/single_instance.cpp
    play/player/sleep_notice.cpp play/player/sleep_watch.cpp play/player/subtitle_add.cpp
    play/player/wiring.cpp
    # session/: playback as seen from the main thread (frames, presentation, tracks, inputs)
    play/session/cadence_watch.cpp play/session/chapters.cpp play/session/edition_plan.cpp
    play/session/episodes.cpp play/session/external_subtitles.cpp play/session/frame_queue.cpp
    play/session/frame_stats.cpp play/session/input.cpp play/session/loop_wait.cpp play/session/osd_text.cpp
    play/session/present_stats.cpp play/session/tally.cpp play/session/present_watch.cpp play/session/resume.cpp
    play/session/scripted_input.cpp play/session/session.cpp play/session/session_display.cpp
    play/session/session_osd.cpp play/session/session_steps.cpp play/session/session_subtitles.cpp
    play/session/subtitle_fonts.cpp play/session/subtitle_lead.cpp play/session/subtitle_queue.cpp
    play/session/anilist.cpp play/session/animethemes.cpp play/session/aniskip.cpp play/session/series_lookup.cpp play/session/series_match.cpp play/session/series_folders.cpp play/session/list_sync.cpp play/session/list_accounts.cpp play/session/list_login.cpp play/session/list_client.cpp play/session/list_tracker.cpp play/session/list_news.cpp play/session/list_send.cpp play/session/list_numbering.cpp play/session/anilist_parts.cpp play/session/list_queue.cpp play/session/list_queue_store.cpp play/session/played_time.cpp play/session/list_login_job.cpp play/session/discord_presence.cpp play/session/episode_name.cpp play/session/extra_name.cpp play/session/theme_cache.cpp play/session/theme_finder.cpp play/session/theme_search.cpp play/session/tsv_store.cpp play/session/audio_read.cpp play/session/subtitle_link.cpp play/session/subtitle_sync.cpp play/session/tracks.cpp play/session/user_keys.cpp "${CMAKE_CURRENT_BINARY_DIR}/gandhi_sans_bold.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}/gandhi_sans_bold_italic.cpp" "${CMAKE_CURRENT_BINARY_DIR}/gandhi_sans_italic.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}/gandhi_sans_regular.cpp"
    # ui/menu, screen, player, engines: what surrounds the chain plan (src/chain, kirari::chain_plan)
    play/ui/menu/card_advice.cpp play/ui/menu/chain_choices.cpp
    play/ui/menu/host_choices.cpp play/screen/host_facts.cpp play/screen/windows_display.cpp play/screen/windows_hdr.cpp
    play/screen/playback_hdr.cpp play/screen/kwin_hdr.cpp play/screen/mutter_hdr.cpp
    play/player/model_lookup.cpp play/engines/motion_model.cpp
    # live/: the chain inside the player (opening, switching, fallbacks, motion guard, statistics)
    play/live/chain.cpp play/live/chain_gmfss.cpp
    play/live/chain_hdr.cpp play/live/chain_retreat.cpp play/live/chain_rife.cpp
    play/live/chain_setup.cpp play/live/chain_verdict.cpp play/live/chain_facts.cpp play/live/chain_shot_plan.cpp play/live/chain_shots.cpp
    play/live/chain_stats.cpp play/live/chain_temporal.cpp play/live/chain_upscaler.cpp
    play/live/bar_trim.cpp play/live/motion_cut.cpp play/live/stage_fallback.cpp
    # screen/: the screen (libplacebo, Wayland, physical display, VRR)
    play/screen/display_contract.cpp play/screen/display_edid.cpp play/screen/display_follow.cpp
    play/screen/display_gpu.cpp play/screen/display_probe.cpp play/screen/look_catalog.cpp
    play/screen/graded_outputs.cpp play/screen/output_announcement.cpp play/screen/placebo_cache.cpp play/screen/placebo_feedback.cpp
    play/screen/placebo_color.cpp play/screen/placebo_grade.cpp play/screen/placebo_peak.cpp
    play/screen/dirty_rects.cpp play/screen/glass_pass.cpp play/screen/glass_plan.cpp
    play/screen/placebo_imgui.cpp play/screen/placebo_offscreen.cpp play/screen/placebo_open.cpp
    play/screen/placebo_overlays.cpp play/screen/placebo_present.cpp play/screen/placebo_ring.cpp
    play/screen/placebo_screen.cpp play/screen/placebo_snapshot.cpp play/screen/placebo_source_grade.cpp
    play/screen/placebo_wayland.cpp play/screen/ring_watcher.cpp play/screen/system_peak.cpp play/screen/vulkan_share.cpp
    play/screen/wayland_activation.cpp play/screen/wayland_output.cpp play/screen/window_vrr.cpp
    # ui/: what is drawn (controls, home screen, wizard, visible errors)
    play/ui/build_progress.cpp play/ui/build_history.cpp play/ui/chain_labels.cpp play/ui/chain_notices.cpp play/ui/controls.cpp play/ui/bar_layout.cpp play/ui/ellipsis.cpp play/ui/controls_draw.cpp play/ui/controls_icons.cpp play/ui/theme.cpp play/ui/motion.cpp play/ui/window_motion.cpp play/ui/window_tip.cpp play/ui/hover_ink.cpp play/ui/button_motion.cpp
    play/ui/engine_screen.cpp play/ui/first_run.cpp play/ui/first_run_wizard.cpp play/ui/screen_frame.cpp play/ui/wizard_screens.cpp play/ui/calibration_run.cpp play/ui/calibration_screen.cpp play/ui/file_pick.cpp play/ui/home_screen.cpp play/ui/update_screen.cpp
    play/ui/home_display.cpp play/ui/home_recent.cpp play/ui/series_heading.cpp play/ui/loading_settings.cpp play/ui/logo.cpp play/ui/recent_list.cpp play/ui/card_button.cpp play/ui/next_card.cpp play/ui/series_card.cpp play/ui/next_preview.cpp play/ui/preview_texture.cpp play/ui/seek_previews.cpp play/ui/skip_offer.cpp play/ui/calibration_view.cpp play/ui/ui.cpp play/ui/font_loader.cpp play/ui/ui_fonts.cpp play/ui/log_console.cpp
    play/ui/wizard.cpp "${CMAKE_CURRENT_BINARY_DIR}/ui_font_data.cpp" "${CMAKE_CURRENT_BINARY_DIR}/logo_data.cpp"
    play/ui/theme_designs.cpp play/ui/theme_icons.cpp play/ui/glass_shape.cpp play/ui/glass_windows.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/theme_fonts_Inter.cpp" "${CMAKE_CURRENT_BINARY_DIR}/theme_fonts_InterBold.cpp" "${CMAKE_CURRENT_BINARY_DIR}/theme_fonts_Roboto.cpp" "${CMAKE_CURRENT_BINARY_DIR}/theme_fonts_Geist.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}/theme_fonts_Figtree.cpp" "${CMAKE_CURRENT_BINARY_DIR}/theme_fonts_NotoSans.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}/theme_icons_fluent.cpp" "${CMAKE_CURRENT_BINARY_DIR}/theme_icons_material.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}/theme_icons_minimal.cpp" "${CMAKE_CURRENT_BINARY_DIR}/theme_icons_adwaita.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}/theme_icons_salon.cpp" "${CMAKE_CURRENT_BINARY_DIR}/theme_icons_glass.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}/theme_icons_breeze.cpp"
    # ui/home/: the home page of each theme
    play/ui/home/home_page.cpp play/ui/home/home_stills.cpp play/ui/home/home_fluent.cpp play/ui/home/home_material.cpp
    play/ui/home/home_minimal.cpp play/ui/home/home_adwaita.cpp play/ui/home/home_classic.cpp play/ui/home/home_salon.cpp play/ui/home/home_glass.cpp
    play/ui/home/home_breeze.cpp
    # ui/overlay/: the playback bar of each theme
    play/ui/overlay/acts.cpp play/ui/overlay/overlay.cpp play/ui/overlay/parts.cpp
    play/ui/overlay/picture_menu.cpp play/ui/overlay/track_menu.cpp
    play/ui/overlay/classic.cpp play/ui/overlay/fluent.cpp play/ui/overlay/material.cpp play/ui/overlay/minimal.cpp
    play/ui/overlay/adwaita.cpp play/ui/overlay/salon.cpp play/ui/overlay/breeze.cpp play/ui/overlay/macos.cpp play/ui/overlay/glass.cpp
    # ui/menu/: the settings menu
    play/ui/menu/close_button.cpp play/ui/menu/color_field.cpp play/ui/menu/font_field.cpp play/ui/menu/panel_size.cpp
    play/ui/menu/panel_choice.cpp play/ui/menu/panel_fields.cpp play/ui/menu/panel_rows.cpp play/ui/menu/panel_tip.cpp play/ui/menu/panel_toggle.cpp
    play/ui/menu/settings_calibration.cpp
    play/ui/menu/settings_chain_tabs.cpp play/ui/menu/settings_color_tabs.cpp play/ui/menu/settings_engines.cpp
    play/ui/menu/settings_export.cpp play/ui/menu/settings_history.cpp play/ui/menu/settings_languages.cpp
    play/ui/menu/settings_layout.cpp play/ui/menu/settings_strips.cpp play/ui/menu/strip_parts.cpp play/ui/menu/settings_subtitles.cpp play/ui/menu/settings_online.cpp
    play/ui/menu/settings_motion_tab.cpp play/ui/menu/settings_pages.cpp play/ui/menu/settings_panel.cpp
    play/ui/menu/settings_sound.cpp play/ui/menu/settings_system.cpp play/ui/menu/settings_upscale_engine.cpp
    # i18n/: the translations
    play/i18n/i18n.cpp play/i18n/i18n_fr.cpp play/i18n/i18n_fr_image.cpp play/i18n/i18n_fr_menu.cpp
    play/i18n/i18n_fr_messages.cpp play/i18n/i18n_fr_settings.cpp play/i18n/i18n_fr_sound.cpp
    play/i18n/i18n_fr_stats.cpp play/i18n/i18n_fr_system.cpp play/i18n/i18n_fr_visible.cpp
    play/i18n/i18n_fr_wizard.cpp play/i18n/system_language.cpp
    # settings/: play.toml and the folders
    play/settings/data_dirs.cpp play/settings/invalid_copies.cpp play/settings/notices.cpp
    play/settings/settings.cpp play/settings/settings_changes.cpp play/settings/settings_schema.cpp
    play/settings/settings_merge.cpp play/settings/settings_options.cpp play/settings/settings_toml.cpp
    play/settings/settings_toml_lenient.cpp
    # engines/: installing, building and deriving the engines
    play/engines/backend_library.cpp play/engines/derived_model.cpp play/engines/drba_model.cpp
    play/engines/engine_build.cpp play/engines/cuda_loss.cpp play/engines/cuda_arch.cpp play/engines/nvidia_generations.cpp
   
    play/engines/engine_switch.cpp play/engines/engine_tools.cpp
    play/engines/gmfss_model.cpp
    play/engines/kernel_verdict.cpp play/engines/span_variants.cpp play/engines/temporal_fix_model.cpp
    play/engines/verdict_judge.cpp play/engines/verdict_probes.cpp
    # bench/: the calibration
    play/bench/auto_bench.cpp play/bench/auto_bench_run.cpp play/bench/bench_events.cpp play/bench/bench_steps.cpp
    play/bench/calibration_offer.cpp play/bench/machine_calibration.cpp
    # export/: the export
    play/export/export_checks.cpp play/export/export_events.cpp play/export/export_grade.cpp play/export/export_job.cpp play/export/export_run.cpp play/export/export_sink.cpp play/export/screenshot_files.cpp play/export/screenshot_saver.cpp
    play/export/placebo_export.cpp play/export/placebo_export_vulkan.cpp
    # system/: default player, installed fonts and updates
    play/system/config_home.cpp play/system/font_families.cpp play/system/sd_bus.cpp play/system/console.cpp play/system/default_player.cpp play/system/mime_names.cpp play/system/mimeapps.cpp play/system/player_registry.cpp play/system/ed25519.cpp play/system/json_scan.cpp play/system/unix_socket.cpp play/system/discord_ipc.cpp play/system/web_query.cpp play/system/private_file.cpp play/system/loopback_http.cpp play/system/update_thread.cpp play/system/updater.cpp
    play/system/updater_state.cpp play/system/update_install.cpp play/system/update_swap.cpp
    play/system/update_selftest.cpp play/system/update_trial.cpp
    play/system/update_record.cpp play/system/update_outcome.cpp
  DEPS kirari::chain_plan kirari::chain_run kirari::core kirari::kernels kirari::core_log kirari::core_os kirari::media kirari::gpu kirari::gpu_span_fp8 kirari::gpu_span_fp8_onnx kirari::onnx kirari::audio kirari::subs
       kirari::render kirari::export
  PRIVATE_DEPS kirari::av kirari::dep::ffmpeg kirari::dep::placebo kirari::dep::sdl3 kirari::dep::spdlog kirari::dep::vulkan
               kirari::dep::imgui kirari::dep::toml ${CMAKE_DL_LIBS})
# The interface font (ui_fonts.h), embedded byte for byte.
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/ui_font_data.cpp"
  COMMAND "${CMAKE_COMMAND}" "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/ui_font_data.cpp"
          "-DINPUT=${PROJECT_SOURCE_DIR}/third_party/inter/Inter-Regular.ttf" -DNAME=kUiFontTtf
          -DNAMESPACE=kirari::app::play "-DHEADER=app/play/ui/ui_fonts.h" -P "${CMAKE_CURRENT_SOURCE_DIR}/play/embed_text.cmake"
  DEPENDS "${PROJECT_SOURCE_DIR}/third_party/inter/Inter-Regular.ttf" "${CMAKE_CURRENT_SOURCE_DIR}/play/embed_text.cmake"
  COMMENT "Embeds third_party/inter/Inter-Regular.ttf"
  VERBATIM)
# The fonts and the icons of the themes (theme_fonts.h), embedded byte for byte.
foreach(kirari_font IN ITEMS "fonts;Inter;kFontInterTitles" "fonts;InterBold;kFontInterBold" "fonts;Roboto;kFontRoboto" "fonts;Geist;kFontGeist" "fonts;Figtree;kFontFigtree"
                             "fonts;NotoSans;kFontNotoSans" "icons;fluent;kIconsFluent" "icons;material;kIconsMaterial"
                             "icons;minimal;kIconsMinimal" "icons;adwaita;kIconsAdwaita" "icons;salon;kIconsSalon"
                             "icons;glass;kIconsGlass" "icons;breeze;kIconsBreeze")
  list(GET kirari_font 0 kirari_kind)
  list(GET kirari_font 1 kirari_file)
  list(GET kirari_font 2 kirari_name)
  add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/theme_${kirari_kind}_${kirari_file}.cpp"
    COMMAND "${CMAKE_COMMAND}" "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/theme_${kirari_kind}_${kirari_file}.cpp"
            "-DINPUT=${PROJECT_SOURCE_DIR}/third_party/theme-${kirari_kind}/${kirari_file}.ttf" -DNAME=${kirari_name}
            -DNAMESPACE=kirari::app::play "-DHEADER=app/play/ui/theme_fonts.h"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/play/embed_text.cmake"
    DEPENDS "${PROJECT_SOURCE_DIR}/third_party/theme-${kirari_kind}/${kirari_file}.ttf"
            "${CMAKE_CURRENT_SOURCE_DIR}/play/embed_text.cmake"
    COMMENT "Embeds third_party/theme-${kirari_kind}/${kirari_file}.ttf"
    VERBATIM)
endforeach()
# The home screen logo (logo.h), embedded byte for byte.
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/logo_data.cpp"
  COMMAND "${CMAKE_COMMAND}" "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/logo_data.cpp"
          "-DINPUT=${PROJECT_SOURCE_DIR}/tools/release/linux/kirari.png" -DNAME=kLogoPng
          -DNAMESPACE=kirari::app::play "-DHEADER=app/play/ui/logo.h" -P "${CMAKE_CURRENT_SOURCE_DIR}/play/embed_text.cmake"
  DEPENDS "${PROJECT_SOURCE_DIR}/tools/release/linux/kirari.png" "${CMAKE_CURRENT_SOURCE_DIR}/play/embed_text.cmake"
  COMMENT "Embeds tools/release/linux/kirari.png"
  VERBATIM)
# The subtitle font (subtitle_fonts.h), its four styles embedded byte for byte.
foreach(kirari_style IN ITEMS "regular;Regular" "italic;Italic" "bold;Bold" "bold_italic;BoldItalic")
  list(GET kirari_style 0 kirari_file)
  list(GET kirari_style 1 kirari_name)
  add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/gandhi_sans_${kirari_file}.cpp"
    COMMAND "${CMAKE_COMMAND}" "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/gandhi_sans_${kirari_file}.cpp"
            "-DINPUT=${PROJECT_SOURCE_DIR}/third_party/gandhi-sans/GandhiSans-${kirari_name}.otf"
            -DNAME=kGandhiSans${kirari_name} -DNAMESPACE=kirari::app::play "-DHEADER=app/play/session/subtitle_fonts.h"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/play/embed_text.cmake"
    DEPENDS "${PROJECT_SOURCE_DIR}/third_party/gandhi-sans/GandhiSans-${kirari_name}.otf"
            "${CMAKE_CURRENT_SOURCE_DIR}/play/embed_text.cmake"
    COMMENT "Embeds third_party/gandhi-sans/GandhiSans-${kirari_name}.otf"
    VERBATIM)
endforeach()
# The displays' EDID under Windows (display_edid.cpp): SetupAPI. The registry and SHChangeNotify of the
# registration as default player (player_registry.cpp): advapi32 and shell32. The crash minidumps
# (crash_dump.cpp): dbghelp. The MyAnimeList sign-in return on 127.0.0.1 (loopback_http.cpp): ws2_32. The
# list of installed fonts (font_families.cpp): gdi32.
if(APPLE)
  target_link_libraries(kirari_app PRIVATE "-framework IOKit")  # the announcement of sleep (sleep_notice.cpp)
endif()
if(WIN32)
  target_link_libraries(kirari_app PRIVATE setupapi dxgi pdh advapi32 gdi32 shell32 shlwapi winmm user32 dbghelp winhttp ole32 ws2_32)
endif()
# wp_presentation (placebo_wayland.cpp) and xdg_activation_v1 (wayland_activation.cpp): the protocols' client
# code, produced by wayland-scanner from third_party/wayland-protocols/.
if(TARGET kirari::dep::wayland)
  set(kirari_wl_dir "${CMAKE_CURRENT_BINARY_DIR}/wayland")
  set(kirari_wl_code "")
  set(kirari_wl_headers "")
  foreach(kirari_wl_name IN ITEMS presentation-time xdg-activation-v1)
    set(kirari_wl_xml "${PROJECT_SOURCE_DIR}/third_party/wayland-protocols/${kirari_wl_name}.xml")
    add_custom_command(
      OUTPUT "${kirari_wl_dir}/${kirari_wl_name}-client.h" "${kirari_wl_dir}/${kirari_wl_name}-protocol.c"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${kirari_wl_dir}"
      COMMAND "${KIRARI_WAYLAND_SCANNER}" client-header "${kirari_wl_xml}" "${kirari_wl_dir}/${kirari_wl_name}-client.h"
      COMMAND "${KIRARI_WAYLAND_SCANNER}" private-code "${kirari_wl_xml}" "${kirari_wl_dir}/${kirari_wl_name}-protocol.c"
      DEPENDS "${kirari_wl_xml}"
      COMMENT "wayland-scanner : ${kirari_wl_name}"
      VERBATIM)
    list(APPEND kirari_wl_code "${kirari_wl_dir}/${kirari_wl_name}-protocol.c")
    list(APPEND kirari_wl_headers "${kirari_wl_dir}/${kirari_wl_name}-client.h")
  endforeach()
  add_library(kirari_wayland_presentation STATIC ${kirari_wl_code})
  set_target_properties(kirari_wayland_presentation PROPERTIES LINKER_LANGUAGE C POSITION_INDEPENDENT_CODE ON)
  target_include_directories(kirari_wayland_presentation SYSTEM PUBLIC "${kirari_wl_dir}")
  target_link_libraries(kirari_wayland_presentation PUBLIC kirari::dep::wayland)
  target_sources(kirari_app PRIVATE ${kirari_wl_headers})
  target_link_libraries(kirari_app PRIVATE kirari_wayland_presentation)
  target_compile_definitions(kirari_app PRIVATE KIRARI_WITH_WAYLAND_PRESENTATION=1)
endif()
# Interface font: the desktop's through fontconfig when it is there, otherwise ImGui's.
if(TARGET kirari::dep::fontconfig)
  target_link_libraries(kirari_app PRIVATE kirari::dep::fontconfig)
  target_compile_definitions(kirari_app PRIVATE KIRARI_WITH_FONTCONFIG=1)
endif()

# The version, the releases repository and the updates' public key (updater.h); the key is given at
# configuration time (-DKIRARI_UPDATE_PUBKEY=<64 hexadecimal digits> for another key). The matching private
# key lives outside the repository, on the signing machine.
set(KIRARI_UPDATE_PUBKEY "c09703350d91e8a6ebdb815bf27ec8b662e301c954aed52568da164258d45088" CACHE STRING "Ed25519 public key (hexadecimal) of the updates")
# The backup key: a manifest signed by it is trusted too, and may revoke the active one (revoked_keys). Its
# private key stays offline, never in the CI.
set(KIRARI_UPDATE_PUBKEY_BACKUP "5300ff802baa8ad547045edf4a02bf469e5837cc7ae7eee1b39980c876880e2a" CACHE STRING "Backup Ed25519 public key (hexadecimal) of the updates")
# The keys are 64-digit hexadecimal strings, brought to lower case: the player compares them with those the
# manifests revoke, written in lower case. The backup key may stay empty.
foreach(kirari_key_var KIRARI_UPDATE_PUBKEY KIRARI_UPDATE_PUBKEY_BACKUP)
  string(TOLOWER "${${kirari_key_var}}" ${kirari_key_var})
  if(${kirari_key_var} AND NOT ${kirari_key_var} MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "${kirari_key_var}: 64 hexadecimal digits expected")
  endif()
  string(LENGTH "${${kirari_key_var}}" kirari_key_length)
  if(kirari_key_length AND NOT kirari_key_length EQUAL 64)
    message(FATAL_ERROR "${kirari_key_var}: 64 hexadecimal digits expected, ${kirari_key_length} received")
  endif()
endforeach()
# The default releases repository comes from tools/release/versions.env, the only source for the workflows and
# the packaging scripts.
file(STRINGS "${PROJECT_SOURCE_DIR}/tools/release/versions.env" kirari_release_repo_line REGEX "^KIRARI_RELEASE_REPO=")
# A change to versions.env redoes the configuration: otherwise, the binary would keep the old repository.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/tools/release/versions.env")
string(REGEX REPLACE "^KIRARI_RELEASE_REPO=" "" kirari_release_repo_default "${kirari_release_repo_line}")
if(NOT kirari_release_repo_default)
  message(FATAL_ERROR "KIRARI_RELEASE_REPO missing from tools/release/versions.env")
endif()
set(KIRARI_RELEASE_REPO "${kirari_release_repo_default}" CACHE STRING "GitHub repository of the releases")
# The tag's pre-release suffix ("-rc.1"), set by the release CI: the binary then reports the same version as
# the tag. Empty for a final release and outside the CI.
set(KIRARI_VERSION_SUFFIX "" CACHE STRING "Pre-release suffix of the version (-rc.N), taken from the tag")
if(KIRARI_VERSION_SUFFIX AND NOT KIRARI_VERSION_SUFFIX MATCHES "^-[0-9A-Za-z.]+$")
  message(FATAL_ERROR "KIRARI_VERSION_SUFFIX \"${KIRARI_VERSION_SUFFIX}\": -<letters, digits, dots> expected")
endif()
# On the only two sources that read them: set on kirari_app, a version change recompiled its 230 units.
set_property(SOURCE play/system/updater.cpp APPEND PROPERTY COMPILE_DEFINITIONS
             KIRARI_VERSION="${PROJECT_VERSION}${KIRARI_VERSION_SUFFIX}"
             KIRARI_RELEASE_REPO="${KIRARI_RELEASE_REPO}"
             KIRARI_UPDATE_PUBKEY="${KIRARI_UPDATE_PUBKEY}"
             KIRARI_UPDATE_PUBKEY_BACKUP="${KIRARI_UPDATE_PUBKEY_BACKUP}")
set_property(SOURCE play/player/problem_report.cpp APPEND PROPERTY COMPILE_DEFINITIONS
             KIRARI_SYSTEM_LIBS="${KIRARI_SYSTEM_LIBS_TEXT}")

# kirari: the executable. The CUDA and Vulkan backends are looked for next to it, then in the build tree when
# they are built there (CUDA: KIRARI_WITH_CUDA).
add_executable(kirari main.cpp)
# Windows: a windowed application, without the console a double click opened for an instant (the player seemed
# to open twice). main() stays the entry point; from a terminal, leave_lone_console() takes its console back.
if(WIN32)
  target_sources(kirari PRIVATE kirari.rc)
  set_target_properties(kirari PROPERTIES WIN32_EXECUTABLE TRUE)
  if(MSVC)
    target_link_options(kirari PRIVATE /ENTRY:mainCRTStartup)
  endif()
endif()
target_link_libraries(kirari PRIVATE kirari::app kirari::dep::ffmpeg kirari::dep::sdl3 kirari::dep::spdlog)
# The backends' paths in the build tree only serve development machines; the shipped binary (Release) no
# longer carries them, nor tries them as a fallback.
if(CMAKE_BUILD_TYPE STREQUAL "Release")
  set(kirari_dev_backend_paths_default OFF)
else()
  set(kirari_dev_backend_paths_default ON)
endif()
option(KIRARI_DEV_BACKEND_PATHS "Also look for the backends in the build tree"
       ${kirari_dev_backend_paths_default})
set(kirari_local_commands)
set(kirari_local_targets)
# An expected module that is missing would let kirari load an old module next to it, or Vulkan: refusal.
if(KIRARI_WITH_CUDA AND NOT TARGET kirari_backend_cuda)
  message(FATAL_ERROR "KIRARI_WITH_CUDA: the kirari_backend_cuda target is missing")
endif()
foreach(runtime cuda metal vulkan)
  if(TARGET kirari_backend_${runtime})
    string(TOUPPER "${runtime}" upper)
    if(KIRARI_DEV_BACKEND_PATHS)
      target_compile_definitions(kirari PRIVATE KIRARI_BACKEND_${upper}="$<TARGET_FILE:kirari_backend_${runtime}>")
    endif()
    add_dependencies(kirari kirari_backend_${runtime})
    list(APPEND kirari_local_targets kirari_backend_${runtime})
    list(APPEND kirari_local_commands COMMAND "${CMAKE_COMMAND}"
      "-Dsource=$<TARGET_FILE:kirari_backend_${runtime}>"
      "-Ddestination=$<TARGET_FILE_DIR:kirari>/$<TARGET_FILE_NAME:kirari_backend_${runtime}>"
      -P "${PROJECT_SOURCE_DIR}/cmake/StageLocalAsset.cmake")
    if(runtime STREQUAL "metal")
      list(APPEND kirari_local_commands COMMAND "${CMAKE_COMMAND}"
        "-Dsource=$<TARGET_PROPERTY:kirari_backend_metal,KIRARI_METALLIB>"
        "-Ddestination=$<TARGET_FILE_DIR:kirari>/kirari_metal.metallib"
        -P "${PROJECT_SOURCE_DIR}/cmake/StageLocalAsset.cmake")
    endif()
  endif()
endforeach()
if(kirari_local_commands)
  # In Debug as in Release: even an already built module or a deleted local resource is put back.
  add_custom_target(kirari_local_modules ${kirari_local_commands} VERBATIM)
  add_dependencies(kirari_local_modules ${kirari_local_targets})
  add_dependencies(kirari kirari_local_modules)
endif()
kirari_set_warnings(kirari)
