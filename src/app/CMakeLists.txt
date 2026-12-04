# app : boucle SDL3, commandes, état de l'interface. Crée les threads et
# dépend de tous les modules, jamais l'inverse. core_log : app seul installe
# les puits du journal (install_log_sinks), depuis main.
#
# play/ : la tranche verticale « kirari play » (session du thread main, câblage des
# threads source, gpu, audio et subs, horloge audio maîtresse).
kirari_add_module(app
  SOURCES
    # player/ : le processus et ses fils (lancement, options, câblage, boucle)
    play/player/after_gap.cpp play/player/bridges.cpp play/player/crash_dump.cpp play/player/gpu_profile_out.cpp
    play/player/gpu_telemetry.cpp play/player/gpu_counters.cpp play/player/latest_writer.cpp play/player/launch_data.cpp
    play/player/mapped_file.cpp play/player/options.cpp play/player/options_usage.cpp play/player/pipeline.cpp
    play/player/player.cpp play/player/player_after.cpp play/player/player_engines.cpp
    play/player/player_machine.cpp play/player/player_notices.cpp play/player/player_probe.cpp
    play/player/player_run.cpp play/player/player_screenshots.cpp play/player/problem_report.cpp play/player/pumped_task.cpp
    play/player/relaunch_args.cpp play/player/relaunch_target.cpp play/player/resource_usage.cpp
    play/player/modal_repaint.cpp play/player/single_instance.cpp play/player/sleep_notice.cpp
    play/player/sleep_watch.cpp
    play/player/wiring.cpp
    # session/ : la lecture vue du fil main (images, présentation, pistes, entrées)
    play/session/cadence_watch.cpp play/session/chapters.cpp play/session/edition_plan.cpp
    play/session/episodes.cpp play/session/external_subtitles.cpp play/session/frame_queue.cpp
    play/session/frame_stats.cpp play/session/input.cpp play/session/loop_wait.cpp play/session/osd_text.cpp
    play/session/present_stats.cpp play/session/present_watch.cpp play/session/resume.cpp
    play/session/scripted_input.cpp play/session/session.cpp play/session/session_display.cpp
    play/session/session_osd.cpp play/session/session_steps.cpp play/session/session_subtitles.cpp
    play/session/subtitle_fonts.cpp play/session/subtitle_lead.cpp play/session/subtitle_queue.cpp
    play/session/anilist.cpp play/session/animethemes.cpp play/session/aniskip.cpp play/session/series_lookup.cpp play/session/series_folders.cpp play/session/list_sync.cpp play/session/list_accounts.cpp play/session/list_login.cpp play/session/list_client.cpp play/session/list_tracker.cpp play/session/list_login_job.cpp play/session/discord_presence.cpp play/session/episode_name.cpp play/session/theme_cache.cpp play/session/theme_finder.cpp play/session/theme_search.cpp play/session/audio_read.cpp play/session/subtitle_sync.cpp play/session/tracks.cpp play/session/user_keys.cpp "${CMAKE_CURRENT_BINARY_DIR}/gandhi_sans_bold.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}/gandhi_sans_bold_italic.cpp" "${CMAKE_CURRENT_BINARY_DIR}/gandhi_sans_italic.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}/gandhi_sans_regular.cpp"
    # ui/menu, screen, player, engines : ce qui entoure le plan de la chaîne (src/chain, kirari::chain_plan)
    play/ui/menu/card_advice.cpp play/ui/menu/chain_choices.cpp
    play/ui/menu/host_choices.cpp play/screen/host_facts.cpp play/screen/windows_display.cpp play/screen/windows_hdr.cpp
    play/player/model_lookup.cpp play/engines/motion_model.cpp
    # live/ : la chaîne dans le lecteur (ouverture, bascule, retraits, garde du mouvement, statistiques)
    play/live/chain.cpp play/live/chain_gmfss.cpp play/live/chain_half.cpp
    play/live/chain_hdr.cpp play/live/chain_retreat.cpp play/live/chain_rife.cpp
    play/live/chain_setup.cpp play/live/chain_facts.cpp play/live/chain_shot_plan.cpp play/live/chain_shots.cpp
    play/live/chain_stats.cpp play/live/chain_temporal.cpp play/live/chain_upscaler.cpp
    play/live/motion_cut.cpp play/live/stage_fallback.cpp
    # screen/ : l'écran (libplacebo, Wayland, écran physique, VRR)
    play/screen/display_contract.cpp play/screen/display_edid.cpp play/screen/display_follow.cpp
    play/screen/display_gpu.cpp play/screen/display_probe.cpp play/screen/look_catalog.cpp
    play/screen/placebo_cache.cpp play/screen/placebo_feedback.cpp play/screen/placebo_grade.cpp
    play/screen/placebo_imgui.cpp play/screen/placebo_offscreen.cpp play/screen/placebo_open.cpp
    play/screen/placebo_overlays.cpp play/screen/placebo_present.cpp play/screen/placebo_ring.cpp
    play/screen/placebo_screen.cpp play/screen/placebo_snapshot.cpp play/screen/placebo_source_grade.cpp
    play/screen/placebo_wayland.cpp play/screen/system_peak.cpp play/screen/vulkan_share.cpp
    play/screen/wayland_activation.cpp play/screen/wayland_output.cpp play/screen/window_vrr.cpp
    # ui/ : ce qu'on dessine (contrôles, accueil, assistant, erreurs visibles)
    play/ui/build_progress.cpp play/ui/build_history.cpp play/ui/chain_labels.cpp play/ui/chain_notices.cpp play/ui/controls.cpp play/ui/controls_draw.cpp play/ui/controls_icons.cpp play/ui/theme.cpp play/ui/motion.cpp
    play/ui/engine_screen.cpp play/ui/first_run.cpp play/ui/first_run_wizard.cpp play/ui/home_screen.cpp
    play/ui/home_recent.cpp play/ui/home_view.cpp play/ui/loading_settings.cpp play/ui/logo.cpp play/ui/recent_list.cpp play/ui/next_card.cpp play/ui/series_card.cpp play/ui/next_preview.cpp play/ui/preview_texture.cpp play/ui/seek_previews.cpp play/ui/skip_offer.cpp play/ui/ui.cpp play/ui/ui_fonts.cpp
    play/ui/wizard.cpp "${CMAKE_CURRENT_BINARY_DIR}/ui_font_data.cpp" "${CMAKE_CURRENT_BINARY_DIR}/logo_data.cpp"
    # ui/menu/ : le menu des paramètres
    play/ui/menu/panel_size.cpp play/ui/menu/panel_tip.cpp play/ui/menu/settings_bench_results.cpp
    play/ui/menu/settings_chain_tabs.cpp play/ui/menu/settings_color_tabs.cpp play/ui/menu/settings_engines.cpp
    play/ui/menu/settings_export.cpp play/ui/menu/settings_history.cpp play/ui/menu/settings_languages.cpp play/ui/menu/settings_lists.cpp
    play/ui/menu/settings_motion_tab.cpp play/ui/menu/settings_pages.cpp play/ui/menu/settings_panel.cpp
    play/ui/menu/settings_sound.cpp play/ui/menu/settings_system.cpp play/ui/menu/settings_upscale_engine.cpp
    # i18n/ : les traductions
    play/i18n/i18n.cpp play/i18n/i18n_fr.cpp play/i18n/i18n_fr_image.cpp play/i18n/i18n_fr_menu.cpp
    play/i18n/i18n_fr_messages.cpp play/i18n/i18n_fr_settings.cpp play/i18n/i18n_fr_sound.cpp
    play/i18n/i18n_fr_stats.cpp play/i18n/i18n_fr_system.cpp play/i18n/i18n_fr_visible.cpp
    play/i18n/i18n_fr_wizard.cpp play/i18n/system_language.cpp
    # settings/ : play.toml et les dossiers
    play/settings/data_dirs.cpp play/settings/invalid_copies.cpp play/settings/legacy_dirs.cpp
    play/settings/settings.cpp play/settings/settings_changes.cpp play/settings/settings_schema.cpp
    play/settings/settings_merge.cpp play/settings/settings_options.cpp play/settings/settings_toml.cpp
    play/settings/settings_toml_lenient.cpp
    # engines/ : installer, construire et dériver les moteurs
    play/engines/backend_library.cpp play/engines/derived_model.cpp play/engines/drba_model.cpp
    play/engines/engine_build.cpp play/engines/engine_cuda_arch.cpp play/engines/nvidia_generations.cpp play/engines/engine_downloads.cpp
    play/engines/engine_install.cpp play/engines/engine_online.cpp play/engines/engine_retry.cpp
    play/engines/engine_space.cpp play/engines/engine_switch.cpp play/engines/engine_tools.cpp
    play/engines/engine_vendor.cpp play/engines/engine_versions.cpp play/engines/gmfss_model.cpp
    play/engines/prebuilt_bundle.cpp play/engines/release_refresh.cpp play/engines/span_variants.cpp play/engines/temporal_fix_model.cpp
    # bench/ : la calibration
    play/bench/auto_bench.cpp play/bench/auto_bench_run.cpp play/bench/bench_events.cpp play/bench/bench_steps.cpp
    play/bench/machine_calibration.cpp
    # export/ : l'export
    play/export/export_job.cpp play/export/export_run.cpp play/export/export_sink.cpp play/export/screenshot_files.cpp play/export/screenshot_saver.cpp
    play/export/placebo_export.cpp play/export/placebo_export_vulkan.cpp
    # system/ : lecteur par défaut et mises à jour
    play/system/default_player.cpp play/system/ed25519.cpp play/system/json_scan.cpp play/system/unix_socket.cpp play/system/discord_ipc.cpp play/system/web_query.cpp play/system/private_file.cpp play/system/loopback_http.cpp play/system/update_thread.cpp play/system/updater.cpp
    play/system/updater_state.cpp
  DEPS kirari::chain_plan kirari::chain_run kirari::core kirari::core_log kirari::core_os kirari::media kirari::gpu kirari::gpu_span_fp8 kirari::gpu_span_fp8_onnx kirari::prepare kirari::audio kirari::subs
       kirari::render kirari::export
  PRIVATE_DEPS kirari::av kirari::dep::ffmpeg kirari::dep::placebo kirari::dep::sdl3 kirari::dep::spdlog kirari::dep::vulkan
               kirari::dep::imgui kirari::dep::toml ${CMAKE_DL_LIBS})
# La police de l'interface (ui_fonts.h), embarquée octet pour octet.
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/ui_font_data.cpp"
  COMMAND "${CMAKE_COMMAND}" "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/ui_font_data.cpp"
          "-DINPUT=${PROJECT_SOURCE_DIR}/third_party/inter/Inter-Regular.ttf" -DNAME=kUiFontTtf
          -DNAMESPACE=kirari::app::play "-DHEADER=app/play/ui/ui_fonts.h" -P "${CMAKE_CURRENT_SOURCE_DIR}/play/embed_text.cmake"
  DEPENDS "${PROJECT_SOURCE_DIR}/third_party/inter/Inter-Regular.ttf" "${CMAKE_CURRENT_SOURCE_DIR}/play/embed_text.cmake"
  COMMENT "Embarque third_party/inter/Inter-Regular.ttf"
  VERBATIM)
# Le logo de l'accueil (logo.h), embarqué octet pour octet.
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/logo_data.cpp"
  COMMAND "${CMAKE_COMMAND}" "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/logo_data.cpp"
          "-DINPUT=${PROJECT_SOURCE_DIR}/tools/release/linux/kirari.png" -DNAME=kLogoPng
          -DNAMESPACE=kirari::app::play "-DHEADER=app/play/ui/logo.h" -P "${CMAKE_CURRENT_SOURCE_DIR}/play/embed_text.cmake"
  DEPENDS "${PROJECT_SOURCE_DIR}/tools/release/linux/kirari.png" "${CMAKE_CURRENT_SOURCE_DIR}/play/embed_text.cmake"
  COMMENT "Embarque tools/release/linux/kirari.png"
  VERBATIM)
# La police des sous-titres (subtitle_fonts.h), ses quatre styles embarqués octet pour octet.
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
    COMMENT "Embarque third_party/gandhi-sans/GandhiSans-${kirari_name}.otf"
    VERBATIM)
endforeach()
# L'EDID des écrans sous Windows (display_edid.cpp) : SetupAPI.
# Le registre et SHChangeNotify de l'inscription comme lecteur par défaut (default_player.cpp) :
# advapi32 et shell32. Les minidumps de plantage (crash_dump.cpp) : dbghelp. Le retour de connexion à
# MyAnimeList sur 127.0.0.1 (loopback_http.cpp) : ws2_32.
if(WIN32)
  target_link_libraries(kirari_app PRIVATE setupapi dxgi pdh advapi32 shell32 shlwapi winmm user32 dbghelp winhttp ole32 ws2_32)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_sources(kirari_app PRIVATE play/engines/engine_vendor_deb.cpp)
  target_link_libraries(kirari_app PRIVATE kirari::dep::lzma)
endif()
# wp_presentation (placebo_wayland.cpp) et xdg_activation_v1 (wayland_activation.cpp, C34-15) : le code
# client des protocoles, produit par wayland-scanner depuis third_party/wayland-protocols/.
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
# Police de l'interface : celle du bureau par fontconfig quand il est là, sinon celle d'ImGui.
if(TARGET kirari::dep::fontconfig)
  target_link_libraries(kirari_app PRIVATE kirari::dep::fontconfig)
  target_compile_definitions(kirari_app PRIVATE KIRARI_WITH_FONTCONFIG=1)
endif()

# La version, le dépôt des releases et la clé publique des mises à jour (updater.h) ; la clé se donne à la configuration
# (-DKIRARI_UPDATE_PUBKEY=<64 chiffres hexadécimaux> pour une autre clé). La clé privée correspondante vit hors du dépôt,
# sur le poste de signature (docs/signature-des-releases.md).
set(KIRARI_UPDATE_PUBKEY "c09703350d91e8a6ebdb815bf27ec8b662e301c954aed52568da164258d45088" CACHE STRING "Clé publique Ed25519 (hexadécimal) des mises à jour")
# La clé de secours (P1.14) : un manifeste signé par elle est cru aussi, et peut révoquer l'active (revoked_keys).
# Sa clé privée reste hors ligne, jamais dans la CI (docs/signature-des-releases.md).
set(KIRARI_UPDATE_PUBKEY_BACKUP "5300ff802baa8ad547045edf4a02bf469e5837cc7ae7eee1b39980c876880e2a" CACHE STRING "Clé publique Ed25519 de secours (hexadécimal) des mises à jour")
# Les clés sont des hexadécimaux de 64 chiffres, ramenés en minuscules : le lecteur les compare à celles que les
# manifestes révoquent, écrites en minuscules (B26-04). La clé de secours peut rester vide.
foreach(kirari_key_var KIRARI_UPDATE_PUBKEY KIRARI_UPDATE_PUBKEY_BACKUP)
  string(TOLOWER "${${kirari_key_var}}" ${kirari_key_var})
  if(${kirari_key_var} AND NOT ${kirari_key_var} MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "${kirari_key_var} : attendu 64 chiffres hexadécimaux")
  endif()
  string(LENGTH "${${kirari_key_var}}" kirari_key_length)
  if(kirari_key_length AND NOT kirari_key_length EQUAL 64)
    message(FATAL_ERROR "${kirari_key_var} : attendu 64 chiffres hexadécimaux, ${kirari_key_length} reçus")
  endif()
endforeach()
# Le dépôt des releases par défaut vient de tools/release/versions.env, la seule source des workflows et des scripts
# de paquet (A28-05).
file(STRINGS "${PROJECT_SOURCE_DIR}/tools/release/versions.env" kirari_release_repo_line REGEX "^KIRARI_RELEASE_REPO=")
# Un changement de versions.env refait la configuration : sans cela, le binaire garderait l'ancien dépôt (B18-08).
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/tools/release/versions.env")
string(REGEX REPLACE "^KIRARI_RELEASE_REPO=" "" kirari_release_repo_default "${kirari_release_repo_line}")
if(NOT kirari_release_repo_default)
  message(FATAL_ERROR "KIRARI_RELEASE_REPO absent de tools/release/versions.env")
endif()
set(KIRARI_RELEASE_REPO "${kirari_release_repo_default}" CACHE STRING "Dépôt GitHub des releases")
# Le suffixe de préversion de l'étiquette (« -rc.1 »), posé par la CI de release (A26-04) : le binaire dit alors la même
# version que l'étiquette. Vide pour une release finale et hors CI.
set(KIRARI_VERSION_SUFFIX "" CACHE STRING "Suffixe de préversion de la version (-rc.N), tiré de l'étiquette")
if(KIRARI_VERSION_SUFFIX AND NOT KIRARI_VERSION_SUFFIX MATCHES "^-[0-9A-Za-z.]+$")
  message(FATAL_ERROR "KIRARI_VERSION_SUFFIX « ${KIRARI_VERSION_SUFFIX} » : attendu -<lettres, chiffres, points>")
endif()
target_compile_definitions(kirari_app PRIVATE KIRARI_VERSION="${PROJECT_VERSION}${KIRARI_VERSION_SUFFIX}"
                           KIRARI_RELEASE_REPO="${KIRARI_RELEASE_REPO}"
                           KIRARI_UPDATE_PUBKEY="${KIRARI_UPDATE_PUBKEY}"
                           KIRARI_UPDATE_PUBKEY_BACKUP="${KIRARI_UPDATE_PUBKEY_BACKUP}"
                           KIRARI_SYSTEM_LIBS="${KIRARI_SYSTEM_LIBS_TEXT}")

# kirari : l'exécutable. Les backends TensorRT et Vulkan se cherchent à côté de lui, puis dans
# l'arbre de construction quand ils y sont construits (TensorRT : KIRARI_WITH_CUDA).
add_executable(kirari main.cpp)
# Windows : une application fenêtrée, sans la console qu'un double clic ouvrait un instant (le lecteur
# semblait s'ouvrir deux fois). main() reste le point d'entrée ; d'un terminal, leave_lone_console() reprend
# sa console.
if(WIN32)
  target_sources(kirari PRIVATE kirari.rc)
  set_target_properties(kirari PROPERTIES WIN32_EXECUTABLE TRUE)
  if(MSVC)
    target_link_options(kirari PRIVATE /ENTRY:mainCRTStartup)
  endif()
endif()
target_link_libraries(kirari PRIVATE kirari::app kirari::dep::ffmpeg kirari::dep::sdl3 kirari::dep::spdlog)
# C18-06 : les chemins des backends dans l'arbre de construction ne servent qu'aux postes de développement ; le
# binaire livré (Release) ne les porte plus, ni ne les essaie en repli.
if(CMAKE_BUILD_TYPE STREQUAL "Release")
  set(kirari_dev_backend_paths_default OFF)
else()
  set(kirari_dev_backend_paths_default ON)
endif()
option(KIRARI_DEV_BACKEND_PATHS "Chercher aussi les backends dans l'arbre de construction"
       ${kirari_dev_backend_paths_default})
set(kirari_local_commands)
set(kirari_local_targets)
foreach(runtime tensorrt vulkan)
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
  endif()
endforeach()
if(TARGET kirari_backend_tensorrt)
  get_property(trt_assets GLOBAL PROPERTY KIRARI_TENSORRT_LOCAL_ASSETS)
  foreach(asset IN LISTS trt_assets)
    get_filename_component(name "${asset}" NAME)
    set(force_copy OFF)
    if("${asset}" STREQUAL "${KIRARI_TRTEXEC_PACKAGED}" AND NOT "${asset}" STREQUAL "${KIRARI_TRTEXEC}")
      set(force_copy ON)
    endif()
    list(APPEND kirari_local_commands COMMAND "${CMAKE_COMMAND}" "-Dsource=${asset}"
      "-Ddestination=$<TARGET_FILE_DIR:kirari>/${name}"
      "-Dforce_copy=${force_copy}" -P "${PROJECT_SOURCE_DIR}/cmake/StageLocalAsset.cmake")
  endforeach()
endif()
if(kirari_local_commands)
  # En Debug comme en Release : même un module déjà construit ou une ressource locale effacée est remis.
  add_custom_target(kirari_local_modules ${kirari_local_commands} VERBATIM)
  add_dependencies(kirari_local_modules ${kirari_local_targets})
  add_dependencies(kirari kirari_local_modules)
endif()
kirari_set_warnings(kirari)
