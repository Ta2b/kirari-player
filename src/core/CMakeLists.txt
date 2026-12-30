# core_types: shared vocabulary and contracts between modules (types.h, inbox.h, frame.h, thread.h,
# gpu_device.h, ring.h…), with no dependency outside the standard library.
kirari_add_module(core_types)

# core_log: each module's log channel and the installation of sinks by app, the folding of repeated error lines
# (error_folder.h), the last lines in memory (log_history.h). Only dependency: spdlog. Modules link it privately.
kirari_add_module(core_log
  SOURCES log.cpp log_file.cpp log_redact.cpp log_history.cpp error_folder.cpp
  DEPS kirari::core_types kirari::dep::spdlog)

# core_os: the threads' place relative to playback (thread_role.h), MMCSS on Windows; libraries opened at run
# time (dynamic_library.h); child processes (process.h: curl, tar, xdg-mime), one launcher per system, and
# the paths given to them (ansi_path.h).
if(WIN32)
  set(kirari_core_process process_win.cpp)
else()
  set(kirari_core_process process_posix.cpp)
endif()
kirari_add_module(core_os
  SOURCES dynamic_library.cpp thread_role.cpp process_text.cpp ${kirari_core_process} ansi_path.cpp
  DEPS kirari::core_types
  PRIVATE_DEPS $<$<PLATFORM_ID:Windows>:avrt> ${CMAKE_DL_LIBS})

# core: settings, cadence, engine choice, shortcuts, atomic writes, SHA-256.
kirari_add_module(core
  SOURCES cadence.cpp engines.cpp
          keys.cpp engine_names.cpp sha256.cpp sha256_blocks.cpp pacing.cpp
          free_rate.cpp free_grid.cpp vsync_phase.cpp vblank_clock.cpp present_ledger.cpp file_sync.cpp settings.cpp update_manifest.cpp text_file.cpp
  DEPS kirari::core_types
  PRIVATE_DEPS kirari::dep::toml)
