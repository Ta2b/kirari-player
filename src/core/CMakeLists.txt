# core_types: shared vocabulary and contracts between modules (types.h, inbox.h, frame.h, thread.h,
# gpu_device.h, ring.h…), with no dependency outside the standard library.
kirari_add_module(core_types)

# core_log: each module's log channel and the installation of sinks by app. Only dependency: spdlog. Modules
# link it privately.
kirari_add_module(core_log
  SOURCES log.cpp log_file.cpp log_redact.cpp
  DEPS kirari::dep::spdlog)

# core_os: the threads' place relative to playback (thread_role.h), MMCSS on Windows; libraries opened at run
# time (dynamic_library.h).
kirari_add_module(core_os
  SOURCES dynamic_library.cpp thread_role.cpp
  DEPS kirari::core_types
  PRIVATE_DEPS $<$<PLATFORM_ID:Windows>:avrt> ${CMAKE_DL_LIBS})

# core: settings, cadence, engine choice, shortcuts, atomic writes.
kirari_add_module(core
  SOURCES cadence.cpp engines.cpp moving_area.cpp
          keys.cpp engine_names.cpp sha256_blocks.cpp pacing.cpp
          free_rate.cpp free_grid.cpp vsync_phase.cpp vblank_clock.cpp present_ledger.cpp file_sync.cpp settings.cpp update_manifest.cpp text_file.cpp
  DEPS kirari::core_types
  PRIVATE_DEPS kirari::dep::toml)
