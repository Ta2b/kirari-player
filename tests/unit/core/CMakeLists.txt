kirari_add_unit_tests(core
  SOURCES cadence_test.cpp contracts_test.cpp
          auto_limits_test.cpp cadence_bounds_test.cpp free_test.cpp free_pacing_test.cpp free_heavy_test.cpp free_starved_test.cpp engines_test.cpp headers_test.cpp inbox_test.cpp keys_test.cpp log_test.cpp
          ansi_path_test.cpp engine_names_test.cpp sha256_test.cpp sha256_blocks_test.cpp pacing_test.cpp core_basics_test.cpp xxh64_test.cpp

          file_sync_test.cpp file_space_test.cpp settings_test.cpp thread_test.cpp update_manifest_test.cpp text_file_test.cpp utf8_path_test.cpp vrr_floor_test.cpp present_test.cpp present_ledger_test.cpp sample_reservoir_test.cpp
  DEPS kirari::core_log kirari::core_os)

# A backend's dispatcher (install_module_log_sinks) applies to its whole binary: separate.
kirari_add_unit_tests(core_log SOURCES log_module_test.cpp)

# close_log closes spdlog for the whole binary: separate (the module stays core_log).
add_executable(kirari_core_log_close_tests log_close_test.cpp)
target_link_libraries(kirari_core_log_close_tests PRIVATE kirari::core_log Catch2::Catch2WithMain)
kirari_set_warnings(kirari_core_log_close_tests)
catch_discover_tests(kirari_core_log_close_tests TEST_PREFIX "core_log_close: " DISCOVERY_MODE PRE_TEST)

# The asynchronous log is only set once per process: separate (the module stays core_log).
add_executable(kirari_core_log_async_tests log_async_test.cpp)
target_link_libraries(kirari_core_log_async_tests PRIVATE kirari::core_log Catch2::Catch2WithMain)
kirari_set_warnings(kirari_core_log_async_tests)
catch_discover_tests(kirari_core_log_async_tests TEST_PREFIX "core_log_async: " DISCOVERY_MODE PRE_TEST)

# Configure refuses a toml++ whose files to fix are missing.
add_test(NAME "core: TomlFixes refuses a toml++ without the #305 fix"
         COMMAND ${CMAKE_COMMAND} -DSOURCE=${PROJECT_SOURCE_DIR} -DWORK=${CMAKE_CURRENT_BINARY_DIR}/toml_fixes
                 -DTOML_INCLUDE=${kirari_toml_include} -P ${CMAKE_CURRENT_SOURCE_DIR}/toml_fixes_test.cmake)
