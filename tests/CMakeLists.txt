find_package(Catch2 3 CONFIG REQUIRED)
include(Catch)

# The hidden tests that judge on the real card or on an installed model, one CTest test per Catch group
# `[.group]`, labelled for `ctest -L <label>`: nvidia (CUDA kernels, NVDEC), gpu (Vulkan fallback on a
# hardware card), models (SPAN installed on the machine). Outside KIRARI_HARDWARE_TESTS they are not
# registered: the CI under lavapipe, the release guard and the cap on skipped tests do not see them. The
# linux-prefix-cuda and windows-rtx presets turn it on.
option(KIRARI_HARDWARE_TESTS "Register the hidden tests that need a real card or models (ctest -L nvidia|gpu|models)" OFF)
# On the reference PC (windows-rtx), a hardware test that skips (missing driver, model not found) is a
# failure, not a green "Skipped": otherwise, everything turns green with the skipped tests.
option(KIRARI_HARDWARE_TESTS_STRICT "A skipped hardware test fails (the reference PC)" OFF)
# Catch2 returns 0 when only some cases of a group skip (a missing model or exported graph), so ctest's report
# shows the group as passed: each hardware test also writes Catch's own JUnit report, one file per ctest test
# named by MAKE_C_IDENTIFIER, which hardware_report.py reads case by case (--cases).
set(KIRARI_HARDWARE_CASES_DIR "${CMAKE_BINARY_DIR}/hardware-cases")
if(KIRARI_HARDWARE_TESTS)
  file(MAKE_DIRECTORY "${KIRARI_HARDWARE_CASES_DIR}")
endif()
function(kirari_hardware_reporter out name)
  string(MAKE_C_IDENTIFIER "${name}" id)
  set(${out} --reporter console --reporter "junit::out=${KIRARI_HARDWARE_CASES_DIR}/${id}.xml" PARENT_SCOPE)
endfunction()
function(kirari_add_hardware_tests target label timeout)
  if(NOT KIRARI_HARDWARE_TESTS)
    return()
  endif()
  foreach(group IN LISTS ARGN)
    set(name "${label}: ${target} ${group}")
    kirari_hardware_reporter(reporter "${name}")
    add_test(NAME "${name}" COMMAND ${target} "[.${group}]" ${reporter})
    set_tests_properties("${name}" PROPERTIES LABELS ${label} TIMEOUT ${timeout} RUN_SERIAL TRUE)
    if(NOT KIRARI_HARDWARE_TESTS_STRICT)
      set_tests_properties("${name}" PROPERTIES SKIP_RETURN_CODE 4)
    endif()
  endforeach()
endfunction()

# Where the engine tests look for the models the machine already has: the folder tools/release/fetch-models.sh
# fills (onnx/ for SPAN, rife/ for RIFE and DistilDRBA), the one the player also tries (kDevModelsDir, options.h).
# HOME does not exist on Windows: without this fallback the paths became "/kirari/...", and the engine tests were
# skipped silently (B28-10). Two settings to set together for another layout: KIRARI_MODELS_DIR (rife_v4.25.onnx,
# distil_drba_v2_lite.onnx...) and KIRARI_ANIMEJANAI_ONNX_DIR (the AnimeJaNai SPAN models); each test keeps its own
# precise setting (KIRARI_SPAN_MODEL...).
if(WIN32)
  # Forward slashes: the path goes into compile definitions (a C string, where "\U" is an error).
  file(TO_CMAKE_PATH "$ENV{USERPROFILE}" KIRARI_TEST_HOME)
else()
  set(KIRARI_TEST_HOME "$ENV{HOME}")
endif()
set(KIRARI_ANIMEJANAI_ONNX_DEFAULT "${KIRARI_TEST_HOME}/kirari/models/onnx")
set(KIRARI_MODELS_DIR "${KIRARI_TEST_HOME}/kirari/models/rife" CACHE PATH "Folder of the RIFE and DistilDRBA ONNX for the engine tests")
set(KIRARI_ANIMEJANAI_ONNX_DIR "${KIRARI_ANIMEJANAI_ONNX_DEFAULT}"
    CACHE PATH "Folder of the AnimeJaNai SPAN ONNX for the engine tests")
# Shared by the split tests and the backend's hardware test (registered before prepare). Keep the old default
# if the models are stored in the same folder, otherwise prefer the player's layout: models/rife and
# models/temporalfix side by side.
set(_kirari_tfix_base "${KIRARI_MODELS_DIR}")
if(KIRARI_DRBA_MODEL_DIR)
  set(_kirari_tfix_base "${KIRARI_DRBA_MODEL_DIR}")
endif()
get_filename_component(_kirari_tfix_parent "${_kirari_tfix_base}" DIRECTORY)
set(_kirari_tfix_default "${_kirari_tfix_base}/temporalfix")
if(IS_DIRECTORY "${_kirari_tfix_parent}/temporalfix")
  set(_kirari_tfix_default "${_kirari_tfix_parent}/temporalfix")
endif()
set(KIRARI_TFIX_MODEL_DIR "${_kirari_tfix_default}" CACHE PATH "Folder of the player's TemporalFix ONNX")

# Support shared by the tests that create a Vulkan device (validation layer, main).
add_subdirectory(support)

# Each built module adds its tests; one folder per module.
file(GLOB module_dirs LIST_DIRECTORIES true "${CMAKE_CURRENT_SOURCE_DIR}/unit/*")
foreach(dir IN LISTS module_dirs)
  get_filename_component(module "${dir}" NAME)
  if(IS_DIRECTORY "${dir}" AND TARGET kirari_${module})
    add_subdirectory("${dir}")
  endif()
endforeach()

# Fuzzing of the inputs that come from outside (tests/fuzz), with the player; POSIX only.
if(TARGET kirari_app AND NOT WIN32)
  add_subdirectory(fuzz)
endif()
