# kirari_add_module(<name> [SOURCES ...] [DEPS ...] [PRIVATE_DEPS ...])
#
# One folder of src/ = one module = one kirari_<name> target, alias kirari::<name>. A module without sources
# stays an INTERFACE target: its dependencies are already declared, and the graph is checked before the first
# line is written.
include_guard(GLOBAL)

function(kirari_set_warnings target)
  if(MSVC)
    # C4324: the intended padding of alignas(page); C4996 (_CRT_SECURE_NO_WARNINGS): the standard CRT's getenv
    # and sscanf, which MSVC 14.51 (windows-2025 image) refuses under /WX.
    target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8 /wd4324)
    target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS)
    if(KIRARI_WARNINGS_AS_ERRORS)
      target_compile_options(${target} PRIVATE /WX)
    endif()
  else()
    target_compile_options(${target} PRIVATE
      -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
      -Wnon-virtual-dtor -Wold-style-cast -Woverloaded-virtual
      # Designated initializers deliberately omit default fields.
      -Wno-missing-field-initializers)
    if(KIRARI_WARNINGS_AS_ERRORS)
      target_compile_options(${target} PRIVATE -Werror)
    endif()
  endif()
endfunction()

function(kirari_add_module name)
  cmake_parse_arguments(ARG "" "" "SOURCES;DEPS;PRIVATE_DEPS" ${ARGN})
  set(target kirari_${name})

  if(ARG_SOURCES)
    add_library(${target} STATIC ${ARG_SOURCES})
    target_include_directories(${target} PUBLIC "${PROJECT_SOURCE_DIR}/src")
    target_link_libraries(${target} PUBLIC ${ARG_DEPS} PRIVATE ${ARG_PRIVATE_DEPS})
    kirari_set_warnings(${target})
    if(KIRARI_PCH)
      target_precompile_headers(${target} PRIVATE
        <algorithm> <array> <cstdint> <expected> <filesystem> <format> <functional> <map> <memory>
        <mutex> <optional> <span> <string> <string_view> <utility> <variant> <vector>)
      # A module that logs reads spdlog through core/log.h: its heaviest header.
      if("kirari::core_log" IN_LIST ARG_DEPS OR "kirari::core_log" IN_LIST ARG_PRIVATE_DEPS)
        target_precompile_headers(${target} PRIVATE <spdlog/logger.h>)
      endif()
    endif()
  else()
    add_library(${target} INTERFACE)
    target_include_directories(${target} INTERFACE "${PROJECT_SOURCE_DIR}/src")
    target_link_libraries(${target} INTERFACE ${ARG_DEPS})
  endif()

  add_library(kirari::${name} ALIAS ${target})
endfunction()

# kirari_add_unit_tests(<module> SOURCES ... [DEPS ...] [MAIN <target>] [FUZZ | DEVICE])
#
# One Catch2 executable per module, kirari_<module>_tests, discovered by CTest. Tests live in
# tests/unit/<module>/, next to nothing else. MAIN: a target that brings its own main in place of Catch2's
# (tests/support). FUZZ: the cases tagged [fuzz] also carry the CTest fuzz label, which the
# linux-prefix-asan-fuzz preset replays under ASan and UBSan (a Catch2 tag does not become a CTest label).
# DEVICE: a module whose cases create a Vulkan device, except those tagged [no_device]; the others carry the
# CTest vulkan_device label, which the presets of a runner without Vulkan leave out (windows-ci).
function(kirari_add_unit_tests module)
  cmake_parse_arguments(ARG "FUZZ;DEVICE" "MAIN" "SOURCES;DEPS" ${ARGN})
  set(target kirari_${module}_tests)
  add_executable(${target} ${ARG_SOURCES})
  if(ARG_MAIN)
    target_link_libraries(${target} PRIVATE kirari::${module} ${ARG_DEPS} ${ARG_MAIN} Catch2::Catch2)
  else()
    target_link_libraries(${target} PRIVATE kirari::${module} ${ARG_DEPS} Catch2::Catch2WithMain)
  endif()
  kirari_set_warnings(${target})
  # The tests too (more than half of the compilation units): Catch2 and the standard library.
  if(KIRARI_PCH)
    target_precompile_headers(${target} PRIVATE
      <algorithm> <array> <cstdint> <expected> <filesystem> <format> <memory> <optional> <span> <string>
      <string_view> <vector> <catch2/catch_test_macros.hpp> <catch2/catch_approx.hpp>)
  endif()
  # The tests redo kernels/ref computations with its rounding: without FMA contraction, like kirari_kernels
  # (the option is no longer PUBLIC, the shipped player no longer receives it; clang contracts by default on
  # arm64). C++ only: nvcc refuses the option.
  if(NOT MSVC)
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  endif()
  if(ARG_FUZZ)
    catch_discover_tests(${target} TEST_SPEC "~[fuzz]" TEST_PREFIX "${module}: " DISCOVERY_MODE PRE_TEST)
    catch_discover_tests(${target} TEST_SPEC "[fuzz]" TEST_PREFIX "${module}: " DISCOVERY_MODE PRE_TEST
                         PROPERTIES LABELS fuzz)
  elseif(ARG_DEVICE)
    catch_discover_tests(${target} TEST_SPEC "[no_device]" TEST_PREFIX "${module}: " DISCOVERY_MODE PRE_TEST)
    catch_discover_tests(${target} TEST_SPEC "~[no_device]" TEST_PREFIX "${module}: " DISCOVERY_MODE PRE_TEST
                         PROPERTIES LABELS vulkan_device)
  else()
    catch_discover_tests(${target} TEST_PREFIX "${module}: " DISCOVERY_MODE PRE_TEST)
  endif()
endfunction()
