# Fuzzing of inputs coming from outside: settings.toml and play.toml, the screen's EDID, the resume memory,
# OSD text escaped into ASS, ASS scripts rendered by libass, user.toml's [keys], the .span8 package, a
# Matroska file's chapters, the answers of the online services, the cache of analyzed shots, the Vulkan engine's
# artifact, a whole video file. Each target (fuzz_<target>.cpp, fuzz_targets.h) reads arbitrary bytes and also
# checks its properties (fuzz_check.h: identical read-back, ranges, nothing leaves an ASS line).
#
# By default, a replay driver (replay_main.cpp) feeds them their corpus (corpus/<target>/) and deterministic
# mutations of that corpus: one ctest test "fuzz: <target>" each, a short fuzz under the ASan/UBSan presets.
# KIRARI_FUZZ_LIBFUZZER (Clang) also builds kirari_fuzz_<target>, linked with libFuzzer with ASan and UBSan,
# for a long campaign that enriches the corpus; the player's libraries are only instrumented (coverage tracked
# by libFuzzer) with -DCMAKE_CXX_FLAGS=-fsanitize=fuzzer-no-link,address,undefined at configure time:
#   build/<preset>/tests/fuzz/kirari_fuzz_settings tests/fuzz/corpus/settings -max_total_time=600
# POSIX only (the driver names the faulty input from a signal handler).
option(KIRARI_FUZZ_LIBFUZZER "libFuzzer targets on top of the replay (Clang: -fsanitize=fuzzer)" OFF)

set(kirari_fuzz_targets settings play_settings edid resume osd_script ass_render mkv_chapters shots vk_artifact
    container)
# The file and stream readers: one source for all of them, fuzz_parsers.cpp (keys and span_package:
# fuzz_formats.cpp; the network answers and local channels: fuzz_online.cpp).
set(kirari_fuzz_parser_targets onnx srt cube episode_names manifest options update_state prepare_onnx keys
    span_package online_answers web_answers local_channels)
set(kirari_fuzz_sources)
foreach(name IN LISTS kirari_fuzz_targets)
  list(APPEND kirari_fuzz_sources fuzz_${name}.cpp)
endforeach()
# The reader of the Vulkan artifacts alone: kirari::vk_backend would compile every shader for it.
set(kirari_fuzz_reader_vk_artifact "${PROJECT_SOURCE_DIR}/src/gpu/vulkan/backend/net/artifact.cpp")

add_executable(kirari_fuzz_replay replay_main.cpp ${kirari_fuzz_sources} ${kirari_fuzz_reader_vk_artifact} fuzz_parsers.cpp fuzz_formats.cpp fuzz_online.cpp)
target_link_libraries(kirari_fuzz_replay PRIVATE kirari::app kirari::core kirari::lower kirari::gpu_span_fp8 kirari::media kirari::onnx kirari::render
                                              kirari::subs)
kirari_set_warnings(kirari_fuzz_replay)
# Resume writes and reads back one file per input: fewer mutations, for a few seconds.
set(kirari_fuzz_mutations_resume 300)
# ASS rendering starts four libass threads per instant; the synthetic .span8 package weighs 600 KB per input.
set(kirari_fuzz_mutations_ass_render 150)
set(kirari_fuzz_mutations_span_package 300)
# Each input is a file, written then read twice (shots), or decoded (container).
set(kirari_fuzz_mutations_shots 1000)
set(kirari_fuzz_mutations_container 300)
foreach(name IN LISTS kirari_fuzz_targets kirari_fuzz_parser_targets)
  add_test(NAME "fuzz: ${name}" COMMAND kirari_fuzz_replay ${name} "${CMAKE_CURRENT_SOURCE_DIR}/corpus/${name}"
                                        ${kirari_fuzz_mutations_${name}})
  set_tests_properties("fuzz: ${name}" PROPERTIES LABELS fuzz)
endforeach()

if(KIRARI_FUZZ_LIBFUZZER)
  foreach(name IN LISTS kirari_fuzz_targets kirari_fuzz_parser_targets)
    if(name IN_LIST kirari_fuzz_parser_targets)
      add_executable(kirari_fuzz_${name} libfuzzer_entry.cpp fuzz_parsers.cpp fuzz_formats.cpp fuzz_online.cpp)
    else()
      add_executable(kirari_fuzz_${name} libfuzzer_entry.cpp fuzz_${name}.cpp ${kirari_fuzz_reader_${name}})
    endif()
    target_link_libraries(kirari_fuzz_${name} PRIVATE kirari::app kirari::core kirari::lower kirari::gpu_span_fp8 kirari::media kirari::onnx
                                                   kirari::render kirari::subs)
    target_compile_definitions(kirari_fuzz_${name} PRIVATE KIRARI_FUZZ_TARGET=${name})
    target_compile_options(kirari_fuzz_${name} PRIVATE -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all)
    target_link_options(kirari_fuzz_${name} PRIVATE -fsanitize=fuzzer,address,undefined)
    kirari_set_warnings(kirari_fuzz_${name})
  endforeach()
endif()
