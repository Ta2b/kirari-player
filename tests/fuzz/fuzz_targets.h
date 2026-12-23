// The fuzz targets: each reads arbitrary bytes and checks its properties (fuzz_check.h). replay_main.cpp
// calls them by name; libfuzzer_entry.cpp makes them the LLVMFuzzerTestOneInput of a libFuzzer executable
// (KIRARI_FUZZ_TARGET).
#pragma once

#include <cstddef>
#include <cstdint>

namespace kirari::fuzz {

int settings(const std::uint8_t* data, std::size_t size);       // settings.toml
int play_settings(const std::uint8_t* data, std::size_t size);  // play.toml
int edid(const std::uint8_t* data, std::size_t size);           // the screen's EDID
int resume(const std::uint8_t* data, std::size_t size);         // resume.tsv
int osd_script(const std::uint8_t* data, std::size_t size);     // OSD text in ASS
// fuzz_ass_render.cpp, fuzz_formats.cpp
int ass_render(const std::uint8_t* data, std::size_t size);    // ASS script read then rendered on four
                                                               // threads
int keys(const std::uint8_t* data, std::size_t size);          // user.toml's [keys]
int span_package(const std::uint8_t* data, std::size_t size);  // .span8 weight package
int mkv_chapters(const std::uint8_t* data, std::size_t size);  // an MKV's chapters
int shots(const std::uint8_t* data, std::size_t size);         // .shots cache of the analyzed shots
int vk_artifact(const std::uint8_t* data, std::size_t size);   // artifact of the Vulkan engine
int container(const std::uint8_t* data, std::size_t size);     // a video file, demuxed and decoded
// fuzz_parsers.cpp
int onnx(const std::uint8_t* data, std::size_t size);            // ONNX model (protobuf)
int srt(const std::uint8_t* data, std::size_t size);             // SRT and WebVTT, encoding included
int cube(const std::uint8_t* data, std::size_t size);            // LUT .cube
int episode_names(const std::uint8_t* data, std::size_t size);   // episode read in a file name and its folder
int manifest(const std::uint8_t* data, std::size_t size);        // update manifest
int options(const std::uint8_t* data, std::size_t size);         // command line
int update_state(const std::uint8_t* data, std::size_t size);    // update.toml
int prepare_onnx(const std::uint8_t* data, std::size_t size);    // ONNX readers of prepare/
int online_answers(const std::uint8_t* data, std::size_t size);  // AniList, AniSkip, AnimeThemes, KWin JSON
// fuzz_online.cpp
int web_answers(const std::uint8_t* data, std::size_t size);     // AniList, AniSkip, AnimeThemes, MAL answers
int local_channels(const std::uint8_t* data, std::size_t size);  // OAuth return, Discord header

}  // namespace kirari::fuzz
