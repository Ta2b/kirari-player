// The machine evaluation's sequence ("Evaluate my machine", kirari bench): a short synthetic clip, written
// once by the player itself, so that the evaluation needs no video. Version 4 (bench-clip-v4.mkv): two-second
// shots, calm then fast fight then dark fight, looping; a scrolling background (40 px per image in a fight),
// characters who cross the screen in one second and hide each other, a spinning blade, fine hatching, dark
// gradients and grain over the whole image.
//
// Difference from a real episode: 8-bit SDR MPEG-2, and every image changes (pan, grain). An episode is most
// often 10-bit HEVC or AV1, animated on twos or threes. Decoding (NVDEC on an RTX) does not take the compute
// GPU, but sending a 10-bit image doubles the input bandwidth; held drawings, for their part, spare RIFE
// whole pairs. The sequence is therefore harder than most episodes for interpolation, and a little lighter
// for input; the actual margin is not measured.
#pragma once

#include <expected>
#include <filesystem>
#include <stop_token>
#include <string_view>

#include "core/types.h"

namespace kirari::media {

// The clip's name in the data folder: one more version changes this name, and purge_bench_leftovers removes
// the clips of the previous versions.
inline constexpr std::string_view kBenchClipName = "bench-clip-v4.mkv";

struct BenchClipSpec {
  int width = 1920;
  int height = 1080;
  int fps = 24;
  int seconds = 12;
};

// Writes the clip (MKV, MPEG-2, ~30 Mb/s: a decoder every machine has); replaces the file if it exists.
// Refused: LibraryUnavailable if FFmpeg lacks the encoder or the container, FileUnwritable if the file cannot
// be written, Cancelled when stop is requested (checked at each image; nothing is left under the name).
std::expected<void, Refusal> write_bench_clip(const std::filesystem::path& file,
                                              const BenchClipSpec& spec = {},
                                              const std::stop_token& stop = {});

}  // namespace kirari::media
