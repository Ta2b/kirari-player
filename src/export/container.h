// An export's container, chosen by the file extension. MKV, the default, carries everything (ASS subtitles,
// attached fonts) but timestamps each packet to the millisecond: at 120 fps, images fall at 8, 8 then 9 ms
// instead of 8.333. MP4 and MOV keep each instant exact, without ASS subtitles or fonts, and with fewer audio
// formats (TrueHD: MKV only; FLAC and Opus: not in MOV); FFV1 does not go into a MOV. Pure logic, without
// FFmpeg.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string_view>

#include "export/encoder_choice.h"

namespace kirari::exporter {

enum class Container : std::uint8_t { Matroska, Mp4, Mov };
inline constexpr std::size_t kContainerCount = 3;

// .mkv, .mp4 or .mov, whatever the case; nothing for another extension.
std::optional<Container> container_of(const std::filesystem::path& output);
std::string_view label(Container container);        // "MKV"
std::string_view format_name(Container container);  // the avformat format name: "matroska"
bool carries(Container container, Codec codec);     // FFV1: MKV and MP4 only
bool carries_attachments(Container container);      // attached fonts: MKV only

// The timescale of an MP4 or MOV video track: the rate, doubled up to at least 10,000, so that each period
// falls on a whole number of steps (1001 to 120000/1001 fps) and the rounding of instants to the microsecond
// disappears. 0: unknown rate, or too fine for this rounding, the encoder's microsecond.
int video_timescale(int fps_num, int fps_den);

// The tracks copied as playback left them: the chosen sound track and subtitle track become the default ones,
// the audio delay shifts the sound packets, the subtitle delay those of the chosen subtitles alone: it was
// set on them, the others may be in step.
struct CopyChoice {
  int audio = -1;              // source stream; -1: the source's flags
  int subtitle = -1;           // idem
  bool subtitles_off = false;  // subtitles off: no default track
  std::int64_t audio_delay_us = 0;
  std::int64_t subtitle_delay_us = 0;  // > 0: later
  friend bool operator==(const CopyChoice&, const CopyChoice&) = default;
};

}  // namespace kirari::exporter
