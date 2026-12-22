// FFmpeg's messages in the log: without this they go to stderr, lost under Windows (windowed executable) and
// absent from the report. Only errors pass (green blocks, damaged HEVC, NVDEC refusals); a repeated line is
// counted, not copied (core/error_folder.h).
#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace kirari::media {

// An FFmpeg line as the log keeps it, without its line break nor the contexts' addresses: a fault that
// several decoding threads report is the same line. Nothing for an empty line, nor for an image subtitle
// track, whose decoder stays closed on purpose (av/input_whitelist.h).
std::optional<std::string> journal_line(std::string_view line);

// To call once, after the log sinks are installed.
void route_ffmpeg_log_to_journal();

// Writes the counts of the repeated lines that wait for a new one: playback ends, none may come.
void write_ffmpeg_counts();

}  // namespace kirari::media
