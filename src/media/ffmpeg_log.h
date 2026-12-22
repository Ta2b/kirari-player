// FFmpeg's messages in the log: without this they go to stderr, lost under Windows (windowed executable) and
// absent from the report. Only errors pass (green blocks, damaged HEVC, NVDEC refusals); a repeated line is
// counted, not copied (core/error_folder.h).
#pragma once

namespace kirari::media {

// To call once, after the log sinks are installed.
void route_ffmpeg_log_to_journal();

}  // namespace kirari::media
