// FFmpeg's messages in the log: without this they go to stderr, lost under Windows (windowed executable) and
// absent from the report. Only errors pass (green blocks, damaged HEVC, NVDEC refusals); a repeated line is
// counted, not copied.
#pragma once

#include <chrono>
#include <string>
#include <vector>

namespace kirari::media {

// To call once, after the log sinks are installed.
void route_ffmpeg_log_to_journal();

// What gets written of FFmpeg's error lines. Two lines that differ only by their numbers ("Invalid NAL unit
// size (123 > 45)") are the same; and at most kMaxLinesPerSecond new lines per second come out, the rest is
// counted. A damaged stream at 24 fps does not write 24 lines per second on the decoding thread. Without a
// lock: the caller keeps its own.
class ErrorFolder {
 public:
  static constexpr int kMaxLinesPerSecond = 5;

  // The log lines for `line` received at instant `now`: nothing, the line, or the count of earlier
  // repetitions then the line.
  std::vector<std::string> push(const std::string& line, std::chrono::steady_clock::time_point now);

 private:
  std::string last_;        // the previous line, numbers replaced
  int repeats_ = 0;         // times it repeated after the first
  bool last_shown_ = true;  // the previous one came out; otherwise its repetitions are omitted lines
  int omitted_ = 0;         // lines silenced by the ceiling
  std::chrono::steady_clock::time_point window_start_{};
  int window_lines_ = 0;
};

}  // namespace kirari::media
