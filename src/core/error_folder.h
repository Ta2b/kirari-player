// The folding of repeated or too many error lines before they reach the log: FFmpeg's (media/ffmpeg_log.h),
// libass's (subs/ass_library.h), the refusals of playback (Session), the unreadable cues of a subtitle file.
// A fault that comes back at each frame is counted, not copied.
#pragma once

#include <chrono>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kirari {

// Two lines that differ only by their numbers ("Invalid NAL unit size (123 > 45)") are the same. A line among
// the last kKept written is counted, since a damaged image gives several faults in turn; its count comes out
// with the next new line, or every kCountEvery while it goes on. At most kMaxLinesPerSecond new lines per
// second come out, the rest is counted: a damaged stream at 24 fps does not write 24 lines per second on the
// decoding thread. Without a lock: the caller keeps its own.
class ErrorFolder {
 public:
  static constexpr int kMaxLinesPerSecond = 5;
  static constexpr std::size_t kKept = 8;
  static constexpr std::chrono::seconds kCountEvery{30};

  // prefix: before every line that comes out, "ffmpeg: ".
  explicit ErrorFolder(std::string prefix = {}) : prefix_(std::move(prefix)) {}

  // The log lines for `line` received at instant `now`: nothing, its count, or the counts that wait then the
  // line.
  std::vector<std::string> push(std::string_view line, std::chrono::steady_clock::time_point now);
  // The counts still waiting for a new line, when none will come (end of playback); returned once.
  std::vector<std::string> take_counts();

 private:
  struct Written {
    std::string key;                           // the line, numbers replaced
    int repeats = 0;                           // since it was written, or counted
    std::chrono::steady_clock::time_point at;  // of either
  };
  std::string count_of(Written& line) const;

  std::string prefix_;
  std::vector<Written> written_;  // the oldest first
  int omitted_ = 0;               // lines silenced by the ceiling
  std::chrono::steady_clock::time_point window_start_{};
  int window_lines_ = 0;
};

}  // namespace kirari
