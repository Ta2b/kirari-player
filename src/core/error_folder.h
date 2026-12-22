// The folding of repeated or too many error lines before they reach the log: FFmpeg's (media/ffmpeg_log.h),
// the refusals of playback (Session). A fault that comes back at each frame is counted, not copied.
#pragma once

#include <chrono>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kirari {

// Two lines that differ only by their numbers ("Invalid NAL unit size (123 > 45)") are the same; and at most
// kMaxLinesPerSecond new lines per second come out, the rest is counted. A damaged stream at 24 fps does not
// write 24 lines per second on the decoding thread. Without a lock: the caller keeps its own.
class ErrorFolder {
 public:
  static constexpr int kMaxLinesPerSecond = 5;

  // prefix: before every line that comes out, "ffmpeg: ".
  explicit ErrorFolder(std::string prefix = {}) : prefix_(std::move(prefix)) {}

  // The log lines for `line` received at instant `now`: nothing, the line, or the count of earlier
  // repetitions then the line.
  std::vector<std::string> push(std::string_view line, std::chrono::steady_clock::time_point now);
  // The counts still waiting for a different line, when none will come (end of playback); returned once.
  std::vector<std::string> take_counts();

 private:
  std::string prefix_;
  std::string last_;        // the previous line, numbers replaced
  int repeats_ = 0;         // times it repeated after the first
  bool last_shown_ = true;  // the previous one came out; otherwise its repetitions are omitted lines
  int omitted_ = 0;         // lines silenced by the ceiling
  std::chrono::steady_clock::time_point window_start_{};
  int window_lines_ = 0;
};

}  // namespace kirari
