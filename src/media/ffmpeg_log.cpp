// FFmpeg's messages in the log (ffmpeg_log.h): the callback set on av_log.
#include "media/ffmpeg_log.h"

#include <array>
#include <chrono>
#include <cstdarg>
#include <mutex>
#include <string>
#include <vector>

extern "C" {
#include <libavutil/log.h>
}

#include "core/error_folder.h"
#include "media/log.h"

namespace kirari::media {
namespace {

struct Folded {
  std::mutex mutex;
  ErrorFolder folder{"ffmpeg: "};
};

Folded& folded() {
  static Folded state;
  return state;
}

void on_ffmpeg_log(void* context, int level, const char* format, std::va_list args) {
  if (level > AV_LOG_ERROR) return;
  std::array<char, 1024> buffer{};
  // The state FFmpeg keeps from one call to the next to stitch back a line written in several pieces; one per
  // decoding thread, otherwise two threads fight over it and each call starts again from 1.
  thread_local int prefix = 1;
  av_log_format_line2(context, level, format, args, buffer.data(), static_cast<int>(buffer.size()), &prefix);
  std::string line = buffer.data();
  while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
  if (line.empty()) return;
  static const auto log = make_logger();
  Folded& state = folded();
  std::vector<std::string> out;
  {
    const std::scoped_lock lock(state.mutex);
    out = state.folder.push(line, std::chrono::steady_clock::now());
  }
  for (const std::string& text : out) log->error("{}", text);
}

}  // namespace

void route_ffmpeg_log_to_journal() {
  av_log_set_level(AV_LOG_ERROR);
  av_log_set_callback(on_ffmpeg_log);
}

}  // namespace kirari::media
