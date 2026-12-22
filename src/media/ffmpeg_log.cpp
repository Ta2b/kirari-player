// FFmpeg's messages in the log (ffmpeg_log.h): the callback set on av_log.
#include "media/ffmpeg_log.h"

#include <array>
#include <chrono>
#include <cstdarg>
#include <cstddef>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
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

// "Codec (pgssub) not on whitelist '…'", written twice per track at each opening of a file.
bool image_subtitle_refused(std::string_view line) {
  static constexpr std::string_view kBefore = "Codec (";
  const std::size_t before = line.find(kBefore);
  const std::size_t after = line.find(") not on whitelist");
  if (before == std::string_view::npos || after == std::string_view::npos || after < before) return false;
  const std::string name(line.substr(before + kBefore.size(), after - before - kBefore.size()));
  const AVCodec* codec = avcodec_find_decoder_by_name(name.c_str());
  const AVCodecDescriptor* description = codec != nullptr ? avcodec_descriptor_get(codec->id) : nullptr;
  return description != nullptr && (description->props & AV_CODEC_PROP_BITMAP_SUB) != 0;
}

}  // namespace

std::optional<std::string> journal_line(std::string_view line) {
  while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.remove_suffix(1);
  if (line.empty() || image_subtitle_refused(line)) return std::nullopt;
  // "[hevc @ 0x7f8c6c011c80] …", the parent's context before it when there is one; no 0x on Windows.
  constexpr std::string_view kAt = " @ ";
  constexpr std::size_t kShortest = 8;  // digits: a shorter number between "@" and "]" is part of the message
  std::string kept(line);
  for (std::size_t at = kept.find(kAt); at != std::string::npos; at = kept.find(kAt, at + 1)) {
    const std::size_t digits = at + kAt.size();
    const std::size_t end = kept.find_first_not_of("0123456789abcdefABCDEFx", digits);
    if (end != std::string::npos && kept[end] == ']' && end - digits >= kShortest) kept.erase(at, end - at);
  }
  return kept;
}

namespace {

void on_ffmpeg_log(void* context, int level, const char* format, std::va_list args) {
  if (level > AV_LOG_ERROR) return;
  std::array<char, 1024> buffer{};
  // The state FFmpeg keeps from one call to the next to stitch back a line written in several pieces; one per
  // decoding thread, otherwise two threads fight over it and each call starts again from 1.
  thread_local int prefix = 1;
  av_log_format_line2(context, level, format, args, buffer.data(), static_cast<int>(buffer.size()), &prefix);
  const std::optional<std::string> line = journal_line(buffer.data());
  if (!line) return;
  static const auto log = make_logger();
  Folded& state = folded();
  std::vector<std::string> out;
  {
    const std::scoped_lock lock(state.mutex);
    out = state.folder.push(*line, std::chrono::steady_clock::now());
  }
  for (const std::string& text : out) log->error("{}", text);
}

}  // namespace

void write_ffmpeg_counts() {
  std::vector<std::string> counts;
  {
    const std::scoped_lock lock(folded().mutex);
    counts = folded().folder.take_counts();
  }
  for (const std::string& text : counts) make_logger()->error("{}", text);
}

void route_ffmpeg_log_to_journal() {
  av_log_set_level(AV_LOG_ERROR);
  av_log_set_callback(on_ffmpeg_log);
}

}  // namespace kirari::media
