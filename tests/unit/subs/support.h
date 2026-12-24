// Tools of the subs tests: reference ASS script, canvas that composes a SubtitleFrame as render will,
// recording sink, temporary file.
#pragma once

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "subs/ass_library.h"
#include "subs/srt.h"
#include "subs/subtitle_frame.h"
#include "subs/subtitle_track.h"

namespace kirari::subs::test {

// ASS script on 640×360, one line per second:
//   [0, 1) s: Default style, bottom center, white bordered with black;
//   [1, 2) s: Top style, top center, yellow, without border;
//   [2, 3) s: \an7\pos(40,60), red, without border;
//   [3, 4) s: same place, \alpha&H80&;
//   [4, 5) s: \move(40,60,440,60), white, without border.
std::string_view reference_script();

// Script of n distinct lines, line i on [i, i + 1) s.
std::string numbered_script(int lines);

// Script on 640×360: on [0, 1) s, a drawn square (\p1) of 100 × 100, top-left corner at (100, 100), white,
// without border or shadow.
std::string square_script();

// The same white drawing, a square of side pixels, top-left corner at (left, top), on [0, 1) s: it can
// overflow the image.
std::string shape_script(int left, int top, int side);

// Script on 640×360 with `events` lines shown together on [0, 2) s: blurred text (\blur), edge blur with
// border and shadow (\be), blurred drawings, karaoke on a moving line. Enough work for libass's threads.
std::string busy_script(int events);

inline constexpr int kScriptWidth = 640;
inline constexpr int kScriptHeight = 360;

struct Box {
  int x0 = 0;
  int y0 = 0;
  int x1 = 0;  // excluded
  int y1 = 0;
  bool empty() const { return x1 <= x0 || y1 <= y0; }
};

// The output image after drawing the subtitles on a black background.
struct Canvas {
  int width = 0;
  int height = 0;
  std::vector<float> opacity;             // 1 − Π(1 − o)
  std::vector<std::array<float, 3>> rgb;  // 0 to 1

  float opacity_at(int x, int y) const;
  const std::array<float, 3>& rgb_at(int x, int y) const;
  // Smallest box of the pixels with opacity above the threshold.
  Box covered(float threshold = 0.1F) const;
};

Canvas draw(const SubtitleFrame& frame);

// Checks the atlas: rectangles inside, non-zero coverage in at least one, and nothing outside the rectangles.
void check_atlas(const SubtitleFrame& frame);

// System TrueType font (DejaVu Sans), read whole; empty if absent.
std::vector<std::byte> system_font_bytes();

// [Fonts] section of an ASS script: the font encoded as Aegisub does (6 bits per character, offset by 33,
// 80-character lines).
std::string ass_font_section(std::string_view file_name, const std::vector<std::byte>& font);

// The script with one more header line in [Script Info].
std::string with_info_line(std::string_view script, std::string_view line);

class RecordingSink final : public SubtitleSink {
 public:
  bool try_push(SubtitleFrame&& frame) override;
  void refused(const Refusal& refusal) override;
  void outdated() override;

  // Waits for at least count answers; false after the delay.
  bool wait_for_frames(std::size_t count, std::chrono::milliseconds timeout);
  std::size_t frame_count() const;
  std::vector<SubtitleFrame> take_frames();
  std::vector<Refusal> refusals() const;
  int outdated_count() const;

 private:
  mutable std::mutex mutex_;
  std::condition_variable arrived_;
  std::vector<SubtitleFrame> frames_;
  std::vector<Refusal> refusals_;
  int outdated_ = 0;
};

class TempFile {
 public:
  TempFile(std::string_view name, std::string_view contents);
  ~TempFile();
  TempFile(const TempFile&) = delete;
  TempFile& operator=(const TempFile&) = delete;
  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

// The track of an .srt file with these contents, read as the player reads it.
std::expected<SubtitleTrack, Refusal> srt_track(const AssLibrary& library, std::string_view contents,
                                                TextLook look = TextLook::Outline);

}  // namespace kirari::subs::test
