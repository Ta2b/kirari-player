// Reading SRT files and the ASS header of text tracks (srt.h). The splitting follows FFmpeg's SRT demuxer
// (libavformat/srtdec.c), mpv's: the timestamps delimit the cues.
#include "subs/srt.h"

#include <algorithm>
#include <format>
#include <optional>
#include <span>
#include <utility>

#include "core/text.h"

namespace kirari::subs {
namespace {

// --- Lines ---

std::unexpected<Refusal> refuse_line(std::size_t line, std::string_view what, std::string_view text) {
  // The faulty line can be megabytes long (trapped file): 80 bytes are enough to recognize it, cut on the
  // start of a UTF-8 character.
  constexpr std::size_t kQuoted = 80;
  if (text.size() > kQuoted) {
    std::size_t cut = kQuoted;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0U) == 0x80U) --cut;
    text = text.substr(0, cut);
  }
  return std::unexpected(
      Refusal{RefusalCode::SubtitleFormat, std::format("SRT, line {}: {} \"{}\"", line, what, text)});
}

bool is_space(char c) {
  return c == ' ' || c == '\t';
}
bool is_digit(char c) {
  return c >= '0' && c <= '9';
}

bool is_blank(std::string_view line) {
  return core::trim(line).empty();
}

bool is_index(std::string_view line) {
  line = core::trim(line);
  if (line.empty()) return false;
  for (const char c : line) {
    if (!is_digit(c)) return false;
  }
  return true;
}

// Lines without their ending: '\n', "\r\n" or a lone '\r' (old Mac, some editors).
std::vector<std::string_view> split_lines(std::string_view text) {
  std::vector<std::string_view> lines;
  while (!text.empty()) {
    const std::size_t end = text.find_first_of("\r\n");
    lines.push_back(text.substr(0, end));
    if (end == std::string_view::npos) break;
    const bool crlf = text[end] == '\r' && end + 1 < text.size() && text[end + 1] == '\n';
    text.remove_prefix(end + (crlf ? 2 : 1));
  }
  return lines;
}

// --- Timestamps ---

// Between min_digits and max_digits decimal digits, consumed at the head of s.
std::optional<int> take_number(std::string_view& s, std::size_t min_digits, std::size_t max_digits) {
  std::size_t count = 0;
  int value = 0;
  while (count < s.size() && count < max_digits && is_digit(s[count])) {
    value = value * 10 + (s[count] - '0');
    ++count;
  }
  if (count < min_digits) return std::nullopt;
  s.remove_prefix(count);
  return value;
}

bool take(std::string_view& s, std::string_view token) {
  if (!s.starts_with(token)) return false;
  s.remove_prefix(token.size());
  return true;
}

// "01:02:03,456" (or ".456") in microseconds, negative after "-".
std::optional<std::int64_t> take_timestamp(std::string_view& s) {
  const bool negative = take(s, "-");
  const auto hours = take_number(s, 1, 2);
  if (!hours || !take(s, ":")) return std::nullopt;
  const auto minutes = take_number(s, 2, 2);
  if (!minutes || !take(s, ":")) return std::nullopt;
  const auto seconds = take_number(s, 2, 2);
  if (!seconds || !(take(s, ",") || take(s, "."))) return std::nullopt;
  const auto millis = take_number(s, 1, 3);  // an integer of milliseconds, like sscanf in FFmpeg
  if (!millis || *hours > kSrtMaxHours || *minutes > 59 || *seconds > 59) return std::nullopt;
  const std::int64_t total_seconds = (std::int64_t{*hours} * 60 + *minutes) * 60 + *seconds;
  const std::int64_t us = total_seconds * 1'000'000 + std::int64_t{*millis} * 1000;
  return negative ? -us : us;
}

struct Timing {
  std::int64_t start_us = 0;
  std::int64_t end_us = 0;
};

// "start --> end", possibly followed by coordinates, ignored.
std::optional<Timing> parse_timing(std::string_view line) {
  line = core::trim(line);
  const auto start = take_timestamp(line);
  if (!start) return std::nullopt;
  line = core::trim(line);
  if (!take(line, "-->")) return std::nullopt;
  line = core::trim(line);
  const auto end = take_timestamp(line);
  if (!end || !(line.empty() || is_space(line.front()))) return std::nullopt;
  return Timing{*start, *end};
}

// What sets a cue aside with its text; nullptr: it is read.
const char* fault_of(const std::optional<Timing>& timing) {
  if (!timing) return "timestamp expected";
  if (timing->end_us < timing->start_us) return "end before start";
  if (timing->start_us < 0 && timing->end_us <= 0) return "over before the start of the video";
  return nullptr;
}

// A cue still on screen at 0 starts there.
SrtCue cue_of(const Timing& timing, std::string&& text) {
  return {.start_us = std::max<std::int64_t>(timing.start_us, 0),
          .end_us = timing.end_us,
          .text = std::move(text)};
}

// --- Start of a cue ---

// A line that presents itself as a timestamp: a digit at the head, or its sign, and an arrow. Well or badly
// formed, it opens a cue; badly formed, it is refused.
bool looks_like_timing(std::string_view line) {
  line = core::trim(line);
  if (line.starts_with('-')) line.remove_prefix(1);
  return !line.empty() && is_digit(line.front()) && line.find("-->") != std::string_view::npos;
}

// The timestamp line of the cue whose number is at i: the next line, or the next after blank lines ("1", a
// blank line, then the timestamp, as some editors export); nothing if no timestamp follows.
std::optional<std::size_t> timing_after_index(std::span<const std::string_view> lines, std::size_t i) {
  if (!is_index(lines[i])) return std::nullopt;
  std::size_t next = i + 1;
  while (next < lines.size() && is_blank(lines[next])) ++next;
  return next < lines.size() && looks_like_timing(lines[next]) ? std::optional(next) : std::nullopt;
}

// A cue starts at i: its timestamp, or its number before it.
bool starts_cue(std::span<const std::string_view> lines, std::size_t i) {
  return looks_like_timing(lines[i]) || timing_after_index(lines, i).has_value();
}

}  // namespace

// --- Header of text tracks ---

namespace {

constexpr std::string_view kHeaderTop =
    "[Script Info]\n"
    "ScriptType: v4.00+\n"
    "PlayResX: 640\n"
    "PlayResY: 360\n"
    "ScaledBorderAndShadow: yes\n"
    "YCbCr Matrix: None\n"
    "\n"
    "[V4+ Styles]\n"
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
    "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
    "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n";
constexpr std::string_view kEvents =
    "\n"
    "[Events]\n"
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n";

// The style of Crunchyroll's French subtitles (cr_fr script: Trebuchet MS 22 on 360 lines, bold, black
// outline and shadow of 1, bottom margin of 25), with Gandhi Sans widened by 5% in place of the proprietary
// Trebuchet MS. The player attaches the font (app/play/session/subtitle_fonts.h); without it, libass takes
// its default font.
constexpr std::string_view kOutline =
    "Style: Default,Gandhi Sans,22,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
    "-1,0,0,0,105,100,0,0,1,1,1,2,2,2,25,1\n";
// The box: BorderStyle 3, a box in the outline's color (black at 38% transparency), its margin given by
// Outline, without shadow.
constexpr std::string_view kBox =
    "Style: Default,Gandhi Sans,22,&H00FFFFFF,&H000000FF,&H60000000,&H00000000,"
    "-1,0,0,0,105,100,0,0,3,3,0,2,2,2,25,1\n";

}  // namespace

std::string_view text_track_header(TextLook look) {
  static const std::string outline = std::format("{}{}{}", kHeaderTop, kOutline, kEvents);
  static const std::string box = std::format("{}{}{}", kHeaderTop, kBox, kEvents);
  return look == TextLook::Box ? box : outline;
}

// --- Splitting the file ---

std::expected<std::vector<SrtCue>, Refusal> parse_srt(std::string_view file,
                                                      std::vector<std::string>* skipped) {
  if (file.starts_with("\xEF\xBB\xBF")) file.remove_prefix(3);
  const std::vector<std::string_view> lines = split_lines(file);

  // A cue's text runs until the next cue, even without a blank line before its number; its blank lines are
  // discarded.
  std::vector<SrtCue> cues;
  std::vector<std::string> skipped_lines;
  std::size_t i = 0;
  while (i < lines.size()) {
    if (is_blank(lines[i])) {
      ++i;
      continue;
    }
    if (const auto timing_line = timing_after_index(lines, i)) i = *timing_line;  // cue number, optional
    const auto timing = parse_timing(lines[i]);
    const char* fault = fault_of(timing);
    if (fault != nullptr || !timing) {
      // A line that presents itself as a timestamp and is not one loses its cue, not the file. Text without a
      // timestamp before the first cue: this is not SRT.
      if (!looks_like_timing(lines[i])) return refuse_line(i + 1, fault, lines[i]);
      skipped_lines.push_back(refuse_line(i + 1, fault, lines[i]).error().detail);
      for (++i; i < lines.size() && !starts_cue(lines, i); ++i) {
      }
      continue;
    }
    ++i;

    std::string text;
    for (; i < lines.size() && !starts_cue(lines, i); ++i) {
      if (is_blank(lines[i])) continue;
      if (!text.empty()) text += '\n';
      text += lines[i];
    }
    cues.push_back(cue_of(*timing, std::move(text)));
  }
  // Nothing readable and faulty cues: the file is refused, at the first one.
  if (cues.empty() && !skipped_lines.empty())
    return std::unexpected(Refusal{RefusalCode::SubtitleFormat, skipped_lines.front()});
  if (skipped != nullptr) *skipped = std::move(skipped_lines);
  return cues;
}

}  // namespace kirari::subs
