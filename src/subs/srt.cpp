// Reading SRT and WebVTT files and the ASS header of text tracks (srt.h). The splitting of SRT follows
// FFmpeg's demuxer (libavformat/srtdec.c), mpv's: the timestamps delimit the cues.
#include "subs/srt.h"

#include <algorithm>
#include <format>
#include <iterator>
#include <optional>
#include <span>
#include <utility>

#include "core/text.h"

namespace kirari::subs {
namespace {

// --- Lines ---

std::unexpected<Refusal> refuse_line(TextMarkup markup, std::size_t line, std::string_view what,
                                     std::string_view text) {
  // The faulty line can be megabytes long (trapped file): 80 bytes are enough to recognize it, cut on the
  // start of a UTF-8 character.
  constexpr std::size_t kQuoted = 80;
  if (text.size() > kQuoted) {
    std::size_t cut = kQuoted;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0U) == 0x80U) --cut;
    text = text.substr(0, cut);
  }
  return std::unexpected(
      Refusal{RefusalCode::SubtitleFormat,
              std::format("{}, line {}: {} \"{}\"", markup == TextMarkup::WebVtt ? "WebVTT" : "SRT", line,
                          what, text)});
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

// A cue's number, plain or followed by the file's mark ("1.").
bool is_index(std::string_view line, std::string_view mark) {
  line = core::trim(line);
  if (line.ends_with(mark)) line.remove_suffix(mark.size());
  if (line.empty()) return false;
  for (const char c : line) {
    if (!is_digit(c)) return false;
  }
  return true;
}

// Lines without their ending: '\n', "\r\n" or a lone '\r' (old Mac, some editors); a BOM at the head is
// dropped.
std::vector<std::string_view> split_lines(std::string_view text) {
  if (text.starts_with("\xEF\xBB\xBF")) text.remove_prefix(3);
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

// "01:02:03,456" (or ".456") in microseconds, "02:03.456" too in WebVTT; negative after "-".
std::optional<std::int64_t> take_timestamp(std::string_view& s, TextMarkup markup) {
  const bool negative = take(s, "-");
  auto hours = take_number(s, 1, 2);
  if (!hours || !take(s, ":")) return std::nullopt;
  auto minutes = take_number(s, 2, 2);
  std::optional<int> seconds;
  if (take(s, ":")) {
    seconds = take_number(s, 2, 2);
  } else if (markup == TextMarkup::WebVtt) {
    seconds = minutes;
    minutes = hours;
    hours = 0;
  }
  if (!minutes || !seconds || !(take(s, ",") || take(s, "."))) return std::nullopt;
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
std::optional<Timing> parse_timing(std::string_view line, TextMarkup markup) {
  line = core::trim(line);
  const auto start = take_timestamp(line, markup);
  if (!start) return std::nullopt;
  line = core::trim(line);
  if (!take(line, "-->")) return std::nullopt;
  line = core::trim(line);
  const auto end = take_timestamp(line, markup);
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

// What the file writes after its numbers, read on the line before its first timestamp: "." of "1."; empty
// with plain numbers, where "1945." is a line of text.
std::string_view index_mark(std::string_view line) {
  constexpr std::string_view kMarks = ".):";
  line = core::trim(line);
  if (line.size() < 2 || !is_digit(line[line.size() - 2]) || !kMarks.contains(line.back())) return {};
  line.remove_prefix(line.size() - 1);
  return line;
}

// The timestamp line of the cue whose number is at i: the next line, or the next after blank lines ("1", a
// blank line, then the timestamp, as some editors export); nothing if no timestamp follows.
std::optional<std::size_t> timing_after_index(std::span<const std::string_view> lines, std::size_t i,
                                              std::string_view mark) {
  if (!is_index(lines[i], mark)) return std::nullopt;
  std::size_t next = i + 1;
  while (next < lines.size() && is_blank(lines[next])) ++next;
  return next < lines.size() && looks_like_timing(lines[next]) ? std::optional(next) : std::nullopt;
}

// A cue starts at i: its timestamp, or its number before it.
bool starts_cue(std::span<const std::string_view> lines, std::size_t i, std::string_view mark) {
  return looks_like_timing(lines[i]) || timing_after_index(lines, i, mark).has_value();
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
// The box: libass's BorderStyle 4, a single box behind the whole cue, in the shadow's color (black at 38%
// transparency). BorderStyle 3 draws one per line and per change of style, which overlap: the picture shows
// through less there, as darker bars. Its margin is an outline nobody sees, which libass counts in the height
// of a cue: that of Shadow would lie over the box of the next cue.
constexpr std::string_view kBox =
    "Style: Default,Gandhi Sans,22,&H00FFFFFF,&H000000FF,&HFF000000,&H60000000,"
    "-1,0,0,0,105,100,0,0,4,3,0,2,2,2,25,1\n";

}  // namespace

std::string_view text_track_header(TextLook look) {
  static const std::string outline = std::format("{}{}{}", kHeaderTop, kOutline, kEvents);
  static const std::string box = std::format("{}{}{}", kHeaderTop, kBox, kEvents);
  return look == TextLook::Box ? box : outline;
}

// --- Splitting the file ---

namespace {

// Nothing readable and faulty cues: the file is refused, at the first one.
std::expected<std::vector<SrtCue>, Refusal> read_cues(std::vector<SrtCue>&& cues,
                                                      std::vector<std::string>&& skipped_lines,
                                                      std::vector<std::string>* skipped) {
  if (cues.empty() && !skipped_lines.empty())
    return std::unexpected(Refusal{RefusalCode::SubtitleFormat, std::move(skipped_lines.front())});
  if (skipped != nullptr) *skipped = std::move(skipped_lines);
  return std::move(cues);
}

}  // namespace

std::expected<std::vector<SrtCue>, Refusal> parse_srt(std::string_view file,
                                                      std::vector<std::string>* skipped) {
  const std::vector<std::string_view> lines = split_lines(file);
  std::vector<SrtCue> cues;
  std::vector<std::string> skipped_lines;

  // What precedes the first timestamp (its number, a credit) is no cue. No timestamp at all: this is not SRT.
  const auto first = std::ranges::find_if(lines, looks_like_timing);
  auto i = static_cast<std::size_t>(first - lines.begin());
  const auto text_line = [](std::string_view line) { return !is_blank(line); };
  if (first == lines.end()) {
    const auto head = std::ranges::find_if(lines, text_line);
    if (head == lines.end()) return cues;
    return refuse_line(TextMarkup::Srt, static_cast<std::size_t>(head - lines.begin()) + 1,
                       fault_of(std::nullopt), *head);
  }
  const auto before = std::find_if(std::make_reverse_iterator(first), lines.rend(), text_line);
  const std::string_view mark = before == lines.rend() ? std::string_view{} : index_mark(*before);

  // A cue's text runs until the next cue, even without a blank line before its number; its blank lines are
  // discarded.
  while (i < lines.size()) {
    if (const auto timing_line = timing_after_index(lines, i, mark)) i = *timing_line;  // number, optional
    const auto timing = parse_timing(lines[i], TextMarkup::Srt);
    if (const char* fault = fault_of(timing); fault != nullptr || !timing) {
      // A line that presents itself as a timestamp and is not one loses its cue, not the file.
      skipped_lines.push_back(refuse_line(TextMarkup::Srt, i + 1, fault, lines[i]).error().detail);
      for (++i; i < lines.size() && !starts_cue(lines, i, mark); ++i) {
      }
      continue;
    }
    ++i;

    std::string text;
    for (; i < lines.size() && !starts_cue(lines, i, mark); ++i) {
      if (is_blank(lines[i])) continue;
      if (!text.empty()) text += '\n';
      text += lines[i];
    }
    cues.push_back(cue_of(*timing, std::move(text)));
  }
  return read_cues(std::move(cues), std::move(skipped_lines), skipped);
}

std::expected<std::vector<SrtCue>, Refusal> parse_webvtt(std::string_view file,
                                                         std::vector<std::string>* skipped) {
  const std::vector<std::string_view> lines = split_lines(file);
  const std::string_view head = lines.empty() ? std::string_view{} : lines.front();
  std::string_view after = head;
  if (!take(after, "WEBVTT") || !(after.empty() || is_space(after.front())))
    return refuse_line(TextMarkup::WebVtt, 1, "WEBVTT expected", head);

  constexpr std::string_view kArrow = "-->";
  std::vector<SrtCue> cues;
  std::vector<std::string> skipped_lines;
  for (std::size_t i = 1; i < lines.size();) {
    const std::size_t at = i++;
    // Everything outside the cues goes the same way: only a timestamp may hold an arrow.
    if (!lines[at].contains(kArrow)) continue;
    std::string text;
    for (; i < lines.size() && !is_blank(lines[i]) && !lines[i].contains(kArrow); ++i) {
      if (!text.empty()) text += '\n';
      text += lines[i];
    }
    const auto timing = parse_timing(lines[at], TextMarkup::WebVtt);
    if (const char* fault = fault_of(timing); fault != nullptr || !timing) {
      skipped_lines.push_back(refuse_line(TextMarkup::WebVtt, at + 1, fault, lines[at]).error().detail);
      continue;
    }
    cues.push_back(cue_of(*timing, std::move(text)));
  }
  return read_cues(std::move(cues), std::move(skipped_lines), skipped);
}

}  // namespace kirari::subs
