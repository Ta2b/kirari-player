// Text subtitles (SRT files, Matroska UTF-8 text packets) converted to ASS, so that libass stays the only
// renderer. Pure functions.
#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::subs {

struct SrtCue {
  std::int64_t start_us = 0;
  std::int64_t end_us = 0;
  std::string text;  // original SRT text, lines separated by '\n'
};

// Hours at most in an SRT timestamp.
inline constexpr int kSrtMaxHours = 99;

// The look of text subtitles (SRT, text tracks): black outline, or a dark box behind the text, more readable
// on a bright, busy image. ASS tracks keep their styles.
enum class TextLook : std::uint8_t { Outline, Box };

// ASS header of text tracks: a "Default" style on 640×360, in bold Gandhi Sans outlined in black (fansub
// anime subtitles), instead of FFmpeg's thin "sans-serif"; or the same text on a box (TextLook::Box).
std::string_view text_track_header(TextLook look = TextLook::Outline);

// Splits an SRT file in UTF-8 (BOM and CRLF line endings accepted). The timestamps delimit the cues, as in
// FFmpeg: a number stuck to the previous text still opens the next cue, a blank line in a text is discarded.
// A cue whose timestamp is malformed, out of range or whose end precedes its start is discarded with its
// text, and reported in `skipped` (one sentence per cue, with its line number); the rest of the file is read.
// Milliseconds are an integer of 1 to 3 digits, as in FFmpeg. SubtitleFormat refusal: text before the first
// timestamp, or no readable cue; the detail gives the line number.
std::expected<std::vector<SrtCue>, Refusal> parse_srt(std::string_view file,
                                                      std::vector<std::string>* skipped = nullptr);

// SRT text to ASS event text: <i> <b> <u> <s> and <font color face size> become ASS tags, '\n' becomes \N.
// ASS {…} blocks, frequent ({\an8}), pass as is; an unknown tag stays text.
std::string srt_text_to_ass(std::string_view text);

}  // namespace kirari::subs
