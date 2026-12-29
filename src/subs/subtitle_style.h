// The viewer's style of the dialogue: a text track (SRT, WebVTT, plain text), which names none, always takes
// it; a styled one (ASS, SSA) only on request, through libass's selective override
// (ass_set_selective_style_override, like mpv's sub-ass-override=force). libass leaves every line with \pos,
// \move, \clip, \org or a drawing as its author made it: the signs do not change.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

struct ass_track;
struct ass_renderer;

namespace kirari::subs {

// The font of the dialogue when none is chosen. The player attaches it (app/play/session/subtitle_fonts.h). A
// little narrower than Trebuchet MS: widened by 5 %, it keeps its line length.
inline constexpr std::string_view kDefaultSubtitleFamily = "Gandhi Sans";
inline constexpr double kDefaultSubtitleScaleX = 1.05;

struct SubtitleStyle {
  std::string font;                     // a family of the system; empty: kDefaultSubtitleFamily
  bool bold = true;                     // text tracks only: a styled line keeps its weight and its italics
  std::uint32_t text_color = 0xFFFFFF;  // 0xRRGGBB
  bool box = false;                     // a dark box behind the text instead of the outline and the shadow
  std::uint32_t outline_color = 0;      // 0xRRGGBB
  int outline = 100;                    // thickness, in percent of the default; 0: none
  int shadow = 100;                     // offset, likewise
  bool on_styled = false;               // the dialogue of styled tracks takes it too
  friend bool operator==(const SubtitleStyle&, const SubtitleStyle&) = default;
};

// The text track (text_track_header) takes the style.
void style_text_track(ass_track& track, const SubtitleStyle& style);

// The dialogue of a styled track takes the style, or gives the script's back (on_styled false).
// storage_height: the height ass_set_storage_size was given, the unit of the outlines of a script without
// "ScaledBorderAndShadow: yes".
void style_dialogue(ass_renderer& renderer, const ass_track& track, const SubtitleStyle& style,
                    int storage_height);

// How far the bottom lines on screen at now_ms may go down, in percent of the way libass moves them
// (ass_set_line_position): to 1 % of the picture's bottom edge, which would cut them. picture_height: the
// height the script is laid out on; line_height: the one its bottom lines are placed in, black bar included
// when they may use it.
double lowest_line_position(const ass_track& track, long long now_ms, double picture_height,
                            double line_height);

}  // namespace kirari::subs
