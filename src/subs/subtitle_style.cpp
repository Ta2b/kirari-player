// The viewer's subtitle style given to libass (subtitle_style.h).
#include "subs/subtitle_style.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>

#include <ass/ass.h>

namespace kirari::subs {
namespace {

// --- The style's fields ---

// libass writes a color 0xRRGGBBTT, TT the transparency.
constexpr std::uint32_t kOpaque = 0x00;
constexpr std::uint32_t kInvisible = 0xFF;
constexpr std::uint32_t kBoxTransparency = 0x60;  // the box lets 38 % of the picture through

std::uint32_t ass_color(std::uint32_t rgb, std::uint32_t transparency) {
  return (rgb << 8U) | transparency;
}

std::string family_of(const SubtitleStyle& style) {
  return style.font.empty() ? std::string(kDefaultSubtitleFamily) : style.font;
}

// The colors, the outline and the shadow. unit: the thickness of the default outline and of the default
// shadow, in the units the style is written in.
void paint(ass_style& out, const SubtitleStyle& style, double unit) {
  out.PrimaryColour = ass_color(style.text_color, kOpaque);
  out.SecondaryColour = out.PrimaryColour;  // karaoke: a syllable still to come reads like the others
  if (style.box) {
    // BorderStyle 4, a single box behind the whole cue, in the shadow's color. BorderStyle 3 draws one per
    // line and per change of style, which overlap: the picture shows through less there, as darker bars. Its
    // margin is an outline nobody sees, which libass counts in the height of a cue: that of Shadow would lie
    // over the box of the next cue.
    constexpr double kBoxMargin = 3.0;
    out.BorderStyle = 4;
    out.OutlineColour = ass_color(0, kInvisible);
    out.BackColour = ass_color(0, kBoxTransparency);
    out.Outline = kBoxMargin * unit;
    out.Shadow = 0.0;
    return;
  }
  out.BorderStyle = 1;
  out.OutlineColour = ass_color(style.outline_color, kOpaque);
  out.BackColour = ass_color(0, kOpaque);
  out.Outline = unit * style.outline / 100.0;
  out.Shadow = unit * style.shadow / 100.0;
}

// --- The script's units ---

// The default outline and shadow: one line out of 360 (text_track_header's PlayResY).
constexpr double kStyleLines = 360.0;
// The script height libass assumes for the fields of an override, before it scales them to the track's.
constexpr double kOverrideLines = 288.0;

// The script's height, as libass fills it in at its first image when the header leaves it out
// (ass_lazy_track_init).
int script_height(const ass_track& track) {
  if (track.PlayResY > 0) return track.PlayResY;
  if (track.PlayResX <= 0) return 288;
  if (track.PlayResX == 1280) return 1024;
  return std::max(1, track.PlayResX * 3 / 4);
}

// The thickness that covers one line out of 360 on the picture, in the units of an override. libass
// multiplies an override by the script's height / 288; then an outline counts in script lines, or, without
// ScaledBorderAndShadow, in lines of the layout (the script's, otherwise the video's).
double override_unit(const ass_track& track, int storage_height) {
  const double script = script_height(track);
  double lines = script;
  if (track.ScaledBorderAndShadow == 0) {
    if (track.LayoutResX > 0 && track.LayoutResY > 0) {
      lines = track.LayoutResY;
    } else if (storage_height > 0) {
      lines = storage_height;
    }
  }
  return lines / kStyleLines * (kOverrideLines / script);
}

// --- Lines without a place of their own ---

// The tags after which libass leaves a line where its author put it (ass_event_has_hard_overrides, which it
// does not export), and the effects that move one.
bool placed_by_script(const ass_event& event) {
  if (event.Effect != nullptr) {
    const std::string_view effect(event.Effect);
    if (effect.starts_with("Banner;") || effect.starts_with("Scroll ")) return true;
  }
  const std::string_view text(event.Text != nullptr ? event.Text : "");
  bool in_tags = false;
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (!in_tags) {
      if (text[i] == '\\') {
        ++i;  // an escaped brace opens nothing
      } else if (text[i] == '{') {
        in_tags = true;
      }
      continue;
    }
    if (text[i] == '}') in_tags = false;
    if (text[i] != '\\') continue;
    const std::string_view tag = text.substr(i + 1);
    constexpr std::array<std::string_view, 5> kPlacing{"p", "move", "clip", "iclip",
                                                       "org"};  // \pos, \pbo, \p1
    if (std::ranges::any_of(kPlacing, [&](std::string_view name) { return tag.starts_with(name); }))
      return true;
  }
  return false;
}

constexpr int kVerticalAlignment = VALIGN_TOP | VALIGN_CENTER;

}  // namespace

// --- Giving the style ---

void style_text_track(ass_track& track, const SubtitleStyle& style) {
  if (track.n_styles <= 0) return;
  ass_style& out = track.styles[track.n_styles - 1];  // the header's Default: libass puts its own before it
  const std::string family = family_of(style);
  // libass frees FontName with free() (ass_free_style): the copy comes from malloc.
  if (char* name = static_cast<char*>(std::malloc(family.size() + 1))) {  // NOLINT(*-no-malloc)
    std::memcpy(name, family.c_str(), family.size() + 1);
    std::free(out.FontName);  // NOLINT(*-no-malloc)
    out.FontName = name;
  }
  out.ScaleX = style.font.empty() ? kDefaultSubtitleScaleX : 1.0;
  out.Bold = style.bold ? 1 : 0;
  paint(out, style, 1.0);
}

void style_dialogue(ass_renderer& renderer, const ass_track& track, const SubtitleStyle& style,
                    int storage_height) {
  // libass's own default: the font scale spares the signs too.
  int fields = ASS_OVERRIDE_BIT_SELECTIVE_FONT_SCALE;
  if (style.on_styled) {
    std::string family = family_of(style);
    ass_style wanted{};
    wanted.FontName = family.data();  // copied
    paint(wanted, style, override_unit(track, storage_height));
    ass_set_selective_style_override(&renderer, &wanted);
    fields |= ASS_OVERRIDE_BIT_FONT_NAME | ASS_OVERRIDE_BIT_COLORS | ASS_OVERRIDE_BIT_BORDER;
  }
  ass_set_selective_style_override_enabled(&renderer, fields);
}

// --- Lowering the lines ---

double lowest_line_position(const ass_track& track, long long now_ms, double picture_height,
                            double line_height) {
  constexpr double kLeastMargin = 0.01;
  const double script = script_height(track);
  double lowest = std::numeric_limits<double>::max();
  for (int i = 0; i < track.n_events; ++i) {
    const ass_event& event = track.events[i];
    if (event.Start > now_ms || now_ms >= event.Start + event.Duration) continue;
    if (event.Style < 0 || event.Style >= track.n_styles) continue;
    const ass_style& style = track.styles[event.Style];
    if ((style.Alignment & kVerticalAlignment) != 0 || placed_by_script(event)) continue;
    const double margin = (event.MarginV != 0 ? event.MarginV : style.MarginV) / script;
    const double way = line_height - margin * picture_height;  // from the line's place to the top
    if (way <= 0.0) continue;
    lowest = std::min(lowest, std::max(margin - kLeastMargin, 0.0) * picture_height / way * 100.0);
  }
  return lowest;
}

}  // namespace kirari::subs
