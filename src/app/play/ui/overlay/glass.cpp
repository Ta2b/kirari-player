// Liquid Glass's playback bar, after the player of Apple's TV app on macOS 26 and 27: the transport as round
// lenses in the middle of the picture, small capsules in the corners, and the timeline laid on the picture
// itself, under the title. Nothing holds the whole: Apple keeps glass for the controls.
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <string>

#include <imgui.h>

#include "app/play/ui/ellipsis.h"
#include "app/play/ui/overlay/acts.h"
#include "app/play/ui/overlay/overlay.h"
#include "app/play/ui/overlay/parts.h"
#include "app/play/ui/series_heading.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play::overlay {
namespace {

constexpr float kMargin = 28.0F;   // from the capsules, the title and the timeline to the window
constexpr float kCapsule = 38.0F;  // their height
constexpr float kStep = 38.0F;     // from one button of a capsule to the next
constexpr float kIn = 4.0F;        // from the ends of a capsule to its first button
constexpr float kApart = 10.0F;    // between two capsules
constexpr float kSlider = 104.0F;
constexpr float kTimeline = 30.0F;  // from the bottom of the window to its middle
constexpr float kRow = 72.0F;       // the same, of the capsules over it

// The lenses in the middle: their diameters, and their centres from that of the play button.
constexpr float kPlay = 84.0F;
constexpr float kSkip = 58.0F;
constexpr float kEpisode = 46.0F;
constexpr float kNear = 112.0F;
constexpr float kFar = 188.0F;

constexpr ImVec4 kLit = theme::rgb(0xFFFFFF, 0.16F);
constexpr Face kFace{.size = 34.0F, .icon = 19.0F, .round = 17.0F, .lit = kLit, .strong = true};
constexpr PictureLook kPicture{.pad = 11.0F, .gap = 7.0F, .text = 0.94F};

constexpr std::initializer_list<Act> kTracks{Act::Audio, Act::Subtitles};

void glass(const Overlay& o, ImVec2 min, ImVec2 max, const theme::Pane& pane) {
  o.pen.list->PushClipRectFullScreen();
  draw_panel(o, o.pen.list, min, max, {.round = 999.0F, .pane = &pane});
  o.pen.list->PopClipRect();
}

float margin(const Overlay& o) {
  return o.px(std::clamp(o.screen.x / o.pen.scale * 0.03F, 12.0F, kMargin));
}

// A capsule of `count` buttons.
float capsule_width(const Overlay& o, int count) {
  return count == 0 ? 0.0F : o.px(kStep * static_cast<float>(count) + 2.0F * kIn);
}

float picture_capsule(const Overlay& o, const Acts& acts) {
  return acts.has(Act::Picture) ? picture_width(o, kFace, kPicture) + o.px(2.0F * kIn + kApart) : 0.0F;
}

// The lenses shrink with a low window, which has the two other rows to hold too.
float lens_scale(const Overlay& o) {
  return std::clamp(o.screen.y / o.pen.scale / 620.0F, 0.52F, 1.0F);
}

float transport_width(const Overlay& o, const Acts& acts) {
  const int around =
      std::max(acts.count({Act::EpisodeBack, Act::Back}), acts.count({Act::EpisodeNext, Act::Forward}));
  const float reach = around == 0   ? kPlay * 0.5F
                      : around == 1 ? kNear + kSkip * 0.5F
                                    : kFar + kEpisode * 0.5F;
  return o.px(2.0F * reach * lens_scale(o));
}

// Each of the three rows has its own width to hold: the widest decides.
float needed(const Overlay& o, const Acts& acts) {
  const float top = capsule_width(o, 2) + o.px(kApart) + (acts.has(Act::Mute) ? capsule_width(o, 1) : 0.0F) +
                    (acts.has(Act::VolumeSlider) ? o.px(kSlider + 10.0F) : 0.0F);
  const float bottom = picture_capsule(o, acts) + capsule_width(o, acts.count(kTracks)) + o.px(150.0F);
  return std::max({top, bottom, transport_width(o, acts)}) + 2.0F * margin(o);
}

// --- The corners ---

void draw_window_capsule(Overlay& o, const Acts& shown) {
  const float in = margin(o);
  const ImVec2 min{in, in};
  const ImVec2 max{min.x + capsule_width(o, 2), min.y + o.px(kCapsule)};
  begin_zone(o, "##corner", min, max);
  glass(o, min, max, theme::look().bar);
  float x = min.x + o.px(kIn + kStep * 0.5F);
  for (const Act act : {Act::Fullscreen, Act::Settings}) {
    act_button(o, shown, act, {x, (min.y + max.y) * 0.5F}, kFace);
    x += o.px(kStep);
  }
  end_zone(o);
}

void draw_sound_capsule(Overlay& o, const Acts& shown) {
  if (!shown.has(Act::Mute)) return;
  const float slider = shown.has(Act::VolumeSlider) ? o.px(kSlider + 10.0F) : 0.0F;
  const ImVec2 max{o.screen.x - margin(o), margin(o) + o.px(kCapsule)};
  const ImVec2 min{max.x - capsule_width(o, 1) - slider, max.y - o.px(kCapsule)};
  const float cy = (min.y + max.y) * 0.5F;
  begin_zone(o, "##sound", min, max);
  glass(o, min, max, theme::look().bar);
  if (slider > 0.0F)
    volume_slider(o, {min.x + o.px(14.0F), cy}, o.px(kSlider), o.px(kCapsule),
                  {.thick = 5.0F,
                   .knob = 14.0F,
                   .rest = theme::rgb(0xFFFFFF, 0.30F),
                   .filled = theme::rgb(0xFFFFFF),
                   .knob_color = theme::rgb(0xFFFFFF),
                   .unity = false,
                   .knob_width = 21.0F});
  act_button(o, shown, Act::Mute, {max.x - o.px(kIn + kStep * 0.5F), cy}, kFace);
  end_zone(o);
}

// --- The middle ---

void draw_transport(Overlay& o, const Acts& shown) {
  const float scale = lens_scale(o);
  // Between the two rows, which a low window brings closer than its own middle allows.
  const float above = margin(o) + o.px(kCapsule);
  const float below = o.screen.y - o.px(kRow + kCapsule * 0.5F);
  const ImVec2 centre{o.screen.x * 0.5F,
                      std::min(o.screen.y * 0.5F,
                               std::max(below - o.px(kPlay * 0.5F * scale + 4.0F), (above + below) * 0.5F))};
  // A lens only carries a large glyph, which stands on a lighter ground than a text.
  theme::Pane clear = theme::look().bar;
  clear.brightest = std::max(clear.brightest, 0.30F);
  const float half = transport_width(o, shown) * 0.5F;
  const float tall = o.px(kPlay * 0.5F * scale);
  if (o.message_over(centre.y + tall)) return;
  begin_zone(o, "##transport", {centre.x - half, centre.y - tall}, {centre.x + half, centre.y + tall});
  const auto lens = [&](Act act, float out, float size, float icon) {
    if (!shown.has(act)) return;
    const ImVec2 at{centre.x + o.px(out * scale), centre.y};
    const float radius = o.px(size * scale * 0.5F);
    glass(o, {at.x - radius, at.y - radius}, {at.x + radius, at.y + radius}, clear);
    act_button(o, shown, act, at,
               {.size = size * scale, .icon = icon * scale, .round = size * scale * 0.5F, .lit = kLit});
  };
  lens(Act::Play, 0.0F, kPlay, 46.0F);
  const auto side = [&](Act skip, Act episode, float way) {
    lens(skip, way * kNear, kSkip, 30.0F);
    lens(episode, way * (shown.has(skip) ? kFar : kNear), kEpisode, 22.0F);
  };
  side(Act::Back, Act::EpisodeBack, -1.0F);
  side(Act::Forward, Act::EpisodeNext, 1.0F);
  end_zone(o, false);
}

// --- The foot ---

// The capsules against the right edge; the left end of what they take.
float draw_track_capsules(Overlay& o, const Acts& shown, float right, float cy) {
  const float half = o.px(kCapsule * 0.5F);
  const float menu = cy - half - o.px(10.0F);
  float end = right;
  if (const int tracks = shown.count(kTracks); tracks > 0) {
    const ImVec2 min{end - capsule_width(o, tracks), cy - half};
    glass(o, min, {end, cy + half}, theme::look().bar);
    float x = min.x + o.px(kIn + kStep * 0.5F);
    for (const Act act : kTracks) {
      if (!shown.has(act)) continue;
      act_button(o, shown, act, {x, cy}, kFace, menu);
      x += o.px(kStep);
    }
    end = min.x - o.px(kApart);
  }
  if (!shown.has(Act::Picture)) return end;
  const ImVec2 min{end - picture_width(o, kFace, kPicture) - o.px(2.0F * kIn), cy - half};
  glass(o, min, {end, cy + half}, theme::look().bar);
  picture_button(o, shown, {min.x + o.px(kIn), cy}, kFace, kPicture, menu);
  return min.x - o.px(kApart);
}

// The series in bold, over it a small line with the episode and the chapter.
void draw_title(Overlay& o, const Acts& shown, float left, float right) {
  const SeriesHeading& heading = series_heading(o.look.title);
  const TextLook large{.size = 1.55F, .strong = true, .shadow = true};
  const TextLook small{.size = 0.93F, .shadow = true};
  const float title_y = o.screen.y - o.px(kTimeline + 29.0F);
  draw_text(o, {left, title_y}, ellipsize_title(heading.series, (right - left) / (large.size * 1.08F)),
            large);
  const float line_y = title_y - o.px(24.0F);
  float x = left;
  if (!heading.episode.empty()) x += draw_text(o, {x, line_y}, heading.episode, small);
  if (!shown.has(Act::Chapter)) return;
  if (x > left) x += draw_text(o, {x, line_y}, " \u00B7", small);
  Face face{.size = 24.0F, .round = 12.0F, .lit = kLit};
  face.ink = theme::rgb(0xFFFFFF, 0.88F);
  // The background of the chapter goes past its text, which lines up with the title when it is alone.
  const float pad = o.px(x > left ? 5.0F : 0.0F);  // the space after the dot
  chapter_button(o, {x, line_y}, right - x, face, pad, small.size, line_y - o.px(20.0F));
}

void draw_timeline(Overlay& o, float left, float right) {
  const float y = o.screen.y - o.px(kTimeline);
  const TextLook time{.size = 0.93F, .strong = true, .shadow = true};
  const ClockText clock = clock_text(o.view, o.look.remaining_time);
  const ClockText widest = widest_clock(o.view, o.look.remaining_time);
  draw_text(o, {left, y}, clock.position, time);
  const float total = text_width(widest.total, time);
  draw_text(o, {right - text_width(clock.total, time), y}, clock.total, time);
  clock_button(o, {right - total, y - o.px(11.0F)}, {right, y + o.px(11.0F)});
  const float gap = o.px(12.0F);
  const Seek seek =
      take_seek(o, {left + text_width(widest.position, time) + gap, right - total - gap}, y, o.px(24.0F));
  draw_rail(o, seek,
            {.thick = 6.0F,
             .thick_lit = 8.0F,
             .rest = theme::rgb(0xFFFFFF, 0.32F),
             .ghost = theme::rgb(0xFFFFFF, 0.24F),
             .played = theme::rgb(0xFFFFFF),
             .knob = 15.0F,
             .knob_lit = 18.0F,
             .knob_width = 22.0F,
             .knob_color = theme::rgb(0xFFFFFF)});
  draw_seek_hint(o, seek, y - o.px(16.0F));
}

}  // namespace

void draw_glass(Overlay& o) {
  // The clear glass asks for a dimmed picture; the title and the timeline have nothing else behind them.
  const float high = o.screen.y;
  shade(o, 0.0F, high, {{0.0F, 0.16F}, {1.0F, 0.16F}});
  shade(o, high - o.px(230.0F), high, {{0.0F, 0.0F}, {0.35F, 0.16F}, {0.7F, 0.42F}, {1.0F, 0.56F}});
  const Acts shown =
      fit(available(o.view, o.look), o.screen.x, [&](const Acts& acts) { return needed(o, acts); });
  draw_window_capsule(o, shown);
  draw_sound_capsule(o, shown);
  // An open menu takes the middle: its panes would stand on the lenses, and glass on glass is drawn plain.
  if (!ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup)) draw_transport(o, shown);

  const float left = margin(o);
  const float right = o.screen.x - left;
  begin_zone(o, "##controls", {0.0F, high - o.px(kRow + 30.0F)}, o.screen);
  const float ends = draw_track_capsules(o, shown, right, high - o.px(kRow));
  draw_title(o, shown, left, ends - o.px(12.0F));
  draw_timeline(o, left, right);
  end_zone(o);
}

}  // namespace kirari::app::play::overlay
