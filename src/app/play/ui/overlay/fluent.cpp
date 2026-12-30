// Fluent's playback bar, after Windows 11's Media Player: an acrylic strip docked to the bottom of the
// window, the time at both ends of the progress bar, the transport in the middle around a ring of accent, and
// what plays at the left.
#include <algorithm>
#include <cmath>
#include <string>

#include <imgui.h>

#include "app/play/ui/overlay/acts.h"
#include "app/play/ui/overlay/overlay.h"
#include "app/play/ui/overlay/parts.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play::overlay {
namespace {

constexpr float kHeight = 112.0F;
constexpr float kButton = 40.0F;
constexpr float kStep = 42.0F;  // from one button to the next
constexpr float kPlay = 52.0F;
constexpr float kSlider = 104.0F;
constexpr float kPad = 14.0F;  // at both ends of the row
constexpr PictureLook kPicture{.whole = true, .pad = 10.0F, .gap = 9.0F, .icon = theme::rgb(0xFFFFFF)};

constexpr ImVec4 kLit = theme::rgb(0xFFFFFF, 0.09F);
constexpr ImVec4 kQuiet = theme::rgb(0xFFFFFF, 0.79F);
constexpr Face kFace{.size = kButton, .icon = 18.0F, .round = 4.0F, .lit = kLit};

// The transport stays in the middle of the window: the wider of its two sides decides what fits.
float needed(const Overlay& o, const Acts& acts) {
  const float right = o.px(kStep * static_cast<float>(acts.count({Act::Subtitles, Act::Audio, Act::Mute,
                                                                  Act::Settings, Act::Fullscreen})) +
                           (acts.has(Act::VolumeSlider) ? kSlider : 0.0F)) +
                      (acts.has(Act::Picture) ? picture_width(o, kFace, kPicture) + o.px(4.0F) : 0.0F);
  const float around = kStep * static_cast<float>(std::max(acts.count({Act::EpisodeBack, Act::Back}),
                                                           acts.count({Act::EpisodeNext, Act::Forward})));
  return 2.0F * (right + o.px(around + kPlay * 0.5F + 8.0F + kPad));
}

// What plays over its chapter, up to `right`.
void draw_title(Overlay& o, const Acts& shown, float left, float right, float cy, float menu) {
  const float room = right - left;
  if (room < o.px(56.0F)) return;
  const TextLook title{.size = 1.24F, .strong = true};
  Face chapter{.size = 26.0F, .round = 4.0F, .lit = kLit};
  chapter.ink = kQuiet;
  const float pad = o.px(6.0F);
  const bool both = shown.has(Act::Chapter) && !chapter_title(o).empty();
  draw_text(o, {left, both ? cy - o.px(12.0F) : cy}, title_in(o, room, title), title);
  // Its text lines up with the title, its background goes past it.
  if (both) chapter_button(o, {left - pad, cy + o.px(13.0F)}, room, chapter, pad, 0.93F, menu);
}

// Media Player's play button: a ring that goes from the accent to violet, nothing inside.
void draw_ring(const Overlay& o, ImVec2 centre) {
  const float radius = o.px(kPlay * 0.5F - 1.5F);
  ImDrawList* list = o.pen.list;
  const int first = list->VtxBuffer.Size;
  list->AddCircle(centre, radius, icons::white(o.pen.opacity), 0, o.px(3.0F));
  const ImVec4 end = theme::mix(theme::accent(), theme::rgb(0xB146C2), 0.85F);
  for (int v = first; v < list->VtxBuffer.Size; ++v) {
    ImDrawVert& vertex = list->VtxBuffer[v];
    // From the top left to the bottom right.
    const float way = (vertex.pos.x - centre.x + 2.0F * (vertex.pos.y - centre.y)) / (radius * 2.24F);
    ImVec4 color = theme::mix(theme::accent(), end, std::clamp(0.5F + 0.6F * way, 0.0F, 1.0F));
    color.w = static_cast<float>((vertex.col & IM_COL32_A_MASK) >> IM_COL32_A_SHIFT) / 255.0F;
    vertex.col = ImGui::ColorConvertFloat4ToU32(color);
  }
}

// The time played, the progress bar, the time left or the duration.
void draw_time_row(Overlay& o, ImVec2 min, ImVec2 max) {
  const float bar_y = min.y + o.px(22.0F);
  const ClockText clock = clock_text(o.view, o.look.remaining_time);
  const ClockText widest = widest_clock(o.view, o.look.remaining_time);
  const TextLook small{.size = 0.86F};
  const float pad = o.px(20.0F);
  const float gap = o.px(13.0F);
  const float left_room = text_width(widest.position, small);
  const float right_room = text_width(widest.total, small);
  draw_text(o, {min.x + pad, bar_y}, clock.position, small);
  draw_text(o, {max.x - pad - text_width(clock.total, small), bar_y}, clock.total, small);
  clock_button(o, {max.x - pad - right_room, bar_y - o.px(12.0F)}, {max.x - pad, bar_y + o.px(12.0F)});
  const Seek seek =
      take_seek(o, {min.x + pad + left_room + gap, max.x - pad - right_room - gap}, bar_y, o.px(28.0F));
  draw_rail(o, seek,
            {.thick = 4.0F,
             .thick_lit = 6.0F,
             .round_parts = true,
             .rest = theme::rgb(0xFFFFFF, 0.54F),
             .ghost = theme::rgb(0xFFFFFF, 0.24F),
             .played = theme::accent(),
             .knob = 20.0F,
             .knob_lit = 21.0F,
             .knob_color = theme::rgb(0x454545),
             .inner = 12.0F});
  draw_seek_hint(o, seek, min.y - o.px(8.0F));
}

// From the right: settings, full screen, the sound, the tracks, what the chain does.
void draw_right(Overlay& o, const Acts& shown, float right, float cy, float menu) {
  const float step = o.px(kStep);
  float x = right - o.px(kButton) * 0.5F;
  for (const Act act : {Act::Settings, Act::Fullscreen}) {
    act_button(o, shown, act, {x, cy}, kFace);
    x -= step;
  }
  if (shown.has(Act::Mute)) {
    // The slider opens under the pointer, on the left of its button's place.
    const float slider = shown.has(Act::VolumeSlider) ? o.px(kSlider) : 0.0F;
    const float open = slider > 0.0F ? sound_open() : 0.0F;
    const float half = o.px(kButton) * 0.5F;
    const float edge = x + half;
    x -= open * slider;
    follow_sound(o, {x - half, cy - half}, {edge, cy + half});
    volume_slider(o, {x + half, cy}, slider - o.px(8.0F), o.px(kButton),
                  {.thick = 4.0F,
                   .knob = 20.0F,
                   .rest = theme::rgb(0xFFFFFF, 0.54F),
                   .filled = theme::accent(),
                   .knob_color = theme::rgb(0x454545),
                   .inner = 12.0F,
                   .unity = false},
                  open);
    act_button(o, shown, Act::Mute, {x, cy}, kFace);
    x -= step;
  }
  for (const Act act : {Act::Audio, Act::Subtitles}) {
    if (!shown.has(act)) continue;
    act_button(o, shown, act, {x, cy}, kFace, menu);
    x -= step;
  }
  PictureLook picture = kPicture;
  picture.icon = theme::accent();
  x += step - o.px(kButton * 0.5F + 4.0F);
  picture_button(o, shown, {x - picture_width(o, kFace, picture), cy}, kFace, picture, menu);
}

}  // namespace

void draw_fluent(Overlay& o) {
  const ImVec2 min{0.0F, o.screen.y - o.px(kHeight)};
  const ImVec2 max = o.screen;
  begin_zone(o, "##controls", min, max);
  draw_panel(o, o.pen.list, min, max,
             {.fill = theme::rgb(0x202020, 0.86F), .edge = {}, .round = 0.0F, .pane = &theme::look().bar});
  // Docked: a line on its free side only.
  o.pen.list->AddRectFilled(min, {max.x, min.y + std::max(1.0F, std::round(o.px(1.0F)))},
                            icons::white(0.08F * o.pen.opacity));
  draw_time_row(o, min, max);

  const float cy = min.y + o.px(70.0F);
  const Acts shown =
      fit(available(o.view, o.look), max.x - min.x, [&](const Acts& acts) { return needed(o, acts); });
  const float menu = min.y - o.px(10.0F);
  const float step = o.px(kStep);
  const float centre = (min.x + max.x) * 0.5F;
  const float side = o.px(kPlay * 0.5F + 8.0F + kButton * 0.5F);

  act_button(o, shown, Act::Play, {centre, cy},
             {.size = kPlay, .icon = 24.0F, .round = kPlay * 0.5F, .lit = kLit});
  draw_ring(o, {centre, cy});
  float left = centre - side;
  for (const Act act : {Act::Back, Act::EpisodeBack}) {
    if (!shown.has(act)) continue;
    act_button(o, shown, act, {left, cy}, kFace);
    left -= step;
  }
  float right = centre + side;
  for (const Act act : {Act::Forward, Act::EpisodeNext}) {
    if (!shown.has(act)) continue;
    act_button(o, shown, act, {right, cy}, kFace);
    right += step;
  }
  draw_title(o, shown, o.px(20.0F), left + o.px(kButton * 0.5F - 16.0F), cy, menu);
  draw_right(o, shown, max.x - o.px(kPad), cy, menu);
  end_zone(o);
}

}  // namespace kirari::app::play::overlay
