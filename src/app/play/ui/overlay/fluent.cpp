// Fluent's playback bar, after Windows 11's Media Player: an acrylic slab floating over the bottom, the time
// at both ends of the progress bar, the transport in the middle around an accent disc.
#include <algorithm>
#include <string>

#include <imgui.h>

#include "app/play/ui/overlay/acts.h"
#include "app/play/ui/overlay/overlay.h"
#include "app/play/ui/overlay/parts.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play::overlay {
namespace {

constexpr float kInset = 12.0F;   // of the slab in the window
constexpr float kHeight = 96.0F;  // of the slab
constexpr float kButton = 40.0F;
constexpr float kPlay = 48.0F;
constexpr float kSlider = 104.0F;

constexpr ImVec4 kLit = theme::rgb(0xFFFFFF, 0.09F);

// The transport stays in the middle of the window: the wider of its two sides decides what fits.
float needed(const Overlay& o, const Acts& acts) {
  const float left = kButton * static_cast<float>(acts.count({Act::Subtitles, Act::Audio})) +
                     (acts.has(Act::Chapter) ? chapter_width(o, o.px(10.0F), 0.94F) / o.pen.scale : 0.0F);
  const float right = kButton * static_cast<float>(acts.count({Act::Mute, Act::Settings, Act::Fullscreen})) +
                      (acts.has(Act::VolumeSlider) ? kSlider + 8.0F : 0.0F);
  const float around =
      kButton * static_cast<float>(std::max(acts.count({Act::EpisodeBack, Act::ChapterBack, Act::Back}),
                                            acts.count({Act::EpisodeNext, Act::ChapterNext, Act::Forward})));
  return o.px(2.0F * (std::max(left, right) + around + kPlay * 0.5F + 12.0F));
}

}  // namespace

void draw_fluent(Overlay& o) {
  shade(o, 0.0F, o.px(96.0F), {{0.0F, 0.55F}, {0.35F, 0.34F}, {0.7F, 0.10F}, {1.0F, 0.0F}});
  const TextLook title{.size = 0.95F, .shadow = true};
  draw_text(o, {o.px(20.0F), o.px(26.0F)}, title_in(o, o.screen.x - o.px(40.0F), title), title);

  const ImVec2 min{o.px(kInset), o.screen.y - o.px(kInset + kHeight)};
  const ImVec2 max{o.screen.x - o.px(kInset), o.screen.y - o.px(kInset)};
  begin_zone(o, "##controls", {min.x, min.y}, {max.x, o.screen.y});
  o.pen.list->PushClipRectFullScreen();
  draw_panel(o, o.pen.list, min, max,
             {.fill = theme::rgb(0x202020, 0.86F),
              .edge = theme::rgb(0xFFFFFF, 0.10F),
              .round = 8.0F,
              .shadow = 14.0F});
  o.pen.list->PopClipRect();

  // The time played, the bar, the time left or the duration.
  const float bar_y = min.y + o.px(26.0F);
  const ClockText clock = clock_text(o.view, o.look.remaining_time);
  const ClockText widest = widest_clock(o.view, o.look.remaining_time);
  const TextLook small{.size = 0.88F};
  const float pad = o.px(16.0F);
  const float gap = o.px(12.0F);
  const float left_room = text_width(widest.position, small);
  const float right_room = text_width(widest.total, small);
  draw_text(o, {min.x + pad, bar_y}, clock.position, small);
  const float total_x = max.x - pad - text_width(clock.total, small);
  draw_text(o, {total_x, bar_y}, clock.total, small, theme::rgb(0xFFFFFF, 0.79F));
  clock_button(o, {max.x - pad - right_room, bar_y - o.px(14.0F)}, {max.x - pad, bar_y + o.px(14.0F)});
  const Seek seek =
      take_seek(o, {min.x + pad + left_room + gap, max.x - pad - right_room - gap}, bar_y, o.px(32.0F));
  draw_rail(o, seek,
            {.thick = 4.0F,
             .thick_lit = 6.0F,
             .rest = theme::rgb(0xFFFFFF, 0.36F),
             .ghost = theme::rgb(0xFFFFFF, 0.24F),
             .played = theme::accent(),
             .knob = 20.0F,
             .knob_lit = 21.0F,
             .knob_color = theme::rgb(0x454545),
             .inner = 11.0F});
  draw_seek_hint(o, seek, min.y - o.px(8.0F));

  const float cy = min.y + o.px(66.0F);
  const Acts shown = fit(available(o.view, o.look), max.x - min.x - 2.0F * o.px(8.0F),
                         [&](const Acts& acts) { return needed(o, acts); });
  const float menu = min.y - o.px(8.0F);
  const Face face{
      .size = kButton, .icon = 18.0F, .round = 4.0F, .inset = 1.0F, .lit = kLit, .underline = true};
  const float step = o.px(kButton);

  float x = min.x + o.px(8.0F) + step * 0.5F;
  for (const Act act : {Act::Subtitles, Act::Audio}) {
    if (!shown.has(act)) continue;
    // The menus open from the left edge here.
    act_button(o, shown, act, {x, cy}, face, menu);
    x += step;
  }
  const float centre = (min.x + max.x) * 0.5F;
  const float around =
      static_cast<float>(shown.count({Act::EpisodeBack, Act::ChapterBack, Act::Back})) * step +
      o.px(kPlay * 0.5F);
  if (shown.has(Act::Chapter))
    chapter_button(o, {x - step * 0.5F, cy}, centre - around - x + step * 0.5F - o.px(12.0F), face,
                   o.px(10.0F), 0.94F, menu);

  Face play{.size = kPlay, .icon = 22.0F, .round = kPlay * 0.5F, .rest = theme::accent()};
  play.lit = theme::rgb(0xFFFFFF, 0.14F);
  play.ink = play.ink_lit = theme::on_accent();
  act_button(o, shown, Act::Play, {centre, cy}, play);
  float left = centre - o.px(kPlay * 0.5F + 6.0F) - step * 0.5F;
  for (const Act act : {Act::Back, Act::ChapterBack, Act::EpisodeBack}) {
    if (!shown.has(act)) continue;
    act_button(o, shown, act, {left, cy}, face);
    left -= step;
  }
  float right = centre + o.px(kPlay * 0.5F + 6.0F) + step * 0.5F;
  for (const Act act : {Act::Forward, Act::ChapterNext, Act::EpisodeNext}) {
    if (!shown.has(act)) continue;
    act_button(o, shown, act, {right, cy}, face);
    right += step;
  }

  x = max.x - o.px(8.0F) - step * 0.5F;
  for (const Act act : {Act::Fullscreen, Act::Settings}) {
    act_button(o, shown, act, {x, cy}, face);
    x -= step;
  }
  x += step * 0.5F;
  if (shown.has(Act::VolumeSlider)) {
    x -= o.px(kSlider + 8.0F);
    volume_slider(o, {x, cy}, o.px(kSlider), o.px(kButton),
                  {.thick = 4.0F,
                   .knob = 18.0F,
                   .rest = theme::rgb(0xFFFFFF, 0.36F),
                   .filled = theme::accent(),
                   .knob_color = theme::rgb(0x454545),
                   .inner = 10.0F});
  }
  act_button(o, shown, Act::Mute, {x - step * 0.5F, cy}, face);
  end_zone(o);
}

}  // namespace kirari::app::play::overlay
