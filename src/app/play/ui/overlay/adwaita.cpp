// Adwaita's playback bar, after GNOME's Showtime: the transport in the middle of the picture, the title and a
// white progress bar at the bottom.
#include <algorithm>
#include <string>

#include <imgui.h>

#include "app/play/ui/overlay/acts.h"
#include "app/play/ui/overlay/overlay.h"
#include "app/play/ui/overlay/parts.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play::overlay {
namespace {

constexpr float kMargin = 24.0F;
constexpr float kSmall = 36.0F;  // the buttons at the right
constexpr float kRound = 48.0F;  // those of the transport
constexpr float kPlay = 80.0F;
constexpr float kGap = 10.0F;
constexpr float kSlider = 96.0F;
constexpr ImVec4 kLit = theme::rgb(0xFFFFFF, 0.12F);

constexpr std::initializer_list<Act> kEnds{Act::Mute, Act::Subtitles, Act::Audio, Act::Settings,
                                           Act::Fullscreen};

float transport_width(const Overlay& o, const Acts& acts) {
  const int sides = std::max(acts.count({Act::Back, Act::ChapterBack, Act::EpisodeBack}),
                             acts.count({Act::Forward, Act::ChapterNext, Act::EpisodeNext}));
  return o.px(kPlay + 2.0F * static_cast<float>(sides) * (kRound + kGap));
}

float ends_width(const Overlay& o, const Acts& acts) {
  return o.px(static_cast<float>(acts.count(kEnds)) * kSmall +
              (acts.has(Act::VolumeSlider) && acts.has(Act::Mute) ? kSlider + 6.0F : 0.0F));
}

}  // namespace

void draw_adwaita(Overlay& o) {
  const ImVec2 centre{o.screen.x * 0.5F, o.screen.y * 0.5F};
  shade(o, 0.0F, o.px(110.0F), {{0.0F, 0.50F}, {0.35F, 0.28F}, {0.7F, 0.08F}, {1.0F, 0.0F}});
  shade(o, o.screen.y - o.px(190.0F), o.screen.y,
        {{0.0F, 0.0F}, {0.25F, 0.08F}, {0.55F, 0.32F}, {0.8F, 0.56F}, {1.0F, 0.70F}});

  // The two rows compete for different widths: the middle one drops its steps, the bottom one its slider.
  Acts shown = fit(available(o.view, o.look), o.screen.x - o.px(2.0F * kMargin), [&](const Acts& acts) {
    return std::max(transport_width(o, acts), ends_width(o, acts) + o.px(120.0F));
  });

  // --- The middle ---
  const float half = transport_width(o, shown) * 0.5F;
  // As wide as the buttons it carries: the outer ones may lie on a face as light as they are.
  round_shade(o, centre, {half + o.px(150.0F), std::min(o.px(230.0F), centre.y)}, 0.50F);
  begin_zone(o, "##transport", {centre.x - half, centre.y - o.px(kPlay * 0.5F)},
             {centre.x + half, centre.y + o.px(kPlay * 0.5F)});
  act_button(o, shown, Act::Play, centre, {.size = kPlay, .icon = 44.0F, .round = kPlay * 0.5F, .lit = kLit});
  const Face around{.size = kRound, .icon = 25.0F, .round = kRound * 0.5F, .lit = kLit};
  const float step = o.px(kRound + kGap);
  float x = centre.x - o.px(kPlay * 0.5F + kGap) - o.px(kRound) * 0.5F;
  for (const Act act : {Act::Back, Act::ChapterBack, Act::EpisodeBack}) {
    if (!shown.has(act)) continue;
    act_button(o, shown, act, {x, centre.y}, around);
    x -= step;
  }
  x = centre.x + o.px(kPlay * 0.5F + kGap) + o.px(kRound) * 0.5F;
  for (const Act act : {Act::Forward, Act::ChapterNext, Act::EpisodeNext}) {
    if (!shown.has(act)) continue;
    act_button(o, shown, act, {x, centre.y}, around);
    x += step;
  }
  end_zone(o, false);

  // --- The foot ---
  const float top = o.screen.y - o.px(96.0F);
  begin_zone(o, "##controls", {0.0F, top}, o.screen);
  const float left = o.px(kMargin);
  const float right = o.screen.x - o.px(kMargin);
  const float row = top + o.px(20.0F);
  const float bar_y = top + o.px(54.0F);
  const float menu = top - o.px(2.0F);
  const Face small{
      .size = kSmall, .icon = 20.0F, .round = kSmall * 0.5F, .inset = 1.0F, .lit = kLit, .underline = true};
  x = right + o.px(8.0F) - o.px(kSmall) * 0.5F;
  for (const Act act : {Act::Fullscreen, Act::Settings, Act::Audio, Act::Subtitles}) {
    if (!shown.has(act)) continue;
    act_button(o, shown, act, {x, row}, small, menu);
    x -= o.px(kSmall);
  }
  x += o.px(kSmall) * 0.5F;
  if (shown.has(Act::Mute)) {
    if (shown.has(Act::VolumeSlider)) {
      x -= o.px(kSlider + 6.0F);
      volume_slider(o, {x, row}, o.px(kSlider), o.px(kSmall),
                    {.thick = 4.0F,
                     .knob = 14.0F,
                     .rest = theme::rgb(0xFFFFFF, 0.30F),
                     .filled = theme::rgb(0xFFFFFF),
                     .knob_color = theme::rgb(0xFFFFFF)});
    }
    x -= o.px(kSmall) * 0.5F;
    act_button(o, shown, Act::Mute, {x, row}, small);
    x -= o.px(kSmall) * 0.5F;
  }
  // The title, then the chapter in a capsule, in the room the buttons leave.
  const TextLook title{.size = 1.18F, .strong = true, .shadow = true};
  const float room = x - o.px(16.0F) - left;
  const float chapter_room =
      shown.has(Act::Chapter) ? chapter_width(o, o.px(10.0F), 0.82F) + o.px(12.0F) : 0.0F;
  const bool both = room - chapter_room > o.px(140.0F);
  const float written =
      draw_text(o, {left, row}, title_in(o, both ? room - chapter_room : room, title), title);
  if (both && chapter_room > 0.0F)
    chapter_button(o, {left + written + o.px(12.0F), row}, chapter_room,
                   {.size = 26.0F, .round = 13.0F, .rest = theme::rgb(0x000000, 0.42F), .lit = kLit},
                   o.px(10.0F), 0.82F, menu);

  const Seek seek = take_seek(o, {left, right}, bar_y, o.px(24.0F));
  draw_rail(o, seek,
            {.thick = 5.0F,
             .thick_lit = 7.0F,
             .rest = theme::rgb(0xFFFFFF, 0.32F),
             .ghost = theme::rgb(0xFFFFFF, 0.26F),
             .played = theme::rgb(0xFFFFFF),
             .knob = 18.0F,
             .knob_lit = 21.0F,
             .knob_color = theme::rgb(0xFFFFFF)});
  draw_seek_hint(o, seek, bar_y - o.px(14.0F));
  const TextLook time{.size = 0.8F, .strong = true};
  const ClockText clock = clock_text(o.view, o.look.remaining_time);
  const float time_y = bar_y + o.px(23.0F);
  draw_text(o, {left, time_y}, clock.position, time);
  const float total = text_width(widest_clock(o.view, o.look.remaining_time).total, time);
  draw_text(o, {right - text_width(clock.total, time), time_y}, clock.total, time);
  clock_button(o, {right - total, bar_y + o.px(13.0F)}, {right, o.screen.y - o.px(6.0F)});
  end_zone(o);
}

}  // namespace kirari::app::play::overlay
