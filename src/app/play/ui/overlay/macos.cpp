// macOS's playback bar, after QuickTime Player: a dark rounded pane floating over the video, the transport in
// its middle; the title in a capsule of its own.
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

constexpr float kWidest = 860.0F;
constexpr float kHeight = 92.0F;
constexpr float kFoot = 22.0F;  // under the pane
constexpr float kButton = 40.0F;
constexpr float kPlay = 58.0F;
constexpr float kSlider = 104.0F;
constexpr float kPad = 14.0F;
constexpr ImVec4 kLit = theme::rgb(0xFFFFFF, 0.14F);

// Dark enough to read white on any picture.
constexpr Panel kPane{.fill = theme::rgb(0x101014, 0.60F),
                      .edge = theme::rgb(0xFFFFFF, 0.46F),
                      .round = 30.0F,
                      .shadow = 22.0F,
                      .lit = true};

float needed(const Overlay& o, const Acts& acts) {
  const float left = kButton * static_cast<float>(acts.count({Act::Mute})) +
                     (acts.has(Act::VolumeSlider) ? kSlider + 6.0F : 0.0F);
  const float right = kButton * static_cast<float>(acts.count({Act::Audio, Act::Subtitles, Act::Picture,
                                                               Act::Settings, Act::Fullscreen}));
  const float around =
      kButton * static_cast<float>(std::max(acts.count({Act::EpisodeBack, Act::ChapterBack, Act::Back}),
                                            acts.count({Act::EpisodeNext, Act::ChapterNext, Act::Forward})));
  return o.px(2.0F * (std::max(left, right) + around + kPlay * 0.5F + kPad + 4.0F));
}

// The title and its chapter, at the top left.
void draw_title_capsule(Overlay& o) {
  const TextLook title{.size = 0.9F, .strong = true};
  const float pad = o.px(18.0F);
  const float left = o.px(16.0F);
  const float top = o.px(14.0F);
  const float height = o.px(40.0F);
  const float room = o.screen.x - 2.0F * (left + pad);
  const float chapter = chapter_width(o, {}, o.px(9.0F), 0.88F);
  const bool both = chapter > 0.0F && room - chapter > o.px(160.0F);
  const std::string name = title_in(o, both ? room - chapter : room, title);
  if (name.empty()) return;
  const float wide = text_width(name, title) + 2.0F * pad + (both ? chapter - o.px(6.0F) : 0.0F);
  begin_zone(o, "##title", {left, top}, {left + wide, top + height});
  o.pen.list->PushClipRectFullScreen();
  Panel capsule = kPane;
  capsule.round = 20.0F;
  capsule.shadow = 12.0F;
  draw_panel(o, o.pen.list, {left, top}, {left + wide, top + height}, capsule);
  o.pen.list->PopClipRect();
  const float written = draw_text(o, {left + pad, top + height * 0.5F}, name, title);
  if (both) {
    Face face{.size = 30.0F, .round = 15.0F, .lit = kLit};
    face.ink = theme::rgb(0xFFFFFF, 0.72F);
    // The menu of the chapters opens under the capsule: there is no room above.
    chapter_button(o, {left + pad + written + o.px(4.0F), top + height * 0.5F}, chapter, face, o.px(9.0F),
                   0.88F, top + height + o.px(8.0F));
  }
  end_zone(o);
}

}  // namespace

void draw_macos(Overlay& o) {
  draw_title_capsule(o);
  const float wide = std::min(o.px(kWidest), o.screen.x - o.px(32.0F));
  const float left = (o.screen.x - wide) * 0.5F;
  const ImVec2 min{std::round(left), o.screen.y - o.px(kFoot + kHeight)};
  const ImVec2 max{min.x + wide, min.y + o.px(kHeight)};
  begin_zone(o, "##controls", min, max);
  o.pen.list->PushClipRectFullScreen();
  draw_panel(o, o.pen.list, min, max, kPane);
  o.pen.list->PopClipRect();

  const Acts shown = fit(available(o.view, o.look), wide, [&](const Acts& acts) { return needed(o, acts); });
  const float menu = min.y - o.px(8.0F);
  const float cy = min.y + o.px(34.0F);
  const float step = o.px(kButton);
  const Face face{
      .size = kButton, .icon = 21.0F, .round = kButton * 0.5F, .inset = 2.0F, .lit = kLit, .underline = true};
  float x = min.x + o.px(kPad) + step * 0.5F;
  if (shown.has(Act::Mute)) {
    act_button(o, shown, Act::Mute, {x, cy}, face);
    if (shown.has(Act::VolumeSlider))
      volume_slider(o, {x + step * 0.5F + o.px(2.0F), cy}, o.px(kSlider), step,
                    {.thick = 5.0F,
                     .knob = 16.0F,
                     .rest = theme::rgb(0xFFFFFF, 0.28F),
                     .filled = theme::rgb(0xFFFFFF),
                     .knob_color = theme::rgb(0xFFFFFF)});
  }
  const float centre = (min.x + max.x) * 0.5F;
  act_button(o, shown, Act::Play, {centre, cy},
             {.size = 46.0F, .width = kPlay, .icon = 34.0F, .round = 23.0F, .lit = kLit});
  Face around = face;
  around.icon = 27.0F;
  x = centre - o.px(kPlay) * 0.5F - step * 0.5F;
  for (const Act act : {Act::Back, Act::ChapterBack, Act::EpisodeBack}) {
    if (!shown.has(act)) continue;
    act_button(o, shown, act, {x, cy}, around);
    x -= step;
  }
  x = centre + o.px(kPlay) * 0.5F + step * 0.5F;
  for (const Act act : {Act::Forward, Act::ChapterNext, Act::EpisodeNext}) {
    if (!shown.has(act)) continue;
    act_button(o, shown, act, {x, cy}, around);
    x += step;
  }
  x = max.x - o.px(kPad) - step * 0.5F;
  for (const Act act : {Act::Fullscreen, Act::Settings, Act::Picture, Act::Subtitles, Act::Audio}) {
    if (!shown.has(act)) continue;
    act_button(o, shown, act, {x, cy}, face, menu);
    x -= step;
  }

  const float bar_y = min.y + o.px(70.0F);
  const TextLook time{.size = 0.82F, .strong = true};
  const ClockText clock = clock_text(o.view, o.look.remaining_time);
  const ClockText widest = widest_clock(o.view, o.look.remaining_time);
  const float pad = o.px(22.0F);
  draw_text(o, {min.x + pad, bar_y}, clock.position, time);
  const float total = text_width(widest.total, time);
  draw_text(o, {max.x - pad - text_width(clock.total, time), bar_y}, clock.total, time);
  clock_button(o, {max.x - pad - total, bar_y - o.px(11.0F)}, {max.x - pad, bar_y + o.px(11.0F)});
  const float gap = o.px(12.0F);
  const Seek seek =
      take_seek(o, {min.x + pad + text_width(widest.position, time) + gap, max.x - pad - total - gap}, bar_y,
                o.px(22.0F));
  draw_rail(o, seek,
            {.thick = 6.0F,
             .thick_lit = 8.0F,
             .rest = theme::rgb(0xFFFFFF, 0.28F),
             .ghost = theme::rgb(0xFFFFFF, 0.22F),
             .played = theme::rgb(0xFFFFFF),
             .knob_lit = 17.0F,
             .knob_color = theme::rgb(0xFFFFFF)});
  draw_seek_hint(o, seek, min.y - o.px(8.0F));
  end_zone(o);
}

}  // namespace kirari::app::play::overlay
