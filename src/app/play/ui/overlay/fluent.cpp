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
constexpr float kHeight = 97.0F;  // of the slab
constexpr float kButton = 40.0F;
constexpr float kStep = 44.0F;  // from one button to the next
constexpr float kPlay = 48.0F;
constexpr float kSlider = 120.0F;
constexpr float kPad = 12.0F;  // of the row in the slab
constexpr PictureLook kPicture{.whole = true, .pad = 12.0F, .gap = 10.0F, .icon = theme::rgb(0xFFFFFF)};

constexpr ImVec4 kLit = theme::rgb(0xFFFFFF, 0.09F);
constexpr ImVec4 kQuiet = theme::rgb(0xFFFFFF, 0.79F);
constexpr Face kFace{.size = kButton, .icon = 18.0F, .round = 4.0F, .lit = kLit};

// The transport stays in the middle of the window: the wider of its two sides decides what fits.
float needed(const Overlay& o, const Acts& acts) {
  const float left = o.px(kStep * static_cast<float>(acts.count({Act::Subtitles, Act::Audio}))) +
                     (acts.has(Act::Chapter) ? chapter_width(o, kFace, o.px(12.0F), 1.0F) : 0.0F);
  const float right =
      o.px(kStep * static_cast<float>(acts.count({Act::Mute, Act::Settings, Act::Fullscreen})) +
           (acts.has(Act::VolumeSlider) ? kSlider + 8.0F : 0.0F)) +
      (acts.has(Act::Picture) ? picture_width(o, kFace, kPicture) + o.px(4.0F) : 0.0F);
  const float around = kStep * static_cast<float>(std::max(acts.count({Act::EpisodeBack, Act::Back}),
                                                           acts.count({Act::EpisodeNext, Act::Forward})));
  return 2.0F * (std::max(left, right) + o.px(around + kPlay * 0.5F + 8.0F + kPad));
}

void draw_title(Overlay& o) {
  shade(o, 0.0F, o.px(104.0F), {{0.0F, 0.66F}, {0.3F, 0.52F}, {0.7F, 0.20F}, {1.0F, 0.0F}});
  const TextLook title{.size = 0.86F, .shadow = true};
  const float cy = o.px(24.0F);
  float x = o.px(16.0F);
  if (o.look.logo != nullptr) {
    draw_logo(o, {x, cy - o.px(8.0F)}, 16.0F, 3.0F);
    x += o.px(28.0F);
  }
  draw_text(o, {x, cy}, title_in(o, o.screen.x - x - o.px(20.0F), title), title);
}

// The time played, the progress bar, the time left or the duration.
void draw_time_row(Overlay& o, ImVec2 min, ImVec2 max) {
  const float bar_y = min.y + o.px(25.0F);
  const ClockText clock = clock_text(o.view, o.look.remaining_time);
  const ClockText widest = widest_clock(o.view, o.look.remaining_time);
  const TextLook small{.size = 0.86F};
  const float pad = o.px(18.0F);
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

// From the right: full screen, settings, the sound, what the chain does.
void draw_right(Overlay& o, const Acts& shown, float right, float cy, float menu) {
  const float step = o.px(kStep);
  float x = right - o.px(kButton) * 0.5F;
  for (const Act act : {Act::Fullscreen, Act::Settings}) {
    act_button(o, shown, act, {x, cy}, kFace);
    x -= step;
  }
  x += step - o.px(kButton) * 0.5F;
  if (shown.has(Act::VolumeSlider)) {
    x -= o.px(kSlider + 8.0F);
    volume_slider(o, {x, cy}, o.px(kSlider), o.px(kButton),
                  {.thick = 4.0F,
                   .knob = 20.0F,
                   .rest = theme::rgb(0xFFFFFF, 0.54F),
                   .filled = theme::accent(),
                   .knob_color = theme::rgb(0x454545),
                   .inner = 12.0F,
                   .unity = false});
    x -= o.px(4.0F);
  }
  if (shown.has(Act::Mute)) {
    act_button(o, shown, Act::Mute, {x - o.px(kButton) * 0.5F, cy}, kFace);
    x -= step;
  }
  PictureLook picture = kPicture;
  picture.icon = theme::accent();
  picture_button(o, shown, {x - picture_width(o, kFace, picture), cy}, kFace, picture, menu);
}

}  // namespace

void draw_fluent(Overlay& o) {
  draw_title(o);
  const ImVec2 min{o.px(kInset), o.screen.y - o.px(kInset + kHeight)};
  const ImVec2 max{o.screen.x - o.px(kInset), o.screen.y - o.px(kInset)};
  begin_zone(o, "##controls", {min.x, min.y}, {max.x, o.screen.y});
  o.pen.list->PushClipRectFullScreen();
  draw_panel(o, o.pen.list, min, max,
             {.fill = theme::rgb(0x202020, 0.86F),
              .edge = theme::rgb(0xFFFFFF, 0.10F),
              .round = 8.0F,
              .shadow = 14.0F,
              .pane = &theme::look().bar});
  o.pen.list->PopClipRect();
  draw_time_row(o, min, max);

  const float cy = min.y + o.px(65.0F);
  const Acts shown =
      fit(available(o.view, o.look), max.x - min.x, [&](const Acts& acts) { return needed(o, acts); });
  const float menu = min.y - o.px(18.0F);
  const float step = o.px(kStep);
  const float centre = (min.x + max.x) * 0.5F;
  const float side = o.px(kPlay * 0.5F + 8.0F + kButton * 0.5F);

  float x = min.x + o.px(kPad + kButton * 0.5F);
  for (const Act act : {Act::Subtitles, Act::Audio}) {
    if (!shown.has(act)) continue;
    act_button(o, shown, act, {x, cy}, kFace, menu);
    x += step;
  }
  x -= o.px(kButton) * 0.5F;
  if (shown.has(Act::Chapter)) {
    Face chapter = kFace;
    chapter.ink = kQuiet;
    const float around = side + step * static_cast<float>(shown.count({Act::EpisodeBack, Act::Back}));
    chapter_button(o, {x, cy}, centre - around - x, chapter, o.px(12.0F), 1.0F, menu);
  }

  Face play{.size = kPlay, .icon = 22.0F, .round = kPlay * 0.5F, .rest = theme::accent()};
  play.lit = theme::rgb(0xFFFFFF, 0.14F);
  play.ink = play.ink_lit = theme::on_accent();
  act_button(o, shown, Act::Play, {centre, cy}, play);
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
  draw_right(o, shown, max.x - o.px(kPad), cy, menu);
  end_zone(o);
}

}  // namespace kirari::app::play::overlay
