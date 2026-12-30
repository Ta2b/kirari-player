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
constexpr float kSmall = 40.0F;  // from one button to the next at the right
constexpr float kRound = 48.0F;  // those of the transport
constexpr float kPlay = 80.0F;
constexpr float kSlider = 96.0F;
constexpr ImVec4 kLit = theme::rgb(0xFFFFFF, 0.15F);
constexpr Face kChip{
    .size = 24.0F, .round = 12.0F, .rest = theme::rgb(0x000000, 0.30F), .lit = kLit, .strong = true};
constexpr float kChipText = 0.86F;

// From the centre of the play button to those of the next ones.
constexpr float kNear = 82.0F;
constexpr float kFar = 143.0F;

constexpr std::initializer_list<Act> kEnds{Act::Settings, Act::Picture, Act::Audio, Act::Subtitles,
                                           Act::Mute};

float transport_width(const Overlay& o, const Acts& acts) {
  const int sides =
      std::max(acts.count({Act::Back, Act::EpisodeBack}), acts.count({Act::Forward, Act::EpisodeNext}));
  return sides == 0 ? o.px(kPlay) : o.px(2.0F * (sides == 1 ? kNear : kFar) + kRound);
}

void draw_transport(Overlay& o, const Acts& shown, ImVec2 centre) {
  const float half = transport_width(o, shown) * 0.5F;
  // As wide as the buttons it carries: the outer ones may lie on a face as light as they are.
  round_shade(o, centre, {half + o.px(210.0F), std::min(o.px(250.0F), centre.y)}, 0.26F);
  if (o.message_over(centre.y + o.px(kPlay * 0.5F))) return;
  begin_zone(o, "##transport", {centre.x - half, centre.y - o.px(kPlay * 0.5F)},
             {centre.x + half, centre.y + o.px(kPlay * 0.5F)});
  act_button(o, shown, Act::Play, centre, {.size = kPlay, .icon = 44.0F, .round = kPlay * 0.5F, .lit = kLit});
  const Face around{.size = kRound, .icon = 22.0F, .round = kRound * 0.5F, .lit = kLit};
  const auto side = [&](Act near, Act far, float way) {
    float out = kNear;
    for (const Act act : {near, far}) {
      if (!shown.has(act)) continue;
      act_button(o, shown, act, {centre.x + way * o.px(out), centre.y}, around);
      out = kFar;
    }
  };
  side(Act::Back, Act::EpisodeBack, -1.0F);
  side(Act::Forward, Act::EpisodeNext, 1.0F);
  end_zone(o, false);
}

// The buttons against the right edge; the left end of what they take.
float draw_ends(Overlay& o, const Acts& shown, float right, float row, float menu) {
  const Face small{.size = 36.0F, .icon = 19.0F, .round = 18.0F, .inset = 1.0F, .lit = kLit};
  float x = right - o.px(5.0F);
  for (const Act act : kEnds) {
    if (!shown.has(act) || act == Act::Mute) continue;
    act_button(o, shown, act, {x, row}, small, menu);
    x -= o.px(kSmall);
  }
  if (!shown.has(Act::Mute)) return x;
  const float slider = shown.has(Act::VolumeSlider) ? o.px(kSlider) : 0.0F;
  const float open = slider > 0.0F ? sound_open() : 0.0F;
  const float reach = o.px(kSmall) * 0.5F;
  const float edge = x + reach;
  x -= open * (slider + o.px(4.0F));
  follow_sound(o, {x - reach, row - reach}, {edge, row + reach});
  volume_slider(o, {x + reach, row}, slider, o.px(36.0F),
                {.thick = 4.0F,
                 .knob = 14.0F,
                 .rest = theme::rgb(0xFFFFFF, 0.30F),
                 .filled = theme::rgb(0xFFFFFF),
                 .knob_color = theme::rgb(0xFFFFFF),
                 .unity = false},
                open);
  act_button(o, shown, Act::Mute, {x, row}, small);
  return x - reach;
}

// The title, then the chapter in a capsule, in the room the buttons leave.
void draw_title(Overlay& o, const Acts& shown, float left, float right, float row, float menu) {
  const TextLook title{.size = 1.22F, .strong = true, .shadow = true};
  const float room = right - left;
  const float chapter_room =
      shown.has(Act::Chapter) ? chapter_width(o, kChip, o.px(10.0F), kChipText) + o.px(12.0F) : 0.0F;
  const bool both = room - chapter_room > o.px(140.0F);
  const float written =
      draw_text(o, {left, row}, title_in(o, both ? room - chapter_room : room, title), title);
  if (both && chapter_room > 0.0F)
    chapter_button(o, {left + written + o.px(12.0F), row}, chapter_room, kChip, o.px(10.0F), kChipText, menu);
}

}  // namespace

void draw_adwaita(Overlay& o) {
  const float high = o.screen.y;
  // Showtime dims the whole picture under its controls.
  shade(o, 0.0F, high, {{0.0F, 0.30F}, {1.0F, 0.30F}});
  shade(o, 0.0F, o.px(162.0F), {{0.0F, 0.60F}, {0.3F, 0.42F}, {0.65F, 0.16F}, {1.0F, 0.0F}});
  shade(o, high - o.px(250.0F), high,
        {{0.0F, 0.0F}, {0.25F, 0.12F}, {0.5F, 0.36F}, {0.75F, 0.56F}, {1.0F, 0.68F}});
  // The two rows compete for different widths: the middle one drops its steps, the bottom one its slider.
  const Acts shown = fit(available(o.view, o.look), o.screen.x - o.px(2.0F * kMargin), [&](const Acts& acts) {
    const float ends = static_cast<float>(acts.count(kEnds)) * kSmall;
    return std::max(transport_width(o, acts), o.px(ends + 130.0F));
  });
  begin_zone(o, "##corner", {0.0F, 0.0F}, {o.px(46.0F), o.px(46.0F)});
  act_button(o, shown, Act::Fullscreen, {o.px(23.0F), o.px(23.0F)},
             {.size = 34.0F, .icon = 18.0F, .round = 17.0F, .lit = kLit});
  end_zone(o);
  draw_transport(o, shown, {o.screen.x * 0.5F, high * 0.5F});

  const float top = high - o.px(106.0F);
  begin_zone(o, "##controls", {0.0F, top}, o.screen);
  const float left = o.px(kMargin);
  const float right = o.screen.x - o.px(kMargin);
  const float row = high - o.px(86.0F);
  const float bar_y = high - o.px(51.0F);
  const float menu = top - o.px(2.0F);
  const float ends = draw_ends(o, shown, right, row, menu);
  draw_title(o, shown, left, ends - o.px(16.0F), row, menu);

  const Seek seek = take_seek(o, {left, right}, bar_y, o.px(26.0F));
  draw_rail(o, seek,
            {.thick = 6.0F,
             .thick_lit = 7.0F,
             .rest = theme::rgb(0xFFFFFF, 0.30F),
             .ghost = theme::rgb(0xFFFFFF, 0.26F),
             .played = theme::rgb(0xFFFFFF),
             .knob = 20.0F,
             .knob_lit = 23.0F,
             .knob_color = theme::rgb(0xFFFFFF)});
  draw_seek_hint(o, seek, bar_y - o.px(14.0F));
  const TextLook time{.size = 0.9F, .strong = true};
  const ClockText clock = clock_text(o.view, o.look.remaining_time);
  const float time_y = high - o.px(25.0F);
  draw_text(o, {left, time_y}, clock.position, time);
  const float total = text_width(widest_clock(o.view, o.look.remaining_time).total, time);
  draw_text(o, {right - text_width(clock.total, time), time_y}, clock.total, time);
  clock_button(o, {right - total, time_y - o.px(12.0F)}, {right, time_y + o.px(12.0F)});
  end_zone(o);
}

}  // namespace kirari::app::play::overlay
