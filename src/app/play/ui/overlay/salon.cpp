// The living room's playback bar, after the streaming services on a television: the series in large letters
// over a deep shade, bare icons that grow under the pointer, a thick accent bar.
#include <algorithm>
#include <optional>
#include <string>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/session/episode_name.h"
#include "app/play/ui/ellipsis.h"
#include "app/play/ui/overlay/acts.h"
#include "app/play/ui/overlay/overlay.h"
#include "app/play/ui/overlay/parts.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play::overlay {
namespace {

constexpr float kButton = 54.0F;
constexpr float kIcon = 32.0F;
constexpr float kSlider = 116.0F;

constexpr std::initializer_list<Act> kLeft{
    Act::Play,        Act::Back,        Act::Forward,   Act::EpisodeBack, Act::ChapterBack,
    Act::ChapterNext, Act::EpisodeNext, Act::Subtitles, Act::Audio,       Act::Settings};

float side_margin(const Overlay& o) {
  return o.px(salon_margin(o.screen.x / o.pen.scale));
}

float needed(const Overlay& o, const Acts& acts) {
  return 2.0F * side_margin(o) +
         o.px(kButton * static_cast<float>(acts.count(kLeft) + acts.count({Act::Mute, Act::Fullscreen})) +
              (acts.has(Act::VolumeSlider) && acts.has(Act::Mute) ? kSlider : 0.0F) + 40.0F);
}

// The name read in the title, once for each video.
struct Heading {
  std::string of;
  std::string series;
  std::string episode;  // empty: a film, or a name without a number
};
const Heading& heading_of(const std::string& title) {
  static Heading known;
  if (known.of == title) return known;
  known = {.of = title, .series = title, .episode = {}};
  if (const std::optional<EpisodeName> name = episode_name(title);
      name && !name->film && !name->title.empty()) {
    known.series = name->title;
    known.episode = i18n::tr_format("Episode {}", name->episode);
    if (name->season > 1) known.episode = i18n::tr_format("Season {} · ", name->season) + known.episode;
  }
  return known;
}

// The series in large letters, the episode under it, down to `bottom`.
void draw_heading(Overlay& o, float margin, float right, float bottom) {
  const Heading& heading = heading_of(o.look.title);
  // A low window gives the picture back: the letters shrink with it.
  const float large = std::clamp(o.screen.y / o.pen.scale / 810.0F, 0.6F, 1.15F);
  const TextLook series{.size = 2.7F * large, .strong = true, .shadow = true};
  const TextLook episode{.size = 1.05F, .shadow = true};
  float y = bottom;
  if (!heading.episode.empty()) {
    y -= text_height(episode) * 0.5F;
    draw_text(o, {margin, y}, heading.episode, episode, theme::rgb(0xFFFFFF, 0.92F));
    y -= text_height(episode) * 0.5F + o.px(6.0F);
  }
  y -= text_height(series) * 0.5F;
  // The strong letters are wider than those the cut is measured with.

  draw_text(o, {margin - o.px(2.0F), y},
            ellipsize_title(heading.series, (right - margin) * 0.8F / (series.size * 1.08F)), series);
}

}  // namespace

void draw_salon(Overlay& o) {
  shade(o, o.screen.y - std::min(o.px(470.0F), o.screen.y * 0.75F), o.screen.y,
        {{0.0F, 0.0F}, {0.2F, 0.10F}, {0.45F, 0.42F}, {0.7F, 0.74F}, {1.0F, 0.92F}});
  const float margin = side_margin(o);
  const float right = o.screen.x - margin;
  const float times_y = o.screen.y - o.px(34.0F);
  const float bar_y = times_y - o.px(30.0F);
  const float row = bar_y - o.px(50.0F);
  const float zone_top = row - o.px(kButton * 0.5F);

  if (salon_names_series(o.screen.y / o.pen.scale)) draw_heading(o, margin, right, zone_top - o.px(18.0F));

  begin_zone(o, "##controls", {0.0F, zone_top}, o.screen);
  const Acts shown =
      fit(available(o.view, o.look), o.screen.x, [&](const Acts& acts) { return needed(o, acts); });
  const float menu = zone_top - o.px(4.0F);
  Face face{.size = kButton, .icon = kIcon, .round = kButton * 0.5F, .grown = 0.20F, .underline = true};
  face.ink = theme::rgb(0xFFFFFF, 0.92F);
  float x = margin - o.px(8.0F) + o.px(kButton) * 0.5F;
  for (const Act act : kLeft) {
    if (!shown.has(act)) continue;
    Face own = face;
    if (act == Act::Play) own.icon = 42.0F;
    act_button(o, shown, act, {x, row}, own, menu);
    x += o.px(kButton);
  }
  x = right + o.px(10.0F) - o.px(kButton) * 0.5F;
  act_button(o, shown, Act::Fullscreen, {x, row}, face);
  x -= o.px(kButton) * 0.5F;
  if (shown.has(Act::VolumeSlider) && shown.has(Act::Mute)) {
    x -= o.px(kSlider);
    volume_slider(o, {x, row}, o.px(kSlider - 10.0F), o.px(kButton),
                  {.thick = 5.0F,
                   .knob = 18.0F,
                   .rest = theme::rgb(0xFFFFFF, 0.32F),
                   .filled = theme::rgb(0xFFFFFF),
                   .knob_color = theme::rgb(0xFFFFFF)});
  }
  act_button(o, shown, Act::Mute, {x - o.px(kButton) * 0.5F, row}, face);

  const Seek seek = take_seek(o, {margin, right}, bar_y, o.px(34.0F));
  draw_rail(o, seek,
            {.thick = 6.0F,
             .thick_lit = 10.0F,
             .rest = theme::rgb(0xFFFFFF, 0.34F),
             .ghost = theme::rgb(0xFFFFFF, 0.24F),
             .played = theme::accent(),
             .knob = 24.0F,
             .knob_lit = 28.0F,
             .knob_color = theme::rgb(0xFFFFFF)});
  draw_seek_hint(o, seek, bar_y - o.px(20.0F));

  const TextLook time{.size = 0.86F, .strong = true};
  const ClockText clock = clock_text(o.view, o.look.remaining_time);
  const float written = draw_text(o, {margin, times_y}, clock.position, time);
  const float total = text_width(widest_clock(o.view, o.look.remaining_time).total, time);
  draw_text(o, {right - text_width(clock.total, time), times_y}, clock.total, time);
  clock_button(o, {right - total, times_y - o.px(12.0F)}, {right, times_y + o.px(12.0F)});
  if (shown.has(Act::Chapter))
    chapter_button(
        o, {margin + written + o.px(10.0F), times_y}, right - total - margin - written - o.px(30.0F),
        {.size = 30.0F, .round = 8.0F, .lit = theme::rgb(0xFFFFFF, 0.14F)}, o.px(10.0F), 0.86F, menu);
  end_zone(o);
}

}  // namespace kirari::app::play::overlay
