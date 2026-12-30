// The living room's playback bar, after the streaming services on a television: the series in large letters
// over a deep shade, bare icons that grow under the pointer, a thick accent bar.
#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <string>
#include <string_view>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/ellipsis.h"
#include "app/play/ui/motion.h"
#include "app/play/ui/overlay/acts.h"
#include "app/play/ui/overlay/overlay.h"
#include "app/play/ui/overlay/parts.h"
#include "app/play/ui/series_heading.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play::overlay {
namespace {

constexpr float kButton = 58.0F;
constexpr float kStep = 64.0F;  // from one button to the next
constexpr float kIcon = 33.0F;
constexpr float kSlider = 130.0F;
constexpr float kRule = 26.0F;  // the line between the two groups, with its margins

constexpr std::initializer_list<Act> kTransport{Act::Play, Act::Back, Act::Forward, Act::EpisodeBack,
                                                Act::EpisodeNext};
constexpr std::initializer_list<Act> kTracks{Act::Audio, Act::Subtitles, Act::Picture, Act::Settings};

float side_margin(const Overlay& o) {
  return o.px(salon_margin(o.screen.x / o.pen.scale));
}

float needed(const Overlay& o, const Acts& acts) {
  const int buttons = acts.count(kTransport) + acts.count(kTracks) + acts.count({Act::Mute, Act::Fullscreen});
  return 2.0F * side_margin(o) +
         o.px(kStep * static_cast<float>(buttons) + kRule +
              (acts.has(Act::VolumeSlider) && acts.has(Act::Mute) ? kSlider : 0.0F) + 24.0F);
}

// "SERIES", spaced as on a streaming service's page; a text without spacing in ImGui, letter by letter.
void draw_eyebrow(const Overlay& o, ImVec2 left_middle) {
  constexpr float kLogo = 22.0F;
  draw_logo(o, {left_middle.x, left_middle.y - o.px(kLogo) * 0.5F}, kLogo, 5.0F);
  float x = left_middle.x + (o.look.logo != nullptr ? o.px(kLogo + 10.0F) : 0.0F);
  const TextLook look{.size = 0.9F, .shadow = true};
  const std::string text = i18n::tr("SERIES");
  for (std::size_t k = 0; k < text.size();) {
    // A whole UTF-8 character: É takes two bytes.
    std::size_t next = k + 1;
    while (next < text.size() && (static_cast<unsigned char>(text[next]) & 0xC0U) == 0x80U) ++next;
    x += draw_text(o, {x, left_middle.y}, std::string_view(text).substr(k, next - k), look,
                   theme::rgb(0xE2E4E9)) +
         o.px(4.5F);
    k = next;
  }
}

// The series in large letters, the episode under it, down to `bottom`.
void draw_heading(Overlay& o, float margin, float right, float bottom) {
  const SeriesHeading& heading = series_heading(o.look.title);
  // A low window gives the picture back: the letters shrink with it.
  const float large = std::clamp(o.screen.y / o.pen.scale / 810.0F, 0.6F, 1.15F);
  TextLook series{.size = 3.9F * large, .strong = true, .shadow = true};
  // A long name takes the whole width, then smaller letters, before it loses any.
  const float room = right - margin;
  const float written = std::max(text_width(heading.series, series), 1.0F);
  series.size *= std::clamp(room / written, 0.55F, 1.0F);
  const TextLook episode{.size = 1.4F, .shadow = true};
  float y = bottom;
  if (!heading.episode.empty()) {
    y -= text_height(episode) * 0.5F;
    draw_text(o, {margin, y}, heading.episode, episode, theme::rgb(0xFFFFFF, 0.92F));
    y -= text_height(episode) * 0.5F + o.px(4.0F);
  }
  y -= text_height(series) * 0.5F;
  // The strong letters are wider than those the cut is measured with.
  draw_text(o, {margin - o.px(2.0F), y},
            written * 0.55F <= room ? heading.series
                                    : ellipsize_title(heading.series, room / (series.size * 1.08F)),
            series);
  if (!heading.episode.empty()) draw_eyebrow(o, {margin, y - text_height(series) * 0.5F - o.px(14.0F)});
}

}  // namespace

void draw_salon(Overlay& o) {
  // Over the whole picture: the bar takes the screen, as on a television.
  shade(o, 0.0F, o.screen.y * 0.2F, {{0.0F, 0.60F}, {0.5F, 0.28F}, {1.0F, 0.0F}});
  shade(o, 0.0F, o.screen.y, {{0.0F, 0.24F}, {0.36F, 0.32F}, {0.58F, 0.62F}, {0.76F, 0.80F}, {1.0F, 0.94F}});
  const float margin = side_margin(o);
  const float right = o.screen.x - margin;
  const float foot = o.screen.y - margin * 0.55F;
  const float times_y = foot - o.px(14.0F);
  const float bar_y = times_y - o.px(31.0F);
  const float row = bar_y - o.px(55.0F);
  const float zone_top = row - o.px(kButton * 0.5F);
  if (salon_names_series(o.screen.y / o.pen.scale)) {
    // The menus and the console open over the name: it leaves them the place instead of showing half its
    // letters.
    static float named = 1.0F;
    const bool under = o.look.console || ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopup);
    named = approach(named, under ? 0.0F : 1.0F, ImGui::GetIO().DeltaTime);
    const float whole = o.pen.opacity;
    o.pen.opacity *= named;
    if (named > 0.0F) draw_heading(o, margin, right, zone_top - o.px(20.0F));
    o.pen.opacity = whole;
  }

  begin_zone(o, "##controls", {0.0F, zone_top}, o.screen);
  const Acts shown =
      fit(available(o.view, o.look), o.screen.x, [&](const Acts& acts) { return needed(o, acts); });
  const float menu = zone_top - o.px(4.0F);
  Face face{.size = kButton, .icon = kIcon, .round = kButton * 0.5F, .grown = 0.20F};
  face.ink = theme::rgb(0xFFFFFF, 0.92F);
  float x = margin - o.px(13.0F - kButton * 0.5F);
  const auto place = [&](std::initializer_list<Act> acts) {
    for (const Act act : acts) {
      if (!shown.has(act)) continue;
      Face own = face;
      if (act == Act::Play) own.icon = 42.0F;
      act_button(o, shown, act, {x, row}, own, menu);
      x += o.px(kStep);
    }
  };
  place(kTransport);
  const float line = x - o.px(kStep * 0.5F - kRule * 0.5F);
  o.pen.list->AddRectFilled({line - o.px(1.0F), row - o.px(14.0F)}, {line + o.px(1.0F), row + o.px(14.0F)},
                            icons::white(0.32F * o.pen.opacity), o.px(1.0F));
  x += o.px(kRule);
  place(kTracks);

  x = right + o.px(13.0F - kButton * 0.5F);
  act_button(o, shown, Act::Fullscreen, {x, row}, face);
  x -= o.px(kStep);
  if (shown.has(Act::Mute)) {
    const float slider = shown.has(Act::VolumeSlider) ? o.px(kSlider) : 0.0F;
    const float open = slider > 0.0F ? sound_open() : 0.0F;
    const float half = o.px(kButton) * 0.5F;
    const float edge = x + half;
    x -= open * slider;
    follow_sound(o, {x - half, row - half}, {edge, row + half});
    volume_slider(o, {x + half + o.px(4.0F), row}, slider - o.px(14.0F), o.px(kButton),
                  {.thick = 6.0F,
                   .knob = 20.0F,
                   .rest = theme::rgb(0xFFFFFF, 0.36F),
                   .filled = theme::rgb(0xFFFFFF),
                   .knob_color = theme::rgb(0xFFFFFF),
                   .unity = false},
                  open);
    act_button(o, shown, Act::Mute, {x, row}, face);
  }

  const Seek seek = take_seek(o, {margin, right}, bar_y, o.px(36.0F));
  draw_rail(o, seek,
            {.thick = 6.0F,
             .thick_lit = 10.0F,
             .gap = 4.0F,
             .round = false,
             .rest = theme::rgb(0xFFFFFF, 0.36F),
             .ghost = theme::rgb(0xFFFFFF, 0.24F),
             .played = theme::accent(),
             .knob = 26.0F,
             .knob_lit = 30.0F,
             .knob_color = theme::rgb(0xFFFFFF)});
  draw_seek_hint(o, seek, bar_y - o.px(20.0F));

  const TextLook time{.size = 1.1F, .strong = true};
  constexpr ImVec4 kTime = theme::rgb(0xE2E4E9);
  const ClockText clock = clock_text(o.view, o.look.remaining_time);
  const float written = draw_text(o, {margin, times_y}, clock.position, time, kTime);
  const float total = text_width(widest_clock(o.view, o.look.remaining_time).total, time);
  draw_text(o, {right - text_width(clock.total, time), times_y}, clock.total, time, kTime);
  clock_button(o, {right - total, times_y - o.px(14.0F)}, {right, times_y + o.px(14.0F)});
  if (shown.has(Act::Chapter)) {
    const float dot = margin + written + o.px(12.0F);
    o.pen.list->AddCircleFilled({dot, times_y}, o.px(2.5F), icons::white(0.88F * o.pen.opacity));
    Face chapter{.size = 32.0F, .round = 8.0F, .lit = theme::rgb(0xFFFFFF, 0.14F), .strong = true};
    chapter.ink = kTime;
    chapter_button(o, {dot + o.px(4.0F), times_y}, right - total - dot - o.px(24.0F), chapter, o.px(8.0F),
                   1.1F, menu);
  }
  end_zone(o);
}

}  // namespace kirari::app::play::overlay
