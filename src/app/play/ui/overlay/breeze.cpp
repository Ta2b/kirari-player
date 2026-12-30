// Breeze's playback bar, after KDE Plasma's floating panels: a compact framed bar, tool buttons with a light
// outline, the chapter and the time over an accent progress bar with a ringed knob.
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <string>
#include <string_view>

#include <imgui.h>

#include "app/play/ui/overlay/acts.h"
#include "app/play/ui/overlay/overlay.h"
#include "app/play/ui/overlay/parts.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play::overlay {
namespace {

constexpr float kWidest = 1120.0F;
constexpr float kHeight = 66.0F;
constexpr float kFoot = 18.0F;
constexpr float kButton = 38.0F;
constexpr float kPlay = 48.0F;
constexpr float kStep = 41.0F;  // from one button to the next
constexpr float kSlider = 106.0F;
constexpr float kPad = 11.0F;
constexpr float kRule = 19.0F;       // a separator and its margins
constexpr float kBarLeast = 220.0F;  // of the progress bar
constexpr ImVec4 kInk = theme::rgb(0xFCFCFC);

// From the right, after full screen.
constexpr std::initializer_list<Act> kTools{Act::Settings, Act::Chapters, Act::Picture, Act::Audio,
                                            Act::Subtitles};

float buttons_width(const Overlay& o, const Acts& acts) {
  float width = 2.0F * kPad + kPlay + 6.0F +
                kStep * static_cast<float>(acts.count({Act::EpisodeBack, Act::EpisodeNext, Act::Fullscreen}) +
                                           acts.count(kTools));
  width += 2.0F * 16.0F;  // around the progress bar
  width += 2.0F * kRule;
  if (acts.has(Act::Mute)) width += kStep;
  if (acts.has(Act::VolumeSlider) && acts.has(Act::Mute)) width += kSlider + 4.0F;
  return o.px(width);
}

void title_bar(Overlay& o) {
  const float header = o.px(38.0F);
  o.pen.list = ImGui::GetBackgroundDrawList();
  o.pen.list->AddRectFilled({0.0F, 0.0F}, {o.screen.x, header},
                            ImGui::ColorConvertFloat4ToU32(theme::rgb(0x202326, 0.86F * o.pen.opacity)));
  o.pen.list->AddRectFilled({0.0F, header - std::max(1.0F, o.pen.scale)}, {o.screen.x, header},
                            icons::white(0.14F * o.pen.opacity));
  const TextLook title{.size = 0.94F};
  // A KDE window's title: the document, then the application.
  constexpr std::string_view kApp = " — Kirari";
  const std::string name =
      title_in(o, o.screen.x - o.px(40.0F) - text_width(kApp, title), title) + std::string(kApp);
  draw_text(o, {(o.screen.x - text_width(name, title)) * 0.5F, header * 0.5F}, name, title, kInk);
}

// The line between two groups of buttons.
void rule(const Overlay& o, float x, float cy) {
  x = std::round(x);
  o.pen.list->AddRectFilled({x, cy - o.px(15.0F)}, {x + std::max(1.0F, o.pen.scale), cy + o.px(15.0F)},
                            icons::white(0.18F * o.pen.opacity));
}

void chapter_ticks(const Overlay& o, const Seek& seek, float bar_y) {
  each_chapter(o.view, [&](float from, float, ChapterKind) {
    if (from <= 0.0F) return;
    const float at = std::round(seek.x_of(from));
    o.pen.list->AddRectFilled({at - o.px(0.75F), bar_y + o.px(9.0F)}, {at + o.px(0.75F), bar_y + o.px(14.0F)},
                              icons::white(0.6F * o.pen.opacity));
  });
}

}  // namespace

void draw_breeze(Overlay& o) {
  if (!o.look.console) title_bar(o);

  const float wide = std::min(o.px(kWidest), o.screen.x - o.px(2.0F * kFoot));
  const ImVec2 min{std::round((o.screen.x - wide) * 0.5F), o.screen.y - o.px(kFoot + kHeight)};
  const ImVec2 max{min.x + wide, min.y + o.px(kHeight)};
  begin_zone(o, "##controls", min, max);
  o.pen.list->PushClipRectFullScreen();
  draw_panel(o, o.pen.list, min, max,
             {.fill = theme::rgb(0x202326, 0.90F),
              .edge = theme::rgb(0xFCFCFC, 0.20F),
              .round = 6.0F,
              .shadow = 16.0F,
              .pane = &theme::look().bar});
  o.pen.list->PopClipRect();
  const Acts shown = fit(available(o.view, o.look), wide - o.px(kBarLeast),
                         [&](const Acts& acts) { return buttons_width(o, acts); });
  const float cy = (min.y + max.y) * 0.5F;
  const float menu = min.y - o.px(6.0F);
  const float step = o.px(kStep);
  const ImVec4 accent = theme::accent();
  Face tool{
      .size = kButton, .icon = 22.0F, .round = 5.0F, .inset = 2.0F, .lit = theme::with_alpha(accent, 0.22F)};
  tool.ink = tool.ink_lit = kInk;

  float x = min.x + o.px(kPad);
  if (shown.has(Act::EpisodeBack)) {
    act_button(o, shown, Act::EpisodeBack, {x + step * 0.5F, cy}, tool);
    x += step;
  }
  Face play{.size = 42.0F,
            .width = kPlay,
            .icon = 26.0F,
            .round = 5.0F,
            .rest = theme::accent_deep(),
            .edge = accent,
            .lit = theme::with_alpha(accent, 0.45F)};
  play.ink = play.ink_lit = kInk;
  act_button(o, shown, Act::Play, {x + o.px(kPlay * 0.5F + 3.0F), cy}, play);
  x += o.px(kPlay + 6.0F);
  if (shown.has(Act::EpisodeNext)) {
    act_button(o, shown, Act::EpisodeNext, {x + step * 0.5F, cy}, tool);
    x += step;
  }
  const float bar_left = x + o.px(16.0F);

  x = max.x - o.px(kPad);
  act_button(o, shown, Act::Fullscreen, {x - step * 0.5F, cy}, tool);
  x -= step + o.px(kRule);
  rule(o, x + o.px(kRule * 0.5F), cy);
  for (const Act act : kTools) {
    if (!shown.has(act)) continue;
    act_button(o, shown, act, {x - step * 0.5F, cy}, tool, menu);
    x -= step;
  }
  x -= o.px(kRule);
  if (shown.has(Act::Mute)) {
    rule(o, x + o.px(kRule * 0.5F), cy);
    if (shown.has(Act::VolumeSlider)) {
      x -= o.px(kSlider);
      volume_slider(o, {x, cy}, o.px(kSlider), step,
                    {.thick = 6.0F,
                     .knob = 16.0F,
                     .rest = theme::rgb(0xFCFCFC, 0.24F),
                     .filled = accent,
                     .knob_color = theme::rgb(0x31353A),
                     .knob_edge = 1.5F,
                     .edge_color = theme::rgb(0xDFE3E6),
                     .unity = false});
      x -= o.px(4.0F);
    }
    act_button(o, shown, Act::Mute, {x - step * 0.5F, cy}, tool);
    x -= step;
  }
  const float bar_right = x - o.px(16.0F);
  if (bar_right - bar_left < o.px(40.0F)) return end_zone(o);

  // The chapter and the time over the bar, the marks of the chapters under it.
  const float text_y = cy - o.px(13.0F);
  const float bar_y = cy + o.px(9.0F);
  const TextLook small{.size = 0.92F};
  const ClockText clock = clock_text(o.view, o.look.remaining_time);
  const ClockText widest = widest_clock(o.view, o.look.remaining_time);
  const bool total = shown.has(Act::Total);
  const std::string line = total ? clock.position + " / " + clock.total : clock.position;
  const float line_width =
      text_width(total ? widest.position + " / " + widest.total : widest.position, small);
  draw_text(o, {bar_right - text_width(line, small), text_y}, line, small, theme::rgb(0xFCFCFC, 0.86F));
  if (total)
    clock_button(o, {bar_right - line_width, text_y - o.px(10.0F)}, {bar_right, text_y + o.px(9.0F)});
  if (shown.has(Act::Chapter)) {
    Face chapter{.size = 22.0F, .round = 4.0F, .lit = theme::with_alpha(accent, 0.22F), .strong = true};
    chapter.ink = chapter.ink_lit = kInk;
    chapter_button(o, {bar_left - o.px(6.0F), text_y}, bar_right - line_width - o.px(10.0F) - bar_left,
                   chapter, o.px(6.0F), 0.92F, menu);
  }
  const Seek seek = take_seek(o, {bar_left, bar_right}, bar_y, o.px(20.0F));
  draw_rail(o, seek,
            {.thick = 6.0F,
             .thick_lit = 6.0F,
             .gap = 0.0F,
             .rest = theme::rgb(0xFCFCFC, 0.24F),
             .ghost = theme::rgb(0xFCFCFC, 0.18F),
             .played = accent,
             .knob = 17.0F,
             .knob_lit = 19.0F,
             .knob_color = theme::rgb(0x31353A),
             .knob_edge = 1.5F,
             .edge_color = theme::mix(theme::rgb(0xDFE3E6), accent, std::min(seek.hover, 1.0F))});
  chapter_ticks(o, seek, bar_y);
  draw_seek_hint(o, seek, min.y - o.px(6.0F));
  end_zone(o);
}

}  // namespace kirari::app::play::overlay
