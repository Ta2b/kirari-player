// Liquid Glass's playback bar, after macOS's QuickTime Player: a rounded pane floating over the video, its
// rim lit, the transport in its middle; the title and the picture in capsules at the top.
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <string>

#include <imgui.h>

#include "app/play/ui/overlay/acts.h"
#include "app/play/ui/overlay/overlay.h"
#include "app/play/ui/overlay/parts.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play::overlay {
namespace {

constexpr float kWidest = 860.0F;
constexpr float kHeight = 94.0F;
constexpr float kFoot = 22.0F;  // under the pane
constexpr float kButton = 40.0F;
constexpr float kStep = 42.0F;  // from one button to the next
constexpr float kNear = 61.0F;  // from the play button to the next ones, by their centres
constexpr float kFar = 113.0F;
constexpr float kSlider = 126.0F;
constexpr float kEdge = 33.0F;     // from the ends of the pane to the first buttons
constexpr float kCapsule = 40.0F;  // the height of those of the top
constexpr float kCorner = 14.0F;   // and their distance to the corner
constexpr ImVec4 kLit = theme::rgb(0xFFFFFF, 0.16F);
constexpr PictureLook kPicture{.pad = 11.0F, .gap = 7.0F, .text = 0.96F};

constexpr std::initializer_list<Act> kEnds{Act::Fullscreen, Act::Subtitles, Act::Audio};

void glass(const Overlay& o, ImVec2 min, ImVec2 max, float round) {
  o.pen.list->PushClipRectFullScreen();
  draw_panel(o, o.pen.list, min, max, {.round = round, .pane = &theme::look().bar});
  o.pen.list->PopClipRect();
}

float needed(const Overlay& o, const Acts& acts) {
  const float left = kEdge + (acts.has(Act::VolumeSlider) ? kSlider + 20.0F : 20.0F);
  const float right = kEdge + kStep * static_cast<float>(acts.count(kEnds));
  const int around =
      std::max(acts.count({Act::EpisodeBack, Act::Back}), acts.count({Act::EpisodeNext, Act::Forward}));
  const float middle = (around == 0 ? 0.0F : around == 1 ? kNear : kFar) + kButton * 0.5F;
  return o.px(2.0F * (std::max(left, right) + middle));
}

Face capsule_face() {
  return {.size = 34.0F, .icon = 19.0F, .round = 17.0F, .lit = kLit, .strong = true};
}

// What the chain makes of the picture, and the settings, at the top right; the left end of the capsule.
float draw_picture_capsule(Overlay& o, const Acts& shown) {
  const Face face = capsule_face();
  const float in = o.px(3.0F);
  const float picture = shown.has(Act::Picture) ? picture_width(o, face, kPicture) : 0.0F;
  const float gear = o.px(36.0F);
  const ImVec2 max{o.screen.x - o.px(kCorner), o.px(kCorner + kCapsule)};
  const ImVec2 min{max.x - picture - gear - 2.0F * in, o.px(kCorner)};
  const float cy = (min.y + max.y) * 0.5F;
  begin_zone(o, "##capsule", min, max);
  glass(o, min, max, kCapsule * 0.5F);
  picture_button(o, shown, {min.x + in, cy}, face, kPicture, max.y + o.px(10.0F));
  act_button(o, shown, Act::Settings, {max.x - in - gear * 0.5F, cy}, face);
  end_zone(o);
  return min.x;
}

// The title and its chapter, at the top left, up to `right`.
void draw_title_capsule(Overlay& o, float right) {
  const TextLook title{.size = 0.96F, .strong = true};
  const float pad = o.px(18.0F);
  const ImVec2 min{o.px(kCorner), o.px(kCorner)};
  const float height = o.px(kCapsule);
  const float room = right - min.x - 2.0F * pad;
  Face face{.size = 30.0F, .round = 15.0F, .lit = kLit};
  face.ink = theme::rgb(0xFFFFFF, 0.80F);
  constexpr float kText = 0.94F;
  const float chapter = chapter_width(o, face, o.px(9.0F), kText);
  const bool both = chapter > 0.0F && room - chapter > o.px(160.0F);
  const std::string name = title_in(o, both ? room - chapter : room, title);
  if (name.empty() || room <= 0.0F) return;
  const float wide = text_width(name, title) + 2.0F * pad + (both ? chapter - o.px(6.0F) : 0.0F);
  const ImVec2 max{min.x + wide, min.y + height};
  const float cy = min.y + height * 0.5F;
  begin_zone(o, "##title", min, max);
  glass(o, min, max, kCapsule * 0.5F);
  const float written = draw_text(o, {min.x + pad, cy}, name, title);
  // The menu of the chapters opens under the capsule: there is no room above.
  if (both)
    chapter_button(o, {min.x + pad + written, cy}, chapter, face, o.px(9.0F), kText, max.y + o.px(10.0F));
  end_zone(o);
}

void draw_transport(Overlay& o, const Acts& shown, ImVec2 centre) {
  act_button(o, shown, Act::Play, centre,
             {.size = 46.0F, .width = 60.0F, .icon = 36.0F, .round = 23.0F, .lit = kLit});
  const Face face{.size = 42.0F, .icon = 25.0F, .round = 21.0F, .lit = kLit};
  const auto side = [&](Act near, Act far, float way) {
    float out = kNear;
    for (const Act act : {near, far}) {
      if (!shown.has(act)) continue;
      act_button(o, shown, act, {centre.x + way * o.px(out), centre.y}, face);
      out = kFar;
    }
  };
  side(Act::Back, Act::EpisodeBack, -1.0F);
  side(Act::Forward, Act::EpisodeNext, 1.0F);
}

void draw_time_row(Overlay& o, ImVec2 min, ImVec2 max) {
  const float bar_y = min.y + o.px(70.0F);
  const TextLook time{.size = 0.93F, .strong = true};
  const ClockText clock = clock_text(o.view, o.look.remaining_time);
  const ClockText widest = widest_clock(o.view, o.look.remaining_time);
  const float pad = o.px(21.0F);
  draw_text(o, {min.x + pad, bar_y}, clock.position, time);
  const float total = text_width(widest.total, time);
  draw_text(o, {max.x - pad - text_width(clock.total, time), bar_y}, clock.total, time);
  clock_button(o, {max.x - pad - total, bar_y - o.px(11.0F)}, {max.x - pad, bar_y + o.px(11.0F)});
  const float gap = o.px(12.0F);
  const Seek seek =
      take_seek(o, {min.x + pad + text_width(widest.position, time) + gap, max.x - pad - total - gap}, bar_y,
                o.px(24.0F));
  draw_rail(o, seek,
            {.thick = 6.0F,
             .thick_lit = 10.0F,
             .round_parts = true,
             .rest = theme::rgb(0xFFFFFF, 0.30F),
             .ghost = theme::rgb(0xFFFFFF, 0.22F),
             .played = theme::rgb(0xFFFFFF),
             .knob_lit = 18.0F,
             .knob_color = theme::rgb(0xFFFFFF)});
  draw_seek_hint(o, seek, min.y - o.px(10.0F));
}

}  // namespace

void draw_glass(Overlay& o) {
  const float wide = std::min(o.px(kWidest), o.screen.x - o.px(40.0F));
  const Acts shown = fit(available(o.view, o.look), wide, [&](const Acts& acts) { return needed(o, acts); });
  draw_title_capsule(o, draw_picture_capsule(o, shown) - o.px(12.0F));

  const ImVec2 min{std::round((o.screen.x - wide) * 0.5F), o.screen.y - o.px(kFoot + kHeight)};
  const ImVec2 max{min.x + wide, min.y + o.px(kHeight)};
  begin_zone(o, "##controls", min, max);
  glass(o, min, max, 32.0F);
  const float menu = min.y - o.px(10.0F);
  const float cy = min.y + o.px(33.0F);
  const Face face{.size = kButton, .icon = 22.0F, .round = kButton * 0.5F, .inset = 1.0F, .lit = kLit};
  act_button(o, shown, Act::Mute, {min.x + o.px(kEdge), cy}, face);
  if (shown.has(Act::VolumeSlider))
    volume_slider(o, {min.x + o.px(kEdge + 12.0F), cy}, o.px(kSlider), o.px(kButton),
                  {.thick = 6.0F,
                   .knob = 18.0F,
                   .rest = theme::rgb(0xFFFFFF, 0.26F),
                   .filled = theme::rgb(0xFFFFFF),
                   .knob_color = theme::rgb(0xFFFFFF),
                   .unity = false,
                   .knob_width = 26.0F});
  draw_transport(o, shown, {(min.x + max.x) * 0.5F, cy});
  float x = max.x - o.px(kEdge);
  for (const Act act : kEnds) {
    if (!shown.has(act)) continue;
    act_button(o, shown, act, {x, cy}, face, menu);
    x -= o.px(kStep);
  }
  draw_time_row(o, min, max);
  end_zone(o);
}

}  // namespace kirari::app::play::overlay
