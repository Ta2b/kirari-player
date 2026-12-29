// Minimal's playback bar, after mpv's uosc: black blocks against the edges of the window, a timeline as tall
// as a line of text, the volume in a column at the right.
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

constexpr float kBlock = 40.0F;  // the timeline, a row of buttons, the title
constexpr float kIcon = 24.0F;
constexpr float kColumn = 300.0F;  // the volume's height at most
constexpr float kInTrack = 14.0F;
constexpr ImVec4 kFill = theme::rgb(0x000000, 0.88F);
constexpr ImVec4 kWhite = theme::rgb(0xFFFFFF);

constexpr std::initializer_list<Act> kLeft{Act::Play, Act::Settings, Act::Subtitles, Act::Audio};
constexpr std::initializer_list<Act> kRight{Act::EpisodeBack, Act::ChapterBack, Act::Back,      Act::Forward,
                                            Act::ChapterNext, Act::EpisodeNext, Act::Fullscreen};

float needed(const Overlay& o, const Acts& acts) {
  const int buttons =
      acts.count(kLeft) + acts.count(kRight) + (acts.has(Act::Mute) && !acts.has(Act::VolumeSlider) ? 1 : 0);
  return o.px(kBlock) * static_cast<float>(buttons) +
         (acts.has(Act::Chapter) ? chapter_width(o, o.px(12.0F), 0.94F) : 0.0F) + o.px(24.0F);
}

void block(const Overlay& o, ImVec2 min, ImVec2 max) {
  o.pen.list->AddRectFilled(min, max, icons::black(kFill.w * o.pen.opacity));
}

// The video's name, then its chapter in grey, in the top left corner.
void draw_title_block(Overlay& o) {
  o.pen.list = ImGui::GetBackgroundDrawList();
  const TextLook title{.size = 0.94F, .strong = true};
  const TextLook chapter{.size = 0.94F};
  const std::string name = title_in(o, o.screen.x * 0.7F, title);
  const std::string part = chapter_title(o);
  const float pad = o.px(14.0F);
  float width = pad * 2.0F + text_width(name, title);
  if (!part.empty()) width += o.px(18.0F) + text_width(part, chapter);
  if (name.empty()) return;
  block(o, {0.0F, 0.0F}, {width, o.px(kBlock)});
  const float x = pad + draw_text(o, {pad, o.px(kBlock * 0.5F)}, name, title);
  if (!part.empty())
    draw_text(o, {x + o.px(18.0F), o.px(kBlock * 0.5F)}, part, chapter, theme::rgb(0xFFFFFF, 0.72F));
}

// The volume in a column: its value, a tube, the button that mutes.
void draw_volume_column(Overlay& o, const Acts& shown) {
  const float width = o.px(44.0F);
  const float height = std::min(o.px(kColumn), o.screen.y - o.px(4.0F * kBlock));
  if (height < o.px(140.0F)) return;
  const float top = std::round((o.screen.y - height) * 0.5F);
  const ImVec2 min{o.screen.x - width, top};
  begin_zone(o, "##volume_column", min, {o.screen.x, top + height});
  block(o, min, {o.screen.x, top + height});
  const float centre = min.x + width * 0.5F;
  const std::string value =
      std::to_string(std::lround(o.controls.muted() ? 0.0F : o.controls.volume() * 100.0F));
  const TextLook look{.size = 0.9F, .strong = true};
  draw_text(o, {centre - text_width(value, look) * 0.5F, top + o.px(18.0F)}, value, look);
  const float from = top + o.px(36.0F);
  const float to = top + height - o.px(kBlock);
  ImGui::SetCursorScreenPos({min.x, from});
  ImGui::InvisibleButton("##volume", {width, to - from});
  if (ImGui::IsItemActive()) {
    const float wanted = std::clamp((to - ImGui::GetIO().MousePos.y) / (to - from), 0.0F, 1.0F) * kMaxVolume;
    if (std::abs(wanted - o.controls.volume()) > 0.004F || o.controls.muted())
      o.actions.emplace_back(Command{o.controls.set_volume(wanted)});
    o.held = true;
  }
  const float half = o.px(kInTrack) * 0.5F + o.px(1.0F);
  const float level = to - (to - from) * volume_level(o.controls);
  o.pen.list->AddRectFilled({centre - half, from}, {centre + half, to}, icons::white(0.22F * o.pen.opacity));
  o.pen.list->AddRectFilled({centre - half, level}, {centre + half, to}, icons::white(o.pen.opacity));
  const float unity = to - (to - from) / kMaxVolume;  // 100 %
  o.pen.list->AddRectFilled({centre + half + o.px(2.0F), unity - o.px(0.75F)},
                            {centre + half + o.px(6.0F), unity + o.px(0.75F)},
                            icons::white(0.7F * o.pen.opacity));
  act_button(o, shown, Act::Mute, {centre, top + height - o.px(kBlock * 0.5F)},
             {.size = kBlock,
              .width = 44.0F,
              .icon = 20.0F,
              .round = 0.0F,
              .lit = kWhite,
              .ink_lit = theme::rgb(0x000000)});
  end_zone(o);
}

void draw_timeline(Overlay& o, float top) {
  const float bottom = o.screen.y;
  const float cy = (top + bottom) * 0.5F;
  const float s = o.pen.scale;
  const Seek seek = take_seek(o, {0.0F, o.screen.x}, cy, bottom - top);
  block(o, {0.0F, top}, {o.screen.x, bottom});
  const float played = std::round(seek.x_of(seek.played));
  o.pen.list->AddRectFilled({0.0F, top}, {played, bottom}, icons::white(0.17F * o.pen.opacity));
  // The opening, the ending and the preview as lines at the foot, the start of each chapter as a tick above.
  each_chapter(o.view, [&](float from, float to, ChapterKind kind) {
    if (from > 0.0F)
      o.pen.list->AddRectFilled({std::round(seek.x_of(from)) - s, top},
                                {std::round(seek.x_of(from)) + s, top + 9.0F * s},
                                icons::white(0.75F * o.pen.opacity));
    if (kind == ChapterKind::Other) return;
    const ImVec4 hue = chapter_color(kind);
    o.pen.list->AddRectFilled({seek.x_of(from), bottom - 3.0F * s}, {seek.x_of(to), bottom},
                              ImGui::ColorConvertFloat4ToU32(theme::with_alpha(hue, 0.9F * o.pen.opacity)));
  });
  if (seek.lit) {
    const float x = std::round(seek.x_of(seek.pointer));
    o.pen.list->AddRectFilled({x - s * 0.5F, top}, {x + s * 0.5F, bottom},
                              icons::white(0.55F * o.pen.opacity));
  }
  const ImVec4 line = theme::accent();
  o.pen.list->AddRectFilled({played - 1.5F * s, top}, {played + 1.5F * s, bottom},
                            ImGui::ColorConvertFloat4ToU32(theme::with_alpha(line, o.pen.opacity)));
  const ClockText clock = clock_text(o.view, o.look.remaining_time);
  const TextLook look{.size = 0.9F, .strong = true, .shadow = true};
  const float pad = o.px(12.0F);
  draw_text(o, {pad, cy}, clock.position, look);
  draw_text(o, {o.screen.x - pad - text_width(clock.total, look), cy}, clock.total, look);
  draw_seek_hint(o, seek, top - o.px(6.0F));
}

}  // namespace

void draw_minimal(Overlay& o) {
  draw_title_block(o);
  Acts shown = fit(available(o.view, o.look), o.screen.x, [&](const Acts& acts) { return needed(o, acts); });
  // The column has its own place, whatever the width of the rows; a window too low for it keeps the button.
  const bool column = std::min(o.px(kColumn), o.screen.y - o.px(4.0F * kBlock)) >= o.px(140.0F);
  if (column) draw_volume_column(o, shown);

  const float timeline = o.screen.y - o.px(kBlock);
  const float row = timeline - o.px(kBlock);
  const float cy = row + o.px(kBlock) * 0.5F;
  const float step = o.px(kBlock);
  const Face face{.size = kBlock,
                  .icon = kIcon,
                  .round = 0.0F,
                  .lit = kWhite,
                  .ink_lit = theme::rgb(0x000000),
                  .grown = 0.0F,
                  .counts = true};
  const float menu = row - o.px(4.0F);

  const int left_count = shown.count(kLeft) + static_cast<int>(!column && shown.has(Act::Mute));
  const float left_end = static_cast<float>(left_count) * step;
  const float right_start = o.screen.x - static_cast<float>(shown.count(kRight)) * step;
  // A window too low for the column keeps the button in the row.
  const float chapter_room = shown.has(Act::Chapter) ? right_start - left_end - o.px(24.0F) : 0.0F;
  const float left_zone =
      left_end + std::max(chapter_room > 0.0F ? chapter_width(o, o.px(12.0F), 0.94F) : 0.0F, 0.0F);
  begin_zone(o, "##controls_left", {0.0F, row}, {std::min(left_zone, right_start), timeline});
  block(o, {0.0F, row}, {left_end, timeline});
  float x = step * 0.5F;
  const auto place = [&](Act act) {
    if (!shown.has(act)) return;
    act_button(o, shown, act, {x, cy}, face, menu);
    x += step;
  };
  for (const Act act : kLeft) place(act);
  if (!column) place(Act::Mute);
  if (chapter_room > 0.0F)
    chapter_button(
        o, {left_end, cy}, chapter_room,
        {.size = kBlock, .round = 0.0F, .rest = kFill, .lit = kWhite, .ink_lit = theme::rgb(0x000000)},
        o.px(12.0F), 0.94F, menu);
  end_zone(o);

  begin_zone(o, "##controls_right", {right_start, row}, {o.screen.x, timeline});
  block(o, {right_start, row}, {o.screen.x, timeline});
  x = right_start + step * 0.5F;
  for (const Act act : kRight) place(act);
  end_zone(o);

  begin_zone(o, "##controls", {0.0F, timeline}, o.screen);
  draw_timeline(o, timeline);
  // The time is a text of the timeline here: its key says the remaining time.
  end_zone(o);
}

}  // namespace kirari::app::play::overlay
