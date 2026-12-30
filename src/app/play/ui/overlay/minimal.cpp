// Minimal's playback bar, after mpv's uosc: black blocks a few points inside the window, a timeline as tall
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
constexpr float kEdge = 6.0F;      // from the blocks to the edges of the window, and to the timeline
constexpr float kCorner = 4.0F;
constexpr ImVec4 kFill = theme::rgb(0x000000, 0.88F);
constexpr ImVec4 kWhite = theme::rgb(0xFFFFFF);

constexpr std::initializer_list<Act> kLeft{Act::Play, Act::Settings, Act::Subtitles, Act::Audio,
                                           Act::Chapters};
constexpr std::initializer_list<Act> kRight{Act::EpisodeBack, Act::Back, Act::Forward, Act::EpisodeNext,
                                            Act::Fullscreen};
constexpr PictureLook kPicture{.whole = true, .pad = 10.0F, .gap = 9.0F, .text = 1.03F};
constexpr Face kFace{.size = kBlock,
                     .icon = kIcon,
                     .round = kCorner,
                     .lit = kWhite,
                     .ink_lit = theme::rgb(0x000000),
                     .grown = 0.0F,
                     .counts = true,
                     .strong = true};

float needed(const Overlay& o, const Acts& acts) {
  const int buttons =
      acts.count(kLeft) + acts.count(kRight) + (acts.has(Act::Mute) && !acts.has(Act::VolumeSlider) ? 1 : 0);
  return o.px(kBlock) * static_cast<float>(buttons) +
         (acts.has(Act::Picture) ? picture_width(o, kFace, kPicture) : 0.0F) + o.px(24.0F + 2.0F * kEdge);
}

void block(const Overlay& o, ImVec2 min, ImVec2 max, float round = kCorner) {
  o.pen.list->AddRectFilled(min, max, icons::black(kFill.w * o.pen.opacity), o.px(round));
}

// The video's name, then its chapter in grey, in the top left corner.
void draw_title_block(Overlay& o) {
  o.pen.list = ImGui::GetBackgroundDrawList();
  const TextLook title{.size = 1.03F, .strong = true};
  const TextLook chapter{.size = 1.03F};
  const std::string name = title_in(o, o.screen.x * 0.7F, title);
  const std::string part = chapter_title(o);
  const float pad = o.px(14.0F);
  float width = pad * 2.0F + text_width(name, title);
  if (!part.empty()) width += o.px(28.0F) + text_width(part, chapter);
  if (name.empty()) return;
  const float edge = o.px(kEdge);
  const float height = o.px(32.0F);
  const float cy = edge + height * 0.5F;
  block(o, {edge, edge}, {edge + width, edge + height});
  const float x = edge + pad + draw_text(o, {edge + pad, cy}, name, title);
  if (!part.empty()) draw_text(o, {x + o.px(28.0F), cy}, part, chapter, theme::rgb(0xFFFFFF, 0.72F));
}

// The volume in a column: a black block that fills with white from its foot, its value in it, the button that
// mutes under it.
void draw_volume_column(Overlay& o, const Acts& shown) {
  const float width = o.px(kBlock);
  const float height = std::min(o.px(kColumn), o.screen.y - o.px(4.0F * kBlock));
  if (height < o.px(140.0F)) return;
  const float top = std::round((o.screen.y - height) * 0.5F);
  const ImVec2 min{o.screen.x - width - o.px(kEdge), top};
  const ImVec2 max{min.x + width, top + height};
  begin_zone(o, "##volume_column", min, max);
  const float centre = min.x + width * 0.5F;
  const float from = top;
  const float to = max.y - o.px(kBlock + 4.0F);
  block(o, min, {max.x, to});
  ImGui::SetCursorScreenPos({min.x, from});
  ImGui::InvisibleButton("##volume", {width, to - from});
  if (ImGui::IsItemActive()) {
    const float wanted = std::clamp((to - ImGui::GetIO().MousePos.y) / (to - from), 0.0F, 1.0F) * kMaxVolume;
    if (std::abs(wanted - o.controls.volume()) > 0.004F || o.controls.muted())
      o.actions.emplace_back(Command{o.controls.set_volume(wanted)});
    o.held = true;
  }
  const float level = to - (to - from) * volume_level(o.controls);
  o.pen.list->PushClipRect({min.x, level}, {max.x, to}, true);
  o.pen.list->AddRectFilled({min.x, from}, {max.x, to}, icons::white(o.pen.opacity), o.px(kCorner));
  o.pen.list->PopClipRect();
  const std::string value =
      std::to_string(std::lround(o.controls.muted() ? 0.0F : o.controls.volume() * 100.0F));
  const TextLook look{.size = 0.96F, .strong = true};
  const float foot = to - o.px(17.0F);
  draw_text(o, {centre - text_width(value, look) * 0.5F, foot}, value, look,
            level < foot ? theme::rgb(0x000000) : kWhite);
  const float mute = max.y - o.px(kBlock * 0.5F);
  block(o, {min.x, max.y - o.px(kBlock)}, max);
  act_button(
      o, shown, Act::Mute, {centre, mute},
      {.size = kBlock, .icon = 21.0F, .round = kCorner, .lit = kWhite, .ink_lit = theme::rgb(0x000000)});
  end_zone(o);
}

void draw_timeline(Overlay& o, float top) {
  const float bottom = o.screen.y;
  const float cy = (top + bottom) * 0.5F;
  const float s = o.pen.scale;
  const Seek seek = take_seek(o, {0.0F, o.screen.x}, cy, bottom - top);
  block(o, {0.0F, top}, {o.screen.x, bottom}, 0.0F);
  const float played = std::round(seek.x_of(seek.played));
  o.pen.list->AddRectFilled({0.0F, top}, {played, bottom}, icons::white(0.17F * o.pen.opacity));
  // The opening, the ending and the preview as lines at the foot, the start of each chapter as a diamond on
  // the upper edge.
  each_chapter(o.view, [&](float from, float to, ChapterKind kind) {
    if (from > 0.0F) {
      const float x = seek.x_of(from);
      const float side = 4.0F * s;
      o.pen.list->AddQuadFilled({x, top - side}, {x + side, top}, {x, top + side}, {x - side, top},
                                icons::white(0.92F * o.pen.opacity));
      o.pen.list->AddQuad({x, top - side}, {x + side, top}, {x, top + side}, {x - side, top},
                          icons::black(0.6F * o.pen.opacity), s);
    }
    if (kind == ChapterKind::Other) return;
    o.pen.list->AddRectFilled({seek.x_of(from), bottom - 3.0F * s}, {seek.x_of(to), bottom},
                              icons::white(0.66F * o.pen.opacity));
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
  const TextLook look{.size = 1.03F, .strong = true, .shadow = true};
  const float pad = o.px(12.0F);
  draw_text(o, {pad, cy}, clock.position, look);
  draw_text(o, {o.screen.x - pad - text_width(clock.total, look), cy}, clock.total, look);
  draw_seek_hint(o, seek, top - o.px(6.0F));
}

}  // namespace

void draw_minimal(Overlay& o) {
  if (!o.look.console) draw_title_block(o);
  Acts shown = fit(available(o.view, o.look), o.screen.x, [&](const Acts& acts) { return needed(o, acts); });
  // The column has its own place, whatever the width of the rows; a window too low for it keeps the button.
  const bool column = std::min(o.px(kColumn), o.screen.y - o.px(4.0F * kBlock)) >= o.px(140.0F);
  if (column) draw_volume_column(o, shown);

  const float timeline = o.screen.y - o.px(kBlock);
  const float edge = o.px(kEdge);
  const float row = timeline - o.px(kBlock) - edge;
  const float foot = row + o.px(kBlock);
  const float cy = row + o.px(kBlock) * 0.5F;
  const float step = o.px(kBlock);
  const float menu = row - o.px(4.0F);

  // A window too low for the column keeps the button in the row.
  const int left_count = shown.count(kLeft) + static_cast<int>(!column && shown.has(Act::Mute));
  const float left_end = edge + static_cast<float>(left_count) * step;
  const float right_end = o.screen.x - edge;
  const float right_start = right_end - static_cast<float>(shown.count(kRight)) * step;
  const float picture = shown.has(Act::Picture) ? picture_width(o, kFace, kPicture) : 0.0F;
  const float left_zone = std::min(left_end + picture, right_start);
  begin_zone(o, "##controls_left", {edge, row}, {left_zone, foot});
  block(o, {edge, row}, {left_zone, foot});
  float x = edge + step * 0.5F;
  const auto place = [&](Act act) {
    if (!shown.has(act)) return;
    act_button(o, shown, act, {x, cy}, kFace, menu);
    x += step;
  };
  for (const Act act : kLeft) place(act);
  if (!column) place(Act::Mute);
  picture_button(o, shown, {left_end, cy}, kFace, kPicture, menu);
  end_zone(o);

  begin_zone(o, "##controls_right", {right_start, row}, {right_end, foot});
  block(o, {right_start, row}, {right_end, foot});
  x = right_start + step * 0.5F;
  for (const Act act : kRight) place(act);
  end_zone(o);

  // The diamonds of the chapters go past its upper edge.
  begin_zone(o, "##controls", {0.0F, timeline - o.px(5.0F)}, o.screen);
  draw_timeline(o, timeline);
  // The time is a text of the timeline here: its key says the remaining time.
  end_zone(o);
}

}  // namespace kirari::app::play::overlay
