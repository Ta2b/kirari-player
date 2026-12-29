// Material's playback bar, after YouTube's: the progress bar over the whole width, the controls gathered in
// translucent capsules, the volume opening under the pointer.
#include <algorithm>
#include <string>

#include <imgui.h>
#include <imgui_internal.h>

#include "app/play/ui/overlay/acts.h"
#include "app/play/ui/overlay/overlay.h"
#include "app/play/ui/overlay/parts.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play::overlay {
namespace {

constexpr float kMargin = 20.0F;
constexpr float kPill = 44.0F;    // the height of a capsule
constexpr float kButton = 40.0F;  // in a capsule
constexpr float kIn = 2.0F;       // at both ends of a capsule
constexpr float kGap = 8.0F;      // between two capsules
constexpr float kPlay = 52.0F;
constexpr float kSlider = 88.0F;
constexpr ImVec4 kPillFill = theme::rgb(0x121214, 0.60F);
constexpr ImVec4 kLit = theme::rgb(0xFFFFFF, 0.12F);

float group(int buttons) {
  return buttons > 0 ? static_cast<float>(buttons) * kButton + 2.0F * kIn + kGap : 0.0F;
}

std::string clock_line(const ClockText& clock, bool total) {
  return total ? clock.position + " / " + clock.total : clock.position;
}

float clock_width(const Overlay& o, bool total) {
  return text_width(clock_line(widest_clock(o.view, o.look.remaining_time), total), {.size = 0.92F});
}

float needed(const Overlay& o, const Acts& acts) {
  float width = 2.0F * kMargin + kPlay + kGap;
  width += group(acts.count(
      {Act::EpisodeBack, Act::Back, Act::ChapterBack, Act::ChapterNext, Act::Forward, Act::EpisodeNext}));
  // Room for the slider even while it is closed: opening it must not push anything out.
  if (acts.has(Act::Mute)) width += group(1) + (acts.has(Act::VolumeSlider) ? kSlider + 8.0F : 0.0F);
  width += 32.0F + kGap;
  width += group(acts.count({Act::Audio, Act::Subtitles, Act::Settings, Act::Fullscreen}));
  float pixels = o.px(width) + clock_width(o, acts.has(Act::Total));
  if (acts.has(Act::Chapter)) pixels += chapter_width(o, o.px(16.0F), 0.92F) + o.px(kGap);
  return pixels;
}

void pill(const Overlay& o, float left, float right, float cy) {
  const float half = o.px(kPill) * 0.5F;
  draw_panel(o, o.pen.list, {left, cy - half}, {right, cy + half},
             {.fill = kPillFill, .edge = {}, .round = 22.0F});
}

}  // namespace

void draw_material(Overlay& o) {
  shade(o, o.screen.y - o.px(196.0F), o.screen.y,
        {{0.0F, 0.0F}, {0.25F, 0.08F}, {0.55F, 0.30F}, {0.8F, 0.54F}, {1.0F, 0.68F}});
  shade(o, 0.0F, o.px(112.0F), {{0.0F, 0.62F}, {0.3F, 0.42F}, {0.7F, 0.10F}, {1.0F, 0.0F}});
  const TextLook title{.size = 1.06F, .strong = true, .shadow = true};
  draw_text(o, {o.px(24.0F), o.px(32.0F)}, title_in(o, o.screen.x - o.px(48.0F), title), title);

  const float top = o.screen.y - o.px(92.0F);
  begin_zone(o, "##controls", {0.0F, top}, o.screen);
  const float bar_y = top + o.px(16.0F);
  const Seek seek = take_seek(o, {o.px(kMargin), o.screen.x - o.px(kMargin)}, bar_y, o.px(24.0F));
  draw_rail(o, seek,
            {.thick = 4.0F,
             .thick_lit = 6.0F,
             .rest = theme::rgb(0xFFFFFF, 0.30F),
             .ghost = theme::rgb(0xFFFFFF, 0.30F),
             .played = theme::accent(),
             .knob = 14.0F,
             .knob_lit = 17.0F,
             .knob_color = theme::accent()});
  draw_seek_hint(o, seek, bar_y - o.px(14.0F));

  const Acts shown =
      fit(available(o.view, o.look), o.screen.x, [&](const Acts& acts) { return needed(o, acts); });
  const float cy = o.screen.y - o.px(18.0F + kPlay * 0.5F - 4.0F);
  const float menu = top - o.px(2.0F);
  const Face face{
      .size = kButton, .icon = 24.0F, .round = kButton * 0.5F, .inset = 1.0F, .lit = kLit, .underline = true};
  const float step = o.px(kButton);
  const float in = o.px(kIn);

  float x = o.px(kMargin);
  act_button(o, shown, Act::Play, {x + o.px(kPlay) * 0.5F, cy},
             {.size = kPlay, .icon = 32.0F, .round = kPlay * 0.5F, .rest = kPillFill, .lit = kLit});
  x += o.px(kPlay + kGap);
  // Each capsule takes the buttons that fit; empty, it is not there.
  const auto capsule = [&](std::initializer_list<Act> acts) {
    const int count = shown.count(acts);
    if (count == 0) return;
    pill(o, x, x + 2.0F * in + static_cast<float>(count) * step, cy);
    float at = x + in + step * 0.5F;
    for (const Act act : acts) {
      if (!shown.has(act)) continue;
      act_button(o, shown, act, {at, cy}, face, menu);
      at += step;
    }
    x += 2.0F * in + static_cast<float>(count) * step + o.px(kGap);
  };
  capsule({Act::EpisodeBack, Act::ChapterBack, Act::Back, Act::Forward, Act::ChapterNext, Act::EpisodeNext});
  if (shown.has(Act::Mute)) {
    // The capsule opens on the slider while the pointer is on it, or while it is dragged.
    const ImGuiID opened = ImGui::GetID("##sound_open");
    const float height = o.px(kPill) * 0.5F;
    const float before = std::clamp(ImGui::GetStateStorage()->GetFloat(opened), 0.0F, 1.0F);
    const float closed_width = 2.0F * in + step;
    const float slider = shown.has(Act::VolumeSlider) ? o.px(kSlider) : 0.0F;
    const float width = closed_width + before * (slider + o.px(8.0F));
    const bool over =
        slider > 0.0F && (ImGui::IsMouseHoveringRect({x, cy - height}, {x + width, cy + height}) ||
                          ImGui::GetActiveID() == ImGui::GetID("##volume"));
    const ButtonMotion& feel =
        o.controls.buttons().follow(opened, over, false, false, ImGui::GetIO().DeltaTime, o.now_us);
    ImGui::GetStateStorage()->SetFloat(opened, feel.hover.value);
    pill(o, x, x + width, cy);
    act_button(o, shown, Act::Mute, {x + in + step * 0.5F, cy}, face);
    volume_slider(o, {x + in + step, cy}, slider, step,
                  {.thick = 4.0F,
                   .knob = 12.0F,
                   .rest = theme::rgb(0xFFFFFF, 0.32F),
                   .filled = theme::rgb(0xFFFFFF),
                   .knob_color = theme::rgb(0xFFFFFF)},
                  slider > 0.0F ? before : 0.0F);
    x += width + o.px(kGap);
  }

  const float right = o.screen.x - o.px(kMargin);
  const int end_count = shown.count({Act::Audio, Act::Subtitles, Act::Settings, Act::Fullscreen});
  const float end_left = right - 2.0F * in - static_cast<float>(end_count) * step;
  {
    const TextLook small{.size = 0.92F};
    const ClockText clock = clock_text(o.view, o.look.remaining_time);
    const float wide = clock_width(o, shown.has(Act::Total)) + o.px(32.0F);
    pill(o, x, x + wide, cy);
    const float at = x + o.px(16.0F);
    const float position = draw_text(o, {at, cy}, clock.position, small);
    if (shown.has(Act::Total))
      draw_text(o, {at + position, cy}, " / " + clock.total, small, theme::rgb(0xFFFFFF, 0.72F));
    clock_button(o, {x, cy - o.px(kPill) * 0.5F}, {x + wide, cy + o.px(kPill) * 0.5F});
    x += wide + o.px(kGap);
  }
  if (shown.has(Act::Chapter))
    chapter_button(o, {x, cy}, end_left - o.px(kGap) - x,
                   {.size = kPill, .round = 22.0F, .rest = kPillFill, .lit = kLit}, o.px(16.0F), 0.92F, menu);
  x = end_left;
  capsule({Act::Audio, Act::Subtitles, Act::Settings, Act::Fullscreen});
  end_zone(o);
}

}  // namespace kirari::app::play::overlay
