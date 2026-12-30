// Drawing of what goes over the video (controls_draw.h): the playback bar of the theme in use (overlay/), the
// next episode's card, "Skip opening", the short messages, and the engine preparation bar.
#include "app/play/ui/controls_draw.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <imgui.h>

#include "app/play/i18n/french_text.h"
#include "app/play/i18n/i18n.h"
#include "app/play/ui/bar_layout.h"
#include "app/play/ui/controls_icons.h"
#include "app/play/ui/ellipsis.h"
#include "app/play/ui/glass_windows.h"
#include "app/play/ui/motion.h"
#include "app/play/ui/next_card.h"
#include "app/play/ui/overlay/overlay.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play {
namespace {

using icons::accent;
using icons::black;
using icons::Pen;
using icons::white;

overlay::Reserve reserve(ImVec2 window, float scale) {
  return overlay::reserve(theme::current(), {window.x / scale, window.y / scale});
}

void draw_title(const Pen& pen, std::string_view title, float width) {
  if (title.empty()) return;
  const float pad = 18.0F * pen.scale;
  constexpr float kTitleScale = 1.1F;
  const float size = ImGui::GetFontSize() * kTitleScale;
  // Cut with "…", not mid-glyph by the clip; ellipsize_title measures at the font's own size.
  const std::string shown = ellipsize_title(std::string(title), (width - 2.0F * pad) / kTitleScale);
  pen.list->PushClipRect({pad, 0.0F}, {width - pad, size * 3.0F});
  pen.list->AddText(ImGui::GetFont(), size, {pad, pad}, white(0.94F * pen.opacity), shown.c_str());
  pen.list->PopClipRect();
}

// Where a text of the preparation screen stops: at the right edge, or before the button that holds the end of
// the same line (its width, plus a gap).
float preparing_text_limit(float x0, float x1, const char* button, float scale) {
  if (button == nullptr) return x1;
  const float taken =
      ImGui::CalcTextSize(button).x + ImGui::GetStyle().FramePadding.x * 2.0F + kBarPad * scale;
  return std::max(x0, x1 - taken);
}

// At the bottom, centred, above the bar when it is there: the top carries the title and the OSD lines
// (statistics), which a message at the top right used to hide. The subtitles rise above it (toast_reserve).
void draw_toast(Controls& controls, float width, float height, float bar_opacity, float scale,
                std::int64_t now_us, const std::optional<ToastSlot>& slot) {
  const auto toast = controls.toast(now_us);
  controls.set_toast_reserve(0.0F);
  if (!toast) return;
  // French typography of short messages: ":", "%" do not go alone at the start of a line.
  std::string text = localized_spaces(*toast);
  const float opacity = controls.toast_opacity(now_us);
  // Above the bar, following its fade rather than its whole height at once.
  const auto bottom = static_cast<float>(bar_reserve(controls_height({width, height}, scale), bar_opacity));
  ImDrawList* list = ImGui::GetForegroundDrawList();
  const ImVec2 pad{16.0F * scale, 8.0F * scale};
  // A long message wraps instead of leaving the window on the left: at most 60 % of the width, and each
  // deferred notice has its line. Menu open, a single line cut with "…": taller, it would cover the settings;
  // the banner of Video > General states the failure in full.
  if (slot) {
    const std::size_t end = text.find('\n');
    const bool more = end != std::string::npos;
    if (more) text.resize(end);
    text = ellipsize(more ? text + "…" : text,
                     std::max(slot->right - slot->left - 2.0F * pad.x, 120.0F * scale));
  }
  const float wrap = slot ? FLT_MAX : std::max(width * 0.6F - 2.0F * pad.x, 200.0F * scale);
  ImFont* font = ImGui::GetFont();
  const float font_size = ImGui::GetFontSize();
  const ImVec2 size = font->CalcTextSizeA(font_size, FLT_MAX, wrap, text.data(), text.data() + text.size());
  // Menu open: in its footer, centred on Undo's line.
  const ImVec2 p0 = slot ? ImVec2{slot->left, std::min((slot->top + slot->bottom - size.y) * 0.5F - pad.y,
                                                       slot->bottom - size.y - 2.0F * pad.y)}
                         : ImVec2{(width - size.x - 2.0F * pad.x) * 0.5F,
                                  std::max(height - bottom - size.y - 2.0F * pad.y - kBarPad * scale, 0.0F)};
  if (!slot) controls.set_toast_reserve(height - p0.y);
  const theme::FloatShape& shape = theme::look().skip;
  const ImVec2 p1{p0.x + size.x + 2.0F * pad.x, p0.y + size.y + 2.0F * pad.y};
  const float round = std::min(shape.message_round * scale, (font_size + 2.0F * pad.y) * 0.5F);
  // The ground of the theme's lists: its glass, or their colour with its outline.
  const theme::Palette& c = theme::colors();
  const auto faded = [&](ImVec4 color, float share) {
    return ImGui::ColorConvertFloat4ToU32(theme::with_alpha(color, share * opacity));
  };
  if (theme::look().menus.on()) {
    draw_pane(list, theme::look().menus, p0, p1, round, opacity);
  } else {
    list->AddRectFilled(p0, p1, faded(c.popup, 0.96F), round);
    list->AddRect(p0, p1, faded(c.line, c.line.w), round, ImDrawFlags_None, std::max(1.0F, scale));
  }
  list->AddText(font, font_size, {p0.x + pad.x, p0.y + pad.y}, faded(c.text, 1.0F), text.data(),
                text.data() + text.size(), wrap);
}

// A button above the bar, on the right, as on streaming platforms, in the theme's shape. True if the mouse
// hovers over it (the bar stays). Large, its text enlarged by a third, an opaque background and an outline:
// at the size of the bar's text, it got lost on the image.
bool pill_button(const char* id, const std::string& label, float right, float top, float s, float opacity,
                 bool& pressed, float fill = -1.0F) {
  const theme::FloatShape& shape = theme::look().skip;
  const ImVec2 text = ImGui::CalcTextSize(label.c_str());
  const ImVec2 size{text.x * shape.text_size + 2.0F * shape.pad.x * s,
                    text.y * shape.text_size + 2.0F * shape.pad.y * s};
  const float round = std::min(shape.round * s, size.y * 0.5F);
  ImGui::SetNextWindowPos({right - size.x, top - size.y - 8.0F * s});
  ImGui::SetNextWindowSize(size);
  ImGui::PushStyleVar(ImGuiStyleVar_Alpha, opacity);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0F, 0.0F});
  ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, round);
  ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, shape.edge_width * s);
  constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoBackground |
                                      ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                                      ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav;
  ImGui::Begin(id, nullptr, kFlags);
  const bool hovered = ImGui::IsWindowHovered();
  if (theme::look().bar.on() && shape.fill.w < 0.5F) {
    const ImVec2 at = ImGui::GetWindowPos();
    ImGui::GetWindowDrawList()->PushClipRectFullScreen();
    draw_pane(ImGui::GetWindowDrawList(), theme::look().bar, at, {at.x + size.x, at.y + size.y}, round,
              opacity);
    ImGui::GetWindowDrawList()->PopClipRect();
  }
  ImGui::SetWindowFontScale(shape.text_size);
  ImGui::PushStyleColor(ImGuiCol_Button, hovered ? shape.lit : shape.fill);
  ImGui::PushStyleColor(ImGuiCol_ButtonHovered, shape.lit);
  ImGui::PushStyleColor(ImGuiCol_ButtonActive, theme::mix(shape.lit, shape.fill, 0.25F));
  ImGui::PushStyleColor(ImGuiCol_Text, hovered ? shape.ink_lit : shape.ink);
  ImGui::PushStyleColor(ImGuiCol_Border, shape.edge);
  pressed = ImGui::Button(label.c_str(), size);
  ImGui::PopStyleColor(5);
  // Automatic skipping fills the button from left to right, under a light veil that lets the text be read.
  if (fill > 0.0F) {
    const ImVec2 at = ImGui::GetItemRectMin();
    ImDrawList* list = ImGui::GetWindowDrawList();
    list->PushClipRect(at, {at.x + size.x * std::min(fill, 1.0F), at.y + size.y}, true);
    list->AddRectFilled(at, {at.x + size.x, at.y + size.y},
                        ImGui::ColorConvertFloat4ToU32(theme::with_alpha(shape.ink, 0.28F * opacity)), round);
    list->PopClipRect();
  }
  ImGui::End();
  ImGui::PopStyleVar(4);
  return hovered;
}

// The next episode card stays above two lines of subtitles, themselves above the bar when it is there: a
// share of the height, a little over what two lines of a text track and their margin take (subs/srt.cpp, 69
// of 360). It does not follow the bar: its buttons would move under the pointer.
constexpr float kSubtitleRoom = 0.2F;

// Above the bar: the next episode card at the end (even with the bar hidden, next_card.h), otherwise "Skip
// opening" during a theme; nothing with the menu open. True if the mouse hovers over one.
struct Pills {
  bool hovered = false;  // the bar stays
  bool shown = false;    // the interface is drawn, even with the bar hidden
};
Pills draw_pills(Controls& controls, const ControlsView& view, const UiLook& look, ImVec2 screen, float s,
                 float opacity, std::int64_t now_us, std::vector<Input>& actions) {
  // The open settings menu covers the pills' place: they wait for it to close.
  if (look.keep_visible) return {};
  const overlay::Reserve taken = reserve(screen, s);
  const float top = screen.y - taken.corner * s;
  const float right = screen.x - taken.right * s;
  bool pressed = false;
  // The card slides in from the right when appearing, and leaves the same way ("Watch credits", end of the
  // theme).
  Appear& card_motion = controls.next_card_motion();
  const bool due = !controls.next_dismissed(look.next_episode) && next_card_due(view, look.next_episode) &&
                   !controls.oled_rest(now_us, view.paused);
  card_motion.follow(due, now_us);
  if (const float card_shown = card_motion.amount(now_us); card_shown > 0.0F) {
    const NextCardView card{.title = look.next_episode,
                            .image = look.next_image,
                            .clock = next_card_clock(view, look.next_starts, look.skips_in_us)};
    const NextCardResult result =
        draw_next_card(card,
                       {.right = right - taken.side * s + (1.0F - card_shown) * 24.0F * s,
                        .bottom = top - screen.y * kSubtitleRoom,
                        .top = title_height(s),
                        .scale = s,
                        .alpha = card_shown,
                        .inputs = due},
                       actions);
    if (result.dismissed) controls.dismiss_next(look.next_episode);
    return {.hovered = result.hovered, .shown = true};
  }
  // "Skip opening": with the bar, alone for the first seconds of the theme (UiLook::skip_offer), or filled
  // during the automatic skip delay. It rises by a few points when appearing.
  const bool counting = look.skip_countdown >= 0.0F;
  const float shown = counting ? 1.0F : std::max(opacity, look.skip_offer);
  Appear& pill = controls.skip_motion();
  pill.follow(look.skip_visible && shown > 0.0F, now_us);
  if (!look.skip_visible || shown <= 0.0F) return {};
  const float rise = pill.amount(now_us);
  const auto here = chapter_at(view.chapters, view.chapter_us());
  const ChapterKind kind = here ? chapter_kind(view.chapters, *here) : ChapterKind::Other;
  const char* label = kind == ChapterKind::Opening  ? i18n::tr("Skip opening")
                      : kind == ChapterKind::Ending ? i18n::tr("Skip ending")
                                                    : i18n::tr("Skip credits");
  const bool hovered = pill_button("##skip", label, right, top + (1.0F - rise) * 8.0F * s, s, shown * rise,
                                   pressed, look.skip_countdown);
  if (pressed) actions.emplace_back(SkipCredits{});
  return {.hovered = hovered, .shown = look.skip_offer > 0.0F || counting};
}

}  // namespace

// --- Playback bar ---

float controls_height(ImVec2 window, float scale) {
  return reserve(window, scale).bottom * scale;
}

float controls_side(float scale) {
  return reserve({}, scale).side * scale;
}

float title_height(float scale) {
  return reserve({}, scale).top * scale;
}

bool draw_controls(Controls& controls, const ControlsView& view, const UiLook& look, std::int64_t now_us,
                   std::vector<Input>& actions) {
  const ImVec2 screen = ImGui::GetIO().DisplaySize;
  const float s = look.scale;
  if (look.keep_visible) controls.set_held(true);  // visible from this round
  const float opacity = look.covered ? 0.0F : controls.opacity(now_us, view.paused);
  bool held = look.keep_visible;
  if (opacity > 0.0F) {
    overlay::Overlay bar{.controls = controls,
                         .view = view,
                         .look = look,
                         .actions = actions,
                         .screen = screen,
                         .now_us = now_us,
                         .pen = {.list = nullptr, .scale = s, .opacity = opacity},
                         .held = held};
    overlay::draw(bar);
    held = bar.held;
  }
  const Pills pills = draw_pills(controls, view, look, screen, s, opacity, now_us, actions);
  held |= pills.hovered;
  controls.set_held(held);
  const float reserved = controls.toast_reserve();
  draw_toast(controls, screen.x, screen.y, opacity, s, now_us, view.toast_slot);
  // The bar drawn before it leaves it the place at the next frame (Overlay::message_over), paused or not.
  if (controls.toast_reserve() != reserved) note_motion();
  return std::max({opacity, static_cast<float>(pills.shown), controls.toast_opacity(now_us)}) > 0.0F;
}

void draw_message(Controls& controls, float scale, std::int64_t now_us,
                  const std::optional<ToastSlot>& slot) {
  const ImVec2 window = ImGui::GetIO().DisplaySize;
  draw_toast(controls, window.x, window.y, 0.0F, scale, now_us, slot);
}

// --- Engine preparation ---

void draw_preparation(const PrepareView& view, const UiLook& look, std::int64_t now_us) {
  const ImGuiIO& io = ImGui::GetIO();
  const float width = io.DisplaySize.x;
  const float height = io.DisplaySize.y;
  const float s = look.scale;
  ImDrawList* list = ImGui::GetBackgroundDrawList();
  const float panel = kBarHeight * s;
  list->AddRectFilledMultiColor({0.0F, height - panel * 2.0F}, {width, height}, black(0.0F), black(0.0F),
                                black(0.6F), black(0.6F));
  const float pad = kBarPad * s;
  const float x0 = pad;
  const float x1 = width - pad;
  // "Settings" at the top right, beside the title.
  const char* settings = view.open_settings != nullptr ? i18n::tr("Settings (p)") : nullptr;
  draw_title(Pen{list, s, 1.0F}, look.title, preparing_text_limit(x0, x1, settings, s) + pad);

  // The bar in place of the progress bar.
  const float bar_y = height - pad - kBarRow * s - kBarZone * s * 0.5F;
  const float thick = 3.5F * s;
  list->AddRectFilled({x0, bar_y - thick * 0.5F}, {x1, bar_y + thick * 0.5F}, white(0.22F), thick * 0.5F);
  std::string percent;
  if (view.fraction) {
    const float f = std::clamp(*view.fraction, 0.0F, 1.0F);
    list->AddRectFilled({x0, bar_y - thick * 0.5F},
                        {std::max(x0 + thick, x0 + f * (x1 - x0)), bar_y + thick * 0.5F}, accent(1.0F),
                        thick * 0.5F);
    percent = std::format("{} %", static_cast<int>(std::floor(f * 100.0F)));
  } else {
    // Unknown duration: a segment that runs along the bar.
    const float span = (x1 - x0) * 0.18F;
    const float t = static_cast<float>(now_us % 1'600'000) / 1'600'000.0F;
    const float start = x0 + t * (x1 - x0 + span) - span;
    list->AddRectFilled({std::max(start, x0), bar_y - thick * 0.5F},
                        {std::min(start + span, x1), bar_y + thick * 0.5F}, accent(1.0F), thick * 0.5F);
  }
  const float cy = height - pad - kBarRow * s * 0.5F;
  // The text stops before "Cancel and watch" and at the window's edge, instead of going under the button or
  // leaving at 1,280 px: the label is cut, the percentage stays.
  const char* watch = view.watch_now != nullptr ? i18n::tr("Cancel and watch") : nullptr;
  const std::string end = percent.empty() ? percent : " · " + percent;
  const std::string label =
      ellipsize(view.label.str(), preparing_text_limit(x0, x1, watch, s) - x0 - shown_width(end));
  const std::string text = label.empty() ? percent : label + end;
  list->AddText({x0, cy - ImGui::GetFontSize() * 0.5F}, white(0.95F), text.c_str());
  const float line = ImGui::GetTextLineHeightWithSpacing();
  // The steps already ready, just above the bar; the details (Tab) go up accordingly.
  float above = bar_y - 14.0F * s;
  if (!view.steps.empty()) {
    above -= line;
    list->AddText({x0, above}, white(0.7F), ellipsize(view.steps, x1 - x0).c_str());
  }
  if (view.show_details && !view.details.empty()) {
    float y = above - line * static_cast<float>(view.details.size());
    for (const std::string& detail : view.details) {
      list->AddText({x0, y}, white(0.7F), ellipsize(detail, x1 - x0).c_str());
      y += line;
    }
  }
  // "Cancel and watch" on the right of the text line: the video starts without this engine.
  if (view.watch_now != nullptr) {
    const ImVec2 button = ImGui::CalcTextSize(watch);
    const ImVec2 frame{button.x + (ImGui::GetStyle().FramePadding.x * 2.0F),
                       button.y + (ImGui::GetStyle().FramePadding.y * 2.0F)};
    ImGui::SetNextWindowPos({x1 - frame.x, cy - (frame.y * 0.5F)});
    constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                        ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoSavedSettings |
                                        ImGuiWindowFlags_NoFocusOnAppearing;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0F, 0.0F});
    if (ImGui::Begin("##watch_now", nullptr, kFlags) && ImGui::Button(watch)) *view.watch_now = true;
    ImGui::End();
    ImGui::PopStyleVar();
  }
  // "Settings": change engine, model or resolution without waiting for the end.
  if (view.open_settings != nullptr) {
    ImGui::SetNextWindowPos({x1, pad}, ImGuiCond_Always, {1.0F, 0.0F});
    constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                        ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoSavedSettings |
                                        ImGuiWindowFlags_NoFocusOnAppearing;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0F, 0.0F});
    if (ImGui::Begin("##settings_button", nullptr, kFlags) && ImGui::Button(settings))
      *view.open_settings = true;
    ImGui::End();
    ImGui::PopStyleVar();
  }
}

}  // namespace kirari::app::play
