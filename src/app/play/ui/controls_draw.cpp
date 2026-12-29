// Drawing of the playback bar (controls_draw.h): title, progress and chapters, buttons, track menus, short
// messages, and the engine preparation bar.
#include "app/play/ui/controls_draw.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <format>
#include <iterator>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <imgui.h>
#include <imgui_internal.h>

#include "app/play/i18n/french_text.h"
#include "app/play/i18n/i18n.h"
#include "app/play/session/user_keys.h"
#include "app/play/ui/bar_layout.h"
#include "app/play/ui/controls_icons.h"
#include "app/play/ui/ellipsis.h"
#include "app/play/ui/next_card.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/ui_fonts.h"
#include "app/play/ui/window_motion.h"
#include "app/play/ui/window_tip.h"
#include "core/keys.h"

namespace kirari::app::play {
namespace {

using icons::accent;
using icons::black;
using icons::icon_audio_track;
using icons::icon_chevron;
using icons::icon_episode;
using icons::icon_fullscreen;
using icons::icon_gear;
using icons::icon_play_pause;
using icons::icon_subtitles;
using icons::icon_volume;
using icons::Pen;
using icons::white;

// --- Drawing tools ---

// Geometry of the bar, in pixels at scale 1; the row of buttons is in bar_layout.h.
constexpr float kIcon = 25.0F;
// One notch above, the main action (YouTube, Netflix, Plex do the same).
constexpr float kPlayIcon = 30.0F;
constexpr float kClockScale = 1.1F;     // the time, × the interface font
constexpr float kChapterLeast = 56.0F;  // the chapter's title after the time, or nothing
constexpr float kBarZone = 22.0F;
constexpr float kPanelExtra = 8.0F;
constexpr float kTitleSize = kUiFontSize * 1.1F;  // title size (interface font × 1.1)

// Places the next track menu above the bar, its right edge on its button's: inside the window whatever its
// size, a longer list scrolls. A long label pushes it to the right rather than out on the left.
void place_track_menu(const std::vector<TrackEntry>& entries, float right, float bottom, float scale) {
  const ImGuiStyle& style = ImGui::GetStyle();
  const float margin = 8.0F * scale;
  float label = 0.0F;
  for (const TrackEntry& entry : entries) label = std::max(label, ImGui::CalcTextSize(entry.label.c_str()).x);
  const float widest = std::min(720.0F * scale, ImGui::GetIO().DisplaySize.x - 2.0F * margin);
  const float narrowest = std::min(260.0F * scale, widest);
  const float width =
      std::clamp(label + 2.0F * style.WindowPadding.x + style.ScrollbarSize, narrowest, widest);
  const float tallest = std::clamp(bottom - margin, ImGui::GetFrameHeight(), 560.0F * scale);
  ImGui::SetNextWindowPos({std::max(right, margin + width), bottom}, ImGuiCond_Always, {1.0F, 1.0F});
  ImGui::SetNextWindowSizeConstraints({narrowest, 0.0F}, {width, tallest});
}

// Menu of a track list, above its button. none_label: the "none" entry (or nothing).
void track_popup(const char* id, const char* heading, const std::vector<TrackEntry>& entries,
                 std::optional<int> selected, const char* none_label, float right, float bottom, float scale,
                 std::vector<Input>& actions, bool subtitles) {
  if (ImGui::IsPopupOpen(id)) place_track_menu(entries, right, bottom, scale);
  if (!ImGui::BeginPopup(id)) return;
  ImGui::TextDisabled("%s", heading);
  ImGui::Separator();
  if (none_label != nullptr && ImGui::Selectable(none_label, !selected))
    actions.emplace_back(SelectSubtitles{});
  for (const TrackEntry& entry : entries) {
    ImGui::PushID(entry.index);
    // The title comes from the file; "##" in a Selectable would hide the rest of the text. The label is
    // therefore drawn apart, without interpretation.
    const ImVec2 row = ImGui::GetCursorPos();
    const bool chosen = ImGui::Selectable("##track", selected == entry.index);
    if (selected == entry.index && ImGui::IsWindowAppearing()) ImGui::SetScrollHereY();
    ImGui::SetCursorPos(row);
    ImGui::TextUnformatted(entry.label.c_str());
    if (chosen) {
      if (subtitles) {
        actions.emplace_back(SelectSubtitles{.track = entry.index});
      } else {
        actions.emplace_back(SelectAudio{.track = entry.index});
      }
    }
    ImGui::PopID();
  }
  // The style, the size and the position: looked for here first, where the track is chosen.
  if (subtitles) {
    ImGui::Separator();
    if (ImGui::Selectable(i18n::tr("Subtitle settings…")))
      actions.emplace_back(ToggleSettings{.subtitles = true});
  }
  ImGui::EndPopup();
}

// Invisible round button: on hover, a light disc that grows from the centre, a touch elastic; on press, it
// darkens and the icon squashes (swell). Returns the button's gesture, clicked on click.
ButtonMotion& round_button(Controls& controls, const Pen& pen, const char* id, ImVec2 center, float size,
                           std::int64_t now_us) {
  ImGui::SetCursorScreenPos({center.x - size * 0.5F, center.y - size * 0.5F});
  const bool pressed = ImGui::InvisibleButton(id, {size, size});
  ButtonMotion& m =
      controls.buttons().follow(ImGui::GetItemID(), ImGui::IsItemHovered(), ImGui::IsItemActive(), pressed,
                                ImGui::GetIO().DeltaTime, now_us);
  const float lit = std::clamp(m.hover.value, 0.0F, 1.2F);
  const float alpha = 0.14F * std::min(lit, 1.0F) + 0.10F * std::clamp(m.press.value, 0.0F, 1.0F);
  if (alpha > 0.004F)
    pen.list->AddCircleFilled(center, size * 0.44F * (0.45F + 0.55F * lit), white(alpha * pen.opacity));
  return m;
}

// The bar's tooltips sit above their button, centred, as on YouTube: under the pointer, where ImGui puts
// them, the bottom of the screen pushed them back onto the icon, which they half covered. Near an edge, the
// tooltip aligns with the button; a long one (the next episode's title) then stays inside the window, which
// ImGui does not see to when the place is given. text_width: its widest line.
void above_item(float text_width) {
  const ImVec2 min = ImGui::GetItemRectMin();
  const ImVec2 max = ImGui::GetItemRectMax();
  const float width = ImGui::GetIO().DisplaySize.x;
  const float middle = (min.x + max.x) * 0.5F;
  const float tip = text_width + 2.0F * ImGui::GetStyle().WindowPadding.x;
  float left = middle - tip * 0.5F;
  if (middle > width * 0.8F)
    left = max.x - tip;
  else if (middle < width * 0.2F)
    left = min.x;
  left = std::clamp(left, tip_margin(), std::max(tip_margin(), width - tip_margin() - tip));
  ImGui::SetNextWindowPos({left, min.y - ImGui::GetFontSize() * 0.25F}, ImGuiCond_Always, {0.0F, 1.0F});
}

// The width of a text wrapped at this width.
float wrapped_width(const std::string& text, float wrap) {
  return ImGui::CalcTextSize(text.data(), text.data() + text.size(), false, wrap).x;
}

// The pointer's place on the bar, nothing when ImGui no longer knows the mouse (focus lost, mouse gone).
std::optional<double> valid_pointer(double pointer) {
  if (!ImGui::IsMousePosValid()) return std::nullopt;
  return pointer;
}

void tooltip(std::string_view text) {
  if (!ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) return;
  const std::string shown = localized_spaces(text);  // ":", "%" do not go alone at the start of a line
  above_item(wrapped_width(shown, tip_room()));
  draw_tip(shown);
}

// The wheel: its tooltip also states the removed step, cut into readable lines.
void gear_tooltip(std::string_view chain_note, float scale) {
  if (!ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) return;
  if (chain_note.empty()) {
    tooltip(i18n::tr("Settings (p)"));
    return;
  }
  const std::string note = localized_spaces(chain_note);
  // The notice under the frame has no button: the way to try the stage again is said here.
  const std::string retry =
      localized_spaces(i18n::tr("Settings > Video > General offers \"Retry\" to prepare the stage again."));
  const float wrap = std::min(360.0F * scale, tip_room());
  above_item(std::max(wrapped_width(note, wrap), wrapped_width(retry, wrap)));
  ImGui::BeginTooltip();
  ImGui::TextUnformatted(i18n::tr("Settings (p)"));
  ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + wrap);
  ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1.0F, 0.76F, 0.40F, 1.0F});  // the menu's kWarn
  ImGui::TextUnformatted(note.c_str());
  ImGui::PopStyleColor();
  ImGui::TextUnformatted(retry.c_str());
  ImGui::PopTextWrapPos();
  ImGui::EndTooltip();
}

// The indicator of an incomplete chain: an amber dot ringed with dark, readable on a bright image.
void warn_dot(const Pen& pen, ImVec2 c) {
  const float r = 3.5F * pen.scale;
  pen.list->AddCircleFilled(c, r + 1.5F * pen.scale, IM_COL32(0, 0, 0, static_cast<int>(160 * pen.opacity)));
  pen.list->AddCircleFilled(c, r, IM_COL32(255, 194, 102, static_cast<int>(255 * pen.opacity)));
}

// The settings wheel, with its indicator when the chain has lost a step. It turns a quarter turn when the
// pointer enters (eight teeth: it comes back to its drawing), a full turn on click, each time on the momentum
// curve: a slow start, a strong acceleration, a damped arrival.
void gear_button(Controls& controls, const Pen& pen, std::string_view chain_note, ImVec2 c, float row,
                 float icon, std::int64_t now_us, std::vector<Input>& actions) {
  constexpr float kPi = std::numbers::pi_v<float>;
  ButtonMotion& m = round_button(controls, pen, "##settings", c, row, now_us);
  if (m.clicked) {
    actions.emplace_back(ToggleSettings{});
    m.spin(2.0F * kPi, 900'000, now_us);
  } else if (m.entered) {
    m.spin(kPi / 2.0F, 650'000, now_us);
  }
  gear_tooltip(chain_note, pen.scale);
  icon_gear(pen, c, icon * m.swell(), m.turn(now_us));
  if (!chain_note.empty()) warn_dot(pen, {c.x + icon * 0.42F, c.y - icon * 0.42F});
}

// Text tooltip centred on x, placed above bottom, kept between min_x and max_x, a longer text (a chapter's
// title) cut with "…". In the foreground: it goes past the top of the bar's window.
void bubble(const Pen& pen, float x, float bottom, std::string_view whole, float min_x, float max_x) {
  ImDrawList* list = ImGui::GetForegroundDrawList();
  const ImVec2 pad{9.0F * pen.scale, 4.0F * pen.scale};
  const std::string text = ellipsize(std::string(whole), max_x - min_x - 2.0F * pad.x);
  const ImVec2 size = ImGui::CalcTextSize(text.c_str());
  const float width = size.x + 2.0F * pad.x;
  const float x0 = std::clamp(x - width * 0.5F, min_x, std::max(min_x, max_x - width));
  const ImVec2 p0{x0, bottom - size.y - 2.0F * pad.y};
  list->AddRectFilled(p0, {x0 + width, bottom}, black(0.82F * pen.opacity), 6.0F * pen.scale);
  list->AddText({p0.x + pad.x, p0.y + pad.y}, white(pen.opacity), text.c_str());
}

// The thumbnail of the hovered instant, above its tooltip, kept within the bar.
void draw_preview(const Pen& pen, BarPreviews& previews, std::int64_t at_us, float x, float bubble_bottom,
                  ImVec2 span) {
  const std::optional<PreviewTile> tile = previews.tile(at_us);
  if (!tile || tile->texture == nullptr) return;
  const float s = pen.scale;
  const ImVec2 size{kPreviewWidth * s, kPreviewWidth * s * tile->height / std::max(tile->width, 1.0F)};
  const float bottom = bubble_bottom - ImGui::GetFontSize() - 8.0F * s - 6.0F * s;
  const float left = std::clamp(x - size.x * 0.5F, span.x, std::max(span.x, span.y - size.x));
  ImDrawList* list = ImGui::GetForegroundDrawList();
  const float round = 6.0F * s;
  const ImVec2 p0{left, bottom - size.y};
  const ImVec2 p1{left + size.x, bottom};
  list->AddRectFilled({p0.x - 2.0F * s, p0.y - 2.0F * s}, {p1.x + 2.0F * s, p1.y + 2.0F * s},
                      black(0.82F * pen.opacity), round + 2.0F * s);
  list->AddImageRounded(tile->texture->GetTexRef(), p0, p1, {0.0F, 0.0F}, {tile->u1, tile->v1},
                        white(pen.opacity), round);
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

// The play/pause button's tooltip with the key actually bound in [keys]; the other tooltips name fixed keys
// (f, m, a, j, p, Page Up/Page Down).
std::string pause_tooltip(bool paused) {
  const std::optional<std::string> key = key_name(core::Action::TogglePause);
  if (!key) return std::string(paused ? i18n::tr("Play") : i18n::tr("Pause"));
  return paused ? i18n::tr_format("Play ({})", *key) : i18n::tr_format("Pause ({})", *key);
}

// The progress bar held: the mouse moved, or stopped on a target whose seek is still due.
bool drags(const Controls& controls, const ControlsView& view, float scale, std::int64_t now_us) {
  return ImGui::IsMouseDragging(ImGuiMouseButton_Left, 2.0F * scale) ||
         controls.drag_seek_due(now_us, view.duration_us);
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
  const auto bottom = static_cast<float>(bar_reserve(controls_height(scale), bar_opacity));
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
                                  height - bottom - size.y - 2.0F * pad.y - kBarPad * scale};
  if (!slot) controls.set_toast_reserve(height - p0.y);
  list->AddRectFilled(p0, {p0.x + size.x + 2.0F * pad.x, p0.y + size.y + 2.0F * pad.y},
                      black(0.72F * opacity), (font_size + 2.0F * pad.y) * 0.5F);
  list->AddText(font, font_size, {p0.x + pad.x, p0.y + pad.y}, white(opacity), text.data(),
                text.data() + text.size(), wrap);
}

// A pill button above the bar, on the right, as on streaming platforms. True if the mouse hovers over it (the
// bar stays). "Skip opening" in the manner of Netflix: a large button with an opaque dark background and a
// white border, text enlarged by a third; on hover, it turns white, with dark text. A pill the size of the
// bar's text got lost on the image.
bool pill_button(const char* id, const std::string& label, float width, float top, float s, float opacity,
                 bool& pressed, float fill = -1.0F) {
  constexpr float kTextScale = 1.35F;
  const ImVec2 text = ImGui::CalcTextSize(label.c_str());
  const ImVec2 size{text.x * kTextScale + 48.0F * s, text.y * kTextScale + 26.0F * s};
  ImGui::SetNextWindowPos({width - kBarPad * s - size.x, top - size.y - 8.0F * s});
  ImGui::SetNextWindowSize(size);
  ImGui::PushStyleVar(ImGuiStyleVar_Alpha, opacity);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0F, 0.0F});
  ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 6.0F * s);
  ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 2.0F * s);
  constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoBackground |
                                      ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                                      ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav;
  ImGui::Begin(id, nullptr, kFlags);
  const bool hovered = ImGui::IsWindowHovered();
  ImGui::SetWindowFontScale(kTextScale);
  ImGui::PushStyleColor(ImGuiCol_Button, hovered ? theme::kText : theme::with_alpha(theme::kWindow, 0.92F));
  ImGui::PushStyleColor(ImGuiCol_ButtonHovered, theme::kText);
  ImGui::PushStyleColor(ImGuiCol_ButtonActive, theme::kTextSecondary);
  ImGui::PushStyleColor(ImGuiCol_Text, hovered ? theme::kWindow : theme::kText);
  ImGui::PushStyleColor(ImGuiCol_Border, theme::with_alpha(theme::kText, 0.9F));
  pressed = ImGui::Button(label.c_str(), size);
  ImGui::PopStyleColor(5);
  // Automatic skipping fills the button from left to right, under a light veil that lets the text be read.
  if (fill > 0.0F) {
    const ImVec2 at = ImGui::GetItemRectMin();
    ImGui::GetWindowDrawList()->AddRectFilled(at, {at.x + size.x * std::min(fill, 1.0F), at.y + size.y},
                                              white(0.3F * opacity), 6.0F * s);
  }
  ImGui::End();
  ImGui::PopStyleVar(4);
  return hovered;
}

// The colour of a chapter range on the bar: opening sea green, ending purple, preview white.
ImU32 chapter_color(ChapterKind kind, float alpha) {
  switch (kind) {
    case ChapterKind::Opening:
      return ImGui::ColorConvertFloat4ToU32(ImVec4(0.31F, 0.82F, 0.75F, alpha));
    case ChapterKind::Ending:
      return ImGui::ColorConvertFloat4ToU32(ImVec4(0.75F, 0.55F, 1.0F, alpha));
    case ChapterKind::Preview:
      return white(0.8F * alpha);
    case ChapterKind::Other:
      break;
  }
  return white(0.0F);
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
  const float top = screen.y - controls_height(s);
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
    const float right = screen.x - kBarPad * s + (1.0F - card_shown) * 24.0F * s;
    const NextCardResult result = draw_next_card(card,
                                                 {.right = right,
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
  const bool hovered = pill_button("##skip", label, screen.x, top + (1.0F - rise) * 8.0F * s, s, shown * rise,
                                   pressed, look.skip_countdown);
  if (pressed) actions.emplace_back(SkipCredits{});
  return {.hovered = hovered, .shown = look.skip_offer > 0.0F || counting};
}

// --- Pieces of the bar ---

// Opening, ending and preview in colour on the bar, over the progress: they can still be seen once passed.
// Then the start of each chapter, as a notch.
void draw_chapter_marks(const Pen& pen, const ControlsView& view, ImVec2 span, float bar_y, float thick) {
  if (view.duration_us <= 0) return;
  const float s = pen.scale;
  const auto x_of = [&](std::int64_t us) {
    return span.x + static_cast<float>(fraction_of(us, view.duration_us)) * (span.y - span.x);
  };
  for (std::size_t k = 0; k < view.chapters.size(); ++k) {
    const ChapterKind kind = chapter_kind(view.chapters, k);
    if (kind == ChapterKind::Other) continue;
    const std::int64_t end = k + 1 < view.chapters.size() ? view.chapters[k + 1].start_us : view.duration_us;
    pen.list->AddRectFilled({x_of(view.chapters[k].start_us), bar_y - thick * 0.5F},
                            {x_of(end), bar_y + thick * 0.5F}, chapter_color(kind, 0.7F * pen.opacity));
  }
  for (const ChapterMark& chapter : view.chapters) {
    if (chapter.start_us <= 0 || chapter.start_us >= view.duration_us) continue;
    const float xc = x_of(chapter.start_us);
    pen.list->AddRectFilled({xc - 1.5F * s, bar_y - thick * 0.5F - 1.0F * s},
                            {xc + 1.5F * s, bar_y + thick * 0.5F + 1.0F * s}, black(0.75F * pen.opacity));
  }
}

// ⏮ ‹ ⏯ › ⏭: the chapters next to play, the folder's neighbouring episodes around them. Each one is only
// there if it is of use (chapters, an episode before or after). Returns the abscissa of the next button. All
// swell on hover and squash under the finger, centred on their hover disc (leaning towards where they lead,
// they went out of the disc).
float draw_transport(Controls& controls, const ControlsView& view, const UiLook& look, const BarLayout& shown,
                     const Pen& pen, ImVec2 at, float icon, std::int64_t now_us,
                     std::vector<Input>& actions) {
  const float row = kBarRow * pen.scale;
  float x = at.x;
  const float cy = at.y;
  const bool chaptered = shown.chapters && !view.chapters.empty();
  const auto button = [&](const char* id, auto&& draw, std::string_view tip, Input action) {
    const ButtonMotion& m = round_button(controls, pen, id, {x, cy}, row, now_us);
    if (m.clicked) actions.push_back(std::move(action));
    tooltip(tip);
    draw(m);
    x += row;
  };
  if (shown.episodes && !look.previous_episode.empty())
    button(
        "##episode_back",
        [&](const ButtonMotion& m) { icon_episode(pen, ImVec2(x, cy), icon * m.swell(), -1); },
        i18n::tr("Start of the episode, then the previous one (Shift+N)"),
        StepEpisode{.direction = -1, .restart_first = true});
  if (chaptered)
    button(
        "##chapter_back",
        [&](const ButtonMotion& m) { icon_chevron(pen, ImVec2(x, cy), icon * m.swell(), -1); },
        i18n::tr("Previous chapter (Page Down)"), StepChapter{.direction = -1});
  button(
      "##play",
      [&](const ButtonMotion& m) {
        icon_play_pause(pen, {x, cy}, kPlayIcon * pen.scale * m.swell(),
                        controls.play_pause_shape(now_us, view.paused));
      },
      pause_tooltip(view.paused), Command{cmd::TogglePause{}});
  if (chaptered)
    button(
        "##chapter_next",
        [&](const ButtonMotion& m) { icon_chevron(pen, ImVec2(x, cy), icon * m.swell(), 1); },
        i18n::tr("Next chapter (Page Up)"), StepChapter{.direction = 1});
  if (shown.episodes && !look.next_episode.empty())
    button(
        "##episode_next",
        [&](const ButtonMotion& m) { icon_episode(pen, ImVec2(x, cy), icon * m.swell(), 1); },
        i18n::tr_format("Next episode (N): {}", look.next_episode), StepEpisode{.direction = 1});
  return x;
}

// "12:34" and " / 23:40", or " / −11:06" with the remaining time.
struct ClockText {
  std::string position;
  std::string total;
};
ClockText clock_text(const ControlsView& view, bool remaining_time) {
  const std::string total =
      remaining_time && view.duration_us > 0
          ? "−" + format_clock(remaining_us(view.position_us, view.duration_us), view.duration_us)
          : format_clock(view.duration_us > 0 ? view.duration_us : kNoPts, view.duration_us);  // 0: unknown
  return {.position = format_clock(view.position_us, view.duration_us), .total = " / " + total};
}

// The widths of the time, in points, at the widest it gets in this video: measured on the digits shown, a
// button at the limit would come and go as the time runs.
void measure_clock(BarContent& content, const ControlsView& view, bool remaining_time, float scale) {
  const auto digit_width = [](char digit) { return ImGui::CalcTextSize(&digit, &digit + 1).x; };
  const char widest = std::ranges::max(std::string_view("0123456789"), {}, digit_width);
  const auto measured = [&](std::string text) {
    std::ranges::replace_if(text, [](char c) { return c >= '0' && c <= '9'; }, widest);
    return ImGui::CalcTextSize(text.c_str()).x * kClockScale / scale;
  };
  ControlsView end = view;
  if (view.duration_us > 0) end.position_us = view.duration_us;
  const ClockText text = clock_text(end, false);
  content.position = measured(text.position);
  content.clock = measured(text.position + text.total + (remaining_time ? "−" : ""));
}

// The time, then the current chapter, cut to the room that remains. A click on the time: total duration or
// remaining time, like YouTube.
void draw_clock(const ControlsView& view, const UiLook& look, const Pen& pen, ImVec2 at, float room,
                bool with_total, std::vector<Input>& actions) {
  const float row = kBarRow * pen.scale;
  const ClockText text = clock_text(view, look.remaining_time);
  std::string clock = with_total ? text.position + text.total : text.position;
  if (const auto chapter = chapter_at(view.chapters, view.chapter_us());
      with_total && chapter && !view.chapters[*chapter].title.empty()) {
    // Cut apart from the time, which stays whole; a letter or two and "…" would say nothing.
    const std::string before = clock + " · ";
    const float left = room / kClockScale - ImGui::CalcTextSize(before.c_str()).x;
    if (left >= kChapterLeast * pen.scale) clock = before + ellipsize(view.chapters[*chapter].title, left);
  }
  const float font_size = ImGui::GetFontSize() * kClockScale;
  const ImVec2 clock_size = ImGui::GetFont()->CalcTextSizeA(font_size, FLT_MAX, 0.0F, clock.c_str());
  if (with_total && view.duration_us > 0) {
    ImGui::SetCursorScreenPos({at.x, at.y - row * 0.5F});
    if (ImGui::InvisibleButton("##clock", {clock_size.x, row})) actions.emplace_back(ToggleRemainingTime{});
    tooltip(look.remaining_time ? i18n::tr("Show the total duration") : i18n::tr("Show the remaining time"));
  }
  pen.list->AddText(ImGui::GetFont(), font_size, {at.x, at.y - clock_size.y * 0.5F},
                    white(0.95F * pen.opacity), clock.c_str());
}

// The sound button: the cross is drawn when muting, the waves spread on hover.
void draw_sound_button(Controls& controls, const Pen& pen, ImVec2 at, float icon, std::int64_t now_us,
                       std::vector<Input>& actions) {
  ButtonMotion& m = round_button(controls, pen, "##mute", at, kBarRow * pen.scale, now_us);
  if (m.clicked) actions.emplace_back(ToggleMute{});
  tooltip(controls.muted() ? i18n::tr("Unmute (m)") : i18n::tr("Mute (m)"));
  const bool silent = controls.muted() || controls.volume() <= 0.0F;
  const float muted = m.toggle.step(silent ? 1.0F : 0.0F, ImGui::GetIO().DeltaTime, 320.0F, 0.7F);
  icon_volume(pen, at, icon * m.swell(), controls.volume(), muted, 1.5F * m.hover.value);
}

// The volume slider, from at.x: it thickens and its handle grows on a spring. span: the edges of the bar,
// which hold its tooltip.
void draw_volume_slider(Controls& controls, const Pen& pen, ImVec2 at, ImVec2 span, std::int64_t now_us,
                        std::vector<Input>& actions) {
  const ImGuiIO& io = ImGui::GetIO();
  const float s = pen.scale;
  const float opacity = pen.opacity;
  const float row = kBarRow * s;
  const float cy = at.y;
  const float vx0 = at.x;
  const float vw = kVolumeWidth * s;
  ImGui::SetCursorScreenPos({vx0, cy - row * 0.5F});
  ImGui::InvisibleButton("##volume", {vw, row});
  if (ImGui::IsItemActive()) {
    const float wanted = std::clamp((io.MousePos.x - vx0) / vw, 0.0F, 1.0F) * kMaxVolume;
    if (std::abs(wanted - controls.volume()) > 0.004F || controls.muted())
      actions.emplace_back(Command{controls.set_volume(wanted)});
  }
  const bool volume_lit = ImGui::IsItemHovered() || ImGui::IsItemActive();
  const ButtonMotion& volume_feel = controls.buttons().follow(
      ImGui::GetItemID(), volume_lit, ImGui::IsItemActive(), false, io.DeltaTime, now_us);
  const float level = controls.muted() ? 0.0F : controls.volume() / kMaxVolume;
  const float track = (3.0F + std::max(volume_feel.hover.value, 0.0F)) * s;
  pen.list->AddRectFilled({vx0, cy - track * 0.5F}, {vx0 + vw, cy + track * 0.5F}, white(0.3F * opacity),
                          track * 0.5F);
  pen.list->AddRectFilled({vx0, cy - track * 0.5F}, {vx0 + vw * level, cy + track * 0.5F}, white(opacity),
                          track * 0.5F);
  const float unity = vx0 + vw / kMaxVolume;  // 100 % marker
  pen.list->AddLine({unity, cy - 5.0F * s}, {unity, cy + 5.0F * s}, white(0.45F * opacity), 1.0F * s);
  pen.list->AddCircleFilled({vx0 + vw * level, cy},
                            (5.5F + 1.5F * volume_feel.hover.value + 1.5F * volume_feel.press.value) * s,
                            white(opacity));
  if (volume_lit) {
    const std::string percent = controls.muted()
                                    ? std::string(i18n::tr("Muted"))
                                    : std::format("{} %", std::lround(controls.volume() * 100.0F));
    bubble(pen, vx0 + vw * level, cy - 12.0F * s, percent, span.x, span.y);
  }
}

// The left of the row, from the edge: play and its neighbours, the sound and its slider, the time, which
// stops at end_x.
void draw_row_left(Controls& controls, const ControlsView& view, const UiLook& look, const BarLayout& shown,
                   const Pen& pen, float cy, float width, float end_x, std::int64_t now_us,
                   std::vector<Input>& actions) {
  const float s = pen.scale;
  const float pad = kBarPad * s;
  const float row = kBarRow * s;
  const float icon = kIcon * s;
  float x = pad + row * 0.5F;
  x = draw_transport(controls, view, look, shown, pen, {x, cy}, icon, now_us, actions);
  if (shown.sound) {
    draw_sound_button(controls, pen, {x, cy}, icon, now_us, actions);
    x += row;
  }
  x -= row * 0.5F;  // from the middle of the next button to the end of the last one
  if (shown.volume_slider) {
    x += kVolumeGap * s;
    draw_volume_slider(controls, pen, {x, cy}, {pad, width - pad}, now_us, actions);
    x += kVolumeWidth * s;
  }
  if (!shown.clock) return;
  x += (shown.volume_slider ? kClockGap : kClockGapBare) * s;
  draw_clock(view, look, pen, {x, cy}, end_x - kClockTailGap * s - x, shown.total, actions);
}

// The right of the row, from the edge: full screen, settings, then the track menus, which open above top.
// Returns the abscissa where it starts.
float draw_row_right(Controls& controls, const ControlsView& view, const TrackMenu& tracks,
                     const BarLayout& shown, const Pen& pen, ImVec2 at, float top, std::int64_t now_us,
                     std::vector<Input>& actions) {
  const float s = pen.scale;
  const float row = kBarRow * s;
  const float icon = kIcon * s;
  const float cy = at.y;
  float x = at.x;
  {
    // The corners spread on hover, like YouTube's, and close in on press.
    const ButtonMotion& m = round_button(controls, pen, "##fullscreen", {x, cy}, row, now_us);
    if (m.clicked) actions.emplace_back(ToggleFullscreen{});
    tooltip(view.fullscreen ? i18n::tr("Exit fullscreen (f, Esc)") : i18n::tr("Fullscreen (f)"));
    icon_fullscreen(pen, {x, cy}, icon, view.fullscreen, 1.8F * m.hover.value - 2.6F * m.press.value);
  }
  x -= row;
  gear_button(controls, pen, view.chain_note, {x, cy}, row, icon, now_us, actions);
  if (shown.audio && !tracks.audio.empty()) {
    x -= row;
    // The globe swells on hover like the other icons; it no longer turns (an animation without purpose).
    const ButtonMotion& m = round_button(controls, pen, "##audio", {x, cy}, row, now_us);
    if (m.clicked) ImGui::OpenPopup("##audio_menu");
    tooltip(i18n::tr("Audio track (a)"));
    icon_audio_track(pen, {x, cy}, icon * m.swell());
    track_popup("##audio_menu", i18n::tr("Audio"), tracks.audio, tracks.audio_selected, nullptr,
                x + row * 0.5F, top - 4.0F * s, s, actions, false);
  }
  if (shown.subtitles && !tracks.subtitles.empty()) {
    x -= row;
    const ButtonMotion& m = round_button(controls, pen, "##subtitles", {x, cy}, row, now_us);
    if (m.clicked) ImGui::OpenPopup("##subtitles_menu");
    tooltip(i18n::tr("Subtitles (j)"));
    // Without swelling: snapped to the pixel, this logo changes proportions at each intermediate zoom size
    // and jittered from one pixel to the other on hover. The hover disc is enough to signal it.
    icon_subtitles(pen, {x, cy}, icon, tracks.subtitle_selected.has_value());
    track_popup("##subtitles_menu", i18n::tr("Subtitles"), tracks.subtitles, tracks.subtitle_selected,
                i18n::tr("None"), x + row * 0.5F, top - 4.0F * s, s, actions, true);
  }
  return x - row * 0.5F;
}

// The row of buttons: play, volume, time on the left; settings and full screen on the right.
void draw_row(Controls& controls, const ControlsView& view, const UiLook& look, const Pen& pen, ImVec2 screen,
              std::int64_t now_us, std::vector<Input>& actions) {
  const float s = pen.scale;
  BarContent content{.episodes = static_cast<int>(!look.previous_episode.empty()) +
                                 static_cast<int>(!look.next_episode.empty()),
                     .chapters = !view.chapters.empty(),
                     .audio = !look.tracks.audio.empty(),
                     .subtitles = !look.tracks.subtitles.empty()};
  measure_clock(content, view, look.remaining_time, s);
  const BarLayout shown = bar_layout(screen.x / s, content);
  const float cy = screen.y - (kBarPad + kBarRow * 0.5F) * s;
  const float right =
      draw_row_right(controls, view, look.tracks, shown, pen, {screen.x - (kBarPad + kBarRow * 0.5F) * s, cy},
                     screen.y - controls_height(s), now_us, actions);
  draw_row_left(controls, view, look, shown, pen, cy, screen.x, right, now_us, actions);
}

}  // namespace

// --- Playback bar ---

float controls_height(float scale) {
  return (kBarPad + kBarRow + kBarZone + kPanelExtra) * scale;
}

float title_height(float scale) {
  return (kBarPad * 1.5F + kTitleSize) * scale;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
bool draw_controls(Controls& controls, const ControlsView& view, const UiLook& look, std::int64_t now_us,
                   std::vector<Input>& actions) {
  const ImGuiIO& io = ImGui::GetIO();
  const float width = io.DisplaySize.x;
  const float height = io.DisplaySize.y;
  const float s = look.scale;
  if (look.keep_visible) controls.set_held(true);  // visible from this round
  const float opacity = controls.opacity(now_us, view.paused);
  bool held = look.keep_visible;

  if (opacity > 0.0F) {
    const float pad = kBarPad * s;
    const float row = kBarRow * s;
    const float bar_zone = kBarZone * s;
    const float panel = controls_height(s);

    // Gradients under the bar and under the title: the text stays readable on a bright image.
    ImDrawList* back = ImGui::GetBackgroundDrawList();
    const float shade = panel * 2.0F;
    back->AddRectFilledMultiColor({0.0F, height - shade}, {width, height}, black(0.0F), black(0.0F),
                                  black(0.74F * opacity), black(0.74F * opacity));
    back->AddRectFilledMultiColor({0.0F, 0.0F}, {width, 96.0F * s}, black(0.55F * opacity),
                                  black(0.55F * opacity), black(0.0F), black(0.0F));
    draw_title(Pen{back, s, opacity}, look.title, width);

    ImGui::SetNextWindowPos({0.0F, height - panel});
    ImGui::SetNextWindowSize({width, panel});
    ImGui::PushStyleVar(ImGuiStyleVar_Alpha, opacity);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0F, 0.0F});
    constexpr ImGuiWindowFlags kPanel =
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav |
        ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoScrollWithMouse;
    ImGui::Begin("##controls", nullptr, kPanel);
    ImGui::PopStyleVar();  // margins: only the bar's window, not its menus
    const Pen pen{ImGui::GetWindowDrawList(), s, opacity};

    // Progress bar: thin, thicker on hover, time tooltip under the mouse.
    const float x0 = pad;
    const float x1 = width - pad;
    const float bar_y = height - pad - row - bar_zone * 0.5F;
    ImGui::SetCursorScreenPos({x0, bar_y - bar_zone * 0.5F});
    ImGui::InvisibleButton("##seek", {x1 - x0, bar_zone});
    const bool bar_hovered = ImGui::IsItemHovered();
    const bool bar_active = ImGui::IsItemActive();
    const double pointer = std::clamp(static_cast<double>((io.MousePos.x - x0) / (x1 - x0)), 0.0, 1.0);
    const bool seekable = view.duration_us > 0;
    if (seekable) {
      if (ImGui::IsItemActivated()) {
        controls.press(pointer);
      } else if (bar_active && drags(controls, view, s, now_us)) {
        if (auto seek = controls.drag_to(pointer, view.duration_us, now_us))
          actions.emplace_back(Command{*seek});
      }
      if (ImGui::IsItemDeactivated() && controls.dragging())
        actions.emplace_back(Command{controls.release(valid_pointer(pointer), view.duration_us)});
    }
    const double played = controls.drag_fraction().value_or(fraction_of(view.position_us, view.duration_us));
    const bool lit = (bar_hovered || bar_active) && seekable;
    // The bar thickens and its handle comes out of a dot, on a spring; it grows further while it is dragged.
    const ButtonMotion& seek_feel = controls.buttons().follow(
        ImGui::GetID("##seek"), lit, bar_active && seekable, false, io.DeltaTime, now_us);
    const float thick = (3.5F + 2.5F * std::max(seek_feel.hover.value, 0.0F)) * s;
    const float xp = x0 + static_cast<float>(played) * (x1 - x0);
    pen.list->AddRectFilled({x0, bar_y - thick * 0.5F}, {x1, bar_y + thick * 0.5F}, white(0.28F * opacity),
                            thick * 0.5F);
    if (lit) {
      const float xh = x0 + static_cast<float>(pointer) * (x1 - x0);
      if (xh > xp)
        pen.list->AddRectFilled({xp, bar_y - thick * 0.5F}, {xh, bar_y + thick * 0.5F}, white(0.3F * opacity),
                                thick * 0.5F);
    }
    pen.list->AddRectFilled({x0, bar_y - thick * 0.5F}, {std::max(xp, x0 + thick), bar_y + thick * 0.5F},
                            accent(opacity), thick * 0.5F);
    draw_chapter_marks(pen, view, {x0, x1}, bar_y, thick);
    if (const float knob = (7.5F * seek_feel.hover.value + 2.0F * seek_feel.press.value) * s; knob > 0.5F)
      pen.list->AddCircleFilled({xp, bar_y}, knob, accent(opacity));
    if (lit) {
      const double shown = controls.dragging() ? played : pointer;
      const std::int64_t shown_us = time_at(shown, view.duration_us);
      std::string text = format_clock(shown_us, view.duration_us);
      if (const auto chapter = chapter_at(view.chapters, shown_us);
          chapter && !view.chapters[*chapter].title.empty())
        text += " · " + view.chapters[*chapter].title;
      const float xs = x0 + static_cast<float>(shown) * (x1 - x0);
      bubble(pen, xs, bar_y - 12.0F * s, text, x0, x1);
      if (look.previews != nullptr)
        draw_preview(pen, *look.previews, shown_us, xs, bar_y - 12.0F * s, {x0, x1});
    }

    draw_row(controls, view, look, pen, {width, height}, now_us, actions);
    held = look.keep_visible || ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem) ||
           bar_active || controls.dragging() || ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId);
    const ImGuiWindow* bar_window = ImGui::GetCurrentWindow();
    ImGui::End();
    ImGui::PopStyleVar();
    // The bar rises a little when appearing, and comes down when fading out.
    transform_window(bar_window, {}, 1.0F, {0.0F, (1.0F - opacity) * 14.0F * s});
  }
  const Pills pills = draw_pills(controls, view, look, {width, height}, s, opacity, now_us, actions);
  held |= pills.hovered;
  controls.set_held(held);
  draw_toast(controls, width, height, opacity, s, now_us, view.toast_slot);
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
  const float panel = controls_height(s);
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
    ImGui::SetNextWindowBgAlpha(0.0F);
    constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                        ImGuiWindowFlags_NoSavedSettings |
                                        ImGuiWindowFlags_NoFocusOnAppearing;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0F, 0.0F});
    if (ImGui::Begin("##watch_now", nullptr, kFlags) && ImGui::Button(watch)) *view.watch_now = true;
    ImGui::End();
    ImGui::PopStyleVar();
  }
  // "Settings": change engine, model or resolution without waiting for the end.
  if (view.open_settings != nullptr) {
    ImGui::SetNextWindowPos({x1, pad}, ImGuiCond_Always, {1.0F, 0.0F});
    ImGui::SetNextWindowBgAlpha(0.0F);
    constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                        ImGuiWindowFlags_NoSavedSettings |
                                        ImGuiWindowFlags_NoFocusOnAppearing;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0F, 0.0F});
    if (ImGui::Begin("##settings_button", nullptr, kFlags) && ImGui::Button(settings))
      *view.open_settings = true;
    ImGui::End();
    ImGui::PopStyleVar();
  }
}

}  // namespace kirari::app::play
