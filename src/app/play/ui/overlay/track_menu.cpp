// The menus of the playback bar (track_menu.h).
#include "app/play/ui/overlay/track_menu.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/session/subtitle_link.h"
#include "app/play/session/tracks.h"
#include "app/play/ui/ellipsis.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/motion.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/theme_icons.h"

namespace kirari::app::play::overlay {

void place_menu(const Overlay& o, float widest_label, float x, float edge, float corner) {
  const ImGuiStyle& style = ImGui::GetStyle();
  const float margin = o.px(8.0F);
  const float widest = std::min(o.px(720.0F), o.screen.x - 2.0F * margin);
  const float narrowest = std::min(o.px(260.0F), widest);
  const float width =
      std::clamp(widest_label + 2.0F * style.WindowPadding.x + style.ScrollbarSize, narrowest, widest);
  const bool below = edge < o.screen.y * 0.25F;
  const float tallest =
      std::clamp((below ? o.screen.y - edge : edge) - margin, ImGui::GetFrameHeight(), o.px(560.0F));
  x = corner > 0.0F ? std::max(x, margin + width) : std::min(x, o.screen.x - margin - width);
  ImGui::SetNextWindowPos({x, edge}, ImGuiCond_Always, {corner, below ? 0.0F : 1.0F});
  // Its lines are drawn over items without a text: nothing in the menu asks for this width by itself.
  ImGui::SetNextWindowSizeConstraints({width, 0.0F}, {width, tallest});
}

namespace {

constexpr float kLinkWidth = 460.0F;  // an address read whole, or nearly; in points

// The lines of a design system's menu are taller than ImGui's, which touch, unless the window is low.
void push_line_gap(const Overlay& o) {
  const ImVec2 gap = ImGui::GetStyle().ItemSpacing;
  ImGui::PushStyleVar(
      ImGuiStyleVar_ItemSpacing,
      theme::current() == UiTheme::Classic || o.screen.y < o.px(420.0F) ? gap : ImVec2(gap.x, gap.y * 1.5F));
}

// How far the texts stand from the menu's edge: the accent bar of the current line stands before its text.
// A tick has its own column.
float text_inset() {
  if (theme::look().menu_check) return 26.0F * theme::unit();
  return theme::current() == UiTheme::Classic ? 0.0F : 8.0F * theme::unit();
}

// inset: that of the texts under it.
void heading(const char* text, float inset) {
  ImGui::SetCursorPosX(ImGui::GetCursorPosX() + inset);
  ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().text_secondary);
  ImGui::TextUnformatted(text);
  ImGui::PopStyleColor();
  ImGui::Separator();
}

// A line of a menu. Its text comes from the file: "##" in a Selectable would hide the rest of it. It is
// therefore drawn apart, without interpretation. aside: in grey at the right edge.
bool line(const std::string& text, bool chosen, const std::string& aside = {},
          ImGuiSelectableFlags flags = 0) {
  const float width = ImGui::GetContentRegionAvail().x;
  const bool tick = theme::look().menu_check;
  const bool pressed = panel::option("##line", chosen && !tick, flags);
  if (chosen && ImGui::IsWindowAppearing()) ImGui::SetScrollHereY();
  const theme::Palette& c = theme::colors();
  const bool hovered = ImGui::IsItemHovered();
  const bool dark_ink = hovered && (!chosen || tick || c.chosen_hover.w * c.chosen_hover.x > 0.99F);
  const ImVec4 ink = dark_ink ? c.on_item_hover : chosen && !tick ? c.on_chosen : c.text;
  const float y = (ImGui::GetItemRectMin().y + ImGui::GetItemRectMax().y - ImGui::GetFontSize()) * 0.5F;
  const float inset = text_inset();
  const float left = ImGui::GetItemRectMin().x + ImGui::GetStyle().ItemSpacing.x * 0.5F;
  ImDrawList* list = ImGui::GetWindowDrawList();
  if (tick && chosen)
    draw_icon(list, Icon::Check,
              {left + inset * 0.5F - 2.0F * theme::unit(), y + ImGui::GetFontSize() * 0.5F},
              16.0F * theme::unit(), ImGui::GetColorU32(ink));
  const float after = aside.empty() ? 0.0F : ImGui::CalcTextSize(aside.c_str()).x + inset;
  const std::string shown = ellipsize(text, width - inset - after - ImGui::GetStyle().ItemSpacing.x);
  list->AddText({left + inset, y}, ImGui::GetColorU32(ink), shown.data(), shown.data() + shown.size());
  if (!aside.empty())
    list->AddText({left + width - after, y}, ImGui::GetColorU32(hovered ? ink : c.text_secondary),
                  aside.c_str());
  return pressed;
}

float widest_of(const std::vector<TrackEntry>& entries) {
  float widest = 0.0F;
  for (const TrackEntry& entry : entries)
    widest =
        std::max(widest, ImGui::CalcTextSize(entry.label.data(), entry.label.data() + entry.label.size()).x);
  return widest + text_inset() + 16.0F * theme::unit();
}

void track_lines(const std::vector<TrackEntry>& entries, std::optional<int> selected,
                 const std::function<void(int)>& choose) {
  for (const TrackEntry& entry : entries) {
    ImGui::PushID(entry.index);
    if (line(entry.label, selected == entry.index)) choose(entry.index);
    ImGui::PopID();
  }
}

// The address of a subtitle file, pasted here: the clipboard's when it holds one.
void open_link_field(SubtitleLinkField& field) {
  field = {.open = true, .focus = true};
  note_motion();
  const char* copied = ImGui::GetClipboardText();
  const auto url = copied != nullptr ? subtitle_link(copied) : std::nullopt;
  if (url && url->size() < field.text.size()) std::ranges::copy(*url, field.text.begin());
}

void link_field(Overlay& o) {
  SubtitleLinkField& field = o.controls.subtitle_link();
  heading(i18n::tr("Address of the subtitle file"), 0.0F);
  if (std::exchange(field.focus, false)) {
    ImGui::SetKeyboardFocusHere();
    field.waiting = true;
  }
  if (ImGui::GetIO().WantTextInput) field.waiting = false;
  if (field.waiting) note_motion();
  const char* add = i18n::tr("Add");
  const float room = ImGui::GetContentRegionAvail().x;
  ImGui::SetNextItemWidth(room - panel::button_width(add) - ImGui::GetStyle().ItemSpacing.x);
  const bool entered =
      ImGui::InputTextWithHint("##link", "https://…", field.text.data(), field.text.size(),
                               ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);
  ImGui::SameLine();
  const bool empty = field.text.front() == '\0';
  ImGui::BeginDisabled(empty);
  // ImGui's own: broken on several lines in the width of the list before it, panel::button would keep that
  // width.
  const bool clicked = ImGui::Button(add);
  ImGui::EndDisabled();
  if (entered || clicked) {
    if (auto url = subtitle_link(field.text.data())) {
      o.actions.emplace_back(AddSubtitles{.link = std::move(*url)});
      ImGui::CloseCurrentPopup();
    } else {  // to be corrected, and Enter took the keyboard away from the field
      field.refused = field.focus = true;
      note_motion();
    }
  }
  // Here, not in the bar's message, which would stand over the field.
  if (!field.refused) return;
  ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().warn);
  ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + room);
  ImGui::TextUnformatted(i18n::tr("The link must start with https://"));
  ImGui::PopTextWrapPos();
  ImGui::PopStyleColor();
}

// The lines under the tracks: what adds one, then the page of the settings.
struct SubtitleLines {
  const char* file = i18n::tr("Add a file…");
  const char* link = i18n::tr("Add from a link…");
  const char* settings = i18n::tr("Subtitle settings…");
};

float widest_subtitle_line() {
  const SubtitleLines lines;
  float widest = 0.0F;
  for (const char* text : {lines.file, lines.link, lines.settings})
    widest = std::max(widest, ImGui::CalcTextSize(text).x);
  return widest + text_inset() + 16.0F * theme::unit();
}

void subtitle_lines(Overlay& o) {
  const SubtitleLines lines;
  ImGui::PushID("file");
  if (line(lines.file, false)) o.actions.emplace_back(AddSubtitles{});
  ImGui::PopID();
  ImGui::PushID("link");
  if (line(lines.link, false, {}, ImGuiSelectableFlags_NoAutoClosePopups))
    open_link_field(o.controls.subtitle_link());
  ImGui::PopID();
  // The style, the size and the position: looked for here first, where the track is chosen.
  ImGui::PushID("settings");
  if (line(lines.settings, false)) o.actions.emplace_back(ToggleSettings{.at = SettingsSpot::Subtitles});
  ImGui::PopID();
}

}  // namespace

void audio_menu(Overlay& o, float right, float bottom) {
  const TrackMenu& tracks = o.look.tracks;
  if (!ImGui::IsPopupOpen(kAudioMenu)) return;
  place_menu(o, widest_of(tracks.audio), right, bottom, 1.0F);
  if (!ImGui::BeginPopup(kAudioMenu)) return;
  push_line_gap(o);
  heading(i18n::tr("Audio"), text_inset());
  track_lines(tracks.audio, tracks.audio_selected,
              [&](int track) { o.actions.emplace_back(SelectAudio{.track = track}); });
  ImGui::PopStyleVar();
  ImGui::EndPopup();
}

void subtitle_menu(Overlay& o, float right, float bottom) {
  const TrackMenu& tracks = o.look.tracks;
  SubtitleLinkField& link = o.controls.subtitle_link();
  if (!ImGui::IsPopupOpen(kSubtitleMenu)) {
    link.open = false;
    return;
  }
  place_menu(o, link.open ? o.px(kLinkWidth) : std::max(widest_of(tracks.subtitles), widest_subtitle_line()),
             right, bottom, 1.0F);
  if (!ImGui::BeginPopup(kSubtitleMenu)) return;
  if (ImGui::IsWindowAppearing()) link.open = false;
  push_line_gap(o);
  if (link.open) {
    link_field(o);
    ImGui::PopStyleVar();
    ImGui::EndPopup();
    return;
  }
  heading(i18n::tr("Subtitles"), text_inset());
  ImGui::PushID("none");
  if (line(i18n::tr("None"), !tracks.subtitle_selected)) o.actions.emplace_back(SelectSubtitles{});
  ImGui::PopID();
  track_lines(tracks.subtitles, tracks.subtitle_selected,
              [&](int track) { o.actions.emplace_back(SelectSubtitles{.track = track}); });
  ImGui::Separator();
  subtitle_lines(o);
  ImGui::PopStyleVar();
  ImGui::EndPopup();
}

void chapter_menu(Overlay& o, float left, float bottom) {
  if (!ImGui::IsPopupOpen(kChapterMenu)) return;
  const auto current = chapter_at(o.view.chapters, o.view.chapter_us());
  float widest = 0.0F;
  for (const ChapterMark& chapter : o.view.chapters)
    widest = std::max(widest, ImGui::CalcTextSize((chapter.title + "    00:00:00").c_str()).x);
  place_menu(o, widest + 2.0F * text_inset() + o.px(16.0F), left, bottom, 0.0F);
  if (!ImGui::BeginPopup(kChapterMenu)) return;
  push_line_gap(o);
  heading(i18n::tr("Chapters"), text_inset());
  for (std::size_t k = 0; k < o.view.chapters.size(); ++k) {
    const ChapterMark& chapter = o.view.chapters[k];
    ImGui::PushID(static_cast<int>(k));
    const std::string name =
        chapter.title.empty() ? i18n::tr_format("Chapter {}", static_cast<int>(k) + 1) : chapter.title;
    if (line(name, current == k, format_clock(chapter.start_us, o.view.duration_us)))
      o.actions.emplace_back(Command{cmd::Seek{.target_us = chapter.start_us, .exact = true}});
    ImGui::PopID();
  }
  ImGui::PopStyleVar();
  ImGui::EndPopup();
}

}  // namespace kirari::app::play::overlay
