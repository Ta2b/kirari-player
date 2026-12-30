// The menus of the playback bar (track_menu.h).
#include "app/play/ui/overlay/track_menu.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/session/tracks.h"
#include "app/play/ui/menu/panel_style.h"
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
  ImGui::SetNextWindowSizeConstraints({narrowest, 0.0F}, {width, tallest});
}

namespace {

// The lines of a design system's menu are taller than ImGui's, which touch.
void push_line_gap() {
  const ImVec2 gap = ImGui::GetStyle().ItemSpacing;
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,
                      theme::current() == UiTheme::Classic ? gap : ImVec2(gap.x, gap.y * 1.5F));
}

// How far the texts stand from the menu's edge: the accent bar of the current line stands before its text.
// A tick has its own column.
float text_inset() {
  if (theme::look().menu_check) return 26.0F * theme::unit();
  return theme::current() == UiTheme::Classic ? 0.0F : 8.0F * theme::unit();
}

void heading(const char* text) {
  ImGui::SetCursorPosX(ImGui::GetCursorPosX() + text_inset());
  ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().text_secondary);
  ImGui::TextUnformatted(text);
  ImGui::PopStyleColor();
  ImGui::Separator();
}

// A line of a menu. Its text comes from the file: "##" in a Selectable would hide the rest of it. It is
// therefore drawn apart, without interpretation. aside: in grey at the right edge.
bool line(const std::string& text, bool chosen, const std::string& aside = {}) {
  const float width = ImGui::GetContentRegionAvail().x;
  const bool tick = theme::look().menu_check;
  const bool pressed = panel::option("##line", chosen && !tick);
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
  list->AddText({left + inset, y}, ImGui::GetColorU32(ink), text.data(), text.data() + text.size());
  if (!aside.empty())
    list->AddText({left + width - inset - ImGui::CalcTextSize(aside.c_str()).x, y},
                  ImGui::GetColorU32(hovered ? ink : c.text_secondary), aside.c_str());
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

}  // namespace

void audio_menu(Overlay& o, float right, float bottom) {
  const TrackMenu& tracks = o.look.tracks;
  if (!ImGui::IsPopupOpen(kAudioMenu)) return;
  place_menu(o, widest_of(tracks.audio), right, bottom, 1.0F);
  if (!ImGui::BeginPopup(kAudioMenu)) return;
  push_line_gap();
  heading(i18n::tr("Audio"));
  track_lines(tracks.audio, tracks.audio_selected,
              [&](int track) { o.actions.emplace_back(SelectAudio{.track = track}); });
  ImGui::PopStyleVar();
  ImGui::EndPopup();
}

void subtitle_menu(Overlay& o, float right, float bottom) {
  const TrackMenu& tracks = o.look.tracks;
  if (!ImGui::IsPopupOpen(kSubtitleMenu)) return;
  place_menu(o, widest_of(tracks.subtitles), right, bottom, 1.0F);
  if (!ImGui::BeginPopup(kSubtitleMenu)) return;
  push_line_gap();
  heading(i18n::tr("Subtitles"));
  ImGui::PushID("none");
  if (line(i18n::tr("None"), !tracks.subtitle_selected)) o.actions.emplace_back(SelectSubtitles{});
  ImGui::PopID();
  track_lines(tracks.subtitles, tracks.subtitle_selected,
              [&](int track) { o.actions.emplace_back(SelectSubtitles{.track = track}); });
  // The style, the size and the position: looked for here first, where the track is chosen.
  ImGui::Separator();
  ImGui::PushID("settings");
  if (line(i18n::tr("Subtitle settings…"), false))
    o.actions.emplace_back(ToggleSettings{.at = SettingsSpot::Subtitles});
  ImGui::PopID();
  ImGui::PopStyleVar();
  ImGui::EndPopup();
}

void chapter_menu(Overlay& o, float left, float bottom) {
  if (!ImGui::IsPopupOpen(kChapterMenu)) return;
  const auto current = chapter_at(o.view.chapters, o.view.chapter_us());
  float widest = 0.0F;
  for (const ChapterMark& chapter : o.view.chapters)
    widest = std::max(widest, ImGui::CalcTextSize((chapter.title + "    00:00:00").c_str()).x);
  place_menu(o, widest + text_inset() + o.px(16.0F), left, bottom, 0.0F);
  if (!ImGui::BeginPopup(kChapterMenu)) return;
  push_line_gap();
  heading(i18n::tr("Chapters"));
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
