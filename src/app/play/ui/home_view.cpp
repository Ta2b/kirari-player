// The home screen's frame (home_view.h), placed next to the settings menu.
#include "app/play/ui/home_view.h"

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/ellipsis.h"
#include "app/play/ui/home/home_page.h"
#include "app/play/ui/hover_ink.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/window_tip.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

using panel::note;

namespace {

// The mouse on a line or on its ×: moved, it takes the choice back from the arrows. At rest there while they
// choose, its tip would hide the lines around.
void follow_pointer(HomeView& view, std::string_view tip) {
  if (!ImGui::IsItemHovered()) return;
  const ImVec2 moved = ImGui::GetIO().MouseDelta;
  if (moved.x != 0.0F || moved.y != 0.0F) view.chosen_recent.reset();
  if (!view.chosen_recent && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) draw_tip(tip);
}

// The image of a video at the head of its line, or a plain ground until it is read.
void draw_recent_image(HomeStills& stills, const RecentRow& row, ImVec2 min, ImVec2 max, float round) {
  ImDrawList* draw = ImGui::GetWindowDrawList();
  const HomeStills::Still still = stills.of(row.file);
  if (still.image == nullptr) {
    draw->AddRectFilled(min, max, ImGui::GetColorU32(ImGuiCol_FrameBg), round);
    return;
  }
  // The place is 16:9: what an image of another shape has more of is cut.
  const float share = std::min(still.aspect * 9.0F / 16.0F, 1.0F / (still.aspect * 9.0F / 16.0F));
  const float cut = (1.0F - share) * 0.5F;
  const bool wide = still.aspect > 16.0F / 9.0F;
  draw->AddImageRounded(still.image->GetTexRef(), min, max, {wide ? cut : 0.0F, wide ? 0.0F : cut},
                        {wide ? 1.0F - cut : 1.0F, wide ? 1.0F : 1.0F - cut},
                        ImGui::GetColorU32(ImVec4(1, 1, 1, 1)), round);
}

// A "Resume" line: the image of the video and its title on the left, the remaining time on the right, a thin
// progress bar at the bottom; the × on the right removes it from the list.
void draw_recent_row(HomeView& view, HomeStills& stills, std::size_t index, float scale) {
  const RecentRow& row = view.recent[index];
  ImGui::PushID(static_cast<int>(index));
  const ImGuiStyle& style = ImGui::GetStyle();
  const float cross = ImGui::GetFrameHeight();
  const float height = ImGui::GetFrameHeight() * 1.45F;
  const float width = ImGui::GetContentRegionAvail().x - cross - style.ItemSpacing.x;
  const ImVec2 at = ImGui::GetCursorScreenPos();
  const bool chosen = view.chosen_recent == index;
  // A single line lit: the pointer left on another one does not light it while the arrows choose.
  const bool dark = view.chosen_recent && !chosen;
  if (dark) ImGui::PushStyleColor(ImGuiCol_HeaderHovered, ImVec4{});
  if (ImGui::Selectable("##resume", chosen, ImGuiSelectableFlags_None, {width, height}))
    view.open_recent = index;
  if (dark) ImGui::PopStyleColor();
  if (chosen && std::exchange(view.reveal_chosen, false)) ImGui::ScrollToItem();
  follow_pointer(view, core::to_utf8(row.file));
  ImDrawList* draw = ImGui::GetWindowDrawList();
  const float text_y = at.y + ((height - ImGui::GetTextLineHeight()) * 0.5F) - (1.5F * scale);
  const float left_w = ImGui::CalcTextSize(row.remaining.c_str()).x;
  const float edge = 3.0F * scale;
  const float image = (height - 2.0F * edge) * 16.0F / 9.0F;
  draw_recent_image(stills, row, {at.x + edge, at.y + edge}, {at.x + edge + image, at.y + height - edge},
                    4.0F * scale);
  const float pad = style.FramePadding.x;
  const float text_x = at.x + edge + image + 1.5F * pad;
  const std::string title = ellipsize_title(row.title, at.x + width - text_x - left_w - (2.0F * pad));
  draw->AddText({text_x, text_y}, ImGui::GetColorU32(ImGuiCol_Text), title.c_str());
  draw->AddText({at.x + width - left_w - pad, text_y},
                ImGui::GetColorU32(chosen ? ImGuiCol_Text : ImGuiCol_TextDisabled), row.remaining.c_str());
  if (row.progress >= 0.0F) {
    const float bar = std::max(2.0F * scale, 1.0F);
    const ImVec2 from{text_x, at.y + height - bar - edge};
    const float span = at.x + width - pad - text_x;
    draw->AddRectFilled(from, {from.x + span, from.y + bar}, ImGui::GetColorU32(ImGuiCol_FrameBg));
    draw->AddRectFilled(from, {from.x + (span * row.progress), from.y + bar},
                        ImGui::GetColorU32(theme::accent()));
  }
  ImGui::SameLine();
  ImGui::SetCursorPosY(ImGui::GetCursorPosY() + ((height - cross) * 0.5F));
  if (ImGui::Button("\u00d7", {cross, cross})) view.forget_recent = index;
  follow_pointer(view, i18n::tr("Remove from the list"));
  ImGui::PopID();
}

void draw_recent(HomeView& view, HomeStills& stills, float scale) {
  if (view.recent.empty()) return;
  ImGui::Spacing();
  ImGui::Separator();
  ImGui::Spacing();
  ImGui::TextUnformatted(i18n::tr("Continue watching"));
  for (std::size_t i = 0; i < view.recent.size(); ++i) draw_recent_row(view, stills, i, scale);
  ImGui::Spacing();
  // Clearing everything is confirmed with a second click; a single line is removed without confirmation.
  if (!view.confirm_forget_all) {
    if (ImGui::SmallButton(i18n::tr("Clear history"))) view.confirm_forget_all = true;
    return;
  }
  ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().warn);
  if (ImGui::SmallButton(i18n::tr("Clear all positions?"))) {
    view.forget_all = true;
    view.confirm_forget_all = false;
  }
  ImGui::PopStyleColor();
  ImGui::SameLine();
  if (ImGui::SmallButton(i18n::tr("Keep"))) view.confirm_forget_all = false;
}

}  // namespace

void draw_home(HomeView& view, HomeStills& stills, float scale, std::optional<PanelSpan> settings,
               ImTextureData* logo) {
  if (theme::current() != UiTheme::Classic)
    return home::draw_home_page(view, stills, scale, settings.has_value(), logo);
  stills.follow(view.recent);
  const ImGuiIO& io = ImGui::GetIO();
  const ImGuiStyle& style = ImGui::GetStyle();
  const float pad = 18.0F * scale;
  // The card widens a little with the window (up to 1.4 times its base width beyond 1280 × 720, at the
  // interface scale); its text keeps the size of the settings menu's.
  const float grow = std::clamp(
      std::min(io.DisplaySize.x / (1280.0F * scale), io.DisplaySize.y / (720.0F * scale)), 1.0F, 1.4F);
  // Next to the settings menu, in the larger of the two places it leaves; too narrow, it overlaps it.
  float from = 0.0F;
  float room = io.DisplaySize.x;
  view.behind = false;
  if (settings) {
    const float left = settings->left;
    const float right = io.DisplaySize.x - settings->right;
    const float best = std::max(left, right);
    if (best >= kHomeCardRoom * scale) {
      from = left >= right ? 0.0F : settings->right;
      room = best;
    } else {
      view.behind = true;
    }
  }
  const float width = std::max(std::min(560.0F * scale * grow, room - 2.0F * pad), 120.0F * scale);
  ImGui::SetNextWindowPos({from + room * 0.5F, io.DisplaySize.y * 0.5F}, ImGuiCond_Always, {0.5F, 0.5F});
  ImGui::SetNextWindowSize({width, 0.0F}, ImGuiCond_Always);  // height: its content
  ImGui::SetNextWindowSizeConstraints({width, 0.0F}, {width, std::max(io.DisplaySize.y - 2.0F * pad, pad)});
  constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                      ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoMove |
                                      ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing;
  if (ImGui::Begin("##home", nullptr, kFlags)) {
    // The logo to the left of the title, the height of two title lines.
    ImGui::PushFont(nullptr, style.FontSizeBase * 2.2F);
    if (logo != nullptr) {
      const float side = ImGui::GetTextLineHeight() * 2.0F;
      ImGui::Image(logo->GetTexRef(), {side, side});
      ImGui::SameLine();
      ImGui::SetCursorPosY(ImGui::GetCursorPosY() + ((side - ImGui::GetTextLineHeight()) * 0.5F));
    }
    ImGui::TextUnformatted("Kirari Player");
    ImGui::PopFont();
    note(
        i18n::tr("Upscaling, interpolation and HDR for anime: adjust the settings here before "
                 "playback."));
    ImGui::Spacing();
    const float tall = ImGui::GetFrameHeight() * 1.6F;
    ImGui::BeginDisabled(view.dialog_open);
    // The main button keeps its accent on hover, lighter: the common hover, dark, dimmed its dark text.
    ImGui::PushStyleColor(ImGuiCol_Button, theme::accent());
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                          inked(theme::mix(theme::accent(), ImVec4(1, 1, 1, 1), 0.25F)));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, theme::accent_active());
    ImGui::PushStyleColor(ImGuiCol_Text, theme::on_accent());
    if (ImGui::Button(i18n::tr("Open a video"), {-1.0F, tall})) view.open_file = true;
    ImGui::PopStyleColor(4);
    ImGui::EndDisabled();
    note(view.dialog_open ? i18n::tr("Pick the video in the open window.")
                          : i18n::tr("or drop a file on this window."));
    if (!view.problem.empty()) {
      ImGui::Spacing();
      ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().warn);
      panel::wrapped(view.problem.c_str());
      ImGui::PopStyleColor();
    }
    draw_recent(view, stills, scale);
    ImGui::Spacing();
    if (!settings && ImGui::Button(i18n::tr("Settings (p)"))) view.show_settings = true;
    if (!settings) ImGui::SameLine();
    note(view.recent.empty() || view.behind ? i18n::tr("q: quit")
                                            : i18n::tr("↑ ↓ then Enter: resume, q: quit"));
  }
  ImGui::End();
}

}  // namespace kirari::app::play
