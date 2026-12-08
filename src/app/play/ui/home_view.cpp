// L'image de l'écran d'accueil (home_view.h), placée à côté du menu des paramètres.
#include "app/play/ui/home_view.h"

#include <algorithm>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/hover_ink.h"
#include "app/play/ui/menu/panel_style.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

using panel::kWarn;
using panel::note;

namespace {

// Une ligne de « Reprendre » : le titre à gauche, le temps qui reste à droite, une fine barre de progression
// en bas ; le × à droite la retire de la liste.
void draw_recent_row(HomeView& view, std::size_t index, float scale) {
  const RecentRow& row = view.recent[index];
  ImGui::PushID(static_cast<int>(index));
  const ImGuiStyle& style = ImGui::GetStyle();
  const float cross = ImGui::GetFrameHeight();
  const float height = ImGui::GetFrameHeight() * 1.3F;
  const float width = ImGui::GetContentRegionAvail().x - cross - style.ItemSpacing.x;
  const ImVec2 at = ImGui::GetCursorScreenPos();
  if (ImGui::Selectable("##reprendre", false, ImGuiSelectableFlags_None, {width, height}))
    view.open_recent = index;
  if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
    ImGui::SetTooltip("%s", core::to_utf8(row.file).c_str());
  ImDrawList* draw = ImGui::GetWindowDrawList();
  const float text_y = at.y + ((height - ImGui::GetTextLineHeight()) * 0.5F) - (1.5F * scale);
  const float left_w = ImGui::CalcTextSize(row.remaining.c_str()).x;
  const float pad = style.FramePadding.x;
  const ImVec4 clip{at.x + pad, at.y, at.x + width - left_w - (2.0F * pad), at.y + height};
  draw->AddText(nullptr, 0.0F, {at.x + pad, text_y}, ImGui::GetColorU32(ImGuiCol_Text), row.title.c_str(),
                nullptr, 0.0F, &clip);
  draw->AddText({at.x + width - left_w - pad, text_y}, ImGui::GetColorU32(ImGuiCol_TextDisabled),
                row.remaining.c_str());
  if (row.progress >= 0.0F) {
    const float bar = std::max(2.0F * scale, 1.0F);
    const ImVec2 from{at.x + pad, at.y + height - bar - (2.0F * scale)};
    const float span = width - (2.0F * pad);
    draw->AddRectFilled(from, {from.x + span, from.y + bar}, ImGui::GetColorU32(ImGuiCol_FrameBg));
    draw->AddRectFilled(from, {from.x + (span * row.progress), from.y + bar},
                        ImGui::GetColorU32(theme::accent()));
  }
  ImGui::SameLine();
  ImGui::SetCursorPosY(ImGui::GetCursorPosY() + ((height - cross) * 0.5F));
  if (ImGui::Button("\u00d7", {cross, cross})) view.forget_recent = index;
  if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
    ImGui::SetTooltip("%s", i18n::tr("Remove from the list"));
  ImGui::PopID();
}

void draw_recent(HomeView& view, float scale) {
  if (view.recent.empty()) return;
  ImGui::Spacing();
  ImGui::Separator();
  ImGui::Spacing();
  ImGui::TextUnformatted(i18n::tr("Continue watching"));
  for (std::size_t i = 0; i < view.recent.size(); ++i) draw_recent_row(view, i, scale);
  ImGui::Spacing();
  // Effacer tout se confirme d'un second clic ; une ligne seule se retire sans confirmation.
  if (!view.confirm_forget_all) {
    if (ImGui::SmallButton(i18n::tr("Clear history"))) view.confirm_forget_all = true;
    return;
  }
  ImGui::PushStyleColor(ImGuiCol_Text, kWarn);
  if (ImGui::SmallButton(i18n::tr("Clear all positions?"))) {
    view.forget_all = true;
    view.confirm_forget_all = false;
  }
  ImGui::PopStyleColor();
  ImGui::SameLine();
  if (ImGui::SmallButton(i18n::tr("Keep"))) view.confirm_forget_all = false;
}

}  // namespace

void draw_home(HomeView& view, float scale, std::optional<PanelSpan> settings, ImTextureData* logo) {
  const ImGuiIO& io = ImGui::GetIO();
  const ImGuiStyle& style = ImGui::GetStyle();
  const float pad = 18.0F * scale;
  // La carte s'élargit un peu avec la fenêtre (jusqu'à 1,4 fois sa largeur de base au-delà de 1280 × 720, à
  // l'échelle de l'interface) ; son texte garde la taille de celui du menu des paramètres.
  const float grow = std::clamp(
      std::min(io.DisplaySize.x / (1280.0F * scale), io.DisplaySize.y / (720.0F * scale)), 1.0F, 1.4F);
  // À côté du menu des paramètres, dans la plus grande des deux places qu'il laisse ; trop étroit, on le
  // chevauche.
  float from = 0.0F;
  float room = io.DisplaySize.x;
  if (settings) {
    const float left = settings->left;
    const float right = io.DisplaySize.x - settings->right;
    const float best = std::max(left, right);
    if (best >= 420.0F * scale) {
      from = left >= right ? 0.0F : settings->right;
      room = best;
    }
  }
  const float width = std::max(std::min(560.0F * scale * grow, room - 2.0F * pad), 120.0F * scale);
  ImGui::SetNextWindowPos({from + room * 0.5F, io.DisplaySize.y * 0.5F}, ImGuiCond_Always, {0.5F, 0.5F});
  ImGui::SetNextWindowSize({width, 0.0F}, ImGuiCond_Always);  // hauteur : son contenu
  constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                      ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing;
  if (ImGui::Begin("##accueil", nullptr, kFlags)) {
    // Le logo à gauche du titre, de la hauteur de deux lignes de titre.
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
    // Le bouton principal garde son accent au survol, plus clair : le survol commun, sombre, éteignait son
    // texte foncé.
    ImGui::PushStyleColor(ImGuiCol_Button, theme::accent());
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                          inked(theme::mix(theme::accent(), ImVec4(1, 1, 1, 1), 0.25F)));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, theme::accent_active());
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{0.05F, 0.07F, 0.12F, 1.0F});
    if (ImGui::Button(i18n::tr("Open a video"), {-1.0F, tall})) view.open_file = true;
    ImGui::PopStyleColor(4);
    ImGui::EndDisabled();
    note(view.dialog_open ? i18n::tr("Pick the video in the open window.")
                          : i18n::tr("or drop a file on this window."));
    if (!view.problem.empty()) {
      ImGui::Spacing();
      ImGui::PushStyleColor(ImGuiCol_Text, kWarn);
      panel::wrapped(view.problem.c_str());
      ImGui::PopStyleColor();
    }
    draw_recent(view, scale);
    ImGui::Spacing();
    if (!settings && ImGui::Button(i18n::tr("Settings (p)"))) view.show_settings = true;
    if (!settings) ImGui::SameLine();
    note(i18n::tr("q: quit"));
  }
  ImGui::End();
}

}  // namespace kirari::app::play
