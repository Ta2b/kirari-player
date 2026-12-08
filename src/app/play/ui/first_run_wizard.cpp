// L'assistant du premier lancement à l'écran : un écran par étape (wizard.h, wizard_screens.cpp), la barre de
// progression et les boutons Retour, Passer, Suivant ; le résultat finit par « Appliquer et commencer ».
#include <algorithm>
#include <string>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/first_run_draw.h"
#include "app/play/ui/hover_ink.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/wizard.h"
#include "app/play/ui/wizard_screens.h"

namespace kirari::app::play {
namespace {

// Le contenu d'un écran de l'assistant.
void draw_wizard_step(FirstRunView& view, Wizard& wizard) {
  switch (current(wizard)) {
    case WizardStep::Welcome:
      draw_welcome(view, wizard);
      break;
    case WizardStep::Watching:
      draw_watching(wizard);
      break;
    case WizardStep::Picture:
      draw_picture(wizard);
      break;
    case WizardStep::Comfort:
      draw_comfort(view, wizard);
      break;
    case WizardStep::Bench:
      draw_bench(view, wizard);
      break;
    case WizardStep::Result:
      draw_result(view, wizard);
      break;
  }
}

// Entrée sans rien de choisi au clavier vaut « Suivant » (A25-14) ; un choix en surbrillance ou une liste
// ouverte la gardent pour eux. Pas sur le résultat : la fin ne part pas d'une touche tapée trop vite.
bool enter_goes_next() {
  const ImGuiIO& io = ImGui::GetIO();
  return (io.ConfigFlags & ImGuiConfigFlags_NavEnableKeyboard) != 0 && !io.NavVisible &&
         !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId) &&
         (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false));
}

}  // namespace

void draw_wizard(FirstRunView& view, float scale) {
  const ImGuiIO& io = ImGui::GetIO();
  const float pad = 24.0F * scale;
  const ImVec2 size{std::min(860.0F * scale, io.DisplaySize.x - 2.0F * pad),
                    std::min(640.0F * scale, io.DisplaySize.y - 2.0F * pad)};
  ImGui::SetNextWindowPos({io.DisplaySize.x * 0.5F, io.DisplaySize.y * 0.5F}, ImGuiCond_Always, {0.5F, 0.5F});
  ImGui::SetNextWindowSize(size, ImGuiCond_Always);
  constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoMove |
                                      ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings;
  Wizard& wizard = view.wizard;
  if (ImGui::Begin(i18n::tr("Welcome"), nullptr, kFlags)) {
    // Au clavier, un nouvel écran remet le focus sur son bouton principal : le bouton choisi à l'écran
    // d'avant (« Garder les réglages recommandés ») a disparu avec lui, et Tab ne mènerait plus nulle part.
    ImGuiStorage* storage = ImGui::GetStateStorage();
    const ImGuiID shown_step = ImGui::GetID("##ecran-vu");
    const bool focus_primary =
        storage->GetInt(shown_step, -1) != static_cast<int>(wizard.at) && io.NavVisible;
    storage->SetInt(shown_step, static_cast<int>(wizard.at));
    note(progress_text(wizard));
    ImGui::PushStyleColor(ImGuiCol_PlotHistogram,
                          theme::accent());  // la couleur d'accent, pas le jaune par défaut
    ImGui::ProgressBar(static_cast<float>(wizard.at + 1) / static_cast<float>(wizard.steps.size()),
                       {-1.0F, 6.0F * scale}, "");
    ImGui::PopStyleColor();
    const float footer = ImGui::GetFrameHeight() * 1.6F + ImGui::GetStyle().ItemSpacing.y * 3.0F;
    // NavFlattened : au clavier, Tab passe des choix de l'écran aux boutons sans s'arrêter sur le cadre.
    ImGui::BeginChild("##ecran", {0.0F, -footer}, ImGuiChildFlags_NavFlattened);
    draw_wizard_step(view, wizard);
    ImGui::EndChild();
    ImGui::Separator();
    const float tall = ImGui::GetFrameHeight() * 1.4F;
    ImGui::BeginDisabled(is_first(wizard));
    if (ImGui::Button(i18n::tr("Back"), {0.0F, tall})) previous(wizard);
    ImGui::EndDisabled();
    ImGui::SameLine();
    // Bienvenue a ses deux choix ; le banc se passe par « Annuler et garder l'estimation ».
    if (!is_last(wizard) && !is_first(wizard) && current(wizard) != WizardStep::Bench) {
      if (ImGui::Button(i18n::tr("Skip"), {0.0F, tall})) skip(wizard);
      ImGui::SameLine();
    }
    // Le bouton principal garde son accent au survol, plus clair : le survol commun, sombre, éteignait son
    // texte foncé.
    ImGui::PushStyleColor(ImGuiCol_Button, theme::accent());
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                          inked(theme::mix(theme::accent(), ImVec4(1, 1, 1, 1), 0.25F)));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, theme::accent_active());
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{0.05F, 0.07F, 0.12F, 1.0F});
    if (focus_primary) ImGui::SetKeyboardFocusHere();
    if (is_last(wizard)) {
      if (ImGui::Button(i18n::tr("Apply and start"), {0.0F, tall})) view.done = true;
    } else {
      const bool waiting = bench_running(view);
      ImGui::BeginDisabled(waiting);
      if ((ImGui::Button(i18n::tr("Next"), {0.0F, tall}) || enter_goes_next()) && !waiting) next(wizard);
      ImGui::EndDisabled();
    }
    ImGui::SetItemDefaultFocus();  // au clavier, Entrée part du bouton principal
    ImGui::PopStyleColor(4);
    if (view.during_playback) {
      ImGui::SameLine();
      if (ImGui::Button(i18n::tr("Cancel"), {0.0F, tall})) view.cancelled = true;
    }
  }
  ImGui::End();
}

}  // namespace kirari::app::play
