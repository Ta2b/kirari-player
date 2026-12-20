// The first-launch assistant on screen: one screen per step (wizard.h, wizard_screens.cpp), the progress bar
// and the Back, Skip, Next buttons; the result ends with "Apply and start".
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

// The content of an assistant screen.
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

// Enter with nothing selected on the keyboard means "Next"; a highlighted choice or an open list keeps it for
// themselves. Not on the result: the end does not go off from a key typed too fast.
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
    // On the keyboard, a new screen puts the focus back on its main button: the button chosen on the previous
    // screen ("Keep the recommended settings") disappeared with it, and Tab would lead nowhere.
    ImGuiStorage* storage = ImGui::GetStateStorage();
    const ImGuiID shown_step = ImGui::GetID("##ecran-vu");
    const bool focus_primary =
        storage->GetInt(shown_step, -1) != static_cast<int>(wizard.at) && io.NavVisible;
    storage->SetInt(shown_step, static_cast<int>(wizard.at));
    view.focus_way =
        focus_primary && current(wizard) == WizardStep::Bench && !view.bench && bench_wanted(wizard);
    note(progress_text(wizard));
    ImGui::PushStyleColor(ImGuiCol_PlotHistogram,
                          theme::accent());  // the accent colour, not the default yellow
    ImGui::ProgressBar(static_cast<float>(wizard.at + 1) / static_cast<float>(wizard.steps.size()),
                       {-1.0F, 6.0F * scale}, "");
    ImGui::PopStyleColor();
    const float footer = ImGui::GetFrameHeight() * 1.6F + ImGui::GetStyle().ItemSpacing.y * 3.0F;
    // NavFlattened: on the keyboard, Tab goes from the screen's choices to the buttons without stopping on
    // the frame.
    ImGui::BeginChild("##ecran", {0.0F, -footer}, ImGuiChildFlags_NavFlattened);
    draw_wizard_step(view, wizard);
    ImGui::EndChild();
    ImGui::Separator();
    const float tall = ImGui::GetFrameHeight() * 1.4F;
    ImGui::BeginDisabled(is_first(wizard));
    if (ImGui::Button(i18n::tr("Back"), {0.0F, tall})) previous(wizard);
    ImGui::EndDisabled();
    ImGui::SameLine();
    // Welcome has its two choices, the fitting screen its three ways.
    if (!is_last(wizard) && !is_first(wizard) && current(wizard) != WizardStep::Bench) {
      if (ImGui::Button(i18n::tr("Skip"), {0.0F, tall})) skip(wizard);
      ImGui::SameLine();
    }
    // The main button keeps its accent on hover, lighter: the common hover, dark, dimmed its dark text.
    ImGui::PushStyleColor(ImGuiCol_Button, theme::accent());
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                          inked(theme::mix(theme::accent(), ImVec4(1, 1, 1, 1), 0.25F)));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, theme::accent_active());
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{0.05F, 0.07F, 0.12F, 1.0F});
    if (focus_primary && !view.focus_way) ImGui::SetKeyboardFocusHere();
    if (is_last(wizard)) {
      if (ImGui::Button(i18n::tr("Apply and start"), {0.0F, tall})) view.done = true;
    } else {
      const bool waiting = bench_blocks_next(view);
      ImGui::BeginDisabled(waiting);
      if ((ImGui::Button(i18n::tr("Next"), {0.0F, tall}) || enter_goes_next()) && !waiting) next(wizard);
      ImGui::EndDisabled();
    }
    ImGui::SetItemDefaultFocus();  // on the keyboard, Enter goes from the main button
    ImGui::PopStyleColor(4);
    if (view.during_playback) {
      ImGui::SameLine();
      if (ImGui::Button(i18n::tr("Cancel"), {0.0F, tall})) view.cancelled = true;
    }
  }
  ImGui::End();
}

}  // namespace kirari::app::play
