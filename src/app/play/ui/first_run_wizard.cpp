// The first-launch assistant on screen: one screen per step (wizard.h, wizard_screens.cpp), the mark of the
// steps and the Back, Skip, Next buttons; the result ends with "Apply and start".
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/screen_frame.h"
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
      draw_comfort(wizard);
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

// What goes back at the left, what goes on at the right.
void draw_foot(FirstRunView& view, Wizard& wizard, bool focus) {
  enum class Way : std::uint8_t { Back, Cancel, Recommended, Skip, Next, Finish };
  std::vector<ScreenButton> buttons;
  std::vector<Way> ways;
  const auto add = [&](Way way, ScreenButton button) {
    ways.push_back(way);
    buttons.push_back(std::move(button));
  };
  if (!is_first(wizard)) add(Way::Back, {.label = i18n::tr("Back")});
  if (view.during_playback) add(Way::Cancel, {.label = i18n::tr("Cancel")});
  const std::size_t back = buttons.size();
  const bool waiting = bench_blocks_next(view);
  if (is_first(wizard)) {
    add(Way::Recommended,
        {.label = i18n::tr("Keep the recommended settings"),
         .tip = i18n::tr("The picture stages recommended for this card, then how to fit this PC: calibrate "
                         "it, take the estimate for this card, or set it yourself. Recommended. Settings (p) "
                         "can change everything later.")});
    add(Way::Next,
        {.label = i18n::tr("Customize"),
         .primary = true,
         .focus = focus,
         .tip = i18n::tr("Three short screens of tastes, then how to fit this PC: calibrate it, take the "
                         "estimate for this card, or set it yourself. Recommended: if you know what you "
                         "like.")});
  } else if (is_last(wizard)) {
    add(Way::Finish, {.label = i18n::tr("Apply and start"), .primary = true, .focus = focus});
  } else {
    // The fitting screen goes on with one of its three ways: nothing to skip, and no "Next" until then.
    if (current(wizard) != WizardStep::Bench) add(Way::Skip, {.label = i18n::tr("Skip")});
    if (!waiting) add(Way::Next, {.label = i18n::tr("Next"), .primary = true, .focus = focus});
  }
  const int pressed = screen_buttons(buttons, back);
  if (pressed < 0) {
    if (!is_last(wizard) && !waiting && enter_goes_next()) next(wizard);
    return;
  }
  switch (ways[static_cast<std::size_t>(pressed)]) {
    case Way::Back:
      return previous(wizard);
    case Way::Cancel:
      view.cancelled = true;
      return;
    case Way::Recommended:
      return keep_recommended(wizard);
    case Way::Skip:
      return skip(wizard);
    case Way::Next:
      return next(wizard);
    case Way::Finish:
      view.done = true;
      return;
  }
}

}  // namespace

void draw_wizard(FirstRunView& view, float scale, ImTextureData* logo) {
  const ImGuiIO& io = ImGui::GetIO();
  Wizard& wizard = view.wizard;
  // One window whatever the step: a language chosen on the first screen, or the next step, does not make a
  // new one that would lose the keyboard focus and the state kept below.
  if (begin_screen("###kirari-wizard", {.width = 620.0F, .height = 660.0F}, scale)) {
    // On the keyboard, a new screen puts the focus back on its main button: the button chosen on the previous
    // screen ("Keep the recommended settings") disappeared with it, and Tab would lead nowhere.
    ImGuiStorage* storage = ImGui::GetStateStorage();
    const ImGuiID shown_step = ImGui::GetID("##step-seen");
    const bool focus_primary =
        storage->GetInt(shown_step, -1) != static_cast<int>(wizard.at) && io.NavVisible;
    storage->SetInt(shown_step, static_cast<int>(wizard.at));
    view.focus_way = focus_primary && way_to_choose(view);
    screen_steps(wizard.at + 1, wizard.steps.size());
    const bool first = is_first(wizard);
    screen_title(std::string(title(current(wizard))), first ? std::string() : progress_text(wizard),
                 first ? logo : nullptr);
    // NavFlattened: on the keyboard, Tab goes from the screen's choices to the buttons without stopping on
    // the frame.
    ImGui::BeginChild("##step", {0.0F, -screen_foot_height()}, ImGuiChildFlags_NavFlattened);
    draw_wizard_step(view, wizard);
    ImGui::EndChild();
    draw_foot(view, wizard, focus_primary && !view.focus_way);
  }
  end_screen();
}

}  // namespace kirari::app::play
