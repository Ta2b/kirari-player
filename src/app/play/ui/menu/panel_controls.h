// The menu's controls in the manner of Dolphin: a setting that is no longer at its default value is written
// in bold, and a right click brings it back; a greyed element says why in its tooltip; a slider names its two
// ends. The reference (the default value) comes from the caller: PlaySettings{} for the menu. The three lists
// of engines (upscaling, interpolation, backend) are the exception: what is advised depends on the card, and
// the list says it by name, "(recommended)", without bold or reset.
#pragma once

#include <algorithm>
#include <array>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/menu/panel_choice.h"
#include "app/play/ui/menu/panel_state.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/panel_tip.h"

namespace kirari::app::play::panel {

// A setting's tooltip: its name, its text (split_tip), what it requires to apply, and why it is greyed
// (empty: active).
struct Tip {
  const char* title = nullptr;
  std::string_view body;
  Apply apply = Apply::Live;
  std::string_view unavailable;
};

// The right click on the last element, when its value is no longer the default: "Reset to default". Returns
// true if the value was reset. popup names the menu when the last element has no identifier (a group, like
// segments): without it, ImGui refuses it.
template <class T>
bool reset_on_right_click(T& value, const T& reference, const char* popup = nullptr) {
  if (value == reference) return false;
  bool reset = false;
  if (ImGui::BeginPopupContextItem(popup)) {
    if (option(i18n::tr("Reset to default"), false)) {
      value = reference;
      reset = true;
    }
    ImGui::EndPopup();
  }
  if (reset_arrow()) {  // the same, in plain view, in a theme that has the room for it
    value = reference;
    reset = true;
  }
  return reset;
}

// A combo box, its label on the left, in bold when the setting is no longer at its default value: for the
// lists choice does not cover (computed choices, extra entries). Followed by reset_on_right_click.
inline bool combo(const char* label, const char* preview, bool modified, ImGuiComboFlags flags = 0) {
  const BoldIf bold(modified);
  return begin_combo(left(label, preview).c_str(), preview, flags);
}

// The reason for greying when ok is false, otherwise nothing: Tip::unavailable.
inline std::string_view unless(bool ok, const char* why) {
  return ok ? std::string_view() : std::string_view(why);
}

// A checkbox: in bold away from its default value, reset on right click, greyed with its reason in the
// tooltip when tip.unavailable is given. Returns true if the value changed.
inline bool check(const char* label, bool& value, bool reference, const Tip& tip) {
  note_row(label);
  const bool disabled = !tip.unavailable.empty();
  ImGui::BeginDisabled(disabled);
  bool changed = false;
  {
    const BoldIf bold(value != reference);
    const GreyIfDisabled grey;
    changed = checkbox(label, &value);
  }
  ImGui::EndDisabled();
  if (!disabled) changed = reset_on_right_click(value, reference) || changed;
  if (!tip.body.empty() || !tip.unavailable.empty())
    panel::tip(tip.title != nullptr ? tip.title : label, tip.body, tip.apply, tip.unavailable);
  return changed;
}

// The two ends of the last slider, small and grey under its rail: "Off" on the left, "Strong" on the right. A
// rail too short for both sends the right one under the value, next to the rail.
inline void slider_ends(const char* low, const char* high) {
  const ImVec2 lo = ImGui::GetItemRectMin();
  const ImVec2 hi = ImGui::GetItemRectMax();
  const float size = ImGui::GetFontSize() * 0.8F;
  ImFont* font = ImGui::GetFont();
  const ImU32 color = ImGui::GetColorU32(ImGuiCol_TextDisabled);
  const char* low_end = ImGui::FindRenderedTextEnd(low);
  const char* high_end = ImGui::FindRenderedTextEnd(high);
  const auto width = [&](const char* text, const char* end) {
    return font->CalcTextSizeA(size, 1e9F, 0.0F, text, end).x;
  };
  const float after_low = lo.x + width(low, low_end) + size;
  const float edge = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
  const float right =
      std::min(std::max(hi.x - width(high, high_end), after_low), edge - width(high, high_end));
  ImDrawList* draw = ImGui::GetWindowDrawList();
  draw->AddText(font, size, ImVec2(lo.x, hi.y), color, low, low_end);
  if (right >= after_low) draw->AddText(font, size, ImVec2(right, hi.y), color, high, high_end);
  if (rows_open()) {  // beside the name and its description, which may already be lower
    float& next = ImGui::GetCurrentWindow()->DC.CursorPos.y;
    next = std::max(next, hi.y + size + ImGui::GetStyle().ItemSpacing.y);
    return;
  }
  // The small line belongs to its rail: the next setting comes as close as after another one.
  ImGui::Dummy(ImVec2(0.0F, std::max(size - ImGui::GetStyle().ItemSpacing.y * 0.75F, 1.0F)));
}

// --- One choice among several ---

// A choice of a setting: its value, its name on screen, what it does and costs (empty: nothing to say),
// whether it can be taken here, and whether it is the one advised on this machine.
template <class T>
struct Option {
  T value;
  const char* name;
  std::string_view text = {};
  bool offered = true;
  bool advised = false;
};

// Buttons as soon as they fit, or always a list: for the names of an expert's setting, which say nothing on
// their own.
enum class Form { Buttons, List };

// The names of a choice that fits nowhere as buttons, in a list.
inline bool choice_list(const char* label, int& chosen, std::span<const Choice> choices) {
  const auto text = [](const Choice& each) {
    return each.advised ? std::string(each.name) + i18n::tr(" (recommended)") : std::string(each.name);
  };
  const std::string shown =
      chosen >= 0 && !choices.empty() ? text(choices[static_cast<std::size_t>(chosen)]) : "";
  const std::string id = left(label, shown.c_str());
  const GreyIfDisabled grey;
  if (!begin_combo(id.c_str(), shown.c_str())) return false;
  bool changed = false;
  for (std::size_t i = 0; i < choices.size(); ++i) {
    const bool on = static_cast<int>(i) == chosen;
    ImGui::BeginDisabled(!choices[i].offered);
    if (option(text(choices[i]).c_str(), on) && !on) {
      chosen = static_cast<int>(i);
      changed = true;
    }
    ImGui::EndDisabled();
  }
  ImGui::EndCombo();
  return changed;
}

// A choice setting in one call: a few short choices are adjacent buttons, beside their label or under it
// (panel_choice.h); a list when they fit nowhere. In bold away from reference, reset on right click, greyed
// with its reason (tip.unavailable), and the tooltip explains each choice that has a text. Returns true if
// the value changed.
template <class T>
bool choice(const char* label, T& value, const std::type_identity_t<T>& reference,
            std::type_identity_t<std::span<const Option<T>>> options, const Tip& tip,
            Form form = Form::Buttons) {
  const bool disabled = !tip.unavailable.empty();
  std::array<Choice, kMostSegments> kept{};
  options = options.first(std::min(options.size(), kept.size()));
  int at = -1;
  for (std::size_t i = 0; i < options.size(); ++i) {
    kept[i] = {.name = options[i].name, .offered = options[i].offered, .advised = options[i].advised};
    if (options[i].value == value) at = static_cast<int>(i);
  }
  const std::span<const Choice> names(kept.data(), options.size());
  bool changed = false;
  ImGui::BeginDisabled(disabled);
  {
    const bool modified = value != reference;
    const Spot spot = form == Form::List ? Spot::Nowhere : spot_for(label, segments_least(names));
    if (spot == Spot::Nowhere) {
      const BoldIf bold(modified);
      changed = choice_list(label, at, names);
    } else {
      changed = labelled_segments(label, spot, at, names, modified);
    }
  }
  ImGui::EndDisabled();
  if (changed) value = options[static_cast<std::size_t>(at)].value;
  if (tip.title != nullptr) rename_row(tip.title);
  if (!disabled)
    changed = reset_on_right_click(value, reference, (std::string(label) + "##reset").c_str()) || changed;
  std::array<ChoiceLine, kMostSegments> lines{};
  std::size_t count = 0;
  for (const Option<T>& option : options)
    if (!option.text.empty()) {
      const std::string_view name(option.name);
      lines[count++] = {.name = name.substr(0, name.find("##")), .text = option.text};
    }
  panel::tip(tip.title != nullptr ? tip.title : label, tip.body, tip.apply, tip.unavailable,
             std::span<const ChoiceLine>(lines.data(), count));
  return changed;
}

// A setting that has a single value here: written, not a control that would not answer.
inline void stated(const char* label, std::string_view value) {
  left(label);
  const std::string text(value);
  if (rows_open())
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x -
                         label_width(text.c_str()));
  ImGui::AlignTextToFramePadding();
  ImGui::TextUnformatted(text.c_str());
}

// An integer slider, in bold away from reference, reset on right click, its two ends named when low and high
// are given. Returns true if the value changed.
inline bool slider(const char* label, int& value, int reference, int lo, int hi, const std::string& shown,
                   const Tip& tip, const char* low = nullptr, const char* high = nullptr) {
  const bool disabled = !tip.unavailable.empty();
  ImGui::BeginDisabled(disabled);
  bool changed = false;
  {
    const BoldIf bold(value != reference);
    changed = slider_int(left(label).c_str(), &value, lo, hi, shown);
  }
  ImGui::EndDisabled();
  live_preview();
  if (!disabled) changed = reset_on_right_click(value, reference) || changed;
  panel::tip(tip.title != nullptr ? tip.title : label, tip.body, tip.apply, tip.unavailable);
  if (low != nullptr && high != nullptr) slider_ends(low, high);
  return changed;
}

}  // namespace kirari::app::play::panel
