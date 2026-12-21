// The menu's controls in the manner of Dolphin: a setting that is no longer at its default value is written
// in bold, and a right click brings it back; a greyed element says why in its tooltip; a slider names its two
// ends. The reference (the default value) comes from the caller: PlaySettings{} for the menu.
#pragma once

#include <algorithm>
#include <array>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/hover_ink.h"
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

// The bold font during the object's life, if modified and if the atlas has it.
class BoldIf {
 public:
  explicit BoldIf(bool modified) {
    const auto* s = static_cast<const State*>(ImGui::GetIO().UserData);
    pushed_ = modified && s != nullptr && s->bold != nullptr;
    if (pushed_) ImGui::PushFont(s->bold, 0.0F);
  }
  ~BoldIf() {
    if (pushed_) ImGui::PopFont();
  }
  BoldIf(const BoldIf&) = delete;
  BoldIf& operator=(const BoldIf&) = delete;

 private:
  bool pushed_ = false;
};

// The right click on the last element, when its value is no longer the default: "Reset to default". Returns
// true if the value was reset. popup names the menu when the last element has no identifier (a group, like
// segmented's buttons): without it, ImGui refuses it.
template <class T>
bool reset_on_right_click(T& value, const T& reference, const char* popup = nullptr) {
  if (value == reference) return false;
  bool reset = false;
  if (ImGui::BeginPopupContextItem(popup)) {
    if (ImGui::MenuItem(i18n::tr("Reset to default"))) {
      value = reference;
      reset = true;
    }
    ImGui::EndPopup();
  }
  return reset;
}

// A combo box, its label on the left, in bold when the setting is no longer at its default value: for the
// lists choice does not cover (computed choices, extra entries). Followed by reset_on_right_click.
inline bool combo(const char* label, const char* preview, bool modified) {
  const BoldIf bold(modified);
  return ImGui::BeginCombo(left(label).c_str(), preview);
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
    changed = ImGui::Checkbox(label, &value);
  }
  ImGui::EndDisabled();
  if (!disabled) changed = reset_on_right_click(value, reference) || changed;
  if (!tip.body.empty() || !tip.unavailable.empty())
    panel::tip(tip.title != nullptr ? tip.title : label, tip.body, tip.apply, tip.unavailable);
  return changed;
}

// The two ends of the last slider, small and grey under its rail: "Off" on the left, "Strong" on the right.
inline void slider_ends(const char* low, const char* high) {
  const ImVec2 lo = ImGui::GetItemRectMin();
  const ImVec2 hi = ImGui::GetItemRectMax();
  const float size = ImGui::GetFontSize() * 0.8F;
  ImFont* font = ImGui::GetFont();
  const ImU32 color = ImGui::GetColorU32(ImGuiCol_TextDisabled);
  const float right = font->CalcTextSizeA(size, 1e9F, 0.0F, high).x;
  ImDrawList* draw = ImGui::GetWindowDrawList();
  draw->AddText(font, size, ImVec2(lo.x, hi.y), color, low);
  draw->AddText(font, size, ImVec2(hi.x - right, hi.y), color, high);
  ImGui::Dummy(ImVec2(0.0F, size));
}

// Adjacent buttons for two or three short choices, in place of a list or a checkbox: the current choice in
// the pressed button colour, the label on the left (left), in bold away from reference. The group is the last
// element: the tooltip that follows covers all of it. Returns true if the choice changed.
inline bool segmented(const char* label, int& chosen, int reference, std::span<const char* const> names) {
  const BoldIf bold(chosen != reference);  // the label too, like the other settings
  const std::string id = left(label);
  const ImGuiStyle& style = ImGui::GetStyle();
  const float each =
      (ImGui::GetContentRegionAvail().x - style.ItemInnerSpacing.x * static_cast<float>(names.size() - 1)) /
      static_cast<float>(names.size());
  bool changed = false;
  ImGui::PushID(id.c_str());
  const GreyIfDisabled grey;
  // The current choice can be seen even when greyed, without an accent (GreyIfDisabled): the buttons'
  // background is an almost transparent white veil, the choice takes three times as much.
  const bool disabled = (ImGui::GetCurrentContext()->CurrentItemFlags & ImGuiItemFlags_Disabled) != 0;
  const ImVec4 base = ImGui::GetStyleColorVec4(ImGuiCol_Button);
  const ImVec4 lit = disabled ? ImVec4(base.x, base.y, base.z, std::min(1.0F, base.w * 3.0F))
                              : ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive);
  ImGui::BeginGroup();
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (i > 0) ImGui::SameLine(0.0F, style.ItemInnerSpacing.x);
    const bool on = static_cast<int>(i) == chosen;
    // The hovered current choice stays lit, a touch lighter: the common hover made it look turned off.
    if (on) ImGui::PushStyleColor(ImGuiCol_Button, lit);
    if (on) ImGui::PushStyleColor(ImGuiCol_ButtonHovered, inked(theme::mix(lit, theme::accent(), 0.3F)));
    if (ImGui::Button(names[i], ImVec2(each, 0.0F)) && !on) {
      chosen = static_cast<int>(i);
      changed = true;
    }
    if (on) ImGui::PopStyleColor(2);
  }
  ImGui::EndGroup();
  ImGui::PopID();
  return changed;
}

// --- One choice among several ---

// A choice of a setting: its value, its name on screen, and what it does and costs (empty: nothing to say).
template <class T>
struct Option {
  T value;
  const char* name;
  std::string_view text = {};
};

// A choice setting, in the manner of Dolphin, in one call: two or three short choices become adjacent
// buttons, more become a list; in bold away from reference, reset on right click, greyed with its reason
// (tip.unavailable), and the tooltip explains each choice that has a text. Returns true if the value changed.
template <class T>
bool choice(const char* label, T& value, const std::type_identity_t<T>& reference,
            std::type_identity_t<std::span<const Option<T>>> options, const Tip& tip) {
  const bool disabled = !tip.unavailable.empty();
  int at = 0;
  for (std::size_t i = 0; i < options.size(); ++i)
    if (options[i].value == value) at = static_cast<int>(i);
  int base = -1;
  for (std::size_t i = 0; i < options.size(); ++i)
    if (options[i].value == reference) base = static_cast<int>(i);
  // Buttons when each name fits in its own, next to the label: otherwise a list.
  const ImGuiStyle& style = ImGui::GetStyle();
  const float room =
      ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(label).x - 4.0F * style.ItemSpacing.x;
  bool short_names = options.size() <= 3;
  for (const Option<T>& option : options)
    short_names = short_names && ImGui::CalcTextSize(option.name).x + 4.0F * style.FramePadding.x <
                                     room / static_cast<float>(options.size());
  bool changed = false;
  ImGui::BeginDisabled(disabled);
  if (short_names) {
    std::array<const char*, 3> names{};
    for (std::size_t i = 0; i < options.size(); ++i) names[i] = options[i].name;
    changed = segmented(label, at, base, std::span<const char* const>(names.data(), options.size()));
  } else {
    const BoldIf bold(value != reference);
    const GreyIfDisabled grey;
    if (combo(label, options.empty() ? "" : options[static_cast<std::size_t>(at)].name)) {
      for (std::size_t i = 0; i < options.size(); ++i) {
        if (option(options[i].name, static_cast<int>(i) == at) && static_cast<int>(i) != at) {
          at = static_cast<int>(i);
          changed = true;
        }
      }
      ImGui::EndCombo();
    }
  }
  ImGui::EndDisabled();
  if (changed) value = options[static_cast<std::size_t>(at)].value;
  if (!disabled)
    changed = reset_on_right_click(value, reference, (std::string(label) + "##reset").c_str()) || changed;
  std::array<ChoiceLine, 16> lines{};
  std::size_t count = 0;
  for (const Option<T>& option : options)
    if (!option.text.empty() && count < lines.size())
      lines[count++] = {.name = option.name, .text = option.text};
  panel::tip(tip.title != nullptr ? tip.title : label, tip.body, tip.apply, tip.unavailable,
             std::span<const ChoiceLine>(lines.data(), count));
  return changed;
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
