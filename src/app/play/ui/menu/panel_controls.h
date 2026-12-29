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
  return begin_combo(left(label).c_str(), preview, flags);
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
    changed = rows_open() ? switch_row(label, value) : checkbox(label, &value);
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
  ImGui::Dummy(ImVec2(0.0F, size));
}

// The width of each of count adjacent buttons that fill the place left.
inline float segment_width(std::size_t count) {
  const float gaps = ImGui::GetStyle().ItemInnerSpacing.x * static_cast<float>(count - 1);
  return (ImGui::GetContentRegionAvail().x - gaps) / static_cast<float>(count);
}

// The buttons of segmented, after their label; id: what left() returned.
inline bool segments(const std::string& id, int& chosen, std::span<const char* const> names) {
  if (!theme::look().segments.fill) return parts(id, chosen, names);
  const float each = segment_width(names.size());
  bool changed = false;
  ImGui::PushID(id.c_str());
  const GreyIfDisabled grey;
  // The current choice can be seen even when greyed, without an accent (GreyIfDisabled).
  const bool disabled = (ImGui::GetCurrentContext()->CurrentItemFlags & ImGuiItemFlags_Disabled) != 0;
  const ImVec4 lit =
      disabled ? theme::colors().raised_active : ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive);
  ImGui::BeginGroup();
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (i > 0) ImGui::SameLine(0.0F, ImGui::GetStyle().ItemInnerSpacing.x);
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

// Adjacent buttons for two or three short choices, in place of a list or a checkbox: the current choice in
// the pressed button colour, the label on the left (left), in bold away from reference. The group is the last
// element: the tooltip that follows covers all of it. Returns true if the choice changed. In the menu, whose
// width changes, choice() takes them only when every name fits.
inline bool segmented(const char* label, int& chosen, int reference, std::span<const char* const> names) {
  const BoldIf bold(chosen != reference);  // the label too, like the other settings
  return segments(left(label), chosen, names);
}

// --- One choice among several ---

// A choice of a setting: its value, its name on screen, and what it does and costs (empty: nothing to say).
template <class T>
struct Option {
  T value;
  const char* name;
  std::string_view text = {};
};

inline constexpr std::size_t kMostSegments = 3;

// Buttons when each name fits in its own with some margin, next to the label just drawn; otherwise a list. In
// bold, wider: the control does not change with the value.
template <class T>
bool names_fit(std::span<const Option<T>> options) {
  if (options.empty() || options.size() > kMostSegments) return false;
  const BoldIf bold(true);
  if (!theme::look().segments.fill) {
    std::array<const char*, kMostSegments> names{};
    for (std::size_t i = 0; i < options.size(); ++i) names[i] = options[i].name;
    return parts_width({names.data(), options.size()}) <= ImGui::GetContentRegionAvail().x;
  }
  const float room = segment_width(options.size()) - 4.0F * ImGui::GetStyle().FramePadding.x;
  return std::ranges::all_of(options, [&](const Option<T>& o) { return label_width(o.name) <= room; });
}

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
  bool changed = false;
  ImGui::BeginDisabled(disabled);
  {
    const BoldIf bold(value != reference);
    const std::string id = left(label);
    if (names_fit<T>(options)) {
      std::array<const char*, kMostSegments> names{};
      for (std::size_t i = 0; i < options.size(); ++i) names[i] = options[i].name;
      changed = segments(id, at, std::span<const char* const>(names.data(), options.size()));
    } else {
      const GreyIfDisabled grey;
      if (begin_combo(id.c_str(), options.empty() ? "" : options[static_cast<std::size_t>(at)].name)) {
        for (std::size_t i = 0; i < options.size(); ++i) {
          if (option(options[i].name, static_cast<int>(i) == at) && static_cast<int>(i) != at) {
            at = static_cast<int>(i);
            changed = true;
          }
        }
        ImGui::EndCombo();
      }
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
