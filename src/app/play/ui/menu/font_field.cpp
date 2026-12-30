// The font field of the menu (font_field.h).
#include "app/play/ui/menu/font_field.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/theme.h"
#include "core/text.h"

namespace kirari::app::play {
namespace {

constexpr float kShownRows = 10.0F;
constexpr float kBeforeName = 8.0F;  // inside the background of the chosen one, in points
constexpr float kWidestEm = 30.0F;   // of the open list, in font sizes

// The width that shows every name whole: families often differ by their last words only ("… ExtraBold",
// "… ExtraLight"), and the field is as wide as the chosen one.
float rows_width(FontPicker& picker, const std::string& own, const std::vector<std::string>* installed) {
  const std::size_t count = installed != nullptr ? installed->size() + 1 : 1;
  if (ImGui::IsWindowAppearing() || picker.measured != count) {
    picker.measured = count;
    picker.widest = ImGui::CalcTextSize(own.c_str()).x;
    if (installed != nullptr)
      for (const std::string& name : *installed)
        picker.widest =
            std::max(picker.widest, ImGui::CalcTextSize(name.data(), name.data() + name.size()).x);
  }
  const ImGuiStyle& style = ImGui::GetStyle();
  const float most = std::min(ImGui::GetFontSize() * kWidestEm, ImGui::GetMainViewport()->WorkSize.x * 0.8F);
  return std::max(ImGui::GetContentRegionAvail().x,
                  std::min(picker.widest + 2.0F * kBeforeName * theme::unit() + style.ScrollbarSize, most));
}

// The family under a search or in the whole list. Its own identifier: a name may hold "##".
bool family_row(const std::string& name, bool selected) {
  ImGui::PushID(name.c_str());
  const ImVec2 at = ImGui::GetCursorScreenPos();
  const bool picked = panel::option("##family", selected);
  ImGui::GetWindowDrawList()->AddText({at.x + kBeforeName * theme::unit(), at.y},
                                      ImGui::GetColorU32(ImGuiCol_Text), name.data(),
                                      name.data() + name.size());
  ImGui::PopID();
  return picked;
}

// The rows of the open list. Null while the system answers.
bool family_rows(std::string& family, const std::string& own, const std::vector<std::string>* installed,
                 std::string_view typed, bool enter, float width) {
  std::vector<const std::string*> shown;
  if (family_matches(own, typed)) shown.push_back(&own);
  if (installed != nullptr)
    for (const std::string& name : *installed)
      if (!core::iequal(name, own) && family_matches(name, typed)) shown.push_back(&name);
  const auto take = [&](const std::string& name) {
    std::string value = &name == &own ? std::string() : name;
    ImGui::CloseCurrentPopup();
    if (value == family) return false;
    family = std::move(value);
    return true;
  };
  if (enter && !typed.empty() && !shown.empty()) return take(*shown.front());
  const auto chosen = [&](const std::string* name) {
    return family.empty() ? name == &own : name != &own && core::iequal(*name, family);
  };
  const float row = ImGui::GetTextLineHeightWithSpacing();
  bool changed = false;
  if (ImGui::BeginChild("##families", {width, row * kShownRows})) {
    const auto at = std::ranges::find_if(shown, chosen);
    if (ImGui::IsWindowAppearing() && at != shown.end())
      ImGui::SetScrollY(std::max(0.0F, (static_cast<float>(at - shown.begin()) - kShownRows * 0.5F) * row));
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(shown.size()), row);
    while (clipper.Step())
      for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
        const std::string& name = *shown[static_cast<std::size_t>(i)];
        if (family_row(name, chosen(&name))) changed = take(name);
      }
    if (installed == nullptr)
      panel::note(i18n::tr("Reading the installed fonts…"));
    else if (shown.empty())
      panel::note(i18n::tr("No font with this name"));
  }
  ImGui::EndChild();
  return changed;
}

}  // namespace

bool family_matches(std::string_view family, std::string_view typed) {
  return core::ascii_lower(family).contains(core::ascii_lower(core::trim(typed, " ")));
}

bool font_field(const char* label, std::string& family, std::string_view own, FontPicker& picker) {
  const std::string own_name(own);
  std::string shown = family.empty() ? own_name : family;
  if (!family.empty()) {
    const auto* installed = picker.families.request();
    const auto same = [&](const std::string& name) { return core::iequal(name, family); };
    if (installed != nullptr && !std::ranges::any_of(*installed, same))
      shown = i18n::tr_format("{} (not found)", family);
  }
  bool changed = false;
  // As tall as its rows and its search box: only the rows scroll.
  if (panel::combo(label, shown.c_str(), !family.empty(), ImGuiComboFlags_HeightLargest)) {
    if (ImGui::IsWindowAppearing()) {
      picker.search.front() = '\0';
      ImGui::SetKeyboardFocusHere();
    }
    const auto* installed = picker.families.request();
    const float width = rows_width(picker, own_name, installed);
    ImGui::SetNextItemWidth(width);
    const bool enter = ImGui::InputTextWithHint("##search", i18n::tr("Search a font"), picker.search.data(),
                                                picker.search.size(), ImGuiInputTextFlags_EnterReturnsTrue);
    changed = family_rows(family, own_name, installed, picker.search.data(), enter, width);
    ImGui::EndCombo();
  }
  return panel::reset_on_right_click(family, std::string()) || changed;
}

}  // namespace kirari::app::play
