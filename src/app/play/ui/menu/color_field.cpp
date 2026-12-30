// The colour field of the menu (color_field.h).
#include "app/play/ui/menu/color_field.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

#include <imgui.h>

#include "app/play/ui/menu/panel_style.h"

namespace kirari::app::play {
namespace {

// NoOptions: ImGui's own right-click menu would open with "Reset to default".
constexpr ImGuiColorEditFlags kPicker = ImGuiColorEditFlags_NoAlpha | ImGuiColorEditFlags_NoOptions |
                                        ImGuiColorEditFlags_NoSidePreview | ImGuiColorEditFlags_NoDragDrop |
                                        ImGuiColorEditFlags_NoLabel | ImGuiColorEditFlags_NoTooltip |
                                        ImGuiColorEditFlags_NoSmallPreview | ImGuiColorEditFlags_DisplayHex;

ImVec4 to_imgui(std::uint32_t rgb) {
  const auto part = [&](unsigned shift) { return static_cast<float>((rgb >> shift) & 0xFFU) / 255.0F; };
  return {part(16U), part(8U), part(0U), 1.0F};
}

std::uint32_t to_rgb(const std::array<float, 3>& color) {
  const auto part = [](float v) {
    return static_cast<std::uint32_t>(std::lround(std::clamp(v, 0.0F, 1.0F) * 255.0F));
  };
  return (part(color[0]) << 16U) | (part(color[1]) << 8U) | part(color[2]);
}

// The open popup: the picker with its hexadecimal field.
bool pick(std::uint32_t& color) {
  bool changed = false;
  const ImVec4 now = to_imgui(color);
  std::array<float, 3> edited{now.x, now.y, now.z};
  ImGui::SetNextItemWidth(ImGui::GetFontSize() * 14.0F);
  if (ImGui::ColorPicker3("##picker", edited.data(), kPicker) && to_rgb(edited) != color) {
    color = to_rgb(edited);
    changed = true;
  }
  panel::live_preview();
  return changed;
}

}  // namespace

bool color_field(const char* label, std::uint32_t& color, std::uint32_t reference,
                 std::span<const std::uint32_t> usual, const panel::Tip& tip) {
  const bool disabled = !tip.unavailable.empty();
  // The usual colours in view, then the one mixed by hand, if any, and the way to mix it.
  std::array<ImVec4, 12> shown{};
  std::size_t count = 0;
  int chosen = -1;
  for (const std::uint32_t each : usual.first(std::min(usual.size(), shown.size() - 1))) {
    if (each == color) chosen = static_cast<int>(count);
    shown[count++] = to_imgui(each);
  }
  if (chosen < 0) {
    chosen = static_cast<int>(count);
    shown[count++] = to_imgui(color);
  }
  const std::string popup = std::string("##pick") + label;
  bool changed = false;
  ImGui::BeginDisabled(disabled);
  const int pressed = panel::swatches(label, std::span<const ImVec4>(shown.data(), count), chosen, true,
                                      nullptr, color != reference);
  ImGui::EndDisabled();
  if (pressed == static_cast<int>(count)) ImGui::OpenPopup(popup.c_str());
  if (pressed >= 0 && pressed < static_cast<int>(usual.size()) && pressed != chosen) {
    color = usual[static_cast<std::size_t>(pressed)];
    changed = true;
  }
  if (!disabled)
    changed =
        panel::reset_on_right_click(color, reference, (std::string(label) + "##reset").c_str()) || changed;
  panel::tip(tip.title != nullptr ? tip.title : label, tip.body, tip.apply, tip.unavailable);
  if (ImGui::BeginPopup(popup.c_str())) {
    changed = pick(color) || changed;
    ImGui::EndPopup();
  }
  return changed;
}

}  // namespace kirari::app::play
