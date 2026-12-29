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
constexpr ImGuiColorEditFlags kSample = ImGuiColorEditFlags_NoAlpha | ImGuiColorEditFlags_NoOptions |
                                        ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoDragDrop;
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

// The open popup: the usual colours in a row, then the picker with its hexadecimal field.
bool pick(std::uint32_t& color, std::span<const std::uint32_t> usual) {
  bool changed = false;
  const float side = ImGui::GetFrameHeight();
  for (std::size_t i = 0; i < usual.size(); ++i) {
    if (i > 0) ImGui::SameLine();
    ImGui::PushID(static_cast<int>(i));
    if (ImGui::ColorButton("##usual", to_imgui(usual[i]), kSample, {side, side}) && usual[i] != color) {
      color = usual[i];
      changed = true;
    }
    ImGui::PopID();
  }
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
  bool changed = false;
  std::string id;
  ImGui::BeginDisabled(disabled);
  {
    const panel::BoldIf bold(color != reference);
    id = panel::left(label);
  }
  const std::string popup = id + "##pick";
  const ImVec2 size{ImGui::GetFrameHeight() * 2.5F, ImGui::GetFrameHeight()};
  if (ImGui::ColorButton(id.c_str(), to_imgui(color), kSample, size)) ImGui::OpenPopup(popup.c_str());
  ImGui::EndDisabled();
  if (!disabled) changed = panel::reset_on_right_click(color, reference);
  panel::tip(tip.title != nullptr ? tip.title : label, tip.body, tip.apply, tip.unavailable);
  if (ImGui::BeginPopup(popup.c_str())) {
    changed = pick(color, usual) || changed;
    ImGui::EndPopup();
  }
  return changed;
}

}  // namespace kirari::app::play
