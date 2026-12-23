// The room of the field names (field_room.h).
#include "app/play/ui/field_room.h"

#include <algorithm>

#include <imgui.h>

#include "app/play/ui/menu/panel_style.h"

namespace kirari::app::play {

FieldRoom::FieldRoom(std::initializer_list<const char*> names) : pushed_(!panel::group_open()) {
  if (!pushed_) return;
  float widest = 0.0F;
  {
    const panel::BoldIf bold(true);
    for (const char* name : names) widest = std::max(widest, ImGui::CalcTextSize(name).x);
  }
  const float left = ImGui::GetContentRegionAvail().x - widest - ImGui::GetStyle().ItemInnerSpacing.x;
  ImGui::PushItemWidth(std::max(std::min(ImGui::CalcItemWidth(), left), ImGui::GetFrameHeight() * 2.0F));
}

FieldRoom::~FieldRoom() {
  if (pushed_) ImGui::PopItemWidth();
}

}  // namespace kirari::app::play
