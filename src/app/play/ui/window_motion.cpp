// Le mouvement d'une fenêtre ImGui tracée (window_motion.h).
#include "app/play/ui/window_motion.h"

#include <imgui_internal.h>

namespace kirari::app::play {
namespace {

// root, ou une de ses filles (fenêtre fille, ou menu déroulant ouvert depuis elle) à n'importe quel degré.
bool descends_from(const ImGuiWindow* window, const ImGuiWindow* root) {
  for (const ImGuiWindow* w = window; w != nullptr; w = w->ParentWindow)
    if (w == root) return true;
  return false;
}

}  // namespace

void transform_window(const ImGuiWindow* root, ImVec2 pivot, float scale, ImVec2 offset) {
  if (root == nullptr || (scale == 1.0F && offset.x == 0.0F && offset.y == 0.0F)) return;
  const auto moved = [&](float x, float y) {
    return ImVec2(pivot.x + (x - pivot.x) * scale + offset.x, pivot.y + (y - pivot.y) * scale + offset.y);
  };
  for (ImGuiWindow* window : GImGui->Windows) {
    if (!window->Active || !descends_from(window, root)) continue;
    ImDrawList* list = window->DrawList;
    for (ImDrawVert& vertex : list->VtxBuffer) vertex.pos = moved(vertex.pos.x, vertex.pos.y);
    for (ImDrawCmd& command : list->CmdBuffer) {
      const ImVec2 min = moved(command.ClipRect.x, command.ClipRect.y);
      const ImVec2 max = moved(command.ClipRect.z, command.ClipRect.w);
      command.ClipRect = ImVec4(min.x, min.y, max.x, max.y);
    }
  }
}

}  // namespace kirari::app::play
