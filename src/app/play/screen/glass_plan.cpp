// The order in which the panes and the interface are drawn (glass_plan.h).
#include "app/play/screen/glass_plan.h"

#include <algorithm>
#include <cfloat>

#include <imgui.h>

namespace kirari::app::play {
namespace {

struct Box {
  ImVec2 min;
  ImVec2 max;
};

bool overlap(const Box& a, const Box& b) {
  return a.min.x < b.max.x && b.min.x < a.max.x && a.min.y < b.max.y && b.min.y < a.max.y;
}

bool covers_any(const Box& box, const std::vector<Box>& others) {
  return std::ranges::any_of(others, [&](const Box& other) { return overlap(box, other); });
}

// What the command draws, cut to its clip rectangle.
Box drawn_box(const ImDrawList& list, const ImDrawCmd& command) {
  Box box{.min = {FLT_MAX, FLT_MAX}, .max = {-FLT_MAX, -FLT_MAX}};
  for (unsigned i = 0; i < command.ElemCount; ++i) {
    const ImDrawIdx index = list.IdxBuffer[static_cast<int>(command.IdxOffset + i)];
    const ImVec2 at = list.VtxBuffer[static_cast<int>(command.VtxOffset + index)].pos;
    box.min = {std::min(box.min.x, at.x), std::min(box.min.y, at.y)};
    box.max = {std::max(box.max.x, at.x), std::max(box.max.y, at.y)};
  }
  box.min = {std::max(box.min.x, command.ClipRect.x), std::max(box.min.y, command.ClipRect.y)};
  box.max = {std::min(box.max.x, command.ClipRect.z), std::min(box.max.y, command.ClipRect.w)};
  return box;
}

}  // namespace

bool has_glass(const ImDrawData* data) {
  if (data == nullptr) return false;
  for (const ImDrawList* list : data->CmdLists)
    for (const ImDrawCmd& command : list->CmdBuffer)
      if (glass_of(command) != nullptr) return true;
  return false;
}

GlassPlan plan_glass(const ImDrawData& data, bool readable) {
  GlassPlan plan;
  std::vector<Box> content;  // drawn so far, above the layer under the panes
  std::vector<Box> panes;
  std::size_t at = 0;
  for (const ImDrawList* list : data.CmdLists) {
    for (const ImDrawCmd& command : list->CmdBuffer) {
      const std::size_t rank = at++;
      const GlassShape* shape = glass_of(command);
      if (shape == nullptr) {
        if (command.UserCallback != nullptr || command.ElemCount == 0) continue;
        const Box box = drawn_box(*list, command);
        if (box.min.x < box.max.x && box.min.y < box.max.y) content.push_back(box);
        continue;
      }
      const Box box{.min = shape->min, .max = shape->max};
      const bool on_content = covers_any(box, content);
      if (!readable || covers_any(box, panes) || (on_content && !panes.empty())) {
        plan.plain.push_back(rank);
        content.push_back(box);
        continue;
      }
      if (on_content) {
        plan.under = rank;
        content.clear();
      }
      panes.push_back(box);
      plan.live.push_back(*shape);
    }
  }
  return plan;
}

}  // namespace kirari::app::play
