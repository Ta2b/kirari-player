// The panes carried by ImGui's draw lists (glass_shape.h).
#include "app/play/ui/glass_shape.h"

#include <cstring>

namespace kirari::app::play {
namespace {

// Never does anything: its address tells the commands that carry a pane.
void glass_marker(const ImDrawList* /*list*/, const ImDrawCmd* /*command*/) {}

}  // namespace

void add_glass(ImDrawList* list, const GlassShape& shape) {
  if (shape.max.x <= shape.min.x || shape.max.y <= shape.min.y || shape.opacity <= 0.0F) return;
  GlassShape stored = shape;
  list->AddCallback(glass_marker, &stored, sizeof stored);
}

void add_glass_behind(ImDrawList* list, const GlassShape& shape) {
  if (shape.max.x <= shape.min.x || shape.max.y <= shape.min.y || shape.opacity <= 0.0F) return;
  // As ImDrawList::AddCallback stores it, but before the first command.
  ImDrawCmd command;
  command.ClipRect = {shape.min.x, shape.min.y, shape.max.x, shape.max.y};
  command.UserCallback = glass_marker;
  command.UserCallbackDataSize = static_cast<int>(sizeof shape);
  command.UserCallbackDataOffset = list->_CallbacksDataBuf.Size;
  list->_CallbacksDataBuf.resize(list->_CallbacksDataBuf.Size + static_cast<int>(sizeof shape));
  std::memcpy(list->_CallbacksDataBuf.Data + command.UserCallbackDataOffset, &shape, sizeof shape);
  list->CmdBuffer.insert(list->CmdBuffer.begin(), command);
}

GlassShape* glass_of(ImDrawList& list, ImDrawCmd& command) {
  if (command.UserCallback != glass_marker || command.UserCallbackDataOffset < 0) return nullptr;
  return reinterpret_cast<GlassShape*>(  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
      list._CallbacksDataBuf.Data + command.UserCallbackDataOffset);
}

const GlassShape* glass_of(const ImDrawCmd& command) {
  return command.UserCallback == glass_marker ? static_cast<const GlassShape*>(command.UserCallbackData)
                                              : nullptr;
}

}  // namespace kirari::app::play
