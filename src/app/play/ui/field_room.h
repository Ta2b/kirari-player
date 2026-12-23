// The room of the field names in a screen without boxes (the assistant): ImGui writes them on the right of
// their field (panel::left), whose usual width cut the longest ones at the edge of a narrow column.
#pragma once

#include <initializer_list>

namespace kirari::app::play {

// While it lives, the fields leave their names whole, in bold too (a value that is not the default). In a
// settings box, where the names are on the left, it changes nothing.
class FieldRoom {
 public:
  explicit FieldRoom(std::initializer_list<const char*> names);
  ~FieldRoom();
  FieldRoom(const FieldRoom&) = delete;
  FieldRoom& operator=(const FieldRoom&) = delete;

 private:
  bool pushed_ = false;
};

}  // namespace kirari::app::play
