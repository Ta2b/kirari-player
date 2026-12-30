// The button of the cards put over the video ("Next episode", a folder's series): in the accent colour
// for the main action, in that of the fields for the others.
#pragma once

#include <span>
#include <vector>

namespace kirari::app::play {

// True if it has just been pressed. width in pixels, the height that of a line.
bool card_button(const char* label, float width, bool primary);

// A button's place among those of its card.
struct CardSlot {
  float width = 0.0F;
  bool new_line = false;  // starts a line under the previous button
};
// The buttons of a card this wide inside, from the width each label needs: equal shares when the longest fits
// in one, otherwise each its own width and a share of what is left, on as many lines as that takes.
std::vector<CardSlot> card_row(std::span<const float> needs, float inner, float spacing);
// The width a button needs for its label.
float card_button_width(const char* label);

}  // namespace kirari::app::play
