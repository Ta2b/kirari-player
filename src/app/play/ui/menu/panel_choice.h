// One choice among several, all in view: adjacent buttons, or swatches for a colour. One press, where a list
// takes two and hides what there is to choose. A field goes after its label when it fits there, otherwise
// under it, over the whole width of the box: a longer language or a narrower window does not turn it into a
// list, which stays for the choices that fit nowhere (panel_controls.h: choice).
#pragma once

#include <cstddef>
#include <span>
#include <string>

#include <imgui.h>

namespace kirari::app::play::panel {

// A button of the row. advised: the player recommends it here, marked with a star.
struct Choice {
  const char* name = "";
  bool offered = true;
  bool advised = false;
};

inline constexpr std::size_t kMostSegments = 9;

// Where a field of this least width goes.
enum class Spot { Beside, Under, Nowhere };
Spot spot_for(const char* label, float least);

// The label, in bold when the setting is modified, then the cursor where the field starts; the identifier of
// the field. Outside a box (the assistant), nothing is written: the label comes after the field
// (labelled_segments).
std::string field_at(const char* label, Spot spot, float least, bool modified);
// The width of the field at the cursor.
float field_room();

// The least width of the buttons.
float segments_least(std::span<const Choice> choices);

// The buttons alone, over room pixels. True if the choice changed. They are one item for what follows (the
// tooltip, the right click).
bool segments(const std::string& id, int& chosen, std::span<const Choice> choices, float room, bool whole);
// The buttons and their label, which has a place for them (spot_for).
bool labelled_segments(const char* label, Spot spot, int& chosen, std::span<const Choice> choices,
                       bool modified);

// The width of a choice's name, with the star that follows it when it is advised.
float name_width(const Choice& choice);
// That star, over its place in name_width: right is the end of it, middle the height of its centre.
void advised_star(float right, float middle, ImVec4 color);

// Swatches: the one pressed, -1 without. chosen: the current one, ringed (-1: none). more: a last swatch, a
// cross, for another colour, returned as colors.size(). said: the name of the current one, after them.
int swatches(const char* label, std::span<const ImVec4> colors, int chosen, bool more, const char* said,
             bool modified);

}  // namespace kirari::app::play::panel
