// How much further P3 goes than BT.709, hue by hue: what the grade's table multiplies the saturation of
// colors by for the purest of the source to land on the edge of the display (shaders/grade-table.glsl,
// kg_vivid).
#pragma once

#include <array>

namespace kirari::render {

// One value every two degrees of Oklab hue, from 0 up; read in a straight line between two, around the
// circle.
inline constexpr int kWideningHues = 180;

// The chroma over the lightness (Oklab) at the edge of P3, over that at the edge of BT.709, averaged over a
// few degrees: 1.01 on a violet, 1.12 on a red, 1.38 on a green. The edges have corners at their primaries:
// followed as they are, two blues one code apart came out 11 times further from each other than in the
// source.
const std::array<float, kWideningHues>& p3_widening();

}  // namespace kirari::render
