// The light axis of the grade's table (grade_pass.h): where its nodes fall, from black to the brightest light
// that reaches the look.
//
// The LUTs of the stack are read on an even grid of PQ codes, 33 points per side: the table is only as good
// as they are if its nodes fall on that grid, where the stack folds. Finding a PQ code costs two powers and a
// division per channel. A polynomial of log2(light + shift) gives the same place to within a tenth of a node:
// one logarithm per channel. The nodes are where the polynomial puts them (axis_nits): the table is filled
// for those lights, and nothing is lost to the approximation.
//
// An SDR source stops at a third of the PQ range: an axis that ends just above the light in use gives it more
// nodes. Four of them, from 8 nodes per cell of the LUTs' grid (309 nits) to 5 (the whole range).
#pragma once

#include <array>

namespace kirari::render {

// Nodes per axis: 160 steps, a multiple of 8 and of 5.
inline constexpr int kGradeTableSize = 161;

struct GradeAxis {
  int per_cell = 5;             // nodes per cell of a 33-point LUT
  float top = 0.0F;             // light of the last node (nits)
  float shift = 0.0F;           // nits
  std::array<float, 5> poly{};  // the node of a light: the sum of poly[i] × log2(nits + shift)^i
  friend bool operator==(const GradeAxis&, const GradeAxis&) = default;
};

// The finest axis whose last node is at `nits` or above.
const GradeAxis& grade_axis(double nits);
// The place of `nits` on the axis, in nodes, and its inverse.
double axis_node(const GradeAxis& axis, double nits);
double axis_nits(const GradeAxis& axis, double node);

}  // namespace kirari::render
