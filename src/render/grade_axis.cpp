// The four light axes of the grade's table (grade_axis.h) and their inverse.
#include "render/grade_axis.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace kirari::render {
namespace {

// Fitted on the PQ code (ST 2084) in the largest error, weighted 0.15 below RGB 8 where the toe hides it; the
// distance to the LUTs' grid, in nodes, above that: 0.054, 0.043, 0.053 and 0.139.
constexpr std::array<GradeAxis, 4> kAxes{{
    {.per_cell = 8,
     .top = 308.985F,
     .shift = 0.00148599F,
     .poly = {38.373562F, 9.0950146F, 0.73560727F, 0.0064362418F, -0.0016069023F}},
    {.per_cell = 7,
     .top = 708.26F,
     .shift = 0.00164067F,
     .poly = {33.573936F, 7.9580817F, 0.64380884F, 0.0057749227F, -0.0014306776F}},
    {.per_cell = 6,
     .top = 2111.52F,
     .shift = 0.00148599F,
     .poly = {28.788212F, 6.8284216F, 0.55000108F, 0.0047205514F, -0.0011896108F}},
    {.per_cell = 5,
     .top = 10000.0F,
     .shift = 0.000905724F,
     .poly = {24.060646F, 5.7220263F, 0.45007825F, 0.0030853248F, -0.00086411566F}},
}};

}  // namespace

const GradeAxis& grade_axis(double nits) {
  const auto* const it = std::ranges::find_if(
      kAxes, [nits](const GradeAxis& axis) { return static_cast<double>(axis.top) >= nits; });
  return it != kAxes.end() ? *it : kAxes.back();
}

double axis_node(const GradeAxis& axis, double nits) {
  const double level = std::log2(std::max(nits, 0.0) + static_cast<double>(axis.shift));
  double node = 0.0;
  for (std::size_t i = axis.poly.size(); i-- > 0;) node = node * level + static_cast<double>(axis.poly.at(i));
  return node;
}

double axis_nits(const GradeAxis& axis, double node) {
  // The axis rises over its whole range: bisection, down to the last bits of a float.
  double lo = 0.0;
  double hi = 2.0 * static_cast<double>(axis.top);
  for (int i = 0; i < 64; ++i) {
    const double middle = 0.5 * (lo + hi);
    (axis_node(axis, middle) < node ? lo : hi) = middle;
  }
  return node <= 0.0 ? 0.0 : 0.5 * (lo + hi);
}

}  // namespace kirari::render
