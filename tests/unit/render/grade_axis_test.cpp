// The light axis of the grade's table (render/grade_axis.h).
#include "render/grade_axis.h"

#include <cmath>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "render/output_tune.h"

namespace kirari::render {

TEST_CASE("grade axis: it rises from black to its last node, and comes back", "[render]") {
  constexpr int kLast = kGradeTableSize - 1;
  for (const double nits : {250.0, 600.0, 1500.0, 9000.0}) {
    const GradeAxis& axis = grade_axis(nits);
    INFO(axis.per_cell << " nodes per cell, up to " << axis.top << " nits");
    CHECK(static_cast<double>(axis.top) >= nits);
    CHECK(std::abs(axis_node(axis, 0.0)) < 1e-3);
    CHECK(axis_node(axis, static_cast<double>(axis.top)) == Catch::Approx(kLast).margin(0.2));
    CHECK(axis_nits(axis, 0.0) == 0.0);
    double before = 0.0;
    for (int node = 1; node <= kLast; ++node) {
      const double at = axis_nits(axis, node);
      CHECK(at > before);
      CHECK(axis_node(axis, at) == Catch::Approx(node).margin(1e-6));
      before = at;
    }
  }
}

TEST_CASE("grade axis: its nodes fall on the grid of the LUTs", "[render]") {
  // A 33-point LUT folds at each of its 32 cells: a node there keeps the fold. Under RGB 48 (4 nits), the
  // look is a toe without LUT.
  for (const double nits : {250.0, 600.0, 1500.0, 9000.0}) {
    const GradeAxis& axis = grade_axis(nits);
    for (int cell = 1; cell <= 32; ++cell) {
      const double light = pq::to_nits(cell / 32.0);
      if (light < 4.0 || light > static_cast<double>(axis.top)) continue;
      INFO(axis.per_cell << " nodes per cell, " << light << " nits");
      CHECK(axis_node(axis, light) == Catch::Approx(cell * axis.per_cell).margin(0.15));
    }
  }
}

TEST_CASE("grade axis: the finest that covers the light", "[render]") {
  CHECK(grade_axis(0.0).per_cell == 8);
  CHECK(grade_axis(300.0).per_cell == 8);
  CHECK(grade_axis(400.0).per_cell == 7);
  CHECK(grade_axis(2000.0).per_cell == 6);
  CHECK(grade_axis(10000.0).per_cell == 5);
  CHECK(grade_axis(20000.0).per_cell == 5);
}

}  // namespace kirari::render
