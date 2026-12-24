// A source's color as libplacebo receives it (placebo_color.h): the mastering display of an HDR source, its
// gamut included, from which the gamut mapping starts.
#include "app/play/screen/placebo_color.h"

#include <catch2/catch_test_macros.hpp>
#include <libplacebo/colorspace.h>

#include "core/frame.h"

using namespace kirari;
using namespace kirari::app::play;

namespace {

ColorInfo hdr10(const HdrMetadata& hdr) {
  return {
      .matrix = ColorMatrix::Bt2020Ncl, .transfer = Transfer::Pq, .primaries = Primaries::Bt2020, .hdr = hdr};
}

}  // namespace

TEST_CASE("source color: the mastering display goes to libplacebo with its gamut", "[app][screen]") {
  HdrMetadata hdr{.primaries_xy = {0.680F, 0.320F, 0.265F, 0.690F, 0.150F, 0.060F},  // P3
                  .white_xy = {0.3127F, 0.3290F},
                  .max_luminance = 1000.0F,
                  .min_luminance = 0.005F,
                  .max_cll = 800.0F,
                  .max_fall = 200.0F};
  const pl_color_space space = color_space_of(hdr10(hdr));
  CHECK(space.primaries == PL_COLOR_PRIM_BT_2020);  // the coding stays that of the stream
  CHECK(space.hdr.max_luma == 1000.0F);
  CHECK(space.hdr.max_cll == 800.0F);
  const pl_raw_primaries* p3 = pl_raw_primaries_get(PL_COLOR_PRIM_DISPLAY_P3);
  CHECK(pl_raw_primaries_similar(&space.hdr.prim, p3));

  // Not given, or not a gamut (a damaged field): nothing, libplacebo takes the source's primaries.
  hdr.primaries_xy = {};
  hdr.white_xy = {};
  const pl_raw_primaries none{};
  const pl_color_space without = color_space_of(hdr10(hdr));
  CHECK(pl_raw_primaries_equal(&without.hdr.prim, &none));
  hdr.primaries_xy.fill(0.3F);
  hdr.white_xy = {0.3F, 0.3F};
  const pl_color_space damaged = color_space_of(hdr10(hdr));
  CHECK(pl_raw_primaries_equal(&damaged.hdr.prim, &none));
}
