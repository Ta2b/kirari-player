// A source's color as libplacebo describes it (placebo_color.h).
#include "app/play/screen/placebo_color.h"

namespace kirari::app::play {

pl_color_space color_space_of(const ColorInfo& color) {
  pl_color_space space{};
  switch (color.primaries) {
    case Primaries::Bt709:
      space.primaries = PL_COLOR_PRIM_BT_709;
      break;
    case Primaries::Bt601_625:
      space.primaries = PL_COLOR_PRIM_BT_601_625;
      break;
    case Primaries::Bt601_525:
      space.primaries = PL_COLOR_PRIM_BT_601_525;
      break;
    case Primaries::Bt2020:
      space.primaries = PL_COLOR_PRIM_BT_2020;
      break;
    case Primaries::DciP3:
      space.primaries = PL_COLOR_PRIM_DCI_P3;
      break;
    case Primaries::DisplayP3:
      space.primaries = PL_COLOR_PRIM_DISPLAY_P3;
      break;
  }
  switch (color.transfer) {
    case Transfer::Bt1886:
      space.transfer = PL_COLOR_TRC_BT_1886;
      break;
    case Transfer::Srgb:
      space.transfer = PL_COLOR_TRC_SRGB;
      break;
    case Transfer::Linear:
      space.transfer = PL_COLOR_TRC_LINEAR;
      break;
    case Transfer::Pq:
      space.transfer = PL_COLOR_TRC_PQ;
      break;
    case Transfer::Hlg:
      space.transfer = PL_COLOR_TRC_HLG;
      break;
  }
  if (color.hdr) {  // the source's peak and light (TrueHDR: the peak it was given)
    space.hdr.max_luma = color.hdr->max_luminance;
    space.hdr.min_luma = color.hdr->min_luminance;
    space.hdr.max_cll = color.hdr->max_cll;
    space.hdr.max_fall = color.hdr->max_fall;
    // The mastering display's gamut, when the source gives one: without it, libplacebo maps from the whole of
    // the source's primaries.
    const auto& [xr, yr, xg, yg, xb, yb] = color.hdr->primaries_xy;
    const auto& [xw, yw] = color.hdr->white_xy;
    const pl_raw_primaries mastered{.red = {xr, yr}, .green = {xg, yg}, .blue = {xb, yb}, .white = {xw, yw}};
    if (pl_primaries_valid(&mastered)) space.hdr.prim = mastered;
  }
  return space;
}

}  // namespace kirari::app::play
