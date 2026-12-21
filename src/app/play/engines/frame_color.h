// The kernels' colour (kernels/ref/color.h) of a decoded frame's colour (core/frame.h): matrix, range and
// chroma siting, for the player's host-side code that writes or reads YUV (the export's CUDA sink, the
// verdict's ingestion). An RGB matrix, which no YUV frame carries, reads as BT.709.
#pragma once

#include "core/frame.h"
#include "kernels/ref/color.h"

namespace kirari::app::play {

constexpr kernels::Matrix kernel_matrix(ColorMatrix matrix) {
  switch (matrix) {
    case ColorMatrix::Bt601:
      return kernels::Matrix::Bt601;
    case ColorMatrix::Bt2020Ncl:
      return kernels::Matrix::Bt2020Ncl;
    case ColorMatrix::Bt709:
    case ColorMatrix::Rgb:
      break;
  }
  return kernels::Matrix::Bt709;
}

constexpr kernels::Siting kernel_siting(ChromaSiting siting) {
  switch (siting) {
    case ChromaSiting::Center:
      return kernels::Siting::Center;
    case ChromaSiting::TopLeft:
      return kernels::Siting::TopLeft;
    case ChromaSiting::Left:
      break;
  }
  return kernels::Siting::Left;
}

constexpr kernels::ref::ColorSpec kernel_color(const ColorInfo& color) {
  return {.matrix = kernel_matrix(color.matrix),
          .range = color.range == ColorRange::Full ? kernels::Range::Full : kernels::Range::Limited,
          .siting = kernel_siting(color.siting)};
}

}  // namespace kirari::app::play
