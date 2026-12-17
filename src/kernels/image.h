// Planar images of the CPU reference. No dependency outside the standard library: kernels is a leaf of the
// graph.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "kernels/error.h"  // IWYU pragma: export
#include "kernels/spec/color.h"
#include "kernels/spec/resample.h"

namespace kirari::kernels {

// A plane: width × height samples, row by row, without a row stride. Dimensions outside [0, kMaxDimension]
// allocate nothing: the plane keeps its dimensions, and each reference function refuses it (check_plane),
// instead of a giant allocation.
template <class T>
struct Plane {
  int width = 0;
  int height = 0;
  std::vector<T> data;

  Plane() = default;
  Plane(int w, int h, T fill = T{}) : width(w), height(h), data(allocatable() ? area() : 0, fill) {}

  // Expected samples, width × height, for positive dimensions.
  std::size_t area() const { return static_cast<std::size_t>(width) * static_cast<std::size_t>(height); }

  std::size_t index(int x, int y) const {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
  }
  const T& at(int x, int y) const { return data[index(x, y)]; }
  T& at(int x, int y) { return data[index(x, y)]; }

  friend bool operator==(const Plane&, const Plane&) = default;

 private:
  bool allocatable() const {
    return width >= 0 && width <= kMaxDimension && height >= 0 && height <= kMaxDimension;
  }
};

using PlaneF = Plane<float>;
using PlaneU16 = Plane<std::uint16_t>;

// Planar float RGB, the networks' input and output (NCHW without batch).
struct RgbImage {
  std::array<PlaneF, 3> planes;  // R, G, B

  RgbImage() = default;
  RgbImage(int w, int h, float fill = 0.0F)
      : planes{PlaneF(w, h, fill), PlaneF(w, h, fill), PlaneF(w, h, fill)} {}

  int width() const { return planes[0].width; }
  int height() const { return planes[0].height; }
  Rgb at(int x, int y) const {
    return {.r = planes[0].at(x, y), .g = planes[1].at(x, y), .b = planes[2].at(x, y)};
  }

  friend bool operator==(const RgbImage&, const RgbImage&) = default;
};

// YUV in container codes (P010 keeps its 6-bit shift), chroma always planar: the interleaving of NV12 and
// P0xx is a matter of memory, not of values.
struct YuvImage {
  Format format = Format::Nv12;
  PlaneU16 y;
  PlaneU16 u;  // Cb
  PlaneU16 v;  // Cr

  YuvImage() = default;
  // Planes at the format's dimensions, filled with a color; width and height even in 4:2:0.
  YuvImage(Format f, int w, int h, std::uint16_t luma, std::uint16_t cb, std::uint16_t cr)
      : format(f),
        y(w, h, luma),
        u(info(f).subsampled ? w / 2 : w, info(f).subsampled ? h / 2 : h, cb),
        v(info(f).subsampled ? w / 2 : w, info(f).subsampled ? h / 2 : h, cr) {}

  int width() const { return y.width; }
  int height() const { return y.height; }

  friend bool operator==(const YuvImage&, const YuvImage&) = default;
};

}  // namespace kirari::kernels
