// CPU reference of RIFE's input contract (spec/rife.h).
#include "kernels/ref/rife.h"

#include <cstddef>
#include <format>
#include <utility>

#include "kernels/ref/check.h"
#include "kernels/ref/color.h"

namespace kirari::kernels::ref {
namespace {

template <class T>
Plane<T> window(const Plane<T>& src, int left, int top, int width, int height) {
  Plane<T> out(width, height);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) out.at(x, y) = src.at(left + x, top + y);
  }
  return out;
}

// The padded output must have the geometry's padded size, and the geometry must be a rife_window window (a
// multiple of 64 or 128 depending on the model): a crop never leaves the plane.
Result<void> check_geometry(int width, int height, const RifeGeometry& g) {
  const RifeGeometry canonical = rife_window(g.width, g.height, g.padded_width, g.padded_height);
  if (!valid_plane_dimension(g.width) || !valid_plane_dimension(g.height) ||
      !rife_fits(g.width, g.height, g.padded_width, g.padded_height) || g.left != canonical.left ||
      g.top != canonical.top) {
    return fail(ErrorCode::ParameterOutOfRange,
                std::format("RIFE geometry {}x{} inconsistent", g.width, g.height));
  }
  if (width != g.padded_width || height != g.padded_height) {
    return fail(ErrorCode::SizeMismatch, std::format("RIFE output {}x{}, {}x{} expected", width, height,
                                                     g.padded_width, g.padded_height));
  }
  return {};
}

}  // namespace

Result<RgbImage> rife_crop(const RgbImage& padded, const RifeGeometry& geometry) {
  if (auto ok = check_rgb(padded, "RIFE output"); !ok) return std::unexpected(ok.error());
  if (auto ok = check_geometry(padded.width(), padded.height(), geometry); !ok)
    return std::unexpected(ok.error());
  RgbImage out;
  for (std::size_t c = 0; c < out.planes.size(); ++c) {
    out.planes[c] = window(padded.planes[c], geometry.left, geometry.top, geometry.width, geometry.height);
  }
  return out;
}

Result<std::array<PlaneF, 4>> rife_constant_planes(int padded_width, int padded_height) {
  for (const int n : {padded_width, padded_height}) {
    if (n < kRifeAlign || n > kMaxDimension || n % kRifeAlign != 0) {
      return fail(ErrorCode::DimensionOutOfRange, std::format("RIFE input {}x{}: multiples of {} expected",
                                                              padded_width, padded_height, kRifeAlign));
    }
  }
  std::array<PlaneF, 4> planes{PlaneF(padded_width, padded_height), PlaneF(padded_width, padded_height),
                               PlaneF(padded_width, padded_height, rife_mesh_step(padded_width)),
                               PlaneF(padded_width, padded_height, rife_mesh_step(padded_height))};
  for (int y = 0; y < padded_height; ++y) {
    for (int x = 0; x < padded_width; ++x) {
      planes[0].at(x, y) = rife_mesh(x, padded_width);
      planes[1].at(x, y) = rife_mesh(y, padded_height);
    }
  }
  return planes;
}

Result<std::vector<PlaneF>> rife_input(const RgbImage& a, const RgbImage& b, float t) {
  if (auto ok = check_same_size(a, b, "RIFE pair frames"); !ok) return std::unexpected(ok.error());
  if (!(t >= 0.0F && t <= 1.0F)) {
    return fail(ErrorCode::ParameterOutOfRange, std::format("RIFE instant {} outside [0, 1]", t));
  }
  auto constants = rife_constant_planes(a.width(), a.height());
  if (!constants) return std::unexpected(constants.error());
  std::vector<PlaneF> input;
  input.reserve(kRifeInputChannels);
  for (const PlaneF& p : a.planes) input.push_back(p);
  for (const PlaneF& p : b.planes) input.push_back(p);
  input.emplace_back(a.width(), a.height(), t);
  for (PlaneF& p : *constants) input.push_back(std::move(p));
  return input;
}

}  // namespace kirari::kernels::ref
