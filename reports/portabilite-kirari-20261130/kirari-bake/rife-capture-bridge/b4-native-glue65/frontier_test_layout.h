#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <span>

namespace glue65 {
inline constexpr float kGuard = 12345.F;

struct PackedView {
  int pack;
  int cstep;
  std::vector<float> data;
};

inline PackedView pack_hwc(std::span<const std::uint16_t> src, int pixels, int pitch, int channels,
                           int pack, int extra) {
  if ((pack != 1 && pack != 4) || pixels <= 0 || channels <= 0 || pitch < channels ||
      channels % pack != 0 || extra < 0 ||
      src.size() != static_cast<std::size_t>(pixels) * static_cast<unsigned>(pitch))
    throw std::runtime_error("formes source et pack incompatibles");
  const int cstep = pixels + extra;
  PackedView result{pack, cstep, std::vector<float>(
                                    static_cast<std::size_t>(cstep) * static_cast<unsigned>(channels), kGuard)};
  auto* dst = result.data.data();
  for (int first = 0; first < channels; first += pack) {
    for (int x = 0; x < pixels; ++x)
      for (int lane = 0; lane < pack; ++lane)
        *dst++ = static_cast<float>(std::bit_cast<_Float16>(src[static_cast<std::size_t>(x) *
                   static_cast<unsigned>(pitch) + static_cast<unsigned>(first + lane)]));
    dst += extra * pack;
  }
  return result;
}

inline bool exact_view(const PackedView& packed, std::span<const std::uint16_t> hwc, int pixels, int pitch,
                       int channels) {
  for (int c = 0; c < channels; ++c) {
    const auto plane = static_cast<std::size_t>(c / packed.pack) * static_cast<unsigned>(packed.cstep);
    const auto lane = static_cast<unsigned>(c % packed.pack);
    for (int i = 0; i < packed.cstep; ++i) {
      const auto offset = (plane + static_cast<unsigned>(i)) * static_cast<unsigned>(packed.pack) + lane;
      if (i >= pixels) {
        if (packed.data[offset] != kGuard) return false;
        continue;
      }
      const auto original = hwc[static_cast<std::size_t>(i) * static_cast<unsigned>(pitch) + static_cast<unsigned>(c)];
      const auto got = std::bit_cast<std::uint16_t>(static_cast<_Float16>(packed.data[offset]));
      if (got != original) return false;
    }
  }
  return true;
}
}  // namespace glue65
