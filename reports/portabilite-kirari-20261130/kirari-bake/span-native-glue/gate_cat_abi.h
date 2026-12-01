#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace kirari::bake::span {

struct GateCatParams {
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t row_begin;
  std::uint32_t row_end;
  std::uint32_t use_mask;
};
static_assert(sizeof(GateCatParams) == 20 && offsetof(GateCatParams, row_end) == 12 &&
              offsetof(GateCatParams, use_mask) == 16);

enum Binding : std::uint32_t { C2, Skip, StemAndOutput, FirstGate, LastRelu, Weights, Bias, TileMask };

inline constexpr std::uint32_t kChannels = 64;
inline constexpr std::uint32_t kWeightElements = (12 + 1 + 4) * kChannels * kChannels;
inline constexpr std::uint32_t kBiasElements = 3 * kChannels;

struct GateCatRanges {
  std::uint64_t image_elements;
  std::uint64_t mask_words;
  std::uint32_t group_rows;
};

inline std::optional<GateCatRanges> ranges(const GateCatParams& p) {
  const auto last_row = p.row_end == 0 ? p.height : p.row_end;
  const auto limit = std::numeric_limits<std::uint32_t>::max() / kChannels;
  const auto pixels = static_cast<std::uint64_t>(p.width) * p.height;
  if (!p.width || !p.height || pixels > limit || p.use_mask > 1 || last_row > p.height ||
      p.row_begin >= last_row)
    return std::nullopt;
  const auto tiles = static_cast<std::uint64_t>((p.width + 31) / 32) * ((p.height + 7) / 8);
  return GateCatRanges{pixels * kChannels, p.use_mask ? (tiles + 31) / 32 : 1,
                       (last_row - (p.row_begin & ~1u) + 1) / 2};
}

}  // namespace kirari::bake::span
