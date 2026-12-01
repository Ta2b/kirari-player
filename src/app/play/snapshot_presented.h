// Diagnostic : codes de la cible vidéo, sans refaire un rendu temporel.
#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include <libplacebo/renderer.h>

namespace kirari::app::play {

enum class PresentedRoute { Existing, Clean, Refuse };

// Une composition gardée avec sous-titres est déjà rendue : aucun deuxième grade pour l'observer.
constexpr PresentedRoute presented_route(bool kept, bool baked_overlays, bool readable, bool clean_possible) {
  if (!baked_overlays && readable) return PresentedRoute::Existing;
  return !kept && clean_possible ? PresentedRoute::Clean : PresentedRoute::Refuse;
}

struct PresentedLayout {
  std::array<int, 3> offsets{};  // dans le texel little endian, selon sample_order ET component_mapping
  int bits = 0;                  // même profondeur effective R, G et B
  std::size_t bytes = 0;
};

inline std::optional<PresentedLayout> presented_layout(const pl_fmt_t& fmt, const pl_plane& plane) {
  if (std::endian::native != std::endian::little || fmt.type != PL_FMT_UNORM || fmt.opaque || fmt.emulated ||
      fmt.num_components < 3 || fmt.num_components > 4 || plane.components < 3 || plane.components > 4 ||
      fmt.texel_size == 0 || fmt.texel_size > 8 || plane.flipped)
    return std::nullopt;
  PresentedLayout layout{.offsets = {-1, -1, -1}, .bytes = fmt.texel_size};
  int offset = 0;
  unsigned sampled = 0;
  for (int host = 0; host < fmt.num_components; ++host) {
    const int index = fmt.sample_order[host];
    const int bits = fmt.host_bits[host];
    if (index < 0 || index >= fmt.num_components || bits <= 0 || bits > 16 || (sampled & (1U << index)) != 0)
      return std::nullopt;
    sampled |= 1U << index;
    const int channel = index < plane.components ? plane.component_mapping[index] : PL_CHANNEL_NONE;
    if (channel >= 0 && channel < 3) {
      const auto semantic = static_cast<std::size_t>(channel);
      if (layout.offsets[semantic] >= 0 || (bits != 8 && bits != 10 && bits != 16) ||
          (layout.bits != 0 && layout.bits != bits) || fmt.component_depth[index] != bits)
        return std::nullopt;
      layout.bits = bits;
      layout.offsets[semantic] = offset;
    }
    offset += bits;
  }
  if (offset != static_cast<int>(fmt.texel_size * 8) || layout.offsets[0] < 0 || layout.offsets[1] < 0 ||
      layout.offsets[2] < 0)
    return std::nullopt;
  return layout;
}

// Expansion injective des codes écran 8/10/16 bits vers la profondeur PPM déclarée.
// Le caller impose 16 bits pour PQ et pour tout écran à plus de 8 bits.
inline std::vector<std::uint8_t> presented_raster(std::span<const std::uint8_t> pixels,
                                                  const PresentedLayout& layout, bool ppm16) {
  const std::uint32_t input_max = (1U << layout.bits) - 1;
  const std::uint32_t output_max = ppm16 ? 65535U : 255U;
  std::vector<std::uint8_t> raster;
  raster.reserve(pixels.size() / layout.bytes * (ppm16 ? 6U : 3U));
  for (std::size_t i = 0; i + layout.bytes <= pixels.size(); i += layout.bytes) {
    std::uint64_t texel = 0;
    for (std::size_t b = 0; b < layout.bytes; ++b)
      texel |= static_cast<std::uint64_t>(pixels[i + b]) << (8 * b);
    for (const int offset : layout.offsets) {
      const auto code = static_cast<std::uint32_t>((texel >> offset) & input_max);
      const std::uint32_t scaled = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(code) * output_max + input_max / 2) / input_max);
      if (ppm16) raster.push_back(static_cast<std::uint8_t>(scaled >> 8));
      raster.push_back(static_cast<std::uint8_t>(scaled & 255U));
    }
  }
  return raster;
}

}  // namespace kirari::app::play
