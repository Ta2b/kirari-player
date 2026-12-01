// La porte de banc D1 CRD : deux modèles livrés, une forme et une architecture qualifiées.
#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace kirari::gpu::cuda::rife_d1_crd {

constexpr bool requested(std::string_view choice, std::string_view manifest_stem, bool motion, int height,
                         int width, int major, int minor, int sms, bool qualified_os,
                         std::string_view device_name) {
  if (!qualified_os || device_name != "NVIDIA GeForce RTX 4070 Ti" || !motion || height != 1088 ||
      width != 1920 || major != 8 || minor != 9 || sms != 60)
    return false;
  // Le Lite reste un essai explicite jusqu'à sa qualification de chaîne.
  return ((choice.empty() || choice == "425") &&
          manifest_stem == "rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-motion") ||
         (choice == "422" && manifest_stem == "rife_v4.22_lite-fusion3-1088x1920-8b30b93ef8ab0b3c-motion");
}

constexpr bool selected_wide(bool native, bool glued, bool staged, bool hwc4) {
  return native && glued && !staged && hwc4;
}

// Une valeur demi finie promue en float garde exactement ses bits utiles, zéro signé compris.
inline bool exact_outputs(std::span<const float> stock, std::span<const float> candidate) {
  if (stock.empty() || stock.size() != candidate.size()) return false;
  for (std::size_t i = 0; i < stock.size(); ++i) {
    if (!std::isfinite(stock[i]) || !std::isfinite(candidate[i]) ||
        std::bit_cast<std::uint32_t>(stock[i]) != std::bit_cast<std::uint32_t>(candidate[i]))
      return false;
  }
  return true;
}

}  // namespace kirari::gpu::cuda::rife_d1_crd
