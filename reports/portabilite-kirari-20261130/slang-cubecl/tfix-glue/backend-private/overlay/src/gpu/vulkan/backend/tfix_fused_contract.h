// Contrat du premier essai Vulkan, volontairement limité à S1 stock demi-1080p.
#pragma once

#include <algorithm>
#include <array>
#include <string_view>

#include "gpu/tensor.h"
#include "kernels/spec/tfix_fused.h"
#include "prepare/sha256.h"
#include "prepare/tfix_split.h"

namespace kirari::gpu::vk {

inline constexpr int kTfixVkHeight = 540, kTfixVkWidth = 960;
inline constexpr auto kTfixVkPacked = kernels::tfix_packed(kTfixVkHeight, kTfixVkWidth, true);
inline constexpr auto kTfixVkLayout = kernels::tfix_layout(kTfixVkHeight, kTfixVkWidth, true, false);
inline constexpr std::uint64_t kTfixVkConfBytes = 72ULL * kTfixVkHeight * kTfixVkWidth;
inline constexpr std::string_view kTfixVkKeyPrefix = "tfix-fused-vk-private1:";
inline constexpr std::array<std::string_view, 5> kTfixVkStockSha = {
    "81c54a34244c80a045e15bd2c6facfa4d65393187fca27886f057510fd3bbae8",
    "ed0cad860121f0968b4237ef2f50ce8e9763f14e3f1d6311de0bdfbaa44a5996",
    "63a4247e9edcbe959c5bc357e3a89223f23443d295d4fc84695784af46a37ca3",
    "b84a9575bd03c02e1b7eefd8d778023be9afafe8622e396c9466bd0964730b82",
    "192380f2f94c515aa94b4f2e1c4b9e52ae464a3eb3cf7e39196a5c175bc70fc8"};

inline Shape tfix_vk_image_shape() {
  return {{1, kernels::kTfixImage, 2 * kTfixVkHeight, 2 * kTfixVkWidth}};
}
inline Shape tfix_vk_packed_shape() {
  return {{1, kernels::tfix_packed_planes(kTfixVkHeight, kTfixVkWidth, true), 2 * kTfixVkHeight,
           2 * kTfixVkWidth}};
}
inline Shape tfix_vk_shape(int n, kernels::TfixDims d) {
  return {{n, d.channels, d.height, d.width}};
}
struct TfixVkPieceShape {
  Shape in, out;
};
inline TfixVkPieceShape tfix_vk_piece_shape(prepare::TfixRole role, std::size_t i) {
  if (role == prepare::TfixRole::Encoder)
    return {tfix_vk_shape(1, {kernels::kTfixImage, kTfixVkHeight, kTfixVkWidth}),
            tfix_vk_shape(1, {kernels::kTfixTraits, kTfixVkHeight, kTfixVkWidth})};
  if (i >= 3)
    return {tfix_vk_shape(kernels::kTfixSupports,
                          kernels::tfix_level(2, kTfixVkHeight, kTfixVkWidth, kernels::kTfixConf)),
            tfix_vk_shape(kernels::kTfixSupports, kernels::tfix_level(2, kTfixVkHeight, kTfixVkWidth, 1))};
  const auto b = static_cast<int>(i);
  return {tfix_vk_shape(kernels::kTfixSupports, kernels::tfix_block_x(b, kTfixVkHeight, kTfixVkWidth)),
          tfix_vk_shape(kernels::kTfixSupports, kernels::tfix_block_y(b, kTfixVkHeight, kTfixVkWidth))};
}
inline bool tfix_vk_stock(const prepare::TfixFusedManifest& m) {
  if (!m.half || m.height != kTfixVkHeight || m.width != kTfixVkWidth) return false;
  const bool encoder = m.role == prepare::TfixRole::Encoder;
  const std::size_t n = encoder ? 1 : 4;
  if (m.pieces.size() != n || m.sizes.size() != n || m.digests.size() != n) return false;
  for (std::size_t i = 0; i < n; ++i)
    if (m.sizes[i] == 0 || m.digests[i] != kTfixVkStockSha[encoder ? 0 : i + 1]) return false;
  return true;
}

inline std::string tfix_vk_cache_key(std::string_view manifest_sha, std::string_view device_profile,
                                     std::span<const std::string> artifacts,
                                     std::span<const std::string> shaders) {
  prepare::Sha256 sha;
  sha.text(kTfixVkKeyPrefix);
  sha.text(manifest_sha);
  sha.text(device_profile);
  sha.integer(artifacts.size());
  for (const auto& a : artifacts) sha.text(a);
  sha.integer(shaders.size());
  for (const auto& s : shaders) sha.text(s);
  return std::string(kTfixVkKeyPrefix) + sha.hex();
}

}  // namespace kirari::gpu::vk
