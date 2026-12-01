// Contrat du prototype Vulkan, volontairement limité aux trois niveaux stock demi-1080p.
#pragma once

#include <algorithm>
#include <array>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/tensor.h"
#include "kernels/spec/tfix_fused.h"
#include "prepare/sha256.h"
#include "prepare/tfix_split.h"

namespace kirari::gpu::vk {

inline constexpr int kTfixVkHeight = 540, kTfixVkWidth = 960;
inline constexpr auto kTfixVkPacked = kernels::tfix_packed(kTfixVkHeight, kTfixVkWidth, true);
inline constexpr auto kTfixVkLayout = kernels::tfix_layout(kTfixVkHeight, kTfixVkWidth, true, false);
inline constexpr std::uint64_t kTfixVkConfBytes = 72ULL * kTfixVkHeight * kTfixVkWidth;
// Le catalogue réseau du paquet public a des octets différents du build local, même pour les
// mêmes shader source. Il ne doit pas importer les cinq artefacts fixed/tuned de private3.
inline constexpr std::string_view kTfixVkKeyPrefix = "tfix-fused-vk-private4-public-stock:";
inline constexpr std::uint64_t kTfixVkSourceCap = 64ULL * 1024 * 1024;
inline constexpr std::uint64_t kTfixVkArtifactCap = 192ULL * 1024 * 1024;
inline constexpr std::uint64_t kTfixVkArtifactSetCap = 200ULL * 1024 * 1024;
// Une ligne par niveau (Light S1, Normal S2, Strong S3) ; ne jamais accepter les morceaux
// d'une fenêtre en recherchant chaque digest dans des lignes différentes.
inline constexpr std::array<std::array<std::string_view, 5>, 3> kTfixVkStockSha = {
    {{"81c54a34244c80a045e15bd2c6facfa4d65393187fca27886f057510fd3bbae8",
      "ed0cad860121f0968b4237ef2f50ce8e9763f14e3f1d6311de0bdfbaa44a5996",
      "63a4247e9edcbe959c5bc357e3a89223f23443d295d4fc84695784af46a37ca3",
      "b84a9575bd03c02e1b7eefd8d778023be9afafe8622e396c9466bd0964730b82",
      "192380f2f94c515aa94b4f2e1c4b9e52ae464a3eb3cf7e39196a5c175bc70fc8"},
     {"81b9da91d219dc1727e68fc1cf4133bbadfd53ba5c5ec51b1ff676d0373503ed",
      "c3aabeb584a4d3999142852ddb8b8cb26468ffe303f5e5c701aa0ca7397ad421",
      "3be3c0a1d9e6bf6a5665a01da454bbddd5ff33fa16ce202e5441d1d985d23ccb",
      "2ab3746e50167e6735be03302a8505c673d85803405d5a514bffc64658288a69",
      "00bac8e6db0c4411d60c0ade645a403a090c4580d77d1e6c6241ac9b1c9f60c9"},
     {"fdb7d3666564f8a83f8a051436751d40bc34090f439eeb20fae2dc3f1f6c5a19",
      "03d6acdde5aaef49c3fe82564263ff3f4f736348a018e6b85a400517a50b8727",
      "0c87165035b462cd71d7d29010cb9066f100a84290d51c0993c489826c3edd57",
      "1b98a3fc5020ec72fcf03e2db64eaae43589ad1cef42644236708ae83024ab73",
      "d418e1d5085d0987af874b2447120966566f9582b140dff46fa956e3dfce2adf"}}};
inline constexpr std::array<std::string_view, 3> kTfixVkSourcePrefix = {
    "90deed0d4b672c91", "9d6c7f6f3d63ebe5", "671aa090c89fa048"};
inline constexpr std::array<std::string_view, 5> kTfixVkPieceNames = {"encode", "bloc0", "bloc1", "bloc2",
                                                                      "conf"};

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
inline std::optional<std::size_t> tfix_vk_stock_level(const prepare::TfixFusedManifest& m) {
  if (!m.half || m.height != kTfixVkHeight || m.width != kTfixVkWidth) return std::nullopt;
  if (m.role != prepare::TfixRole::Encoder && m.role != prepare::TfixRole::Window) return std::nullopt;
  const bool encoder = m.role == prepare::TfixRole::Encoder;
  const std::size_t n = encoder ? 1 : 4;
  if (m.pieces.size() != n || m.sizes.size() != n || m.digests.size() != n) return std::nullopt;
  for (std::size_t level = 0; level < kTfixVkStockSha.size(); ++level) {
    bool exact = true;
    for (std::size_t i = 0; i < n; ++i)
      exact = exact && m.sizes[i] != 0 && m.digests[i] == kTfixVkStockSha[level][encoder ? 0 : i + 1];
    if (exact) return level;
  }
  return std::nullopt;
}
inline bool tfix_vk_stock(const prepare::TfixFusedManifest& m) {
  return tfix_vk_stock_level(m).has_value();
}

// derive_tfix_fused nomme les deux manifestes avec le préfixe SHA du même modèle source.
// Une vieille fenêtre valide S1 déplacée sous le nom S2 doit être refusée, même si tous
// ses propres octets restent valides. Les formes de tampon sont les mêmes aux trois niveaux.
inline bool tfix_vk_stock_identity(const prepare::TfixFusedManifest& m, std::string_view stem) {
  const auto level = tfix_vk_stock_level(m);
  if (!level) return false;
  const bool encoder = m.role == prepare::TfixRole::Encoder;
  std::string suffix = "-";
  suffix += prepare::kTfixFusedDerivation;
  suffix += encoder ? "-encoder-half-540x960-" : "-window-half-540x960-";
  suffix += kTfixVkSourcePrefix[*level];
  if (!stem.ends_with(suffix)) return false;
  for (std::size_t i = 0; i < m.pieces.size(); ++i) {
    std::string_view name = m.pieces[i];
    if (!name.starts_with(stem)) return false;
    name.remove_prefix(stem.size());
    if (!name.starts_with('-')) return false;
    name.remove_prefix(1);
    const auto piece = kTfixVkPieceNames[encoder ? 0 : i + 1];
    if (!name.starts_with(piece)) return false;
    name.remove_prefix(piece.size());
    if (name != ".onnx") return false;
  }
  return true;
}

inline std::string tfix_vk_piece_id(std::string_view stem, bool autotune) {
  return std::string(stem) + (autotune ? "-tfix-vk-private4-public-stock-tuned" : "-tfix-vk-private4-public-stock-fixed");
}

inline std::string tfix_vk_sha(std::span<const std::byte> bytes) {
  prepare::Sha256 sha;
  sha.update(bytes);
  return sha.hex();
}

// Lecture bornée des mêmes octets qui seront ensuite interprétés. Une longueur différente (même
// en cas de remplacement concurrent) ou un digest inattendu invalide la recette avant utilisation.
inline std::expected<std::vector<std::byte>, Refusal> tfix_vk_read(const std::filesystem::path& path,
                                                                   std::uint64_t cap,
                                                                   std::uint64_t expected_size = 0,
                                                                   std::string_view expected_sha = {}) {
  const auto bad = [] {
    return std::unexpected(
        Refusal{RefusalCode::CacheIo, "TemporalFix Vulkan : octets absents, hors borne ou différents"});
  };
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) return bad();
  const auto end = file.tellg();
  if (end <= 0 || static_cast<std::uint64_t>(end) > cap ||
      (expected_size != 0 && static_cast<std::uint64_t>(end) != expected_size))
    return bad();
  std::vector<std::byte> bytes(static_cast<std::size_t>(end));
  file.seekg(0);
  file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if (!file) return bad();
  if (file.peek() != std::char_traits<char>::eof() || file.bad()) return bad();
  if (!expected_sha.empty() && tfix_vk_sha(bytes) != expected_sha) return bad();
  return bytes;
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
