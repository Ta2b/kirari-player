// La fusion de GMFSS Fortuna Union coupée pour les noyaux natifs (docs/moteurs.md) : son IFNet (half0,
// half1, time → l'image de l'IFNet) extrait en un petit modèle, que le backend CUDA relit en blocs
// (gmfss_ifnet_blocks), et le GridNet refait par les noyaux CUDA avec les poids de la fusion entière. Rien
// n'est construit : un refus fait passer GMFSS sur Vulkan (nets/gmfss/backend_fused.cpp).
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "onnx/rife_native.h"

namespace kirari::onnx {

// Le manifeste (« .gmfssfused ») que le backend lit pour construire et charger la fusion native : la taille
// de la fusion (la moitié des plans remplis), puis ses deux fichiers dans le dossier du manifeste, la fusion
// entière et l'IFNet, avec leurs tailles et leurs SHA-256.
inline constexpr std::string_view kGmfssFusedExtension = ".gmfssfused";

struct GmfssFusedManifest {
  int height = 0;
  int width = 0;
  std::vector<std::string> pieces;  // la fusion entière, puis l'IFNet
  std::vector<std::uint64_t> sizes;
  std::vector<std::string> digests;
};

// Les noyaux prennent une fusion dont les deux côtés sont des multiples de 32 (le quart du GridNet en entier
// de pixels, les plans remplis de GMFSS étant des multiples de 64), et au plus 4K : la fusion seule comme la
// paire (gmfss_pair_split.h).
constexpr bool gmfss_fusion_size_valid(int height, int width) {
  return height >= 32 && width >= 32 && height % 32 == 0 && width % 32 == 0 && height <= 2176 &&
         width <= 3840;
}

std::string format_gmfss_manifest(const GmfssFusedManifest& manifest);
// Refus : FieldOutOfRange (champ absent ou inconnu, taille hors des multiples de 32, morceaux en nombre).
std::expected<GmfssFusedManifest, Refusal> parse_gmfss_manifest(std::string_view text);
// Le manifeste du fichier path, lu puis analysé. Refus : FileUnreadable, ceux de parse_gmfss_manifest.
std::expected<GmfssFusedManifest, Refusal> load_gmfss_manifest(const std::filesystem::path& path);

bool is_gmfss_fused_manifest(const std::filesystem::path& path);

// L'image de l'IFNet dans la fusion, quel que soit son export : la deuxième des trois images du Concat que
// lit la première convolution du GridNet (residual_model_head0, après son PReLU) : [image0, IFNet, image1],
// tools/gmfss/gmfss_graph.py Fusion.grid. « rife » pour ifnet_rife.py, « /ifnet/Add_16_output_0 » pour
// export_gmfss.py. Refus : ceux de read_onnx_graph, FieldMissing (pas de GridNet d'union, ou pas ce Concat).
std::expected<std::string, Refusal> gmfss_ifnet_tensor(std::span<const std::byte> fusion);

// L'IFNet d'une fusion de height × width : half0 et half1 (1 × 3 × h × w), time (1 × 1 × 1 × 1) vers l'image
// de l'IFNet (gmfss_ifnet_tensor). Refus : ceux de gmfss_ifnet_tensor et d'extract_subgraph.
std::expected<std::vector<std::byte>, Refusal> gmfss_ifnet(std::span<const std::byte> fusion, int height,
                                                           int width);

// Les convolutions de l'IFNet d'origine de Fortuna Union, blocs 0 à 3 (réductions 8, 4, 2, 1).
// Dimensions de l'IFNet dérivé par gmfss_ifnet : celles des demi-images de la fusion.
// Chaque bloc va de sa première Conv à sa ConvTranspose, avant le PixelShuffle à 6 canaux.
using GmfssIfnetBlocks = std::array<std::vector<RifeNativeLayer>, 4>;
std::expected<GmfssIfnetBlocks, Refusal> gmfss_ifnet_blocks(std::span<const std::byte> ifnet, int height,
                                                            int width);

// Version de la dérivation : elle entre dans le nom des fichiers.
inline constexpr std::string_view kGmfssFusedDerivation = "natif1";

// L'IFNet et le manifeste de la fusion fusion (à forme fixe height × width), écrits à côté d'elle ; ce qui
// s'y trouve déjà et reste intact est gardé. Rend le chemin du manifeste. Refus : ModelUnreadable, ceux de
// gmfss_ifnet, FileUnwritable.
std::expected<std::filesystem::path, Refusal> derive_gmfss_fused(const std::filesystem::path& fusion,
                                                                 int height, int width);

// Le morceau piece du dossier dir (un manifeste « .gmfssfused » ou « .gmfsspair »), relu s'il a encore
// l'empreinte digest : le backend y lit les poids des réseaux natifs. Refus : ModelUnreadable (changé ou
// illisible), ceux de read_onnx_bytes.
std::expected<std::vector<std::byte>, Refusal> read_gmfss_piece(const std::filesystem::path& dir,
                                                                const std::string& piece,
                                                                const std::string& digest);

}  // namespace kirari::onnx
