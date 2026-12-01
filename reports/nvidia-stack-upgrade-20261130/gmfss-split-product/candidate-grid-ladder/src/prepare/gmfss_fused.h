// La fusion de GMFSS Fortuna Union coupée pour les noyaux natifs (--gmfss-native, docs/gmfss-natif.md) : son
// IFNet (half0, half1, time → l'image de l'IFNet) extrait en un petit modèle que TensorRT construit, le
// GridNet refait par les noyaux CUDA avec les poids de la fusion entière. La fusion entière reste construite
// : elle est la référence de l'essai au chargement et le repli quand le natif est écarté.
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
#include "prepare/identity.h"
#include "prepare/rife_native.h"

namespace kirari::prepare {

// Le manifeste (« .gmfssfused ») que le backend lit pour construire et charger la fusion native : la taille
// de la fusion (la moitié des plans remplis), puis ses deux fichiers dans le dossier du manifeste, la fusion
// entière et l'IFNet, avec leurs tailles et leurs SHA-256.
inline constexpr std::string_view kGmfssFusedExtension = ".gmfssfused";

// Seule la fusion 1920 × 1152 t2 a reproduit le gonflement à froid sur RTX 4070 Ti/Linux.
// La 11.3 est qualifiée ; le candidat exact 11.5 doit repasser les contrôles avant publication.
inline constexpr std::string_view kGmfssFusion1080T2Sha =
    "76b14e6b8fc49cc12b914f82bc8accfbc5ff0abc684b902ec056e762c1320f9e";
constexpr bool gmfss_fusion_needs_prewarm(std::string_view sha, const TrtRuntime& runtime,
                                          const CudaDevice& device, int loaded_build) {
#if defined(__linux__)
  constexpr bool qualified_os = true;
#else
  constexpr bool qualified_os = false;
#endif
  return qualified_os && sha == kGmfssFusion1080T2Sha && prewarm_runtime_candidate(runtime, loaded_build) &&
         device.name == "NVIDIA GeForce RTX 4070 Ti" && device.sm_major == 8 && device.sm_minor == 9;
}

struct GmfssFusedManifest {
  int height = 0;
  int width = 0;
  std::vector<std::string> pieces;  // la fusion entière, puis l'IFNet
  std::vector<std::uint64_t> sizes;
  std::vector<std::string> digests;
};

std::string format_gmfss_manifest(const GmfssFusedManifest& manifest);
// Refus : FieldOutOfRange (champ absent ou inconnu, taille hors des multiples de 32, morceaux en nombre).
std::expected<GmfssFusedManifest, Refusal> parse_gmfss_manifest(std::string_view text);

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

// Dérivation distincte de natif1 : sortie statique, identité du seul IFNet 1080p t2 qualifiable.
std::expected<std::filesystem::path, Refusal> derive_gmfss_ifnet115(
    const std::filesystem::path& manifest_path, const GmfssFusedManifest& manifest);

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

}  // namespace kirari::prepare
