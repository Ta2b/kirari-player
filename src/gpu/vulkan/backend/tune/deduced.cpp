// Le choix déduit d'une couche sans mesure ni table (tune/deduced.h).
#include "gpu/vulkan/backend/tune/deduced.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/tune/presets.h"

namespace kirari::gpu::vk::net {

namespace {

// Sans matrices : pixels de sortie (lot compris) et canaux d'entrée au-delà desquels le direct prend quatre
// pixels par invocation, et pixels en deçà desquels Winograd passe avant le direct.
constexpr std::uint64_t kDirectFourPixelsMin = 512ULL * 512ULL;
constexpr std::uint32_t kDirectFourPixelsMinChannels = 64;
constexpr std::uint64_t kWinogradMaxPixels = 128ULL * 128ULL;
// Conv par tuiles : canaux d'entrée au moins (64 jusqu'à kTiledSplitMaxPixels pixels de sortie, les seuls
// mesurés), tranches de K jusque-là, seize quads au-delà de kTiledMidMaxPixels pour 48 canaux de sortie au
// moins.
constexpr std::uint32_t kTiledMinChannels = 32;
constexpr std::uint32_t kTiledSmallMinChannels = 64;
constexpr std::uint64_t kTiledSplitMaxPixels = 32ULL * 32ULL;
constexpr std::uint64_t kTiledMidMaxPixels = 240ULL * 136ULL;
constexpr std::uint32_t kTiledWideMinOutputs = 48;
// Moins d'un quad de canaux de sortie (la confiance de TemporalFix, 32 → 1) : ni tuiles, qui en calculent
// au moins 16, ni quatre pixels par invocation au direct en sommes float.
constexpr std::uint32_t kOneQuadOutputs = 4;
constexpr std::uint32_t kMatrixSmallMinChannels = 64;
constexpr std::uint32_t kHaloSplitMinChannels = 128;
// Au plus 128 canaux en 60 × 34 : 192 canaux en 60 × 34 (RIFE 4.25, bloc 0 en 1080p) y perdent, 0,512 →
// 0,650 ms pour neuf couches en lecture ; 192 en 30 × 17 et 128 en 60 × 34 y gagnent.
constexpr std::uint64_t kHaloSplitMaxElements = std::uint64_t{1} << 18;
constexpr std::uint32_t kMatrixBigMinChannels = 16;
constexpr std::uint64_t kHaloTileMinPixels = std::uint64_t{1} << 14;
constexpr std::uint64_t kHaloTileMaxPixels = std::uint64_t{1} << 18;
constexpr std::uint32_t kStridedHaloMinChannels = 48;

const KernelChoice* find(std::span<const KernelChoice> candidates, std::string_view variant,
                         std::span<const std::uint32_t> tuning) {
  const auto it = std::ranges::find_if(candidates, [&](const KernelChoice& c) {
    return c.variant == variant && std::ranges::equal(c.tuning, tuning);
  });
  return it == candidates.end() ? nullptr : &*it;
}

}  // namespace

const KernelChoice* small_halo_split(const Target& target, std::span<const KernelChoice> candidates,
                                     std::uint64_t pixels, std::uint32_t channels) {
  if (!target.matrix_units || pixels == 0 || pixels > detail::kMatrixSplitMaxPixels ||
      channels < kHaloSplitMinChannels || pixels * channels > kHaloSplitMaxElements)
    return nullptr;
  return find(candidates, "coopmat", std::array<std::uint32_t, 6>{1, 4, 0, 0, 1, 2});
}

// Huit lignes de 16 pixels par groupe, la fenêtre de KC canaux copiée une fois pour les neuf prises : les
// tuiles 2D des noyaux CUDA de RIFE (conv_kernel, resident_residual_kernel, 32 × 8 pixels). RIFE 4.25 en
// 1080p, RTX 4070 Ti, avec matrices, variante forcée dans le réseau, un passage profilé par variante : 3 × 3
// 64 → 64 en 136 × 240 (bloc 3) 65 → 44 µs, 32 → 32 en 272 × 480 (bloc 4) 49 → 40 µs, 4,214 → 3,995 ms par
// image (4.22 lite 4,190 → 4,001) ; les autres tuiles à halo, de 42 à 80 µs. Au-delà de 2^18 pixels, la règle
// des grandes grilles reste : TemporalFix (lots de 6 en 272 × 480 et 544 × 960) y perdait 1,7 % en taille
// pleine (12,594 → 12,814 ms) et 2,6 % en demi-taille, ses 3 × 3 de 32 canaux de 0,934 à 1,035 ms.
const KernelChoice* halo_tile(const Target& target, std::span<const KernelChoice> candidates,
                              std::uint64_t pixels, std::uint32_t channels) {
  if (!target.matrix_units || pixels < kHaloTileMinPixels || pixels > kHaloTileMaxPixels ||
      channels < kMatrixBigMinChannels)
    return nullptr;
  return find(candidates, "coopmat", std::array<std::uint32_t, 8>{2, 4, 0, 0, 1, 0, 1, 1});
}

// Les têtes de bloc de RIFE et de DistilDRBA (3 × 3 de pas 2) : la tuile d'entrée et son halo une fois par
// paquet de canaux, comme les noyaux CUDA (gpu/nvidia/kernels/conv/conv.cuh, quatre warps sur quatre lignes),
// plutôt qu'une copie de A par prise. En 1080p, RTX 4070 Ti, profil par dispatch, dans le réseau, choix
// d'avant contre tuiles à halo (µs) : RIFE 4.25, 64 → 128 en 34 × 60, 31,7 → 12,3, et 48 → 96 en 68 × 120,
// 30,7 → 19,5 ; DistilDRBA, de 48 à 109 canaux d'entrée jusqu'à 68 × 120, 16,4 → 8,2, 18,4 → 12,3, 30,4 →
// 22,4, 29,7 → 12,3, 28,6 → 23,6 (instant seul −4 à −5 %). Elles perdaient sous 48 canaux (RIFE, 15 → 96, 8,7
// → 11,9) et dès 2^14 pixels (28 → 48 et 32 → 64 en 136 × 240, 23,0 → 25,9 et 29,2 → 35,4 ; TemporalFix,
// lots de 6, jusqu'à 36,9 → 50,2) : le choix d'avant y reste. 96 → 192 en 34 × 60 (RIFE, bloc 0) y perd peu,
// 20,5 → 22,5, et y gagne en 17 × 30 (DistilDRBA).
const KernelChoice* strided_halo(const Target& target, std::span<const KernelChoice> candidates,
                                 std::uint64_t pixels, std::uint32_t channels) {
  if (!target.matrix_units || pixels == 0 || pixels >= kHaloTileMinPixels ||
      channels < kStridedHaloMinChannels)
    return nullptr;
  if (const KernelChoice* c = find(candidates, "coopmat", std::array<std::uint32_t, 6>{1, 4, 0, 0, 1, 2}))
    return c;
  return find(candidates, "coopmat", std::array<std::uint32_t, 5>{1, 4, 0, 0, 1});
}

namespace {

// Matrices coopératives : petite grille, puis grande grille ; nullptr hors de leurs règles. En pas 2, les
// tuiles à halo de pas 2 seules, puis la règle des petites grilles.
const KernelChoice* matrix_choice(const Target& target, std::span<const KernelChoice> candidates,
                                  std::uint64_t pixels, std::uint32_t channels, std::uint32_t stride) {
  // Matrices coopératives sur une petite grille (au plus detail::kMatrixSplitMaxPixels pixels de sortie, 64
  // canaux d'entrée au moins) : deux tuiles de M, deux sous-groupes, deux tuiles de sortie par groupe, plutôt
  // que la découpe de K en tête. DistilDRBA en 1080p, porte stricte, RTX 4070 Ti
  // ([.drba_fused_banc], µs par couche) : 192 → 192 en 30 × 17, 68 → 33 ; 128 → 128 en 60 × 34, 45 → 27 ; 96
  // → 96 en 120 × 68, 87 → 31 ; le réseau 2,53 → 2,07 ms à instant seul, RIFE 4.25 fusionné 6,57 → 5,83 ms.
  // Chaîne TemporalFix + SPAN + RIFE en lecture, cache neuf : inchangée (RIFE 7,05 → 6,91 ms).
  // À partir de 128 canaux sur une très petite image (kHaloSplitMaxElements), le schéma des noyaux « resident
  // » de DistilDRBA en CUDA : une ligne de 16 pixels par sous-groupe, quatre sous-groupes, la fenêtre entière
  // en mémoire partagée, deux groupes par tuile de pixels qui se partagent les canaux de sortie (grille plus
  // pleine). DistilDRBA en 1080p, RTX 4070 Ti, en lecture, cache neuf, ABBA de huit passes
  // : 2,25 → 1,99 ms (corps 128 → 128 en 60 × 34 et 192 → 192 en 30 × 17, 0,385 et 0,321 → 0,356 et 0,223 ms
  // pour neuf) ; banc [.drba_fused_banc] 2,13 → 1,56 ms à instant seul.
  if (stride > 1) {
    if (const KernelChoice* c = strided_halo(target, candidates, pixels, channels)) return c;
  } else {
    if (const KernelChoice* c = small_halo_split(target, candidates, pixels, channels)) return c;
    if (const KernelChoice* c = halo_tile(target, candidates, pixels, channels)) return c;
  }
  if (target.matrix_units && pixels != 0 && pixels <= detail::kMatrixSplitMaxPixels &&
      channels >= kMatrixSmallMinChannels) {
    if (const KernelChoice* c = find(candidates, "coopmat", std::array<std::uint32_t, 6>{2, 2, 0, 0, 0, 2}))
      return c;
  }
  // En pas 2, les tuiles à halo des grandes grilles ne sont pas mesurées : la suite d'avant (aucune).
  if (stride > 1) return nullptr;
  // Matrices sur une grande grille (au-delà de detail::kMatrixSplitMaxPixels pixels de sortie, 16 canaux
  // d'entrée au moins) : tuiles à halo (la fenêtre de KC canaux copiée une fois pour les KH × KW prises),
  // quatre tuiles de M, huit sous-groupes et sommes float16 quand elles sont permises, sinon une tuile,
  // quatre sous-groupes et l'épilogue en registres. TemporalFix s2 en 1080p, hors de la table Ada, RTX 4070
  // Ti, en lecture, cache neuf : 3 × 3 de 25 et 32 à 32 canaux en 6 × 960 × 540, 3,00 et
  // 1,90 (cN_wino) → 1,43 et 1,41 ms ; 32 → 1, 1,53 (tuiles sans matrices) → 0,94 ms ; fenêtre 14,85 → 12,2
  // ms.
  // Sur RDNA 3 (Target::matrix_f16_sums_wide), la même tuile en sommes float : une tuile de sommes float16 y
  // prend 8 VGPR comme en float (GPUOpen, « How to accelerate AI applications on RDNA 3 using WMMA ») et
  // aucun débit n'y est annoncé à part pour elles (déduit, non mesuré), mais ACO déverse 181 VGPR à 64
  // canaux, 41 à 48 et 70 sur la 2 × 2 de 32 à 52 canaux de RIFE, contre aucun en sommes float (navi31 et
  // gfx1150, Mesa 25.2.8, appareil nul, [.isa_audit_candidats]). RDNA 4 ne déverse pas : inchangé.
  if (target.matrix_units && pixels > detail::kMatrixSplitMaxPixels && channels >= kMatrixBigMinChannels) {
    using T = std::array<std::uint32_t, 8>;
    if (target.matrix_f16_sums_wide) {
      if (const KernelChoice* c = find(candidates, "coopmat", T{4, 8, 0, 0, 1, 0, 1, 1})) return c;
    }
    if (const KernelChoice* c = find(candidates, "coopmat_acc16", T{4, 8, 0, 0, 1, 0, 1, 1})) return c;
    if (const KernelChoice* c = find(candidates, "coopmat", T{1, 4, 0, 1, 1, 0, 1, 1})) return c;
  }
  return nullptr;
}

const KernelChoice* tiled_choice(std::span<const KernelChoice> candidates, std::uint64_t pixels,
                                 std::uint32_t channels, std::uint32_t outputs) {
  // Conv par tuiles en mémoire partagée (net_conv.glsl, KIRARI_CONV_TILED, sommes en float). Mesuré sans
  // matrices (RTX 4070 Ti en --vk-no-matrix, contre le Winograd et le direct d'avant).
  // Petites grilles, DistilDRBA en 1080p ([.drba_fused_banc], porte stricte, µs par couche) : 192 → 192 en 30
  // × 17, 107 → 40 à quatre quads et huit tranches de K ; 128 → 128 en 60 × 34, 145 → 62 à huit quads sur 128
  // invocations ; 96 → 96 en 120 × 68, 215 → 92 ; ConvTranspose des fins de bloc, 103 → 38, 149 → 81, 420 →
  // 190. Grandes grilles, chaîne TemporalFix + SPAN + RIFE 4.25 en lecture (cache neuf, ms par passe) : deux
  // quads par invocation ; SPAN, 64 canaux en 960 × 540, 110,1 → 77,2 à seize quads (81,6 à huit) ;
  // TemporalFix, 32 canaux, 25,4 → 22,8 à huit (24,9 à seize) ; RIFE, bloc fin de 32 canaux en 480 × 272,
  // 11,8 → 10,7. Le banc d'une couche seule ([.drba_corps_banc], écarté) les donnait deux fois plus lentes
  // qu'au moteur. Non mesuré sur Intel.
  // Les 1 × 1 y comptent leurs canaux (deduced_choice, pointwise_channels). TemporalFix en fenêtre 1080p,
  // même carte, en lecture, profil par dispatch, choix déduits contre autotune : 48 → 48 en 6 × 240 × 135,
  // 0,86 ms au direct contre 0,084 aux tuiles ; 64 → 64 en 6 × 120 × 68, 0,093 contre 0,026 ; la fenêtre 19,4
  // ms au déduit contre 14,55 à l'autotune, l'écart presque tout dans ces 1 × 1. L'autotune RDNA 2 (RX 6500,
  // RADV) les prend aussi : 48 → 48 en 6 × 120 × 68 à 16,128,2,0,1, ce choix-ci, et 64 → 64 en 6 × 60 × 34 à
  // 8,64,1,0,1 (8,128,1,0,1 ici). SPAN (1 × 1 de 48 à 256 canaux en 960 × 540) : déduit, non mesuré.
  // Sur une grille moyenne, dès 32 canaux : les autotunes les y prennent là où le déduit gardait le direct.
  // RX 6500 (RADV, rc.46) : 48 → 96 en 120 × 68 (bloc 2 de DistilDRBA et de RIFE) à 12,64,3,0,1, 8,128,1,0,1
  // troisième, le direct hors des trois premiers ; 32 → 64 en 6 × 60 × 34 (TemporalFix) et en 240 × 136
  // (RIFE 4.25) à 16,64,4,0,1 ; 48 → 96 en 6 × 30 × 17 à 16,256,1,0,1,2. RTX 4070 Ti en --vk-no-matrix, en
  // lecture : les mêmes sorties (96 canaux en 120 × 68, 64 en 240 × 136) aux tuiles à l'autotune, environ
  // 0,15 ms en tout avec deux couches de moins de 32 canaux. Les parties fixes des têtes de DistilDRBA
  // (net/head_split.h, 48 canaux), sans rang de table, y passent aussi : déduit, non mesuré.
  // Pas sous un quad de sorties : 32 → 1 en 6 × 960 × 540 (TemporalFix, confiance), 1,16 ms aux tuiles contre
  // 0,65 en Winograd à l'autotune (RTX 4070 Ti en --vk-no-matrix, en lecture) ; en 6 × 480 × 270, l'autotune
  // de la RX 6500 ne met que le direct dans ses trois premiers. Les sorties sont celles de la Conv avant un
  // DepthToSpace fondu : la dernière couche de SPAN (48, puis 3 canaux en 4K) prend seize quads, comme toute
  // couche de 48 sorties (déduit, non mesuré).
  const bool outputs_fill = outputs == 0 || outputs >= kOneQuadOutputs;
  if (pixels != 0 && channels >= kTiledMinChannels && outputs_fill) {
    std::array<std::uint32_t, 5> tiled{};
    if (pixels > kTiledMidMaxPixels)
      tiled = outputs >= kTiledWideMinOutputs ? std::array<std::uint32_t, 5>{16, 128, 2, 0, 1}
                                              : std::array<std::uint32_t, 5>{8, 128, 2, 0, 1};
    else if (pixels > kTiledSplitMaxPixels)
      tiled = {8, 128, 1, 0, 1};
    else if (channels >= kTiledSmallMinChannels)
      tiled = {4, 64, 1, 0, 8};
    if (const KernelChoice* c = find(candidates, "tiled", tiled)) return c;
  }
  return nullptr;
}

// Le direct (fp16 empaqueté, puis en sommes float), puis Winograd ; nullptr sans aucun.
const KernelChoice* direct_choice(const Target& target, std::span<const KernelChoice> candidates,
                                  std::uint64_t pixels, std::uint32_t channels, std::uint32_t outputs) {
  const auto direct = std::ranges::find(candidates, std::string_view("direct"), &KernelChoice::variant);
  const std::uint32_t quads = direct != candidates.end() && !direct->tuning.empty() ? direct->tuning[0] : 0;
  // Le direct en fp16 empaqueté aux quads du défaut (premier direct), 64 invocations.
  const auto packed_direct = [&](std::uint32_t pixels_per_invocation) -> const KernelChoice* {
    if (quads == 0) return nullptr;
    if (pixels_per_invocation == 1)
      return find(candidates, "direct_f16p", std::array<std::uint32_t, 2>{quads, 64});
    return find(candidates, "direct_f16p", std::array<std::uint32_t, 3>{quads, 64, pixels_per_invocation});
  };
  // Mesuré sans matrices (RTX 4070 Ti en --vk-no-matrix, banc [.wino_tuiles_banc], µs ;
  // direct_f16p à 1, 2 et 4 pixels, winograd_f16p) : 3 × 3 64 → 64 en 540 × 960, 3 904, 8 004, 2 670, 4 442 ;
  // 32 → 32 en 540 × 960, 634, 2 156, 654, 1 441 ; 64 → 64 en 136 × 240, 228, 599, 457, 935 ; 128 → 128 en
  // 68 × 120, 433, 1 175, 3 226, 212. Deux pixels rangent leurs sommes en mémoire locale sur NVIDIA (160
  // octets, KIRARI_AB_VK_PIPELINE_STATS) : jamais en tête. Dérouler les boucles de net_conv.glsl l'évite mais
  // ralentit SPAN sans matrices de 2,5 % (101,5 → 104,2 ms) : écarté. Winograd ne garde que les petites
  // grilles. Les 1 × 1 (canaux non transmis ici) gardent un pixel : 256 → 64 en 540 × 960, 3 724 µs à un
  // pixel et quatre quads contre 10 404 à quatre pixels ; 64 → 64, 786 contre 1 723 à deux. Non mesuré sur
  // RDNA 2 ni Intel.
  if (pixels > kDirectFourPixelsMin && channels >= kDirectFourPixelsMinChannels) {
    if (const KernelChoice* c = packed_direct(4)) return c;
  }
  if (pixels > kWinogradMaxPixels) {
    // Huit quads, proposés pour les 1 × 1 seulement (lower_conv.cpp) : 256 → 64 en 540 × 960, 1 745 µs contre
    // 3 724 à quatre ; 64 → 64, 478 contre 786.
    if (const KernelChoice* c = find(candidates, "direct_f16p", std::array<std::uint32_t, 2>{8, 64}))
      return c;
    if (const KernelChoice* c = packed_direct(1)) return c;
    // Sous un quad de sorties, un pixel en sommes float aussi : 32 → 1 en 6 × 480 × 270, les trois premiers
    // de l'autotune de la RX 6500 à un pixel (1,64,1,32, puis 1,128,1,32 et 1,64 à 1,074) ; ACO (navi21,
    // Mesa 26.3.1) y estime quatre pixels deux fois plus chers, les tuiles six fois. Déduit sur NVIDIA.
    if (outputs != 0 && outputs < kOneQuadOutputs && quads != 0) {
      if (const KernelChoice* c = find(candidates, "direct", std::array<std::uint32_t, 2>{quads, 64}))
        return c;
    }
    // Sommes en float seulement (vérification décochée, porte stricte) : une 1 × 1 à huit quads, une 3 × 3 à
    // quatre pixels quand ses jumeaux float existent (net/conv_float_twins.h ; même banc, µs : 64 → 64 en
    // 540 × 960, 2 853 contre 5 003 à un pixel ; 32 → 32, 759 contre 1 098 ; 64 → 64 en 136 × 240, 207 contre
    // 374), sinon le direct à quatre quads, 64 invocations (5 463 contre 5 076 µs à Winograd, 1 063 contre
    // 1 368, 336 contre 941).
    if (const KernelChoice* c = find(candidates, "direct", std::array<std::uint32_t, 2>{8, 64})) return c;
    // Deux pixels sur Intel Gen12, où quatre débordent (Target::direct_two_pixels ; compilé, non mesuré).
    if (channels > 0 && quads != 0) {
      const std::uint32_t per_invocation = target.direct_two_pixels ? 2 : 4;
      if (const KernelChoice* c =
              find(candidates, "direct", std::array<std::uint32_t, 3>{quads, 64, per_invocation}))
        return c;
    }
    if (const KernelChoice* c = find(candidates, "direct", std::array<std::uint32_t, 2>{4, 64})) return c;
    if (direct != candidates.end()) return &*direct;
  }
  // Winograd F(2×2, 3×3) : ses candidats n'existent que pour une conv 3 × 3 qui s'y prête et sans unités
  // matricielles (lower_conv.cpp) ; un quad, 64 invocations, la taille de sous-groupe du pilote.
  const std::array<std::uint32_t, 2> wino{1, 64};
  if (const KernelChoice* c = find(candidates, "winograd_f16p", wino)) return c;
  if (const KernelChoice* c = find(candidates, "winograd", wino)) return c;
  if (const KernelChoice* c = packed_direct(1)) return c;
  return nullptr;
}

}  // namespace

const KernelChoice& deduced_choice(const Target& target, std::span<const KernelChoice> candidates,
                                   std::uint64_t pixels, std::uint32_t channels, std::uint32_t outputs,
                                   std::uint32_t pointwise_channels, std::uint32_t stride) {
  const KernelChoice& first = candidates.front();
  if (const KernelChoice* c = matrix_choice(target, candidates, pixels, channels, stride)) return *c;
  if (target.matrix_first && matrix_variant(first)) return first;
  const std::uint32_t tiled_channels = channels != 0 ? channels : pointwise_channels;
  if (const KernelChoice* c = tiled_choice(candidates, pixels, tiled_channels, outputs)) return *c;
  if (const KernelChoice* c = direct_choice(target, candidates, pixels, channels, outputs)) return *c;
  return first;
}

bool cn_wino_choice(const KernelChoice& choice) {
  const std::string_view v = choice.variant;
  return v.starts_with('c') && (v.ends_with("_wino") || v.ends_with("_wino_f32"));
}

// chosen rendu tel quel quand rien ne le remplace : chaque appelant passe un rang de table ou un candidat,
// jamais un temporaire.
// NOLINTBEGIN(bugprone-return-const-ref-from-parameter)
const KernelChoice& trial_choice(const Target& target, const KernelChoice& chosen,
                                 std::span<const KernelChoice> candidates, std::uint64_t pixels) {
  // Sur une grande grille, cN_wino en sommes float16 (porte de SPAN fondue) passe devant tout : SPAN b8f64,
  // RTX 4070 Ti, en lecture, vérification cochée : 15,5 ms en c64_wino contre 19,4 en
  // tuiles à halo coopmat_acc16 en 1080p, 3,65 contre 4,51 ms en 540p. En sommes float, à 64 canaux, le choix
  // reste. Sur une petite grille, où coopmat n'occupe pas la carte, c64_wino_f32 gagne (RIFE 4.25, bloc 3, 64
  // canaux à 136 × 240 : 0,051 ms contre 0,086 en coopmat_tb, profil par dispatch).
  const bool small_grid = pixels != 0 && pixels <= detail::kMatrixSplitMaxPixels;
  const bool halo = (chosen.variant == "coopmat" || chosen.variant == "coopmat_acc16") &&
                    chosen.tuning.size() > 4 && chosen.tuning[4] == 1;
  // Sur une grande grille, les tuiles à halo du choix déduit restent devant cN_wino en sommes float
  // (TemporalFix s2, 32 → 32 en 6 × 960 × 540 : 1,90 ms en c32_wino_f32 contre 1,41).
  if (target.wino_cn) {
    const auto eligible = [small_grid, halo](const KernelChoice& c) {
      if (!cn_wino_choice(c)) return false;
      const bool float_sums = c.variant.ends_with("_wino_f32");
      return small_grid || !float_sums || (!halo && !c.variant.starts_with("c64_"));
    };
    // Sur une grande grille, une paire de lignes et quatre parts de canaux d'abord : en 540p, c64_wino
    // 1,4 / 2,4 / 1,2 font 0,122 / 0,139 / 0,189 ms par couche de SPAN.
    const auto it = std::ranges::find_if(candidates, [&eligible](const KernelChoice& c) {
      return eligible(c) && std::ranges::equal(c.tuning, std::array<std::uint32_t, 2>{1, 4});
    });
    if (!small_grid && it != candidates.end()) return *it;
    const auto any = std::ranges::find_if(candidates, eligible);
    if (any != candidates.end()) return *any;
  }
  const bool coopmat = chosen.variant == "coopmat" || chosen.variant == "coopmat_acc16";
  // Huitième réglage à 1 : déjà par tuiles ; septième au-delà de 1 : découpe de K, sans jumeau par tuiles.
  if (!target.tile_weights || !coopmat || (chosen.tuning.size() > 7 && chosen.tuning[7] != 0) ||
      (chosen.tuning.size() > 6 && chosen.tuning[6] > 1))
    return chosen;
  KernelChoice twin = chosen;
  twin.tuning.resize(8, 0);
  twin.tuning[6] = 1;
  twin.tuning[7] = 1;
  const auto it = std::ranges::find(candidates, twin);
  return it == candidates.end() ? chosen : *it;
}
// NOLINTEND(bugprone-return-const-ref-from-parameter)

std::vector<KernelChoice> with_trials(const Target& target, std::span<const KernelChoice> ranks,
                                      std::span<const KernelChoice> candidates) {
  std::vector<KernelChoice> out;
  for (const KernelChoice& rank : ranks) {
    for (const KernelChoice* c : {&trial_choice(target, rank, candidates), &rank})
      if (!std::ranges::contains(out, *c)) out.push_back(*c);
  }
  return out;
}

}  // namespace kirari::gpu::vk::net
