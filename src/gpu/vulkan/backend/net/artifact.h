// Artefact du moteur Vulkan : ce que build() écrit dans le dossier de cache et que load() relit.
// Format binaire versionné, petit-boutiste, terminé par une somme xxHash64 (core/xxh64.h) de tout ce qui
// précède : l'IR optimisée (tenseurs, constantes, nœuds et attributs), le choix de noyau de
// chaque nœud, les dispatchs (shaders, constantes de spécialisation, liaisons, push, groupes)
// et le hachage du SPIR-V de chaque shader utilisé. Un artefact d'une autre version du format,
// de l'abaissement ou des shaders est refusé au chargement : il se reconstruit.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/vulkan/backend/net/program.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// 2 : GridSampleAttrs::grid_nchw ; 3 : Dispatch::subgroup ; 4 : Epilogue::gate et space ;
// 5 : ConvAttrs::in_quant et out_quant (FP8 E4M3) ; 6 : porte de bout en bout à 1 % (P2.45), les artefacts
// passés à 10 % se reconstruisent ; 7 : porte à 0,5 dB (B45-01), les artefacts passés à 3 dB de perte se
// reconstruisent ; 8 : l'avis de précision réduite (ArtifactData::notice, C45-01), les artefacts d'avant se
// reconstruisent pour le recevoir ; 9 : une perte gardée au-dessus de 60 dB contre le float
// (kGateInvisibleDb), les artefacts repassés en sommes float par la seule règle des 0,5 dB se reconstruisent
// ; 10 : ConvAttrs::quant_grid et l'opération FakeQuantInt8 (INT8 sous Vulkan) ; 11 : les opérations de
// TemporalFix (CumSumAttrs, FillAttrs) et net_reduce.comp qui remplace net_reduce_mean.comp ; 12 : les
// grandes réductions en un groupe par sortie (net_reduce.comp, GROUP) ; 13 : la porte de SPAN fondue dans la
// 3 × 3 c64_wino qui la précède ; 14 : les grandes réductions de peu de sorties en deux étages
// (net_reduce.comp, GROUP 2 et 3) ; 15 : les phases d'une ConvTranspose et leur DepthToSpace en un passage
// (net_phase_space.comp) ; 16 : ArtCNN calculé en FP16 (net/build.cpp, demote_to_half) ; 17 : le FP8 retiré
// (ConvAttrs::quant_grid et l'opération FakeQuantE4M3 partent, les numéros d'opération suivants glissent) ;
// 18 : le choix déduit d'une coopmat sur une petite grille remplit la carte (net/conv_matrix.h,
// matrix_fill_first), les artefacts construits sur l'ancien choix se reconstruisent ; 19 : sans matrices,
// ConvTranspose en phases sur une grande entrée et tuiles de Winograd de toutes les lignes à la suite (un
// autre dispatch) ; c64_wino d'abord sur une petite grille et noyau direct d'abord sous 4 canaux de sortie
// (les tables, mesurées sur les variantes matricielles inchangées, gardent leur version d'abaissement) ; 20 :
// sans matrices, le choix déduit suit la taille de la grille (tune/deduced.h) ; 21 : quatre pixels
// par invocation sur une grande grille à 64 canaux et plus seulement ; 22 : jamais pour une 1 × 1 ; 23 : huit
// quads pour une 1 × 1 ; 24 : jumeaux en sommes float par défaut ; 25 :
// copie Nhwc16 d'entrée par paquets de huit canaux, jusqu'à 64 Mio ; 26 : Conv par tuiles sans matrices sur
// les petites grilles ; 27 : et sur les grandes ; 28 : coopmat
// 2,2,0,0,0,2 sur les petites grilles ; 29 : Conv par canal ; 30 : copie Nhwc16
// des entrées larges sans matrices ; 31 : tuiles à halo déduites sur les grandes grilles avec matrices ; 32 :
// tuiles à halo à canaux découpés sur les petites grilles ; 33 : cN_wino en sommes float16 devant les tuiles
// à halo sur les grandes grilles ; 34 : c96_wino_f32 à six parts d'abord ; 35 : sans matrices, les 1 × 1
// aux tuiles ; 36 : et dès 32 canaux sur une grille moyenne ; 37 : sous un quad de sorties, le direct à un
// pixel ; 38 : fin d'ArtCNN fondue (LumaChroma) ; 39 : somme xxHash64 ; 40 : choix déduits quand ceux de
// la table ratent la porte ; 41 : dernier morceau du RIFE fusionné sans sa ConvTranspose finale (sans
// matrices) ; 42 : tuiles à halo 2 × 4 des grilles de 2^14 à 2^18 pixels, devant les tables sous la porte
// stricte ; 43 : sortie des autres blocs rangée par phases, comme la lit la colle ; 44 : c96_wino à 16
// colonnes par groupe ; 45 : bloc 2 du DistilDRBA fusionné sans sa ConvTranspose finale (avec matrices) ; 46
// : blocs du RIFE fusionné sans leur ConvTranspose finale (avec matrices) ; 47 : tuiles à halo de pas 2 des
// têtes de bloc sur les petites grilles
inline constexpr std::uint32_t kArtifactVersion = 47;

struct ShaderHash {
  std::string shader;
  std::uint64_t hash = 0;  // FNV-1a 64 des mots SPIR-V
  friend bool operator==(const ShaderHash&, const ShaderHash&) = default;
};

struct ArtifactData {
  std::uint32_t lowering = 0;  // kLoweringVersion à la construction
  std::string model_id;
  std::string model_sha256;
  std::string device_key;  // DeviceProfile::key
  bool fp16 = true;        // précision demandée (ModelSpec::precision)
  lower::Graph graph;
  std::vector<KernelChoice> choices;  // un par nœud
  std::vector<Dispatch> dispatches;   // le programme sans ses blobs
  std::vector<ShaderHash> shaders;
  PrecisionNotice notice;  // la précision réduite gardée, montrée à l'écran à chaque lancement (C45-01)
};

std::uint64_t fnv1a(std::span<const std::byte> bytes, std::uint64_t hash = 0xCBF29CE484222325ULL);
std::uint64_t spirv_hash(std::span<const std::uint32_t> words);

std::vector<std::byte> serialize(const ArtifactData& data);

// Refus : HashMismatch (somme fausse), FormatVersion (autre version du format), CacheIo (octets
// tronqués ou valeur hors de son énumération). Dans tous les cas l'artefact se reconstruit.
std::expected<ArtifactData, Refusal> deserialize(std::span<const std::byte> bytes);

// Le tampon d'un artefact, lu sur ses premiers octets sans vérifier la somme : le format, et sous le format
// en cours l'abaissement et l'appareil (ArtifactData::device_key). Rien : pas un artefact, ou début tronqué.
struct ArtifactStamp {
  std::uint32_t version = 0;
  std::uint32_t lowering = 0;  // 0 hors du format en cours
  std::string device_key;      // vide hors du format en cours
};
std::optional<ArtifactStamp> read_stamp(std::span<const std::byte> head);

}  // namespace kirari::gpu::vk::net
