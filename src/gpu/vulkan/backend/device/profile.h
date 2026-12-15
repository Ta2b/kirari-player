// Profil d'un appareil pour le moteur de réseaux : famille, pilote, unités matricielles et ce
// que les noyaux peuvent y faire (net::Target), plus la clé des caches (autotuner, artefacts).
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "gpu/vulkan/backend/device/family.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/compute/context.h"

namespace kirari::gpu::vk {

struct DeviceProfile {
  GpuFamily family = GpuFamily::Unknown;
  DriverKind driver = DriverKind::Other;
  // Produit float16 × float16 + float32 en 16 × 16 × 16 par sous-groupe, activé sur le VkDevice.
  bool matrix_hardware = false;
  bool matrix_allowed = false;   // famille et pilote hors de la liste d'exclusion (matrix_units_excluded)
  bool matrix_unlisted = false;  // famille inconnue : proposées sans être en tête (matrix_units_unlisted)
  std::string matrix_shapes;     // tuiles annoncées par le pilote (« 16×16×16 f16→f32, … »), ou vide
  net::Target target;
  // « 10de:2782:NVIDIA:615.78.08:9a13a200 » : constructeur, appareil, nom, version lisible et
  // driverVersion du pilote. Les artefacts y sont liés : refaits à chaque pilote, ce qui coûte
  // peu tant que l'autotuner retrouve ses mesures.
  std::string key;
  // « 10de:2782:NVIDIA » : la même carte sous le même pilote, d'une version à l'autre. Les mesures
  // de l'autotuner y sont liées ; driver_build dit sous quelle version chacune a été vérifiée.
  std::string stable_key;
  std::string driver_build;  // « 615.78.08:9a13a200 »
};

// La carte vue sans matrices coopératives (kTrialVkNoMatrix) : cibles et clés à part.
void drop_matrices(DeviceProfile& profile);
// La variante coopmat_m8 retirée (sans --vk-coopmat-m8, Q11), là où la carte l'offrait : cible et clés à
// part, pour qu'un artefact construit avec elle ne serve plus. Rend vrai s'il a été retiré.
bool drop_matrix_m8(DeviceProfile& profile);
// Les poids des variantes coopmat et cN_wino en colonnes (kTrialVkWeightsColumns), là seulement où la famille
// s'y prête (matrix_b_columns_suited) : cible et clés à part. Rend vrai s'il a été posé.
bool allow_weights_columns(DeviceProfile& profile);
// Un essai de l'abaissement (Target::tile_weights, wino_cn, store16) posé : cible, et
// clés suffixées de « :<suffix> » (artefacts et cache de l'autotuner à part, la table de la famille reste).
void set_lowering_trial(DeviceProfile& profile, bool net::Target::* flag, std::string_view suffix);
// Les recettes de l'abaissement (docs/moteurs.md), sur matrices coopératives seulement, clés à part de celles
// d'avant (artefacts et cache de l'autotuner ne se mêlent pas) : écritures de 16 octets et poids par tuiles
// partout (même sortie au bit près) ; cN_wino d'abord sur NVIDIA seulement, la seule famille mesurée (ABBA
// sur RTX 4070 Ti : SPAN b5f48 −6 %, TemporalFix −11 %, DistilDRBA −5 %), sauf à 64 canaux (tune/deduced.h).
// Le lecteur les pose toujours (VulkanBackend::take_trials) ; un banc hors du lecteur aussi, pour choisir
// comme lui.
void take_lowering_recipes(DeviceProfile& profile);
// Les Conv en produits float16 par paires (Target::f16_dot2), avec le calcul en float16 : là où l'appareil a
// activé VK_VALVE_shader_mixed_float_dot_product (extension), ou en GLSL ordinaire (glsl, sous le pilote AMD,
// forcé par KIRARI_AB_VK_F16_DOT2=1). Faux et rien de posé sans calcul float16 ni l'un ni l'autre. Le défaut
// du lecteur (glsl faux) vaut aussi pour un banc.
bool take_f16_dot2(DeviceProfile& profile, bool extension, bool glsl = false);
// Les sommes float16 du noyau direct en fp16 empaqueté vidées tous les channels canaux (16, 32 ou 64,
// variable de banc KIRARI_AB_VK_F16P_FLUSH) : cible et clés à part.
void set_f16p_flush(DeviceProfile& profile, std::uint32_t channels);
// Les paquets de canaux des tuiles à halo plafonnés (16 ou 32, variable de banc KIRARI_AB_VK_HALO_KC) ; clés
// inchangées : un banc à cache neuf.
void set_halo_kc_max(DeviceProfile& profile, std::uint32_t channels);

DeviceProfile profile_device(const VkContext& context);

// Les tuiles de produits par sous-groupe qu'annonce le pilote
// (vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) et dont un noyau se sert : 16 × 16 × 16 à sommes en
// float (net_conv_coopmat.glsl) ou en float16 (_acc16), FP8 et INT8 en 16 × 16 × 16, et 8 × 16 × 16 à sommes
// en float (_m8).
struct MatrixTiles {
  bool f32_sums = false;
  bool f16_sums = false;
  bool f8_e4m3 = false;  // FP8 E4M3 × E4M3 → float32 (VK_EXT_shader_float8) : RDNA 4, Blackwell
  bool s8 = false;       // INT8 × INT8 → int32 : RDNA 3 et 4, GeForce ; pas les Arc (M = 8)
  // float16 × float16 → float32 en 8 × 16 × 16 (M = 8) : Intel Xe2 sous ANV. Les Arc A (DG2) y annoncent
  // 8 × 8 × 16 (N = 8), qu'aucun noyau ne tuile.
  bool m8_f32_sums = false;
  std::string shapes;  // toutes celles du pilote, pour le journal
};
MatrixTiles matrix_tiles(std::span<const VkCooperativeMatrixPropertiesKHR> properties);

}  // namespace kirari::gpu::vk
