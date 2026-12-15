// Familles de GPU et liste d'autorisation des unités matricielles. La famille se déduit des
// identifiants PCI (constructeur, appareil), jamais du nom ; le pilote se lit dans
// VkPhysicalDeviceDriverProperties. Les unités matricielles ne servent que sur une famille
// et un pilote qualifiés : un pilote qui se trompe ne casse pas l'image.
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace kirari::gpu::vk {

enum class GpuFamily : std::uint8_t {
  Unknown,
  Software,      // lavapipe, SwiftShader : processeur
  NvidiaPascal,  // GTX 10 : float16 de calcul au 1/64, INT8 par dp4a
  NvidiaTuring,
  NvidiaAmpere,
  NvidiaAda,
  NvidiaBlackwell,
  AmdBeforeRdna3,
  AmdRdna3,
  AmdRdna4,
  IntelXeLp,   // Tiger Lake à Raptor Lake (UHD 770, Iris Xe), DG1
  IntelXeLpg,  // Meteor Lake et Arrow Lake (Arc intégré des Core Ultra 100 et 200)
  IntelAlchemist,
  IntelXe2,
  Apple,  // puces M d'Apple sous MoltenVK
};

std::string_view name(GpuFamily family);

// cpu : VkPhysicalDeviceType vaut VK_PHYSICAL_DEVICE_TYPE_CPU. device_name : un appareil AMD hors
// des plages connues se reconnaît à la puce que RADV nomme (« (RADV NAVI48) », « (RADV GFX1150) »).
GpuFamily detect_family(std::uint32_t vendor_id, std::uint32_t device_id, bool cpu,
                        std::string_view device_name = {});

// La famille revue d'après les tuiles que le pilote annonce, pour un appareil AMD hors des plages PCI que
// RADV ne nomme pas (pilote AMD de Windows, puce plus récente que les tables) : detect_family le range avant
// RDNA3, sans unités matricielles. Des tuiles FP8 E4M3 n'existent qu'à partir de RDNA 4 : il y est rangé. La
// seule tuile float16 16 × 16 × 16 en fait une famille inconnue : les unités matricielles sont proposées à
// l'autotuner, qui les vérifie et les mesure (matrix_units_unlisted), au lieu d'être écartées. Une puce que
// RADV nomme garde sa famille.
GpuFamily family_from_tiles(GpuFamily family, std::string_view device_name, bool f16_tile, bool e4m3_tile);

// Pilotes connus, depuis VkPhysicalDeviceDriverProperties::driverName.
enum class DriverKind : std::uint8_t {
  Other,
  NvidiaProprietary,
  Radv,
  AmdProprietary,
  IntelMesa,
  IntelWindows
};
DriverKind driver_kind(std::string_view driver_name);

// Unités matricielles (P2.46) : décidées sur les tuiles que le pilote annonce
// (vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR, device/profile.cpp) et sur la sortie de chaque couche,
// vérifiée par l'autotuner ; une seule liste d'exclusion écarte les appareils et pilotes connus pour les
// annoncer à tort (AMD avant RDNA3, Intel sans XMX, processeur, NVIDIA hors pilote propriétaire...).
// matrix_units_excluded en donne la raison. Intel Alchemist et Xe2 ne sont pas exclus. Les Xe2 annoncent sous
// ANV une tuile 8×16×16 : la variante coopmat_m8 (net/conv_m8.h, Target::matrix_m8), que l'autotuner seul
// retient, en sous-groupes de 16. Les Arc A (DG2) y annoncent 8×8×16 (N = 8), qu'aucun noyau ne tuile encore.
std::optional<std::string_view> matrix_units_excluded(GpuFamily family, DriverKind driver);
bool matrix_units_allowed(GpuFamily family, DriverKind driver);

// Les graphes INT8 (variante INT8 du SPAN, cran Performance) : seulement là où les tuiles INT8 vont deux fois
// plus vite que les tuiles float16, d'après les fiches des constructeurs : RDNA 4 et GeForce Turing à Ada.
// Les RDNA 3 font l'INT8 au rythme du float16 (122,8 TOPS INT8 comme TFLOPS FP16 sur RX 7900 XTX) : l'INT8 y
// perdrait de la qualité sans rien gagner. Pas de RTX 50 ni de famille inconnue (une RTX 50 peut sortir des
// plages des tables, C45-05). Les tuiles INT8 restent proposées à l'autotuner partout où le pilote les
// annonce (Target::matrix_i8).
bool int8_graphs_allowed(GpuFamily family);

// Les mêmes graphes INT8 sans tuiles, par produits dot4 (Target::int_dot4, net/conv_dot4.h) : là où les
// fiches donnent l'INT8 en dot4 au double du float16 empaqueté, RDNA 1 et 2, rangées dans AmdBeforeRdna3 avec
// GCN et Vega, et GTX 16 (Turing sans cœurs tensoriels) ; GTX 10 (Pascal, dp4a de sm_61), dont le float16
// de calcul ne vaut rien et où l'INT8 est la seule voie rapide. Déduit des fiches, non mesuré : aucune de ces
// cartes au banc. Le pilote doit encore dire les produits accélérés (DeviceCaps::int_dot4_accelerated) : lui
// seul écarte Navi 10, qui ne les accélère pas, et les autres puces de la famille sans dot4. L'essai
// --vk-int8-dot4 doit enfin les ouvrir (kTrialVkInt8Dot4).
bool int8_dot4_graphs_allowed(GpuFamily family);

// Les familles où chaque voie d'un produit matriciel lit une colonne de la matrice B (WMMA de RDNA 3 et 4,
// GPUOpen) : les poids rangés en colonnes s'y lisent par blocs de 16 octets au lieu de demi par demi (essai
// --vk-weights-columns, net::Target::weights_columns). Compilé par ACO sur des appareils RADV nuls (gfx1152,
// gfx1201), non mesuré ; le pilote AMD de Windows compile autrement. Sur NVIDIA (mma m16n8k16, PTX ISA),
// chaque voie tient des paires de k consécutifs d'une même colonne de B : contiguës aussi en colonnes ; à
// l'essai.
bool matrix_b_columns_suited(GpuFamily family);

// Le Winograd vertical cN_wino en tête des 3 × 3 de C → C (net::Target::wino_cn) : mesuré gagnant sur Ada
// seulement, posé sur les familles NVIDIA à matrices coopératives (Turing et après).
bool cn_wino_first_suited(GpuFamily family);

// Permises sur une famille inconnue (puce hors des plages PCI) : proposées et vérifiées par l'autotuner,
// jamais en tête des candidats.
bool matrix_units_unlisted(GpuFamily family, DriverKind driver);

}  // namespace kirari::gpu::vk
