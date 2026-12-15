// Programme d'un réseau : un graphe lower abaissé vers les noyaux GLSL du moteur Vulkan.
//
// Chaque nœud de l'IR reçoit un choix de noyau (KernelChoice : variante et réglages, choisis par
// défaut ou par l'autotuner), puis devient un ou plusieurs dispatchs : shader embarqué,
// constantes de spécialisation, tampons liés, bloc push_constant et nombre de groupes. Les poids
// rangés pour le noyau choisi forment des blobs, envoyés une fois au chargement. L'abaissement
// est déterministe : la même IR et les mêmes choix donnent le même programme, ce que load()
// vérifie contre l'artefact.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "lower/memory_plan.h"

namespace kirari::gpu::vk::net {

// Ce qu'un dispatch lie à un binding : un tenseur du graphe (entrée, sortie ou activation de
// l'arène), un blob du programme, un petit tampon factice pour un binding que le shader
// n'utilise pas, ou le tampon de travail du programme (Program::scratch_bytes : les sommes partielles de
// la découpe de K, V1), partagé par tous ses dispatchs.
enum class BindingKind : std::uint8_t { Tensor, Blob, Dummy, Scratch };

struct Binding {
  BindingKind kind = BindingKind::Dummy;
  std::uint32_t index = 0;  // identifiant de tenseur ou rang du blob
  friend bool operator==(const Binding&, const Binding&) = default;
};

struct Dispatch {
  std::uint32_t node = 0;  // nœud de l'IR d'où il vient
  std::string shader;      // nom embarqué, variante comprise (« net_conv_f16 »)
  std::vector<std::uint32_t> constants;
  std::vector<Binding> bindings;
  std::vector<std::uint32_t> push;  // mots du bloc push_constant
  std::array<std::uint32_t, 3> groups{1, 1, 1};
  std::uint32_t subgroup = 0;  // taille de sous-groupe exigée ; 0 : celle du pilote
  friend bool operator==(const Dispatch&, const Dispatch&) = default;
};

// Noyau choisi pour un nœud : la variante (« direct », « direct_f16p », « coopmat »…) et ses
// réglages (pour Conv directe : quads, largeur du groupe ; pour coopmat : tuiles).
struct KernelChoice {
  std::string variant;
  std::vector<std::uint32_t> tuning;
  friend bool operator==(const KernelChoice&, const KernelChoice&) = default;
};

struct Program {
  std::vector<Dispatch> dispatches;
  std::vector<std::vector<std::byte>> blobs;  // poids rangés, biais, constantes lues par les noyaux
  std::vector<lower::Alias> aliases;          // un par tenseur (net/alias.h), ou vide : aucun
  std::uint64_t scratch_bytes = 0;            // tampon de travail (BindingKind::Scratch) ; 0 : aucun
};

// Ce que l'appareil permet aux noyaux.
struct Target {
  bool f16_storage = false;  // tenseurs float16 (variantes « _f16 »)
  bool f16_math = false;     // calcul en fp16 (« _f16p »)
  // Matrices coopératives en tuiles 16 × 16 × 16 proposées (famille et pilote, voir device/family.h).
  bool matrix_units = false;
  // Et en tête des candidats, choix par défaut sans autotuner : famille de la liste
  // d'autorisation ; faux pour un appareil hors liste (matrix_units_unlisted).
  bool matrix_first = false;
  // Tuiles 16 × 16 × 16 à sommes float16 aussi annoncées (variante coopmat_acc16, deux fois plus
  // rapide sur GeForce, retenue seulement si sa sortie concorde).
  bool matrix_f16_acc = false;
  // Tuiles 16 × 16 × 16 s8 × s8 → s32 annoncées par le pilote, shaderInt8 activé (RDNA 3 et 4) : la
  // variante coopmat_int8 des Conv quantifiées en INT8 (graphes Q/DQ INT8, SPAN INT8).
  bool matrix_i8 = false;
  // Tuiles 8 × 16 × 16 f16 × f16 → f32 par sous-groupe annoncées (M = 8 : Intel Xe2 sous ANV, Lunar Lake et
  // Battlemage), sur un appareil permis qui n'annonce pas la tuile 16 × 16 × 16 et laisse exiger des
  // sous-groupes de 16 : la variante coopmat_m8 (net/conv_m8.h), toujours derrière le noyau direct.
  bool matrix_m8 = false;
  // Produits scalaires INT8 de quatre octets accélérés (VK_KHR_shader_integer_dot_product, Vulkan 1.3) : la
  // variante dot4_int8 des Conv quantifiées en INT8 (net/conv_dot4.h), pour les cartes sans tuiles INT8.
  bool int_dot4 = false;
  // Les réglages du fp16 empaqueté (pixels, sous-groupe, découpe de K) proposés aussi en sommes float, que la
  // porte stricte et la vérification décochée gardent (net/conv_float_twins.h) ; faux dans quelques tests.
  bool float_twins = true;
  // Essai --vk-weights-columns : les poids des variantes coopmat et cN_wino rangés en colonnes dans chaque
  // tuile de 16 × 16 (net/weights.h, matrix_weights_columns), lus ainsi (B_COLS) ; posé seulement sur les
  // familles dont chaque voie lit une colonne de B (device/family.h, matrix_b_columns_suited).
  bool weights_columns = false;
  // Recettes de l'abaissement (docs/moteurs.md), posées par le backend sur matrices coopératives
  // (take_lowering_recipes) ; artefacts et mesures à part (device/profile.h, set_lowering_trial). Éteintes
  // ici : les tests comparent avec et sans. tile_weights : la variante coopmat que prend la table ou le choix
  // déduit cède la place à son jumeau aux poids par tuiles (tune/deduced.h, trial_choice). wino_cn (NVIDIA) :
  // les largeurs de cN_wino à 96 canaux et en sommes float proposées, et cN_wino prise à la place de la table
  // ou du choix déduit, sauf à 64 canaux. store16 : l'épilogue de coopmat par la mémoire partagée écrit huit
  // canaux d'un coup (constante 42).
  bool tile_weights = false;
  bool wino_cn = false;
  bool store16 = false;
  // Sommes float16 d'une tuile 16 × 16 rangées une par registre de 32 bits (WMMA de RDNA 3 en wave32 : 8 VGPR
  // par tuile, contre 4 sur RDNA 4) : les réglages cN_wino à plus de deux tuiles de sortie par sous-groupe y
  // déversent leurs registres (net/conv_cn_wino.h).
  bool matrix_f16_sums_wide = false;
  // Intel Gen12 (Xe-LP, Xe-LPG, Alchemist) : 128 registres de 32 octets par fil, en SIMD8 au mieux pour ces
  // noyaux. Le direct en sommes float à quatre pixels par invocation (tune/deduced.h) y déborde sur presque
  // chaque couche (72 à 121 registres, brw de Mesa 26.3.1, drm-shim, [.isa_audit_candidats]) ; à deux pixels,
  // jamais. Xe2 ne déborde pas.
  bool direct_two_pixels = false;
  // Essai KIRARI_AB_VK_F16P_FLUSH : canaux d'entrée sommés en float16 avant chaque vidage vers le float dans
  // le noyau direct en fp16 empaqueté (net_conv.glsl, FLUSH) ; 0 : le vidage d'avant (8 canaux par uvec4 lu,
  // 16 sinon).
  std::uint32_t f16p_flush = 0;
  // Essai KIRARI_AB_VK_HALO_KC : canaux par paquet des tuiles à halo plafonnés à 16 ou 32 (0 : le plus grand
  // qui tient, 64 au plus). Le paquet fixe la mémoire partagée et les registres, donc les groupes par SM ;
  // les clés ne changent pas (mêmes tables), un banc le compare dans le réseau.
  std::uint32_t halo_kc_max = 0;
  // Essai KIRARI_AB_VK_F16_DOT2 : la variante par tuiles en produits float16 par paires à somme float
  // (net_conv_tiled_dot2_f16, VK_VALVE_shader_mixed_float_dot_product), mêmes réglages, poids en float16
  // (BlobType::F16, comme le fp16 empaqueté). f16_dot2_glsl : la même variante écrite en GLSL ordinaire
  // (net_conv_tiled_dot2g_f16), sans l'extension, que le compilateur d'AMD fond lui-même (pilotes AMD autres
  // que RADV).
  bool f16_dot2 = false;
  bool f16_dot2_glsl = false;
  std::uint32_t subgroup_size = 0;
  // Tailles de sous-groupe qu'un dispatch peut exiger ; 0 : aucune (le pilote choisit).
  std::uint32_t subgroup_min = 0;
  std::uint32_t subgroup_max = 0;
  std::uint32_t max_push_constants = 128;
  std::uint32_t max_shared_memory = 16384;
  std::uint32_t max_workgroup_invocations = 128;
  std::uint32_t max_workgroup_count_x = 65535;  // maxComputeWorkGroupCount[0] : groupes d'un dispatch en x
  // Les entrées d'un Concat sur les canaux Nhwc16 écrites par leur Conv directement dans leur tranche
  // (net/alias.h) ; faux : chaque entrée est copiée.
  bool concat_in_place = true;
  // Les sorties d'un Split sur les canaux Nhwc16 lues dans leur entrée (net/alias.h) ; faux : copiées.
  bool split_views = true;
  std::uint32_t storage_alignment = 256;  // minStorageBufferOffsetAlignment : décalage d'une vue liée
};

}  // namespace kirari::gpu::vk::net
