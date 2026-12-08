// Tables pré-réglées du moteur Vulkan, à la manière de MIOpen (ses « find-db » livrées par architecture) mais
// à liste courte, comme CLBlast : pour chaque signature de couche, les trois meilleures variantes relevées
// sur une carte de la famille, avec leur temps rapporté au plus rapide. Clé d'une table : famille × type de
// pilote × version des candidats × version de l'abaissement ; une table d'une autre version des candidats ou
// de l'abaissement est ignorée (méthode : étude « Réglage automatique », section b). Les tables se génèrent
// depuis le cache de l'autotuner (tune/presets.cpp, tools/vk/presets_from_cache.py) ; ce fichier n'en garde
// que la forme et la recherche, sans appareil.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/device/family.h"
#include "gpu/vulkan/backend/net/program.h"

namespace kirari::gpu::vk::net {

// Les variantes gardées par signature : assez pour qu'une carte voisine trouve une variante qui concorde,
// et pour la liste courte d'une carte inconnue (TuneMode::ShortList), qui ne mesure qu'elles.
inline constexpr std::size_t kPresetRanks = 3;

struct PresetChoice {
  std::string_view variant;  // vide : rang absent
  std::string_view tuning;   // comme au cache : « 64,2,1 »
  double relative = 1.0;     // médiane rapportée à celle de la plus rapide de la couche
};

// Les rangs dans l'ordre où l'autotuner les classe : son choix d'abord (à vitesse proche, la variante aux
// sommes en float l'emporte), puis les autres par temps croissant.
struct PresetEntry {
  std::uint64_t signature = 0;
  std::array<PresetChoice, kPresetRanks> ranked{};
};

// driver : le pilote sous lequel la table a été relevée ; rien, une table valable pour tous (RADV et le
// pilote AMD classent différemment les variantes matricielles).
struct PresetTable {
  GpuFamily family = GpuFamily::Unknown;
  std::optional<DriverKind> driver;
  std::string_view candidates;  // candidate_set() de la carte relevée
  std::uint32_t lowering = 0;   // kLoweringVersion du relevé
  std::span<const PresetEntry> entries;
  // L'identité du relevé, pour le journal et une garde de release qui la comparerait : les versions du
  // pilote (DeviceProfile::driver_build) et les cartes des caches sources. Ne choisit rien.
  std::string_view driver_build;
  std::string_view cards;
};
std::span<const PresetTable> preset_tables();

// La famille dont la table sert à une famille sans table. Déduit, non mesuré : Ampere et Blackwell prennent
// Ada (mêmes cœurs tensoriels à tuiles 16 × 16 × 16, même compilateur de shaders du pilote) ; RDNA 3 et 4
// prennent RDNA 2 (AmdBeforeRdna3), dont la table ne porte aucune variante matricielle : ses rangs ne servent
// qu'aux couches sans matrices (drops_matrices, short_list).
std::optional<GpuFamily> neighbour_family(GpuFamily family);

// Les tables qui servent à une carte : celle de sa famille, celle de la voisine. Une table de la famille ou
// de la voisine, au bon pilote, mais d'une autre version des candidats ou de l'abaissement, est ignorée et
// dite dans `ignored` (une ligne de journal chacune). Une table liée au pilote passe avant une table
// valable pour tous.
struct PresetSelection {
  const PresetTable* own = nullptr;
  const PresetTable* neighbour = nullptr;
  std::vector<std::string> ignored;
};
PresetSelection select_presets(std::span<const PresetTable> tables, GpuFamily family, DriverKind driver,
                               std::string_view candidates, std::uint32_t lowering);

// Une ligne de journal : la table de la famille et celle de la voisine retenues, avec leur identité, ou
// l'absence de table (choix par défaut, sans mesure).
std::string describe(const PresetSelection& selection, GpuFamily family);

// Les rangs d'une signature dans la table, dans son ordre, réduits à ceux qui sont parmi les candidats ;
// des réglages illisibles sont ignorés.
std::vector<KernelChoice> ranked_choices(const PresetTable& table, std::uint64_t signature,
                                         std::span<const KernelChoice> candidates);

// Une variante à matrices coopératives : coopmat et ses déclinaisons, Winograd vertical (cN_wino, sommes en
// float16 ou en float).
bool matrix_variant(const KernelChoice& choice);

// Les rangs d'une voisine retirent-ils les matrices ? Vrai quand les candidats de la couche en portent (la
// carte les a, permises) et les rangs aucun : une table RDNA 2 servie à une Radeon 860M (RDNA 3.5).
bool drops_matrices(std::span<const KernelChoice> ranks, std::span<const KernelChoice> candidates);

// La liste courte (TuneMode::ShortList) d'une couche que seule la voisine connaît : le noyau direct,
// référence des sorties, puis les rangs, puis le premier candidat matriciel quand les rangs n'en ont aucun.
std::vector<KernelChoice> short_list(std::span<const KernelChoice> ranks,
                                     std::span<const KernelChoice> candidates);

// Les réglages d'un choix comme au cache (« 64,2,1 ») et l'inverse ; une valeur illisible : rien.
std::string tuning_text(const KernelChoice& choice);
std::optional<std::vector<std::uint32_t>> tuning_of(std::string_view text);

}  // namespace kirari::gpu::vk::net
