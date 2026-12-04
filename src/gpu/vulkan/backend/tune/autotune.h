// Autotuner du moteur Vulkan : pour chaque nœud qui a plusieurs variantes (convolutions), garde
// la plus rapide sur cet appareil parmi celles dont la sortie concorde avec celle du noyau direct
// (un pilote dont les matrices coopératives se trompent ne casse pas l'image). Ordre de recherche : cache
// (par GPU et nom de pilote, modèle et résolution, signature de la couche), table pré-réglée de la
// famille, puis mesure. Un choix du cache tranché sous une autre version du pilote, ou lu dans la
// table, n'est pas remesuré : sa sortie est revérifiée une fois par version contre le noyau direct. En
// mesure : chaque candidat est sondé (une passe) puis, s'il n'est pas loin du plus rapide, chronométré
// seul, sur des entrées pseudo-aléatoires, par requêtes d'horodatage : toutes ses passes
// (échauffement compris, plusieurs dispatchs enchaînés chacune) dans une soumission, une estampille
// entre deux, et la médiane des passes comptées l'emporte.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/backend/device/family.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// Signature d'une couche : opération, attributs et formes, types et dispositions de ses
// tenseurs, sans les valeurs des poids ni les noms.
std::uint64_t layer_signature(const lower::Graph& graph, std::size_t node);

// La version des candidats dans la clé du cache : celle de tous les appareils, suivie de « m8 » là où la
// variante coopmat_m8 s'ajoute aux candidats (Target::matrix_m8) : ces appareils seuls remesurent ce qu'ils
// avaient tranché sans elle, les autres gardent leurs mesures.
std::string candidate_set(const Target& target);

// Réglages connus d'avance pour une famille, relevés dans le cache d'un PC de référence
// (tune/presets.cpp, tools/vk/presets_from_cache.py) : le choix d'une couche de même signature.
struct PresetEntry {
  std::uint64_t signature = 0;
  std::string_view variant;
  std::string_view tuning;  // comme au cache : « 64,2,1 »
};
// driver : le pilote sous lequel la table a été relevée ; rien, une table valable pour tous (RADV et
// le pilote AMD classent différemment les variantes matricielles).
struct PresetTable {
  GpuFamily family = GpuFamily::Unknown;
  std::optional<DriverKind> driver;
  std::span<const PresetEntry> entries;
};
std::span<const PresetTable> preset_tables();

// Les entrées d'une mesure : une valeur pseudo-aléatoire de [-1, 1] par élément, hachage de son
// index modulo la période du type, arrondie au type (float16 ou float). Une période première : un
// voisin, une ligne ou un plan décalés n'y lisent pas la même valeur, si bien qu'un noyau qui se
// trompe de voisin, de remplissage ou de canal sort une image discordante. 0 pour les autres types.
inline constexpr std::uint32_t kPatternPeriodF16 = 32749;  // 65 498 octets
inline constexpr std::uint32_t kPatternPeriodF32 = 16381;  // 65 524 octets
float tuning_input(lower::DataType type, std::uint64_t index);

// Les variantes à précision réduite (P2.45) : sommes en float16 (coopmat_acc16, *_f16p, cN_wino) ou produits
// en FP8 ou en INT8. Leur sortie a droit à un écart plus large que celle des sommes en float, par couche
// comme de bout en bout.
inline bool low_precision(const KernelChoice& c) {
  return c.variant == "coopmat_acc16" || c.variant.ends_with("_f16p") || c.variant == "coopmat_fp8" ||
         c.variant == "coopmat_int8" || (c.variant.starts_with('c') && c.variant.ends_with("_wino"));
}

// Ce que disent les estampilles d'une mesure (C45-06). À l'envers : l'horloge est fausse, la mesure se
// reprend et, au troisième relevé, passe à l'hôte pour toutes les suivantes. Égales : la résolution de
// l'horloge du pilote dépasse la durée de la passe (petit nœud), ce qui n'accuse pas l'horloge : on enchaîne
// plus de dispatchs par passe, et, au plafond, ce choix seul se chronomètre sur l'hôte.
enum class StampCheck : std::uint8_t { Ok, Backwards, Flat };
StampCheck check_stamps(std::span<const std::uint64_t> ticks);
inline constexpr std::uint32_t kMaxStampRepeats = 192;
// Les dispatchs par passe à essayer quand les estampilles sont égales : le quadruple, au plafond.
constexpr std::uint32_t longer_repeats(std::uint32_t repeats) {
  const std::uint32_t grown = std::max<std::uint32_t>(1, repeats) * 4;
  return grown > kMaxStampRepeats ? kMaxStampRepeats : grown;
}

struct TunerOptions {
  // Passes non comptées : assez pour que la carte, au repos pendant la compilation du candidat, remonte en
  // fréquence (2 laissaient une RTX 4070 Ti mesurer à basse fréquence et choisir des variantes plus lentes en
  // lecture : SPAN 720p à 13–14 ms au lieu de 8).
  std::uint32_t warmup = 24;
  std::uint32_t passes = 9;   // passes mesurées : la médiane compte
  std::uint32_t repeats = 3;  // dispatchs enchaînés par passe
  // Après un sondage de chaque candidat (une passe), seuls ceux à moins de ce facteur du plus
  // rapide sont mesurés en entier.
  double keep_within = 2.0;
  // La porte stricte (BuildRequest::strict) : les variantes à précision réduite sans jumeau aux sommes en
  // float (tout low_precision sauf coopmat_acc16) ne se mesurent pas. La porte les remplacerait par le noyau
  // de référence de leur couche : un Winograd FP16 refusé devenait un noyau direct trois fois plus lent.
  bool strict = false;
};

// Une mesure : le choix et sa médiane, en microsecondes par exécution du nœud.
struct Measured {
  KernelChoice choice;
  double median_us = 0.0;
  double spread_us = 0.0;  // écart type des passes
  // La sortie du nœud sur les entrées de tuning_input : choose() la compare à celle du noyau direct.
  std::vector<float> output;
};

// Une couche dont le choix retenu est à précision réduite (low_precision), avec son gain de temps : la
// médiane du choix et celle de la meilleure variante en sommes float mesurée à côté (rien : pas mesurée,
// choix repris du cache ou variante float écartée dès son sondage). Sert à annoncer la perte consentie à la
// vitesse.
struct ReducedChoice {
  std::size_t node = 0;
  std::string variant;
  double chosen_us = 0.0;
  std::optional<double> full_precision_us;
};

class Autotuner {
 public:
  // presets : les tables pré-réglées (celles du lecteur hors tests).
  Autotuner(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, DeviceProfile profile,
            std::filesystem::path cache_file, TunerOptions options = {},
            std::span<const PresetTable> presets = preset_tables());

  // Le meilleur choix du nœud parmi candidates (non vide). scope distingue le modèle et la
  // résolution. Refus : Cancelled (stop demandé), ceux de l'abaissement et de l'exécution.
  std::expected<KernelChoice, Refusal> choose(const lower::Graph& graph, std::size_t node,
                                              std::span<const KernelChoice> candidates,
                                              std::string_view scope, const std::stop_token& stop = {});

  // Mesure un choix seul (banc, tests). Refus : ceux de l'abaissement et de l'exécution.
  std::expected<Measured, Refusal> measure(const lower::Graph& graph, std::size_t node,
                                           const KernelChoice& choice);

  // Écrit le cache, une entrée par ligne. Refus CacheIo.
  std::expected<void, Refusal> save() const;

  std::size_t measured() const { return measured_; }  // choix tranchés par mesure
  std::size_t cached() const { return cached_; }      // choix lus dans le cache ou une table
  std::size_t rejected() const { return rejected_; }  // candidats écartés : sortie discordante
  std::size_t pruned() const { return pruned_; }      // candidats écartés dès leur sondage
  // choix repris d'une autre version du pilote ou de la table, sortie revérifiée (comptés dans cached)
  std::size_t reverified() const { return reverified_; }
  // Une ligne par choix tranché par mesure (couche, variante, médiane et écart type), pour le journal.
  const std::vector<std::string>& decisions() const { return decisions_; }
  // Les couches dont le choix est à précision réduite, dans l'ordre où choose() les a tranchées.
  const std::vector<ReducedChoice>& reduced() const { return reduced_; }

 private:
  std::expected<Measured, Refusal> measure_with(const lower::Graph& graph, std::size_t node,
                                                const KernelChoice& choice, const TunerOptions& options);
  // Des mesures bruitées (écart type au-delà de kNoisy de la médiane du plus rapide) se reprennent une fois,
  // avec deux fois plus de passes ; faux si l'arrêt est demandé.
  bool remeasure_noisy(const lower::Graph& graph, std::size_t node, std::vector<Measured>& measured,
                       const std::stop_token& stop);
  // Les options d'une reprise de la mesure si ses estampilles ne valent rien, sinon rien (C45-06).
  std::optional<TunerOptions> stamp_retry(std::span<const std::uint64_t> ticks, const TunerOptions& options);
  // La sortie de choice concorde-t-elle avec celle d'un noyau direct des candidats ? Vrai pour un
  // noyau direct, faux sans noyau direct parmi eux.
  std::expected<bool, Refusal> agrees_with_direct(const lower::Graph& graph, std::size_t node,
                                                  const KernelChoice& choice,
                                                  std::span<const KernelChoice> candidates);
  // Le motif de tuning_input du type, envoyé au premier appel puis copié sur chaque entrée ;
  // nullptr hors float16 et float.
  std::expected<const Buffer*, Refusal> pattern(lower::DataType type);

  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  DeviceProfile profile_;
  std::filesystem::path cache_file_;
  TunerOptions options_;
  std::span<const PresetTable> presets_;
  double period_ns_ = 0.0;  // 0 : pas de requêtes d'horodatage, mesure hôte
  // Relevés d'estampilles qui n'avancent pas : chacun se remesure ; au troisième, la mesure passe à l'hôte.
  std::uint32_t bad_stamps_ = 0;
  bool host_once_ =
      false;  // la prochaine mesure se chronomètre sur l'hôte, sans changer l'horloge des autres
  std::vector<std::string> decisions_;
  std::vector<ReducedChoice> reduced_;
  struct Remembered {
    KernelChoice choice;
    std::string driver;  // DeviceProfile::driver_build sous lequel sa sortie a été vérifiée
  };
  std::map<std::string, Remembered> cache_;
  // Les lignes du fichier de cache, ajoutées à `into` sans écraser ce qu'elle contient déjà.
  void read_cache(std::map<std::string, Remembered>& into) const;
  void load_cache() { read_cache(cache_); }
  std::size_t measured_ = 0;
  std::size_t cached_ = 0;
  std::size_t rejected_ = 0;
  std::size_t pruned_ = 0;
  std::size_t reverified_ = 0;
  std::optional<Buffer> pattern_f16_;
  std::optional<Buffer> pattern_f32_;
};

}  // namespace kirari::gpu::vk::net
