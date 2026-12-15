// Autotuner du moteur Vulkan : pour chaque nœud qui a plusieurs variantes (convolutions), garde
// une variante dont la sortie concorde avec celle du noyau direct (un pilote dont les matrices coopératives
// se trompent ne casse pas l'image). Ordre de recherche : cache de l'utilisateur (par GPU et nom de pilote,
// modèle et résolution, signature de la couche), table pré-réglée de la famille (tune/presets.h), table de la
// famille voisine, puis le candidat par défaut. En TuneMode::Tables, rien ne se chronomètre : un choix de
// table ou par défaut est seulement vérifié contre le noyau direct, comme un choix du cache tranché sous une
// autre version du pilote ; le candidat par défaut est celui que la règle de la famille déduit
// (tune/deduced.h). Le lecteur s'en tient toujours là. En TuneMode::Full (--vk-autotune seulement), tout
// ce que le cache ne connaît pas se mesure, sans les tables : chaque candidat est
// sondé (une passe) puis, s'il n'est pas loin du plus rapide, chronométré seul, sur des entrées
// pseudo-aléatoires, par requêtes d'horodatage : toutes ses passes (échauffement compris, plusieurs dispatchs
// enchaînés chacune) dans une soumission, une estampille entre deux, et la médiane des passes comptées
// l'emporte. TuneMode::ShortList ne mesure que les trois premiers de la table voisine (short_list).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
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
#include "gpu/vulkan/backend/tune/presets.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// Signature d'une couche : opération, attributs et formes, types et dispositions de ses
// tenseurs, sans les valeurs des poids ni les noms.
std::uint64_t layer_signature(const lower::Graph& graph, std::size_t node);

// La version des candidats dans la clé du cache : celle de tous les appareils, suivie de « m8 » là où la
// variante coopmat_m8 s'ajoute aux candidats (Target::matrix_m8) : ces appareils seuls remesurent ce qu'ils
// avaient tranché sans elle, les autres gardent leurs mesures.
std::string candidate_set(const Target& target);

// Les entrées d'une mesure : une valeur pseudo-aléatoire de [-1, 1] par élément, hachage de son
// index modulo la période du type, arrondie au type (float16 ou float). Une période première : un
// voisin, une ligne ou un plan décalés n'y lisent pas la même valeur, si bien qu'un noyau qui se
// trompe de voisin, de remplissage ou de canal sort une image discordante. 0 pour les autres types.
inline constexpr std::uint32_t kPatternPeriodF16 = 32749;  // 65 498 octets
inline constexpr std::uint32_t kPatternPeriodF32 = 16381;  // 65 524 octets
float tuning_input(lower::DataType type, std::uint64_t index);

// Les variantes à précision réduite (P2.45) : sommes en float16 (coopmat_acc16, *_f16p, cN_wino) ou produits
// en INT8. Leur sortie a droit à un écart plus large que celle des sommes en float, par couche
// comme de bout en bout.
inline bool low_precision(const KernelChoice& c) {
  return c.variant == "coopmat_acc16" || c.variant.ends_with("_f16p") || c.variant == "coopmat_int8" ||
         (c.variant.starts_with('c') && c.variant.ends_with("_wino"));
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

// Ce que l'autotuner chronomètre. Tables, le défaut : rien ; le premier lancement sur une famille connue
// n'attend que la vérification des sorties. ShortList : comme Tables, sauf qu'une couche que seule la table
// voisine connaît se tranche en mesurant ses trois rangs (et le noyau direct, référence des sorties), pas
// tous les candidats : des secondes au lieu de minutes sur une carte inconnue. Full : l'autotuner entier, le
// banc qui remplit les tables ; aucune table n'y sert, pour que chaque couche reçoive ses rangs mesurés.
enum class TuneMode : std::uint8_t { Tables, ShortList, Full };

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
  // « Vérifier les noyaux » (BackendInit::kernel_check) : chaque choix se compare au noyau direct. Décoché,
  // rien ne se compare et la porte de bout en bout ne joue pas ; plus rien ne jugeant une perte de précision,
  // seules les variantes aux sommes en float restent candidates, plus coopmat_acc16 hors de la porte stricte
  // (SPAN, Autotuner::choose).
  bool verify = true;
  // Tables, toujours au chargement, table ou non : rien ne se mesure, une couche inconnue prend le choix
  // déduit (tune/deduced.h). Full sur demande seulement (--vk-autotune, kTrialVkAutotune) ; ShortList pour
  // les tests et l'outil.
  TuneMode mode = TuneMode::Tables;
  // Durée visée d'une soumission de mesure, et durée d'une première passe au-delà de laquelle elle seule
  // mesure le candidat (Autotuner::time_passes) : loin sous le délai du pilote (amdgpu, Windows : 2 s), même
  // quand la première passe, froide, sous-estime une suivante.
  std::chrono::nanoseconds submit_budget = std::chrono::milliseconds(250);
  std::chrono::nanoseconds slow_pass = std::chrono::milliseconds(200);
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

// La cible des recettes de l'abaissement (tune/deduced.h) : sans cN_wino d'abord sous la porte stricte
// vérifiée, dont les produits en float16 la font échouer sur le morceau entier (TemporalFix, RTX 4070 Ti :
// encodeur 78,9 dB contre 86,1 aux noyaux de référence, fenêtre 74,1 contre 85,3), et le morceau passait
// alors tout entier aux noyaux de référence (fenêtre +11,8 %).
Target lowering_trial_target(Target target, const TunerOptions& options);

class Autotuner {
 public:
  // presets : les tables pré-réglées (celles du lecteur hors tests). Celles d'une autre version des
  // candidats ou de l'abaissement sont écartées ici, une ligne de decisions() chacune.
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

  // Écrit le cache, une entrée par ligne : « clé, variante, réglages, version du pilote » et, pour une couche
  // mesurée, « version de l'abaissement, rangs ». Un choix de table ou par défaut ne s'y écrit pas : une
  // table plus récente prend effet sans que le cache la masque. Refus CacheIo.
  std::expected<void, Refusal> save() const;

  std::size_t measured() const { return measured_; }      // choix tranchés par mesure
  std::size_t timings() const { return timings_; }        // candidats chronométrés (sondage et mesure)
  std::size_t from_table() const { return from_table_; }  // choix de la table de la famille
  std::size_t from_neighbour() const { return from_neighbour_; }  // choix de la table voisine
  std::size_t defaulted() const { return defaulted_; }            // candidat par défaut, faute de table
  std::size_t cached() const { return cached_; }                  // choix lus dans le cache ou une table
  std::size_t rejected() const { return rejected_; }              // candidats écartés : sortie discordante
  std::size_t pruned() const { return pruned_; }                  // candidats écartés dès leur sondage
  // choix repris d'une autre version du pilote ou de la table, sortie revérifiée (comptés dans cached)
  std::size_t reverified() const { return reverified_; }
  // Pipelines d'essai encore vivants : aucun entre deux couches (voir trials_).
  std::size_t trial_pipelines() const { return trials_ ? trials_->size() : 0; }
  // Une ligne par choix tranché par mesure (couche, variante, médiane et écart type), et une par table
  // pré-réglée ignorée (autre version des candidats ou de l'abaissement), pour le journal.
  const std::vector<std::string>& decisions() const { return decisions_; }
  // Les couches dont le choix est à précision réduite, dans l'ordre où choose() les a tranchées.
  const std::vector<ReducedChoice>& reduced() const { return reduced_; }

 private:
  // --- Recherche sans mesure (tune/autotune_lookup.cpp) ---
  // Le choix du cache de l'utilisateur : tel quel sous la même version du pilote ; sous une autre, sa sortie
  // revérifiée, et rien s'il est à précision réduite (son gain ne se reprend pas d'un pilote à l'autre).
  std::optional<KernelChoice> from_cache(const lower::Graph& graph, std::size_t node, const std::string& key,
                                         std::span<const KernelChoice> candidates);
  // Le premier des rangs d'une table dont la sortie concorde avec le noyau direct ; low : les variantes à
  // précision réduite admises.
  std::optional<KernelChoice> from_ranks(const lower::Graph& graph, std::size_t node,
                                         std::span<const KernelChoice> ranks,
                                         std::span<const KernelChoice> candidates, bool low);
  // Les canaux d'entrée d'un groupe d'une Conv à plusieurs prises (0 : une 1 × 1, ou pas une Conv).
  static std::uint32_t input_channels(const lower::Graph& graph, std::size_t node);
  // Ceux d'une Conv 1 × 1 (0 : une autre couche).
  static std::uint32_t pointwise_channels(const lower::Graph& graph, std::size_t node);
  // Le plus grand pas d'une Conv (1 : une autre couche).
  static std::uint32_t conv_stride(const lower::Graph& graph, std::size_t node);
  // Les tuiles à halo du choix déduit qui passent devant les tables, relevées sans elles : devant celle de la
  // famille (own_table), ou devant toutes (all_tables).
  struct HaloAhead {
    bool own_table = false;
    bool all_tables = false;
  };
  HaloAhead halo_ahead(const lower::Graph& graph, std::size_t node, std::span<const KernelChoice> candidates,
                       std::uint64_t pixels) const;
  // Le candidat par défaut (le premier) ; si sa sortie diffère de celle du noyau direct, le noyau direct.
  KernelChoice default_choice(const lower::Graph& graph, std::size_t node,
                              std::span<const KernelChoice> candidates);

  // --- Mesure (tune/autotune.cpp) ---
  // Sonde, mesure et départage les candidats ; le choix et ses rangs vont au cache.
  std::expected<KernelChoice, Refusal> measure_candidates(const lower::Graph& graph, std::size_t node,
                                                          std::span<const KernelChoice> candidates,
                                                          const std::string& key,
                                                          const std::stop_token& stop);
  // Chaque candidat sondé (une passe) et sa sortie comparée à celle du noyau direct ; les concordants.
  std::expected<std::vector<Measured>, Refusal> probe_candidates(const lower::Graph& graph, std::size_t node,
                                                                 std::span<const KernelChoice> candidates,
                                                                 const std::stop_token& stop);
  // Une mesure qui chronomètre (sondage, mesure, reprise), comptée dans timings(), sur les pipelines
  // d'essai. Les vérifications de sortie passent par measure_with seule, sur ceux du backend.
  std::expected<Measured, Refusal> timed(const lower::Graph& graph, std::size_t node,
                                         const KernelChoice& choice, const TunerOptions& options);
  std::expected<Measured, Refusal> measure_with(PipelineCache& cache, const lower::Graph& graph,
                                                std::size_t node, const KernelChoice& choice,
                                                const TunerOptions& options);
  // Le cache des pipelines d'essai, créé à la première mesure.
  std::expected<PipelineCache*, Refusal> trials();
  // Des mesures bruitées (écart type au-delà de kNoisy de la médiane du plus rapide) se reprennent une fois,
  // avec deux fois plus de passes ; faux si l'arrêt est demandé.
  bool remeasure_noisy(const lower::Graph& graph, std::size_t node, std::vector<Measured>& measured,
                       const std::stop_token& stop);
  // --- Passes chronométrées (tune/autotune.cpp) ---
  using PassRecorder = std::function<Done(Recorder&)>;
  struct PassTimes {
    std::vector<double> samples;        // µs par répétition, des passes comptées (après l'échauffement)
    std::optional<TunerOptions> retry;  // estampilles sans valeur : la mesure se reprend avec ces options
  };
  // La préparation et les passes d'une mesure, enregistrées par prepare et pass ; shape : les descripteurs
  // d'une passe. Refus : ceux de l'enregistrement, de la soumission, de l'attente et des estampilles.
  std::expected<PassTimes, Refusal> time_passes(const DescriptorLimits& shape, const PassRecorder& prepare,
                                                const PassRecorder& pass, const TunerOptions& options);
  std::expected<PassTimes, Refusal> stamped_passes(const DescriptorLimits& shape, const PassRecorder& pass,
                                                   const TunerOptions& options,
                                                   std::chrono::nanoseconds first);
  std::expected<PassTimes, Refusal> host_passes(const DescriptorLimits& shape, const PassRecorder& pass,
                                                const TunerOptions& options);
  // Les options d'une reprise de la mesure si ses estampilles ne valent rien, sinon rien (C45-06).
  std::optional<TunerOptions> stamp_retry(std::span<const std::uint64_t> ticks, const TunerOptions& options);
  // La sortie de choice concorde-t-elle avec celle d'un noyau direct des candidats ? Vrai pour un
  // noyau direct, et sans noyau direct parmi eux (rien à comparer : la porte de bout en bout juge).
  std::expected<bool, Refusal> agrees_with_direct(const lower::Graph& graph, std::size_t node,
                                                  const KernelChoice& choice,
                                                  std::span<const KernelChoice> candidates);
  // Un choix repris (cache, table, défaut) refusé par cette vérification : compté, et sa raison dans
  // decisions() (journal de débogage à la construction), sans quoi un repli sur le direct ne se voyait pas.
  void note_rejected(const lower::Graph& graph, std::size_t node, const KernelChoice& choice,
                     const std::expected<bool, Refusal>& same);
  Target trial_target() const { return lowering_trial_target(profile_.target, options_); }
  // Le motif de tuning_input du type, envoyé au premier appel puis copié sur chaque entrée ;
  // nullptr hors float16 et float.
  std::expected<const Buffer*, Refusal> pattern(lower::DataType type);

  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  DeviceProfile profile_;
  std::filesystem::path cache_file_;
  TunerOptions options_;
  PresetSelection tables_;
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
    // Pour une couche mesurée seulement : kLoweringVersion de la mesure, et ses rangs
    // (« variante/réglages/temps relatif » séparés par « ; »), que tools/vk/presets_from_cache.py relit.
    std::uint32_t lowering = 0;
    std::string ranking;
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
  std::size_t timings_ = 0;
  std::size_t from_table_ = 0;
  std::size_t from_neighbour_ = 0;
  std::size_t defaulted_ = 0;
  // Les pipelines des variantes chronométrées, à part de ceux du backend et rendus après chaque couche
  // mesurée, avec le VkPipelineCache qui garde leur code : chaque variante d'une couche est un pipeline
  // propre (ses formes sont des constantes de spécialisation), et le pilote garde le sien en mémoire vive.
  // Dans le cache du backend, ils restaient jusqu'à la fin (environ 6 Mo chacun sous lavapipe : 1 Gio pour
  // SPAN b8f64, des dizaines de Gio pour une chaîne entière) et allaient au fichier des pipelines. Le choix
  // retenu se recompile une fois pour le moteur.
  std::unique_ptr<PipelineCache> trials_;
  std::optional<Buffer> pattern_f16_;
  std::optional<Buffer> pattern_f32_;
};

}  // namespace kirari::gpu::vk::net
