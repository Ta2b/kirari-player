#include "gpu/vulkan/backend/tune/autotune.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "gpu/vulkan/backend/net/artifact.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/deduced.h"
#include "gpu/vulkan/backend/tune/measure.h"
#include "gpu/vulkan/backend/tune/query.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/recording.h"
#include "kernels/ref/half.h"
#include "kirari_vk_backend_spirv.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net {
namespace {

// 2 : Conv directe à plusieurs pixels (PIX) ; 3 : taille de sous-groupe exigée ; 4 : coopmat à
// 8 sous-groupes, en wave32 sur AMD, sorties vérifiées contre le noyau direct ; 5 : Conv 3 × 3
// par Winograd ; 6 : coopmat à 16 sous-groupes et tm 8 (mémoire partagée des RDNA 4) ; 7 : tolérance selon
// la précision, 1 % en sommes float (P2.45) ; 8 : boucles des matrices coopératives déroulées, dont les temps
// relatifs changent ; 9 : mesures après 24 passes de chauffe (TunerOptions::warmup) ; 10 : Winograd des 3 × 3
// de 64 canaux (c64_wino), sondages chauffés ; 11 : le même Winograd à 16, 32 et 48 canaux (c16_wino…
// c48_wino), que les mesures d'avant n'ont pas vu ; 12 : coopmat aux poids par tuiles de 16 × 16 et découpe
// de K de coopmat sur les petites images ; 13 : Winograd à plusieurs tuiles par invocation (winograd_tiles).
// Un appareil à tuiles 8 × 16 × 16 y ajoute « m8 », un appareil sans matrices « q12 », ses tuiles de 12 quads
// (add_tiled_candidates, net/lower_conv.cpp), que les mesures « c13 » n'ont pas vues (candidate_set).
constexpr std::string_view kCandidateSet = "c13";

// --- Signatures et comparaisons des sorties ---

// Hachage incrémental d'entiers, FNV-1a sur leurs huit octets.
class Signature {
 public:
  Signature& add(std::int64_t v) {
    std::array<std::byte, 8> b{};
    for (std::size_t k = 0; k < 8; ++k)
      b[k] = static_cast<std::byte>((static_cast<std::uint64_t>(v) >> (8 * k)) & 0xFFU);
    hash_ = fnv1a(b, hash_);
    return *this;
  }
  Signature& add(float v) { return add(static_cast<std::int64_t>(std::bit_cast<std::uint32_t>(v))); }
  template <std::size_t N>
  Signature& add(const std::array<std::int64_t, N>& values) {
    for (const std::int64_t v : values) add(v);
    return *this;
  }
  Signature& add(const lower::Dims& dims) {
    add(static_cast<std::int64_t>(dims.size()));
    for (const std::int64_t d : dims) add(d);
    return *this;
  }
  std::uint64_t value() const { return hash_; }

 private:
  std::uint64_t hash_ = 0xCBF29CE484222325ULL;
};

double deviation(const std::vector<double>& values) {
  double mean = 0.0;
  for (const double v : values) mean += v;
  mean /= static_cast<double>(values.size());
  double sum = 0.0;
  for (const double v : values) sum += (v - mean) * (v - mean);
  return std::sqrt(sum / static_cast<double>(values.size()));
}

// Octets du motif de tuning_input : une période du type, 0 hors float16 et float.
std::size_t pattern_bytes(lower::DataType type) {
  if (type == lower::DataType::F16) return std::size_t{kPatternPeriodF16} * 2;
  return type == lower::DataType::F32 ? std::size_t{kPatternPeriodF32} * 4 : 0;
}

std::vector<float> as_floats(std::span<const std::byte> bytes, lower::DataType type) {
  std::vector<float> out;
  if (type == lower::DataType::F16) {
    out.resize(bytes.size() / 2);
    for (std::size_t i = 0; i < out.size(); ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, bytes.data() + (2 * i), 2);
      out[i] = kernels::ref::half_to_float(bits);
    }
  } else if (type == lower::DataType::F32) {
    out.resize(bytes.size() / 4);
    std::memcpy(out.data(), bytes.data(), out.size() * 4);
  }
  return out;
}

// La sortie d'une mesure rendue à l'allocateur, capacité comprise.
void give_back(std::vector<float>& output) {
  std::vector<float>().swap(output);
}

// La sortie d'un candidat concorde-t-elle avec celle de la référence ? Écart permis : 3 % de la
// plus grande valeur de la référence plus 2 % de la valeur (sommes en float16 de direct_f16p).
// La sortie d'une variante contre la référence, à la tolérance de sa précision (P2.45) : sommes en float à 1
// % du pic plus 1 % de la valeur, précision réduite (low_precision) à 3 % plus 2 %.
bool agrees(const std::vector<float>& out, const std::vector<float>& ref, bool low) {
  if (out.size() != ref.size()) return false;
  const float of_peak = low ? 0.03F : 0.01F;
  const float of_value = low ? 0.02F : 0.01F;
  float peak = 0.0F;
  for (const float v : ref) {
    if (std::isfinite(v)) peak = std::max(peak, std::abs(v));
  }
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (std::isnan(out[i]) != std::isnan(ref[i])) return false;
    if (std::isnan(ref[i])) continue;
    if (!(std::abs(out[i] - ref[i]) <= (of_peak * peak) + (of_value * std::abs(ref[i])) + 1e-3F))
      return false;
  }
  return true;
}

// Rend les pipelines d'essai en quittant la portée, quelle qu'en soit l'issue : ceux d'une couche ne servent
// plus à la suivante (autres formes, autres constantes de spécialisation).
class TrialRelease {
 public:
  explicit TrialRelease(std::unique_ptr<PipelineCache>& trials) : trials_(trials) {}
  TrialRelease(const TrialRelease&) = delete;
  TrialRelease& operator=(const TrialRelease&) = delete;
  TrialRelease(TrialRelease&&) = delete;
  TrialRelease& operator=(TrialRelease&&) = delete;
  ~TrialRelease() { trials_.reset(); }

 private:
  std::unique_ptr<PipelineCache>& trials_;
};

// Écart de vitesse sous lequel la précision départage deux variantes.
constexpr double kPrecisionTie = 1.05;
// Au plus ce que le bruit ajoute à kPrecisionTie : une couche mesurée à ± 50 % ne laisse pas une variante
// deux fois plus lente l'emporter par sa précision (sur une RTX 4070 Ti, SPAN restait en sommes float, 17 ms
// au lieu de 9,5).
constexpr double kNoiseTieCap = 0.10;
// Écart type relatif au-delà duquel une mesure se reprend.
constexpr double kNoisy = 0.10;

}  // namespace

// --- Entrées de mesure et signature d'une couche ---

float tuning_input(lower::DataType type, std::uint64_t index) {
  if (type != lower::DataType::F16 && type != lower::DataType::F32) return 0.0F;
  // splitmix64 de l'index dans la période, 24 bits gardés : exacts en float.
  std::uint64_t z = (index % (type == lower::DataType::F16 ? kPatternPeriodF16 : kPatternPeriodF32)) +
                    0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
  z ^= z >> 31U;
  const float v = (static_cast<float>(z >> 40U) / 8388608.0F) - 1.0F;
  return type == lower::DataType::F16 ? kernels::ref::half_to_float(kernels::ref::float_to_half(v)) : v;
}

std::uint64_t layer_signature(const lower::Graph& graph, std::size_t node) {
  const lower::Node& n = graph.nodes[node];
  Signature s;
  s.add(static_cast<std::int64_t>(n.op));
  const auto tensor = [&](lower::TensorId id) {
    if (id == lower::kNoTensor) {
      s.add(std::int64_t{-1});
      return;
    }
    const lower::Tensor& t = graph.tensors[id];
    s.add(static_cast<std::int64_t>(t.kind)).add(static_cast<std::int64_t>(t.type));
    s.add(static_cast<std::int64_t>(t.layout)).add(t.dims);
  };
  for (const lower::TensorId id : n.inputs) tensor(id);
  for (const lower::TensorId id : n.outputs) tensor(id);
  if (const auto* a = std::get_if<lower::ConvAttrs>(&n.attrs)) {
    s.add(a->kernel).add(a->strides).add(a->dilations).add(a->pads);
    s.add(static_cast<std::int64_t>(a->auto_pad)).add(a->group);
    s.add(static_cast<std::int64_t>(a->epilogue.residual)).add(static_cast<std::int64_t>(a->epilogue.act));
    s.add(a->epilogue.alpha).add(a->epilogue.lo).add(a->epilogue.hi);
    s.add(static_cast<std::int64_t>(a->epilogue.gate)).add(a->epilogue.space);
    s.add(static_cast<std::int64_t>(a->epilogue.space_mode));
    s.add(a->in_quant).add(a->out_quant);
  } else if (const auto* t = std::get_if<lower::ConvTransposeAttrs>(&n.attrs)) {
    s.add(t->kernel).add(t->strides).add(t->dilations).add(t->pads).add(t->output_padding);
    s.add(t->output_shape).add(static_cast<std::int64_t>(t->auto_pad)).add(t->group);
  }
  return s.value();
}

// --- Tables pré-réglées ---

Autotuner::Autotuner(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines,
                     DeviceProfile profile, std::filesystem::path cache_file, TunerOptions options,
                     std::span<const PresetTable> presets)
    : context_(context),
      memory_(memory),
      pipelines_(pipelines),
      profile_(std::move(profile)),
      cache_file_(std::move(cache_file)),
      options_(options),
      tables_(select_presets(presets, profile_.family, profile_.driver, candidate_set(profile_.target),
                             kLoweringVersion)),
      period_ns_(timestamp_period(context)) {
  decisions_ = tables_.ignored;
  load_cache();
}

// --- Choix d'une couche ---

namespace {

// À vitesse proche (moins de 5 %, ou de deux écarts types du plus rapide, au plus 10 %), la variante aux
// sommes en float l'emporte sur celle à précision réduite : la précision ne coûte alors rien, et un écart de
// bruit ne tranche pas. `full_precision_us` reçoit la meilleure variante aux sommes float, pour chiffrer le
// gain.
std::optional<Measured> pick_best(std::vector<Measured>& measured, std::optional<double>& full_precision_us) {
  const auto fp16_sums = [](const Measured& m) { return low_precision(m.choice); };
  std::optional<Measured> best;
  for (const Measured& m : measured) {
    if (!fp16_sums(m) && (!full_precision_us || m.median_us < *full_precision_us))
      full_precision_us = m.median_us;
  }
  if (measured.empty()) return best;
  const Measured& quick = std::ranges::min(measured, {}, &Measured::median_us);
  const double noise = std::min(2.0 * quick.spread_us, kNoiseTieCap * quick.median_us);
  const double tie = std::max(kPrecisionTie * quick.median_us, quick.median_us + noise);
  for (Measured& m : measured) {
    if (m.median_us > tie) continue;
    if (!best || fp16_sums(*best) > fp16_sums(m) ||
        (fp16_sums(*best) == fp16_sums(m) && m.median_us < best->median_us))
      best = std::move(m);
  }
  return best;
}

// Les candidats aux sommes en float, plus coopmat_acc16 quand kept_acc16 : ses sommes sont en float16, mais
// sous la porte de bout en bout, la porte peut la rendre à sa tuile en float (tune/gate.h, full_precision).
std::vector<KernelChoice> float_sums(std::span<const KernelChoice> candidates, bool kept_acc16) {
  std::vector<KernelChoice> kept;
  for (const KernelChoice& c : candidates)
    if (!low_precision(c) || (kept_acc16 && c.variant == "coopmat_acc16")) kept.push_back(c);
  return kept;
}

// Noyaux non vérifiés, sous la porte stricte (interpolation, TemporalFix) : aucune porte ne rendrait
// coopmat_acc16 à sa tuile en float, et les artefacts la prenaient sur leurs grandes couches (choix déduit,
// [.isa_audit]) ; DistilDRBA en sommes float16 perd jusqu'à 6 dB. Elle n'y est plus candidate. SPAN (porte
// réduite) la garde : ses sommes float16 sont son choix case cochée aussi, et sans elle, SPAN avec matrices
// passait de 19,4 à 41,9 ms décochée (RTX 4070 Ti, en lecture, cache neuf, ABBA de cinq paires). Vide :
// tous les candidats restent.
std::vector<KernelChoice> gated(const TunerOptions& options, std::span<const KernelChoice> candidates) {
  if (!options.strict && options.verify) return {};
  return float_sums(candidates, options.verify || !options.strict);
}

}  // namespace

std::string candidate_set(const Target& target) {
  const bool matrices = target.matrix_units || target.matrix_m8;
  return std::format("{}{}{}", kCandidateSet, target.matrix_m8 ? "m8" : "", matrices ? "" : "q12");
}

std::expected<KernelChoice, Refusal> Autotuner::choose(const lower::Graph& graph, std::size_t node,
                                                       std::span<const KernelChoice> candidates,
                                                       std::string_view scope, const std::stop_token& stop) {
  const std::span<const KernelChoice> all = candidates;
  const std::vector<KernelChoice> kept = gated(options_, candidates);
  if (!kept.empty()) candidates = kept;
  if (candidates.empty()) return std::unexpected(Refusal{RefusalCode::InputMismatch, "aucun candidat"});
  if (candidates.size() == 1) return candidates.front();
  const std::uint64_t signature = layer_signature(graph, node);
  // La carte et le nom du pilote, pas sa version : une mise à jour du pilote ne remesure rien. La
  // version des candidats : une entrée tranchée avant l'ajout d'une variante est remesurée.
  const std::string key = std::format("{}|{}|{:016x}|{}{}", profile_.stable_key, scope, signature,
                                      candidate_set(profile_.target), options_.strict ? "|strict" : "");
  if (auto hit = from_cache(graph, node, key, candidates)) return *hit;
  // L'autotuner entier mesure tout, tables comprises : ses rangs vont au cache, d'où se refont les tables.
  if (options_.mode == TuneMode::Full) return measure_candidates(graph, node, candidates, key, stop);
  // La table de la famille : ses rangs, dans l'ordre, jusqu'au premier dont la sortie concorde. Un rang à
  // précision réduite se reprend : relevé sur la famille même, il n'y est en tête que s'il y battait les
  // sommes en float de plus que kPrecisionTie, et la porte de bout en bout juge sa perte. Un rang qui ne
  // concorde plus ou n'est plus parmi les candidats (variante retirée, inéligible ici) est passé.
  // En sommes float seulement, sur une petite grille (découpe de K de coopmat,
  // detail::kMatrixSplitMaxPixels), une table dont le premier rang est à précision réduite ne classe ses
  // rangs en float que contre lui : le choix déduit, qui découpe K, passe devant. DistilDRBA en 1080p, RTX
  // 4070 Ti, cache neuf : 3 × 3 192 → 192 en 30 × 17, rangs « coopmat_acc16 1,2 » puis «
  // coopmat 1,2 », ce dernier à 192 µs seul et 335 au moteur, contre 29 et 68 au premier coopmat
  // ([.coopmat_grilles_banc], [.drba_fused_banc]). Sur les grandes grilles, la même règle doublait SPAN (19,4
  // → 38,0 ms par passe) : elle s'y arrête.
  const lower::Dims& out = graph.tensors[graph.nodes[node].outputs[0]].dims;
  const std::uint64_t pixels =
      out.size() == 4 ? static_cast<std::uint64_t>(std::max<std::int64_t>(0, out[0] * out[2] * out[3])) : 0;
  const bool table_low_first = [&] {
    if (kept.empty() || tables_.own == nullptr || pixels == 0 || pixels > detail::kMatrixSplitMaxPixels)
      return false;
    const std::vector<KernelChoice> ranked = ranked_choices(*tables_.own, signature, all);
    return !ranked.empty() && low_precision(ranked.front());
  }();
  const HaloAhead ahead = halo_ahead(graph, node, candidates, pixels);
  if (ahead.all_tables) return default_choice(graph, node, candidates);
  if (tables_.own != nullptr && !table_low_first && !ahead.own_table) {
    // Un essai de l'abaissement passe sa variante devant chaque rang (tune/deduced.h, with_trials).
    std::vector<KernelChoice> ranks =
        with_trials(trial_target(), ranked_choices(*tables_.own, signature, candidates), candidates);
    if (auto chosen = from_ranks(graph, node, ranks, candidates, true)) {
      ++from_table_;
      return *chosen;
    }
    if (std::ranges::contains(tables_.own->entries, signature, &PresetEntry::signature))
      decisions_.push_back(
          std::format("couche {} ({:016x}) : aucun rang de la table ne sert ici (variante "
                      "retirée, inéligible, discordante ou hors de la porte stricte), repli",
                      node, signature));
  }
  // La table voisine, déduite d'une autre famille : ses rangs à précision réduite ne se reprennent pas sans
  // mesure. En liste courte, ses rangs se mesurent, avec le noyau direct, référence des sorties, et le
  // premier candidat matriciel si la voisine n'en a pas. Sans mesure, une voisine sans matrices laisse le
  // défaut, qui les met en tête.
  if (tables_.neighbour != nullptr) {
    const std::vector<KernelChoice> ranks =
        with_trials(trial_target(), ranked_choices(*tables_.neighbour, signature, candidates), candidates);
    if (options_.mode == TuneMode::ShortList && !ranks.empty())
      return measure_candidates(graph, node, short_list(ranks, candidates), key, stop);
    if (drops_matrices(ranks, candidates)) return default_choice(graph, node, candidates);
    if (auto chosen = from_ranks(graph, node, ranks, candidates, false)) {
      ++from_neighbour_;
      return *chosen;
    }
  }
  return default_choice(graph, node, candidates);
}

Autotuner::HaloAhead Autotuner::halo_ahead(const lower::Graph& graph, std::size_t node,
                                           std::span<const KernelChoice> candidates,
                                           std::uint64_t pixels) const {
  // Les tuiles à halo à canaux découpés des petites grilles (tune/deduced.h, small_halo_split), et celles de
  // pas 2 (strided_halo), passent devant la table Ada, relevée avant qu'elles ne soient candidates.
  const std::uint32_t channels = input_channels(graph, node);
  if (conv_stride(graph, node) > 1)
    return {.own_table = strided_halo(profile_.target, candidates, pixels, channels) != nullptr};
  // Sous la porte stricte, les tuiles à halo des grilles moyennes (tune/deduced.h, halo_tile)
  // passent devant les tables, relevées au nœud seul et à basse fréquence : RIFE 4.25 en 1080p, bloc 4, la
  // table Ada y prenait une tuile à 49 µs dans le réseau, contre 40.
  return {
      .own_table = small_halo_split(profile_.target, candidates, pixels, channels) != nullptr,
      .all_tables = options_.strict && halo_tile(profile_.target, candidates, pixels, channels) != nullptr};
}

namespace {

// Les rangs d'une couche mesurée pour le cache : le choix d'abord, puis les autres par temps croissant, au
// plus kPresetRanks, chacun « variante/réglages/temps rapporté au plus rapide ».
std::string ranking_text(const KernelChoice& chosen, std::vector<std::pair<KernelChoice, double>> times) {
  if (times.empty()) return std::format("{}/{}/1.000", chosen.variant, tuning_text(chosen));
  std::ranges::stable_sort(times, {}, &std::pair<KernelChoice, double>::second);
  std::ranges::stable_partition(times, [&](const auto& t) { return t.first == chosen; });
  const double fastest = std::ranges::min(times, {}, &std::pair<KernelChoice, double>::second).second;
  std::string out;
  for (std::size_t i = 0; i < std::min(times.size(), kPresetRanks); ++i) {
    const auto& [choice, us] = times[i];
    out += std::format("{}{}/{}/{:.3f}", out.empty() ? "" : ";", choice.variant, tuning_text(choice),
                       fastest > 0.0 ? us / fastest : 1.0);
  }
  return out;
}

}  // namespace

// Le noyau direct d'abord : sa sortie sert de référence aux autres variantes. Chaque candidat est sondé
// (échauffement de la mesure, sinon la carte reste à basse fréquence et c64_wino était élagué) et comparé.
std::expected<std::vector<Measured>, Refusal> Autotuner::probe_candidates(
    const lower::Graph& graph, std::size_t node, std::span<const KernelChoice> candidates,
    const std::stop_token& stop) {
  std::vector<KernelChoice> order(candidates.begin(), candidates.end());
  std::ranges::stable_partition(order, [](const KernelChoice& c) { return c.variant == "direct"; });
  std::vector<Measured> probes;
  std::optional<Refusal> last_error;
  std::optional<std::vector<float>> reference;
  bool direct_reference = false;  // la référence vient du noyau direct, pas d'une variante seule
  const TunerOptions probe{.warmup = options_.warmup, .passes = 1, .repeats = 1};
  for (const KernelChoice& c : order) {
    if (stop.stop_requested()) return std::unexpected(Refusal{RefusalCode::Cancelled, "autotuner arrêté"});
    auto m = timed(graph, node, c, probe);
    if (!m) {
      last_error = m.error();
      continue;
    }
    if (!reference) {
      reference = std::move(m->output);
      direct_reference = c.variant == "direct";
    } else if (!agrees(m->output, *reference, low_precision(c))) {
      ++rejected_;
      last_error =
          Refusal{RefusalCode::InputMismatch,
                  std::format("{} {} : sortie discordante du noyau direct", c.variant, tuning_text(c))};
      continue;
    }
    // Rendue, pas vidée : clear(), comme « = {} » (affectation d'une initializer_list vide), garde la
    // capacité, soit la sortie entière de la couche par candidat gardé (127 Mo à 1080p), et la mesure d'une
    // chaîne montait à 37 Gio de mémoire vive (RTX 4070 Ti, 65 sorties vivantes à 20 s sur SPAN b8f64).
    give_back(m->output);
    probes.push_back(std::move(*m));
  }
  if (probes.empty()) {
    return std::unexpected(last_error.value_or(Refusal{RefusalCode::InputMismatch, "aucun candidat mesuré"}));
  }
  // Noyau direct en échec : une variante seule n'est vérifiée par rien. Il en faut deux qui concordent.
  if (!direct_reference && probes.size() < 2) {
    ++rejected_;
    return std::unexpected(
        Refusal{RefusalCode::InputMismatch,
                std::format("noyau direct en échec ({}), aucune seconde variante pour vérifier {} {}",
                            last_error ? last_error->detail : std::string("?"), probes.front().choice.variant,
                            tuning_text(probes.front().choice))});
  }
  return probes;
}

// Seuls les candidats sondés à moins de keep_within fois le meilleur sondage sont mesurés en entier.
std::expected<KernelChoice, Refusal> Autotuner::measure_candidates(const lower::Graph& graph,
                                                                   std::size_t node,
                                                                   std::span<const KernelChoice> candidates,
                                                                   const std::string& key,
                                                                   const std::stop_token& stop) {
  const TrialRelease release(trials_);
  auto probed = probe_candidates(graph, node, candidates, stop);
  if (!probed) return std::unexpected(probed.error());
  const std::vector<Measured>& probes = *probed;
  if (probes.size() == 1) {  // un seul candidat concordant : rien à départager
    const KernelChoice& only = probes.front().choice;
    ++measured_;
    decisions_.push_back(std::format("nœud {} ({}) : {} {}, seul concordant", node, graph.nodes[node].name,
                                     only.variant, tuning_text(only)));
    cache_[key] = {.choice = only,
                   .driver = profile_.driver_build,
                   .lowering = kLoweringVersion,
                   .ranking = ranking_text(only, {})};
    return only;
  }
  const double fastest = std::ranges::min(probes, {}, &Measured::median_us).median_us;
  std::vector<Measured> measured;
  std::optional<Refusal> last_error;
  for (const Measured& p : probes) {
    if (p.median_us > options_.keep_within * fastest) {
      ++pruned_;
      continue;
    }
    if (stop.stop_requested()) return std::unexpected(Refusal{RefusalCode::Cancelled, "autotuner arrêté"});
    auto m = timed(graph, node, p.choice, options_);
    if (!m) {
      last_error = m.error();
      continue;
    }
    give_back(m->output);  // déjà comparée au sondage
    measured.push_back(std::move(*m));
  }
  if (!remeasure_noisy(graph, node, measured, stop))
    return std::unexpected(Refusal{RefusalCode::Cancelled, "autotuner arrêté"});
  std::vector<std::pair<KernelChoice, double>> times;
  times.reserve(measured.size());
  for (const Measured& m : measured) times.emplace_back(m.choice, m.median_us);
  // À vitesse proche (moins de 5 %, ou de deux écarts types du plus rapide, au plus 10 %), la variante aux
  // sommes en float l'emporte sur celle à précision réduite : la précision ne coûte alors rien, et un écart
  // de bruit ne tranche pas.
  std::optional<double> full_precision_us;  // la meilleure variante aux sommes float, pour chiffrer le gain
  std::optional<Measured> best = pick_best(measured, full_precision_us);
  if (!best) {
    return std::unexpected(last_error.value_or(Refusal{RefusalCode::InputMismatch, "aucun candidat mesuré"}));
  }
  ++measured_;
  decisions_.push_back(std::format("nœud {} ({}) : {} {}, {:.1f} ± {:.1f} µs parmi {} mesurés", node,
                                   graph.nodes[node].name, best->choice.variant, tuning_text(best->choice),
                                   best->median_us, best->spread_us, measured.size()));
  if (low_precision(best->choice)) {
    reduced_.push_back({.node = node,
                        .variant = best->choice.variant,
                        .chosen_us = best->median_us,
                        .full_precision_us = full_precision_us});
  }
  cache_[key] = {.choice = best->choice,
                 .driver = profile_.driver_build,
                 .lowering = kLoweringVersion,
                 .ranking = ranking_text(best->choice, std::move(times))};
  return best->choice;
}

bool Autotuner::remeasure_noisy(const lower::Graph& graph, std::size_t node, std::vector<Measured>& measured,
                                const std::stop_token& stop) {
  if (measured.empty()) return true;
  const Measured& quick = std::ranges::min(measured, {}, &Measured::median_us);
  if (quick.spread_us <= kNoisy * quick.median_us) return true;
  const TunerOptions longer{
      .warmup = options_.warmup, .passes = options_.passes * 2, .repeats = options_.repeats};
  for (Measured& m : measured) {
    if (stop.stop_requested()) return false;
    if (auto again = timed(graph, node, m.choice, longer)) {
      give_back(again->output);
      m = std::move(*again);
    }
  }
  return true;
}

// --- Mesure d'un candidat ---

std::expected<bool, Refusal> Autotuner::agrees_with_direct(const lower::Graph& graph, std::size_t node,
                                                           const KernelChoice& choice,
                                                           std::span<const KernelChoice> candidates) {
  if (choice.variant == "direct") return true;
  const auto direct = std::ranges::find(candidates, std::string_view("direct"), &KernelChoice::variant);
  // Rien à quoi comparer (la Conv en profondeur n'a que ses réglages) : comme le choix déduit, la porte de
  // bout en bout juge. Refusés, les rangs de la table cédaient au premier réglage, 1,4 à 1,6 fois plus lent
  // sur les Conv en profondeur de TemporalFix (autotune de la RX 6500).
  if (direct == candidates.end()) return true;
  const TunerOptions once{.warmup = 0, .passes = 1, .repeats = 1};
  auto reference = measure_with(pipelines_, graph, node, *direct, once);
  if (!reference) return std::unexpected(reference.error());
  auto mine = measure_with(pipelines_, graph, node, choice, once);
  if (!mine) return std::unexpected(mine.error());
  return agrees(mine->output, reference->output, low_precision(choice));
}

std::expected<const Buffer*, Refusal> Autotuner::pattern(lower::DataType type) {
  const std::size_t bytes = pattern_bytes(type);
  if (bytes == 0) return nullptr;
  std::optional<Buffer>& slot = type == lower::DataType::F16 ? pattern_f16_ : pattern_f32_;
  if (!slot) {
    std::vector<std::byte> host(bytes);
    if (type == lower::DataType::F16) {
      for (std::size_t i = 0; i < bytes / 2; ++i) {
        const std::uint16_t bits = kernels::ref::float_to_half(tuning_input(type, i));
        std::memcpy(host.data() + (2 * i), &bits, 2);
      }
    } else {
      for (std::size_t i = 0; i < bytes / 4; ++i) {
        const float v = tuning_input(type, i);
        std::memcpy(host.data() + (4 * i), &v, 4);
      }
    }
    auto buffer = Buffer::create(context_, memory_, bytes, MemoryUse::Device);
    if (!buffer) return std::unexpected(buffer.error());
    if (auto ok = upload(context_, memory_, *buffer, 0, host); !ok) return std::unexpected(ok.error());
    slot = std::move(*buffer);
  }
  return &*slot;
}

std::expected<Measured, Refusal> Autotuner::measure(const lower::Graph& graph, std::size_t node,
                                                    const KernelChoice& choice) {
  const TrialRelease release(trials_);
  return timed(graph, node, choice, options_);
}

std::expected<PipelineCache*, Refusal> Autotuner::trials() {
  if (!trials_) {
    auto made = PipelineCache::create(context_);
    if (!made) return std::unexpected(made.error());
    trials_ = std::move(*made);
  }
  return trials_.get();
}

std::expected<Measured, Refusal> Autotuner::timed(const lower::Graph& graph, std::size_t node,
                                                  const KernelChoice& choice, const TunerOptions& options) {
  ++timings_;
  auto cache = trials();
  if (!cache) return std::unexpected(cache.error());
  return measure_with(**cache, graph, node, choice, options);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity,readability-function-size)
std::expected<Measured, Refusal> Autotuner::measure_with(PipelineCache& cache, const lower::Graph& graph,
                                                         std::size_t node, const KernelChoice& choice,
                                                         const TunerOptions& options) {
  Lowerer lowerer(graph, profile_.target);
  if (auto ok = lowerer.node(node, choice); !ok) return std::unexpected(ok.error());
  const Program program = lowerer.take();

  // Des tampons neufs pour les tenseurs du nœud et les blobs, ceux-ci écrits dans un tampon de
  // transit commun puis copiés par la préparation ; un tampon factice.
  std::map<std::uint32_t, Buffer> tensors;
  std::vector<Buffer> blobs;
  std::size_t staged = 0;
  for (const auto& bytes : program.blobs) {
    auto buffer =
        Buffer::create(context_, memory_, std::max<std::size_t>(bytes.size(), 4), MemoryUse::Device);
    if (!buffer) return std::unexpected(buffer.error());
    blobs.push_back(std::move(*buffer));
    staged += bytes.size();
  }
  std::optional<Buffer> staging;
  if (staged > 0) {
    auto buffer = Buffer::create(context_, memory_, staged, MemoryUse::Upload);
    if (!buffer) return std::unexpected(buffer.error());
    std::size_t offset = 0;
    for (const auto& bytes : program.blobs) {
      std::memcpy(buffer->mapped() + offset, bytes.data(), bytes.size());
      offset += bytes.size();
    }
    staging = std::move(*buffer);
  }
  auto dummy = Buffer::create(context_, memory_, 256, MemoryUse::Device);
  if (!dummy) return std::unexpected(dummy.error());
  std::optional<Buffer> scratch;
  if (program.scratch_bytes > 0) {
    auto buffer = Buffer::create(context_, memory_, program.scratch_bytes, MemoryUse::Device);
    if (!buffer) return std::unexpected(buffer.error());
    scratch = std::move(*buffer);
  }
  std::vector<const Pipeline*> pipelines;
  std::uint32_t buffers = 0;
  for (const Dispatch& d : program.dispatches) {
    for (const Binding& b : d.bindings) {
      if (b.kind != BindingKind::Tensor || tensors.contains(b.index)) continue;
      const std::uint64_t bytes = (lower::storage_bytes(graph.tensors[b.index]) + 3) / 4 * 4;
      auto buffer = Buffer::create(context_, memory_, bytes, MemoryUse::Device);
      if (!buffer) return std::unexpected(buffer.error());
      tensors.emplace(b.index, std::move(*buffer));
    }
    auto pipeline = cache.get({.shader = d.shader,
                               .constants = d.constants,
                               .buffers = static_cast<std::uint32_t>(d.bindings.size()),
                               .push_bytes = static_cast<std::uint32_t>(d.push.size() * 4),
                               .spirv = spirv::words(d.shader),
                               .subgroup_size = d.subgroup});
    if (!pipeline) return std::unexpected(pipeline.error());
    pipelines.push_back(*pipeline);
    buffers += static_cast<std::uint32_t>(d.bindings.size());
  }
  const auto view = [&](const Binding& b) {
    if (b.kind == BindingKind::Tensor) return tensors.at(b.index).view();
    if (b.kind == BindingKind::Blob) return blobs[b.index].view();
    if (b.kind == BindingKind::Scratch && scratch) return scratch->view();
    return dummy->view();
  };

  // Le motif de chaque entrée, nullptr pour les tenseurs remplis de zéros : une entrée non
  // initialisée pourrait porter des NaN, et la sortie doit pouvoir se comparer d'un candidat à
  // l'autre.
  const lower::Node& n = graph.nodes[node];
  std::map<std::uint32_t, const Buffer*> sources;
  for (const auto& [id, buffer] : tensors) {
    const Buffer* source = nullptr;
    if (std::ranges::contains(n.inputs, static_cast<lower::TensorId>(id))) {
      auto found = pattern(graph.tensors[id].type);
      if (!found) return std::unexpected(found.error());
      source = *found;
    }
    sources.emplace(id, source);
  }
  // La préparation : les zéros, puis les blobs depuis le transit et le motif sur chaque entrée,
  // copié période par période.
  const auto prepare = [&](Recorder& recorder) -> Done {
    for (const auto& [id, buffer] : tensors) {
      if (sources.at(id) != nullptr) continue;
      if (auto ok = recorder.fill(buffer.view(), 0U); !ok) return ok;
    }
    return recorder.commands([&](VkCommandBuffer cb) {
      const DeviceFunctions& fn = context_.fn();
      VkDeviceSize offset = 0;
      for (std::size_t k = 0; staging && k < program.blobs.size(); ++k) {
        const VkDeviceSize size = program.blobs[k].size();
        if (size == 0) continue;
        const VkBufferCopy region{.srcOffset = offset, .dstOffset = 0, .size = size};
        fn.vkCmdCopyBuffer(cb, staging->handle(), blobs[k].handle(), 1, &region);
        offset += size;
      }
      std::vector<VkBufferCopy> regions;
      for (const auto& [id, buffer] : tensors) {
        const Buffer* source = sources.at(id);
        if (source == nullptr) continue;
        regions.clear();
        for (VkDeviceSize at = 0; at < buffer.size(); at += source->size())
          regions.push_back(
              {.srcOffset = 0, .dstOffset = at, .size = std::min(source->size(), buffer.size() - at)});
        fn.vkCmdCopyBuffer(cb, source->handle(), buffer.handle(), static_cast<std::uint32_t>(regions.size()),
                           regions.data());
      }
    });
  };

  // Une passe : les dispatchs du nœud, repeats fois de suite.
  const std::uint32_t repeats = std::max<std::uint32_t>(1, options.repeats);
  std::vector<BufferView> views;
  const PassRecorder pass = [&](Recorder& recorder) -> Done {
    for (std::uint32_t r = 0; r < repeats; ++r) {
      for (std::size_t k = 0; k < program.dispatches.size(); ++k) {
        const Dispatch& d = program.dispatches[k];
        views.clear();
        for (const Binding& b : d.bindings) views.push_back(view(b));
        if (auto ok = recorder.dispatch(*pipelines[k], views, {}, std::as_bytes(std::span(d.push)), d.groups);
            !ok)
          return ok;
      }
    }
    return {};
  };
  const DescriptorLimits shape{.sets = static_cast<std::uint32_t>(program.dispatches.size()) * repeats,
                               .buffers = buffers * repeats,
                               .images = 1};
  auto times = time_passes(shape, prepare, pass, options);
  if (!times) return std::unexpected(times.error());
  if (times->retry) return measure_with(cache, graph, node, choice, *times->retry);
  const std::vector<double>& samples = times->samples;
  Measured result{.choice = choice, .median_us = median(samples), .spread_us = deviation(samples)};
  if (const auto out = tensors.find(n.outputs[0]); out != tensors.end()) {
    std::vector<std::byte> bytes(lower::storage_bytes(graph.tensors[n.outputs[0]]));
    if (auto ok = download(context_, memory_, out->second, 0, bytes); !ok) return std::unexpected(ok.error());
    result.output = as_floats(bytes, graph.tensors[n.outputs[0]].type);
  }
  return result;
}

// --- Passes chronométrées ---

// La préparation et une première passe partent seules, chronométrées sur l'hôte : leur durée borne le nombre
// de passes qu'une soumission enchaîne ensuite (TunerOptions::submit_budget). Toutes d'un seul envoi,
// l'échauffement compris, dépassaient le délai du pilote sur une petite carte : RX 6500 (RADV, Linux 7.2),
// carte perdue au bout de 529 s d'autotune de SPAN en 720p. Au-delà de TunerOptions::slow_pass, cette
// première passe est la seule mesure : un candidat aussi lent ne gagne pas, et le rechauffer coûterait des
// secondes par candidat.
std::expected<Autotuner::PassTimes, Refusal> Autotuner::time_passes(const DescriptorLimits& shape,
                                                                    const PassRecorder& prepare,
                                                                    const PassRecorder& pass,
                                                                    const TunerOptions& options) {
  const bool stamped = period_ns_ > 0.0 && !std::exchange(host_once_, false);
  auto setup = Recorder::begin(context_, memory_, shape);
  if (!setup) return std::unexpected(setup.error());
  if (auto ok = prepare(*setup); !ok) return std::unexpected(ok.error());
  if (auto ok = pass(*setup); !ok) return std::unexpected(ok.error());
  auto recording = setup->finish();
  if (!recording) return std::unexpected(recording.error());
  const auto start = std::chrono::steady_clock::now();
  if (auto ok = context_.submit(**recording); !ok) return std::unexpected(ok.error());
  if (auto ok = context_.wait_on_host((*recording)->last_run()); !ok) return std::unexpected(ok.error());
  const auto first = std::chrono::steady_clock::now() - start;
  // Une passe sans échauffement (vérification de la sortie) : celle-ci suffit.
  if (first > options.slow_pass || (options.warmup == 0 && options.passes <= 1)) {
    const double us = std::chrono::duration<double, std::micro>(first).count();
    return PassTimes{.samples = {us / std::max<std::uint32_t>(1, options.repeats)}};
  }
  if (stamped) return stamped_passes(shape, pass, options, first);
  return host_passes(shape, pass, options);
}

// Par soumissions d'au plus TunerOptions::submit_budget (estimé par la première passe), attendues l'une après
// l'autre pour que le pilote ne les fonde pas en un seul envoi. Chacune pose une estampille avant sa première
// passe et une après chacune : aucun intervalle ne couvre l'attente entre deux soumissions.
std::expected<Autotuner::PassTimes, Refusal> Autotuner::stamped_passes(const DescriptorLimits& shape,
                                                                       const PassRecorder& pass,
                                                                       const TunerOptions& options,
                                                                       std::chrono::nanoseconds first) {
  const std::uint32_t passes = options.warmup + std::max<std::uint32_t>(1, options.passes);
  const std::uint32_t repeats = std::max<std::uint32_t>(1, options.repeats);
  const auto fit = options.submit_budget / std::max(first, std::chrono::nanoseconds{1});
  const auto per_submit = static_cast<std::uint32_t>(std::clamp<std::int64_t>(fit, 1, passes));
  const std::uint32_t submits = (passes + per_submit - 1) / per_submit;
  QueryPool queries(context_, query_functions(context_), passes + submits);
  if (auto ok = queries.create(); !ok) return std::unexpected(ok.error());
  for (std::uint32_t s = 0; s < submits; ++s) {
    const std::uint32_t from = s * per_submit;
    const std::uint32_t count = std::min(per_submit, passes - from);
    auto recorder = Recorder::begin(
        context_, memory_,
        {.sets = shape.sets * count, .buffers = shape.buffers * count, .images = shape.images});
    if (!recorder) return std::unexpected(recorder.error());
    const auto stamp = [&](std::uint32_t index) -> Done {
      return recorder->commands([&](VkCommandBuffer cb) {
        if (index == 0) queries.fn().reset(cb, queries.handle(), 0, queries.count());
        queries.fn().write(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries.handle(), index);
      });
    };
    if (auto ok = stamp(from + s); !ok) return std::unexpected(ok.error());
    for (std::uint32_t i = 0; i < count; ++i) {
      if (auto ok = pass(*recorder); !ok) return std::unexpected(ok.error());
      if (auto ok = stamp(from + s + 1 + i); !ok) return std::unexpected(ok.error());
    }
    auto recording = recorder->finish();
    if (!recording) return std::unexpected(recording.error());
    if (auto ok = context_.submit(**recording); !ok) return std::unexpected(ok.error());
    if (auto ok = context_.wait_on_host((*recording)->last_run()); !ok) return std::unexpected(ok.error());
  }
  // Avec WAIT : la soumission est finie, mais MoltenVK ne range les estampilles qu'un peu après, dans le
  // rappel de fin du tampon de commandes ; sans, il répond VK_NOT_READY.
  std::vector<std::uint64_t> ticks(queries.count());
  if (auto ok = check(
          queries.fn().results(context_.device(), queries.handle(), 0, queries.count(),
                               ticks.size() * sizeof(std::uint64_t), ticks.data(), sizeof(std::uint64_t),
                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
          "vkGetQueryPoolResults");
      !ok) {
    return std::unexpected(ok.error());
  }
  PassTimes out;
  for (std::uint32_t s = 0; s < submits; ++s) {
    const std::uint32_t from = s * per_submit;
    const std::uint32_t count = std::min(per_submit, passes - from);
    const std::span<const std::uint64_t> own = std::span(ticks).subspan(from + s, count + 1);
    if (auto again = stamp_retry(own, options)) return PassTimes{.retry = again};
    for (std::uint32_t i = 0; i < count; ++i) {
      if (from + i < options.warmup) continue;
      out.samples.push_back(static_cast<double>(own[i + 1] - own[i]) * period_ns_ / 1000.0 / repeats);
    }
  }
  return out;
}

// Sans horodatage : une passe par soumission, chronométrée sur l'hôte.
std::expected<Autotuner::PassTimes, Refusal> Autotuner::host_passes(const DescriptorLimits& shape,
                                                                    const PassRecorder& pass,
                                                                    const TunerOptions& options) {
  const std::uint32_t passes = options.warmup + std::max<std::uint32_t>(1, options.passes);
  const std::uint32_t repeats = std::max<std::uint32_t>(1, options.repeats);
  auto recorder = Recorder::begin(context_, memory_, shape);
  if (!recorder) return std::unexpected(recorder.error());
  if (auto ok = pass(*recorder); !ok) return std::unexpected(ok.error());
  auto recording = recorder->finish();
  if (!recording) return std::unexpected(recording.error());
  PassTimes out;
  for (std::uint32_t p = 0; p < passes; ++p) {
    const auto start = std::chrono::steady_clock::now();
    if (auto ok = context_.submit(**recording); !ok) return std::unexpected(ok.error());
    if (auto ok = context_.wait_on_host((*recording)->last_run()); !ok) return std::unexpected(ok.error());
    const auto host = std::chrono::steady_clock::now() - start;
    if (p >= options.warmup)
      out.samples.push_back(std::chrono::duration<double, std::micro>(host).count() / repeats);
  }
  return out;
}

// --- Horodatages ---

// Des estampilles à l'envers ne mesurent rien : la mesure se reprend ; au troisième relevé raté de la séance
// seulement, elle passe à l'hôte pour ce choix et les suivants (un raté isolé ne change plus l'horloge de
// toutes les mesures, P2.45). Des estampilles égales (nœud plus court que la résolution de l'horloge) ne sont
// pas un raté de l'horloge : plus de dispatchs par passe, et, au plafond, l'hôte pour ce choix seul (C45-06).
std::optional<TunerOptions> Autotuner::stamp_retry(std::span<const std::uint64_t> ticks,
                                                   const TunerOptions& options) {
  switch (check_stamps(ticks)) {
    case StampCheck::Ok:
      break;
    case StampCheck::Backwards:
      if (++bad_stamps_ >= 3) period_ns_ = 0.0;
      return options;
    case StampCheck::Flat: {
      const std::uint32_t repeats = std::max<std::uint32_t>(1, options.repeats);
      if (repeats >= kMaxStampRepeats) {
        host_once_ = true;
        return options;
      }
      TunerOptions longer = options;
      longer.repeats = longer_repeats(repeats);
      return longer;
    }
  }
  return std::nullopt;
}

StampCheck check_stamps(std::span<const std::uint64_t> ticks) {
  if (std::ranges::adjacent_find(ticks, std::greater<>()) != ticks.end()) return StampCheck::Backwards;
  if (std::ranges::adjacent_find(ticks, std::equal_to<>()) != ticks.end()) return StampCheck::Flat;
  return StampCheck::Ok;
}

}  // namespace kirari::gpu::vk::net
