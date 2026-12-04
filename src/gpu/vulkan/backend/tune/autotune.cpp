#include "gpu/vulkan/backend/tune/autotune.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <functional>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "gpu/vulkan/backend/net/artifact.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/lower.h"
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
// Un appareil à tuiles 8 × 16 × 16 y ajoute « m8 » (candidate_set).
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

// Écart de vitesse sous lequel la précision départage deux variantes.
constexpr double kPrecisionTie = 1.05;
// Au plus ce que le bruit ajoute à kPrecisionTie : une couche mesurée à ± 50 % ne laisse pas une variante
// deux fois plus lente l'emporter par sa précision (sur une RTX 4070 Ti, SPAN restait en sommes float, 17 ms
// au lieu de 9,5).
constexpr double kNoiseTieCap = 0.10;
// Écart type relatif au-delà duquel une mesure se reprend.
constexpr double kNoisy = 0.10;

// --- Cache texte et tables pré-réglées ---

std::string tuning_text(const KernelChoice& c) {
  std::string out;
  for (const std::uint32_t t : c.tuning) out += std::format("{}{}", out.empty() ? "" : ",", t);
  return out;
}

// L'inverse de tuning_text ; une valeur illisible : rien.
std::optional<std::vector<std::uint32_t>> tuning_of(std::string_view text) {
  std::vector<std::uint32_t> out;
  if (text.empty()) return out;
  for (const auto part : std::views::split(text, ',')) {
    const std::string_view item(part.begin(), part.end());
    std::uint32_t v = 0;
    const auto [ptr, ec] = std::from_chars(item.data(), item.data() + item.size(), v);
    if (ec != std::errc{} || ptr != item.data() + item.size()) return std::nullopt;
    out.push_back(v);
  }
  return out;
}

// Le choix que la table pré-réglée de la famille (et du pilote, si elle en nomme un) donne à cette signature,
// s'il est parmi les candidats.
std::optional<KernelChoice> preset_choice(std::span<const PresetTable> presets, const DeviceProfile& profile,
                                          std::uint64_t signature, std::span<const KernelChoice> candidates) {
  for (const PresetTable& table : presets) {
    if (table.family != profile.family) continue;
    if (table.driver && *table.driver != profile.driver) continue;
    for (const PresetEntry& e : table.entries) {
      if (e.signature != signature) continue;
      auto tuning = tuning_of(e.tuning);
      if (!tuning) continue;
      KernelChoice c{.variant = std::string(e.variant), .tuning = std::move(*tuning)};
      if (std::ranges::find(candidates, c) != candidates.end()) return c;
    }
  }
  return std::nullopt;
}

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
    s.add(a->in_quant).add(a->out_quant).add(static_cast<std::int64_t>(a->quant_grid));
  } else if (const auto* t = std::get_if<lower::ConvTransposeAttrs>(&n.attrs)) {
    s.add(t->kernel).add(t->strides).add(t->dilations).add(t->pads).add(t->output_padding);
    s.add(t->output_shape).add(static_cast<std::int64_t>(t->auto_pad)).add(t->group);
  }
  return s.value();
}

// --- Cache de l'autotuner ---

Autotuner::Autotuner(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines,
                     DeviceProfile profile, std::filesystem::path cache_file, TunerOptions options,
                     std::span<const PresetTable> presets)
    : context_(context),
      memory_(memory),
      pipelines_(pipelines),
      profile_(std::move(profile)),
      cache_file_(std::move(cache_file)),
      options_(options),
      presets_(presets),
      period_ns_(timestamp_period(context)) {
  load_cache();
}

void Autotuner::read_cache(std::map<std::string, Remembered>& into) const {
  if (cache_file_.empty()) return;
  std::ifstream in(cache_file_);
  std::string line;
  while (std::getline(in, line)) {
    const std::size_t a = line.find('\t');
    const std::size_t b = a == std::string::npos ? a : line.find('\t', a + 1);
    if (b == std::string::npos) continue;  // ligne abîmée : ignorée, elle se remesurera
    // Quatrième colonne, la version du pilote ; absente des caches plus anciens : revérifiée.
    const std::size_t c = line.find('\t', b + 1);
    auto tuning = tuning_of(std::string_view(line).substr(b + 1, c == std::string::npos ? c : c - b - 1));
    if (tuning) {
      into.try_emplace(
          line.substr(0, a),
          Remembered{.choice = {.variant = line.substr(a + 1, b - a - 1), .tuning = std::move(*tuning)},
                     .driver = c == std::string::npos ? std::string() : line.substr(c + 1)});
    }
  }
}

std::expected<void, Refusal> Autotuner::save() const {
  if (cache_file_.empty()) return {};
  // Par write_file : nom de travail propre à cet écrivain, puis renommage.
  // Les mesures qu'un autre processus (le lecteur, un export) a écrites depuis la lecture sont
  // gardées : les nôtres priment, les siennes s'ajoutent.
  std::map<std::string, Remembered> merged = cache_;
  read_cache(merged);
  std::ostringstream text;
  for (const auto& [key, entry] : merged) {
    text << key << '\t' << entry.choice.variant << '\t' << tuning_text(entry.choice) << '\t' << entry.driver
         << '\n';
  }
  const std::string bytes = text.str();
  return write_file(cache_file_, std::as_bytes(std::span(bytes)));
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

// Sous la porte stricte, les candidats aux sommes en float seuls (coopmat_acc16 en est).
std::vector<KernelChoice> float_sums(std::span<const KernelChoice> candidates) {
  std::vector<KernelChoice> kept;
  for (const KernelChoice& c : candidates)
    if (!low_precision(c) || c.variant == "coopmat_acc16") kept.push_back(c);
  return kept;
}

}  // namespace

std::string candidate_set(const Target& target) {
  return std::format("{}{}", kCandidateSet, target.matrix_m8 ? "m8" : "");
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<KernelChoice, Refusal> Autotuner::choose(const lower::Graph& graph, std::size_t node,
                                                       std::span<const KernelChoice> candidates,
                                                       std::string_view scope, const std::stop_token& stop) {
  const std::vector<KernelChoice> kept =
      options_.strict ? float_sums(candidates) : std::vector<KernelChoice>{};
  if (!kept.empty()) candidates = kept;
  if (candidates.empty()) return std::unexpected(Refusal{RefusalCode::InputMismatch, "aucun candidat"});
  if (candidates.size() == 1) return candidates.front();
  const std::uint64_t signature = layer_signature(graph, node);
  const auto known = [&](const KernelChoice& c) {
    return std::ranges::find(candidates, c) != candidates.end();
  };
  // La carte et le nom du pilote, pas sa version : une mise à jour du pilote ne remesure rien. La
  // version des candidats : une entrée tranchée avant l'ajout d'une variante est remesurée.
  const std::string key = std::format("{}|{}|{:016x}|{}{}", profile_.stable_key, scope, signature,
                                      candidate_set(profile_.target), options_.strict ? "|strict" : "");
  std::optional<KernelChoice> remembered;
  if (const auto found = cache_.find(key); found != cache_.end() && known(found->second.choice)) {
    if (found->second.driver == profile_.driver_build) {
      ++cached_;
      if (low_precision(found->second.choice))
        reduced_.push_back({.node = node, .variant = found->second.choice.variant});
      return found->second.choice;
    }
    remembered = found->second.choice;
  }
  if (!remembered) remembered = preset_choice(presets_, profile_, signature, candidates);
  // Tranché sous une autre version du pilote, ou lu dans la table : sa sortie, pas son temps, se
  // revérifie. Discordante, le nœud se remesure. Un choix à précision réduite se remesure toujours : il ne
  // vaut que par son gain de temps (kPrecisionTie), que rien ne garantit sous un autre pilote ni sur une
  // autre carte de la famille (A45-01).
  if (remembered && low_precision(*remembered)) remembered.reset();
  if (remembered) {
    // Un choix qui ne s'exécute plus (pilote changé, limite dépassée) est discordant : on remesure.
    const auto same = agrees_with_direct(graph, node, *remembered, candidates);
    if (same && *same) {
      ++cached_;
      ++reverified_;
      cache_[key] = {.choice = *remembered, .driver = profile_.driver_build};
      return *remembered;
    }
    ++rejected_;
  }
  // Le noyau direct d'abord : sa sortie sert de référence aux autres variantes. Chaque candidat
  // est sondé (échauffement de la mesure, sinon la carte reste à basse fréquence et c64_wino était élagué) et
  // comparé ; seuls ceux à moins de keep_within fois le meilleur sondage sont mesurés en entier.
  std::vector<KernelChoice> order(candidates.begin(), candidates.end());
  std::ranges::stable_partition(order, [](const KernelChoice& c) { return c.variant == "direct"; });
  struct Probe {
    KernelChoice choice;
    double us = 0.0;
  };
  std::vector<Probe> probes;
  std::optional<Refusal> last_error;
  std::optional<std::vector<float>> reference;
  bool direct_reference = false;  // la référence vient du noyau direct, pas d'une variante seule
  const TunerOptions probe{.warmup = options_.warmup, .passes = 1, .repeats = 1};
  for (const KernelChoice& c : order) {
    if (stop.stop_requested()) return std::unexpected(Refusal{RefusalCode::Cancelled, "autotuner arrêté"});
    auto m = measure_with(graph, node, c, probe);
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
    probes.push_back({.choice = c, .us = m->median_us});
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
  if (probes.size() == 1) {  // un seul candidat concordant : rien à départager
    ++measured_;
    decisions_.push_back(std::format("nœud {} ({}) : {} {}, seul concordant", node, graph.nodes[node].name,
                                     probes.front().choice.variant, tuning_text(probes.front().choice)));
    cache_[key] = {.choice = probes.front().choice, .driver = profile_.driver_build};
    return probes.front().choice;
  }
  const double fastest = std::ranges::min(probes, {}, &Probe::us).us;
  std::vector<Measured> measured;
  for (const Probe& p : probes) {
    if (p.us > options_.keep_within * fastest) {
      ++pruned_;
      continue;
    }
    if (stop.stop_requested()) return std::unexpected(Refusal{RefusalCode::Cancelled, "autotuner arrêté"});
    auto m = measure(graph, node, p.choice);
    if (!m) {
      last_error = m.error();
      continue;
    }
    measured.push_back(std::move(*m));
  }
  if (!remeasure_noisy(graph, node, measured, stop))
    return std::unexpected(Refusal{RefusalCode::Cancelled, "autotuner arrêté"});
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
  cache_[key] = {.choice = best->choice, .driver = profile_.driver_build};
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
    if (auto again = measure_with(graph, node, m.choice, longer)) m = std::move(*again);
  }
  return true;
}

// --- Mesure d'un candidat ---

std::expected<bool, Refusal> Autotuner::agrees_with_direct(const lower::Graph& graph, std::size_t node,
                                                           const KernelChoice& choice,
                                                           std::span<const KernelChoice> candidates) {
  if (choice.variant == "direct") return true;
  const auto direct = std::ranges::find(candidates, std::string_view("direct"), &KernelChoice::variant);
  if (direct == candidates.end()) return false;
  const TunerOptions once{.warmup = 0, .passes = 1, .repeats = 1};
  auto reference = measure_with(graph, node, *direct, once);
  if (!reference) return std::unexpected(reference.error());
  auto mine = measure_with(graph, node, choice, once);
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
  return measure_with(graph, node, choice, options_);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity,readability-function-size)
std::expected<Measured, Refusal> Autotuner::measure_with(const lower::Graph& graph, std::size_t node,
                                                         const KernelChoice& choice,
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
    auto pipeline = pipelines_.get({.shader = d.shader,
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

  // Avec l'horodatage, une seule soumission : la préparation, puis toutes les passes, une
  // estampille avant la première et après chacune (fin de pipeline : chaque intervalle couvre une
  // passe entière). Sans, la préparation à part, puis une passe par soumission, chronométrée sur
  // l'hôte.
  const bool stamped = period_ns_ > 0.0 && !std::exchange(host_once_, false);
  const std::uint32_t passes = options.warmup + std::max<std::uint32_t>(1, options.passes);
  const std::uint32_t repeats = std::max<std::uint32_t>(1, options.repeats);
  const std::uint32_t recorded = stamped ? passes : 1;
  QueryPool queries(context_, query_functions(context_), passes + 1);
  if (stamped) {
    if (auto ok = queries.create(); !ok) return std::unexpected(ok.error());
  } else {
    auto setup = Recorder::begin(context_, memory_);
    if (!setup) return std::unexpected(setup.error());
    if (auto ok = prepare(*setup); !ok) return std::unexpected(ok.error());
    auto recording = setup->finish();
    if (!recording) return std::unexpected(recording.error());
    if (auto ok = context_.submit(**recording); !ok) return std::unexpected(ok.error());
    if (auto ok = context_.wait_on_host((*recording)->last_run()); !ok) return std::unexpected(ok.error());
  }
  auto recorder =
      Recorder::begin(context_, memory_,
                      {.sets = static_cast<std::uint32_t>(program.dispatches.size()) * repeats * recorded,
                       .buffers = buffers * repeats * recorded,
                       .images = 1});
  if (!recorder) return std::unexpected(recorder.error());
  const auto stamp = [&](std::uint32_t index) -> Done {
    if (!stamped) return {};
    return recorder->commands([&](VkCommandBuffer cb) {
      if (index == 0) queries.fn().reset(cb, queries.handle(), 0, queries.count());
      queries.fn().write(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries.handle(), index);
    });
  };
  if (stamped) {
    if (auto ok = prepare(*recorder); !ok) return std::unexpected(ok.error());
  }
  if (auto ok = stamp(0); !ok) return std::unexpected(ok.error());
  std::vector<BufferView> views;
  for (std::uint32_t pass = 0; pass < recorded; ++pass) {
    for (std::uint32_t r = 0; r < repeats; ++r) {
      for (std::size_t k = 0; k < program.dispatches.size(); ++k) {
        const Dispatch& d = program.dispatches[k];
        views.clear();
        for (const Binding& b : d.bindings) views.push_back(view(b));
        if (auto ok =
                recorder->dispatch(*pipelines[k], views, {}, std::as_bytes(std::span(d.push)), d.groups);
            !ok) {
          return std::unexpected(ok.error());
        }
      }
    }
    if (auto ok = stamp(pass + 1); !ok) return std::unexpected(ok.error());
  }
  auto recording = recorder->finish();
  if (!recording) return std::unexpected(recording.error());

  std::vector<double> samples;
  if (stamped) {
    if (auto ok = context_.submit(**recording); !ok) return std::unexpected(ok.error());
    if (auto ok = context_.wait_on_host((*recording)->last_run()); !ok) return std::unexpected(ok.error());
    // Avec WAIT : la soumission est finie, mais MoltenVK ne range les estampilles qu'un peu après,
    // dans le rappel de fin du tampon de commandes ; sans, il répond VK_NOT_READY.
    std::vector<std::uint64_t> ticks(queries.count());
    if (auto ok = check(
            queries.fn().results(context_.device(), queries.handle(), 0, queries.count(),
                                 ticks.size() * sizeof(std::uint64_t), ticks.data(), sizeof(std::uint64_t),
                                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
            "vkGetQueryPoolResults");
        !ok) {
      return std::unexpected(ok.error());
    }
    if (const auto again = stamp_retry(ticks, options)) return measure_with(graph, node, choice, *again);
    for (std::uint32_t pass = options.warmup; pass < passes; ++pass) {
      const double us = static_cast<double>(ticks[pass + 1] - ticks[pass]) * period_ns_ / 1000.0;
      samples.push_back(us / repeats);
    }
  } else {
    for (std::uint32_t pass = 0; pass < passes; ++pass) {
      const auto start = std::chrono::steady_clock::now();
      if (auto ok = context_.submit(**recording); !ok) return std::unexpected(ok.error());
      if (auto ok = context_.wait_on_host((*recording)->last_run()); !ok) return std::unexpected(ok.error());
      const auto host = std::chrono::steady_clock::now() - start;
      if (pass >= options.warmup)
        samples.push_back(std::chrono::duration<double, std::micro>(host).count() / repeats);
    }
  }
  Measured result{.choice = choice, .median_us = median(samples), .spread_us = deviation(samples)};
  if (const auto out = tensors.find(n.outputs[0]); out != tensors.end()) {
    std::vector<std::byte> bytes(lower::storage_bytes(graph.tensors[n.outputs[0]]));
    if (auto ok = download(context_, memory_, out->second, 0, bytes); !ok) return std::unexpected(ok.error());
    result.output = as_floats(bytes, graph.tensors[n.outputs[0]].type);
  }
  return result;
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
