// The Vulkan engine's autotuner: choosing and measuring a layer; the contract is in autotune.h.
#include "gpu/vulkan/backend/tune/autotune.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "core/fnv1a.h"
#include "gpu/vulkan/backend/net/artifact.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/engine.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/agreement.h"
#include "gpu/vulkan/backend/tune/deduced.h"
#include "gpu/vulkan/backend/tune/measure.h"
#include "gpu/vulkan/backend/tune/query.h"
#include "gpu/vulkan/backend/tune/trial_guard.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/recording.h"
#include "kernels/ref/half.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net {
namespace {

// 2: direct Conv with several pixels (PIX); 3: required subgroup size; 4: coopmat with 8 subgroups, in wave32
// on AMD, outputs checked against the direct kernel; 5: 3 × 3 Conv through Winograd; 6: coopmat with 16
// subgroups and tm 8 (shared memory of RDNA 4); 7: tolerance by precision, 1 % in float sums; 8: cooperative
// matrix loops unrolled, whose relative timings change; 9: measurements after 24 warm-up passes
// (TunerOptions::warmup); 10: Winograd of the 3 × 3 with 64 channels (c64_wino), warmed-up probes; 11: the
// same Winograd at 16, 32 and 48 channels (c16_wino… c48_wino), which earlier measurements did not see; 12:
// coopmat with weights by 16 × 16 tiles and coopmat K split on small images; 13: Winograd with several tiles
// per invocation (winograd_tiles). A device without matrices adds "q12" there, its tiles of 12 quads
// (add_tiled_candidates, net/lower_conv.cpp), which the "c13" measurements did not see (candidate_set).
constexpr std::string_view kCandidateSet = "c13";

// --- Signatures and outputs ---

// Incremental hash of integers, FNV-1a over their eight bytes.
class Signature {
 public:
  Signature& add(std::int64_t v) {
    std::array<std::byte, 8> b{};
    for (std::size_t k = 0; k < 8; ++k)
      b[k] = static_cast<std::byte>((static_cast<std::uint64_t>(v) >> (8 * k)) & 0xFFU);
    hash_ = core::fnv1a(b, hash_);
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
  std::uint64_t hash_ = core::kFnv1aBasis;
};

double deviation(const std::vector<double>& values) {
  double mean = 0.0;
  for (const double v : values) mean += v;
  mean /= static_cast<double>(values.size());
  double sum = 0.0;
  for (const double v : values) sum += (v - mean) * (v - mean);
  return std::sqrt(sum / static_cast<double>(values.size()));
}

// Bytes of the tuning_input pattern: one period of the type, 0 outside float16 and float.
std::size_t pattern_bytes(lower::DataType type) {
  if (type == lower::DataType::F16) return std::size_t{kPatternPeriodF16} * 2;
  return type == lower::DataType::F32 ? std::size_t{kPatternPeriodF32} * 4 : 0;
}

// The output of a measurement, on the host.
OutputBytes output_bytes(const lower::Graph& graph, std::size_t node, const Measured& measured) {
  OutputBytes out{.type = graph.tensors[graph.nodes[node].outputs[0]].type};
  if (measured.output) out.bytes = {measured.output->mapped(), measured.output->size()};
  return out;
}

// The output tensor of a run read back on the host; nothing if no dispatch bound it.
std::expected<std::optional<Buffer>, Refusal> node_output(VkContext& context, MemoryAllocator& memory,
                                                          const lower::Graph& graph, lower::TensorId id,
                                                          const std::map<std::uint32_t, Buffer>& tensors) {
  const auto out = tensors.find(id);
  if (out == tensors.end()) return std::nullopt;
  return read_back(context, memory, out->second, 0, lower::storage_bytes(graph.tensors[id]));
}

// Returns the trial pipelines when leaving the scope, whatever the outcome: those of one layer no longer
// serve the next one (other shapes, other specialization constants).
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

// Speed difference under which precision decides between two variants.
constexpr double kPrecisionTie = 1.05;
// At most what noise adds to kPrecisionTie: a layer measured at ± 50 % does not let a variant twice as slow
// win through its precision (on an RTX 4070 Ti, SPAN stayed in float sums, 17 ms instead of 9.5).
constexpr double kNoiseTieCap = 0.10;
// Relative standard deviation beyond which a measurement is redone.
constexpr double kNoisy = 0.10;

}  // namespace

// --- Measurement inputs and layer signature ---

float tuning_input(lower::DataType type, std::uint64_t index) {
  if (type != lower::DataType::F16 && type != lower::DataType::F32) return 0.0F;
  // splitmix64 of the index within the period, 24 bits kept: exact in float.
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
    // Two removed attributes held these places: a Conv without an input activation keeps the signature it has
    // in the recorded tables and caches.
    s.add(a->in_slope == 1.0F ? 0.0F : a->in_slope).add(0.0F);
  } else if (const auto* t = std::get_if<lower::ConvTransposeAttrs>(&n.attrs)) {
    s.add(t->kernel).add(t->strides).add(t->dilations).add(t->pads).add(t->output_padding);
    s.add(t->output_shape).add(static_cast<std::int64_t>(t->auto_pad)).add(t->group);
  }
  return s.value();
}

// --- Preset tables ---

Autotuner::Autotuner(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines,
                     DeviceProfile profile, std::filesystem::path cache_file, TunerOptions options,
                     std::span<const PresetTable> presets)
    : context_(context),
      memory_(memory),
      pipelines_(pipelines),
      profile_(std::move(profile)),
      cache_file_(std::move(cache_file)),
      options_(options),
      tables_(select_presets(presets, profile_.family, profile_.driver, profile_.stable_key,
                             candidate_set(profile_.target), kLoweringVersion)),
      period_ns_(timestamp_support(context).period_ns),
      valid_bits_(timestamp_support(context).valid_bits) {
  decisions_ = tables_.ignored;
  load_cache();
}

// --- Choosing a layer ---

namespace {

// At close speed (less than 5 %, or two standard deviations of the fastest, at most 10 %), the variant with
// float sums wins over the reduced precision one: precision then costs nothing, and a noise difference does
// not decide. `full_precision_us` receives the best variant without float16 rounding (announced_precision),
// to quantify the gain.
std::optional<Measured> pick_best(std::vector<Measured>& measured, std::optional<double>& full_precision_us) {
  const auto fp16_sums = [](const Measured& m) { return low_precision(m.choice); };
  std::optional<Measured> best;
  for (const Measured& m : measured) {
    if (!announced_precision(m.choice) && (!full_precision_us || m.median_us < *full_precision_us))
      full_precision_us = m.median_us;
  }
  if (measured.empty()) return best;
  const Measured& quick = *std::ranges::min_element(measured, {}, &Measured::median_us);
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

}  // namespace

std::vector<KernelChoice> float_sums(std::span<const KernelChoice> candidates, bool kept_acc16) {
  std::vector<KernelChoice> kept;
  for (const KernelChoice& c : candidates)
    if (!low_precision(c) || (kept_acc16 && c.variant == "coopmat_acc16")) kept.push_back(c);
  return kept;
}

namespace {

// Unchecked kernels ("Check kernels" unticked), under the strict gate (DistilDRBA, TemporalFix): no gate
// would send coopmat_acc16 back to its float tile, and DistilDRBA in float16 sums loses up to 6 dB: float
// sums only. SPAN (reduced gate) keeps coopmat_acc16: it is its choice with the box ticked too, and without
// it SPAN with matrices went from 19.4 to 41.9 ms unticked (RTX 4070 Ti, in playback, fresh cache, ABBA of
// five pairs). Empty: all candidates stay.
std::vector<KernelChoice> gated(const TunerOptions& options, std::span<const KernelChoice> candidates) {
  if (!options.strict && options.verify) return {};
  return float_sums(candidates, options.verify || !options.strict);
}

}  // namespace

std::string Autotuner::cache_key(std::string_view scope, std::uint64_t signature) const {
  return std::format("{}|{}|{:016x}|{}{}{}", profile_.stable_key, scope, signature,
                     candidate_set(profile_.target), options_.strict ? "|strict" : "",
                     options_.verify ? "" : "|unverified");
}

std::string candidate_set(const Target& target) {
  return std::format("{}{}", kCandidateSet, target.matrix_units ? "" : "q12");
}

std::expected<KernelChoice, Refusal> Autotuner::choose(const lower::Graph& graph, std::size_t node,
                                                       std::span<const KernelChoice> candidates,
                                                       std::string_view scope, const std::stop_token& stop) {
  const std::span<const KernelChoice> all = candidates;
  const std::vector<KernelChoice> kept = gated(options_, candidates);
  if (!kept.empty()) candidates = kept;
  if (candidates.empty()) return std::unexpected(Refusal{RefusalCode::InputMismatch, "no candidate"});
  if (candidates.size() == 1) return candidates.front();
  referenced_ = false;
  const std::string key = cache_key(scope, layer_signature(graph, node));
  if (auto hit = from_cache(graph, node, key, candidates)) return *hit;
  // The full autotuner measures everything, tables included: its ranks go to the cache, from which the tables
  // are rebuilt.
  if (options_.mode == TuneMode::Full) return measure_candidates(graph, node, candidates, key, stop);
  if (const auto untried = rivals(graph, node, candidates); !untried.empty())
    return duel(graph, node, untried, candidates, all, key, stop);
  return known_choice(graph, node, candidates, all);
}

KernelChoice Autotuner::known_choice(const lower::Graph& graph, std::size_t node,
                                     std::span<const KernelChoice> candidates,
                                     std::span<const KernelChoice> all) {
  const std::uint64_t signature = layer_signature(graph, node);
  if (const auto ranks = table_ranks(graph, node, candidates, all)) {
    if (auto chosen = from_ranks(graph, node, *ranks, candidates, *tables_.own, signature)) {
      ++from_table_;
      return *chosen;
    }
    if (std::ranges::contains(tables_.own->entries, signature, &PresetEntry::signature))
      decisions_.push_back(
          std::format("layer {} ({:016x}): no row of the table serves here (variant "
                      "retired, ineligible, mismatching or outside the strict gate), fallback",
                      node, signature));
  }
  return default_choice(graph, node, candidates);
}

// The family's table: its ranks, in order, up to the first whose output agrees. A reduced precision rank is
// taken again: recorded on the family itself, it only leads there if it beat the float sums by more than
// kPrecisionTie, and the end-to-end gate judges its loss. A rank that no longer agrees or is no longer among
// the candidates (variant removed, ineligible here) is skipped. In float sums only, on a small grid (coopmat
// K split, detail::kMatrixSplitMaxPixels), a table whose first rank is reduced precision only ranks its float
// ranks against it: the deduced choice, which splits K, goes first. DistilDRBA at 1080p, RTX 4070 Ti, fresh
// cache: 3 × 3 192 → 192 at 30 × 17, ranks "coopmat_acc16 1,2" then "coopmat 1,2", the latter at 192 µs alone
// and 335 in the engine, against 29 and 68 for the first coopmat ([.coopmat_grids_bench],
// [.drba_fused_bench]). On large grids, the same rule doubled SPAN (19.4 → 38.0 ms per pass): it stops there.
std::optional<std::vector<KernelChoice>> Autotuner::table_ranks(const lower::Graph& graph, std::size_t node,
                                                                std::span<const KernelChoice> candidates,
                                                                std::span<const KernelChoice> all) const {
  if (tables_.own == nullptr) return std::nullopt;
  const std::uint64_t signature = layer_signature(graph, node);
  const std::uint64_t pixels = output_pixels(graph, node);
  const HaloAhead ahead = halo_ahead(graph, node, candidates, pixels);
  if (ahead.all_tables || ahead.own_table) return std::nullopt;
  if (candidates.size() < all.size() && pixels > 0 && pixels <= detail::kMatrixSplitMaxPixels) {
    const std::vector<KernelChoice> ranked = ranked_choices(*tables_.own, signature, all);
    if (!ranked.empty() && low_precision(ranked.front())) return std::nullopt;
  }
  // A lowering recipe puts its variant ahead of each rank (tune/deduced.h, with_recipes).
  return with_recipes(recipe_target(), ranked_choices(*tables_.own, signature, candidates), candidates);
}

std::optional<KernelChoice> Autotuner::first_checked(const lower::Graph& graph, std::size_t node,
                                                     std::span<const KernelChoice> candidates,
                                                     std::string_view scope) const {
  if (!only_checks()) return std::nullopt;
  const std::span<const KernelChoice> all = candidates;
  const std::vector<KernelChoice> kept = gated(options_, candidates);
  if (!kept.empty()) candidates = kept;
  if (candidates.size() < 2) return std::nullopt;
  const std::string key = cache_key(scope, layer_signature(graph, node));
  if (const auto found = cache_.find(key);
      found != cache_.end() && std::ranges::contains(candidates, found->second.choice)) {
    if (found->second.driver == profile_.driver_build) return std::nullopt;
    if (!low_precision(found->second.choice)) return found->second.choice;
  }
  if (const auto ranks = table_ranks(graph, node, candidates, all); ranks && !ranks->empty())
    return ranks->front();
  return default_order(graph, node, candidates).front();
}

void Autotuner::prepare(const lower::Graph& graph, std::span<const std::vector<KernelChoice>> candidates,
                        std::string_view scope, const PipelineWatch& watch) {
  std::vector<Program> programs;
  for (std::size_t node = 0; node < candidates.size(); ++node) {
    const std::optional<KernelChoice> first = first_checked(graph, node, candidates[node], scope);
    const auto direct =
        std::ranges::find(candidates[node], std::string_view("direct"), &KernelChoice::variant);
    if (!first || first->variant == "direct" || direct == candidates[node].end()) continue;
    std::vector<KernelChoice> tried{*direct, *first};
    std::ranges::copy(rivals(graph, node, candidates[node]), std::back_inserter(tried));
    for (const KernelChoice& choice : tried) {
      Lowerer lowerer(graph, profile_.target);
      if (lowerer.node(node, choice)) programs.push_back(lowerer.take());
    }
  }
  prepare_pipelines(pipelines_, programs, watch);
}

Autotuner::HaloAhead Autotuner::halo_ahead(const lower::Graph& graph, std::size_t node,
                                           std::span<const KernelChoice> candidates,
                                           std::uint64_t pixels) const {
  // The halo tiles with split channels of small grids (tune/deduced.h, small_halo_split), and the stride-2
  // ones (strided_halo), go ahead of the Ada table, recorded before they were candidates.
  const std::uint32_t channels = input_channels(graph, node);
  if (conv_stride(graph, node) > 1)
    return {.own_table = strided_halo(profile_.target, candidates, pixels, channels) != nullptr};
  // Under the strict gate, the halo tiles of medium grids (tune/deduced.h, halo_tile) go ahead of the tables,
  // recorded on the node alone and at low frequency: RIFE 4.25 at 1080p, block 4, the Ada table took a tile
  // there at 49 µs in the network, against 40.
  return {
      .own_table = small_halo_split(profile_.target, candidates, pixels, channels) != nullptr,
      .all_tables = options_.strict && halo_tile(profile_.target, candidates, pixels, channels) != nullptr};
}

namespace {

// The ranks of a layer measured for the cache: the choice first, then the others by increasing time, at most
// kPresetRanks, each "variant/settings/time relative to the fastest".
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

// The direct kernel first: its output serves as the reference for the other variants. Each candidate is
// probed (warming up the measurement, otherwise the card stays at low frequency and c64_wino was pruned) and
// compared.
std::expected<std::vector<Measured>, Refusal> Autotuner::probe_candidates(
    const lower::Graph& graph, std::size_t node, std::span<const KernelChoice> candidates,
    const std::stop_token& stop) {
  std::vector<KernelChoice> order(candidates.begin(), candidates.end());
  std::ranges::stable_partition(order, [](const KernelChoice& c) { return c.variant == "direct"; });
  std::vector<Measured> probes;
  std::optional<Refusal> last_error;
  bool referenced = false;        // reference_ holds the output of this layer
  bool direct_reference = false;  // it comes from the direct kernel, not from a single variant
  const TunerOptions probe{.warmup = options_.warmup, .passes = 1, .repeats = 1};
  for (const KernelChoice& c : order) {
    if (stop.stop_requested()) return std::unexpected(Refusal{RefusalCode::Cancelled, "autotuner stopped"});
    auto m = timed(graph, node, c, probe);
    if (!m) {
      last_error = m.error();
      continue;
    }
    if (const OutputBytes out = output_bytes(graph, node, *m); !referenced) {
      reference_.assign(out.bytes.begin(), out.bytes.end());
      referenced = true;
      direct_reference = c.variant == "direct";
    } else if (!agrees(out, {.bytes = reference_, .type = out.type}, low_precision(c))) {
      ++rejected_;
      last_error =
          Refusal{RefusalCode::InputMismatch,
                  std::format("{} {}: mismatching output from the direct kernel", c.variant, tuning_text(c))};
      continue;
    }
    // Given back at once: a layer's whole output per kept candidate (127 MB at 1080p) took the measurement of
    // a chain up to 37 GiB of RAM (RTX 4070 Ti, 65 live outputs at 20 s on SPAN b8f64).
    m->output.reset();
    probes.push_back(std::move(*m));
  }
  if (probes.empty()) {
    return std::unexpected(last_error.value_or(Refusal{RefusalCode::InputMismatch, "no candidate measured"}));
  }
  // Direct kernel failing: a single variant is checked by nothing. Two that agree are needed.
  if (!direct_reference && probes.size() < 2) {
    ++rejected_;
    return std::unexpected(
        Refusal{RefusalCode::InputMismatch,
                std::format("direct kernel failed ({}), no second variant to check {} {}",
                            last_error ? last_error->detail : std::string("?"), probes.front().choice.variant,
                            tuning_text(probes.front().choice))});
  }
  return probes;
}

// Only the candidates probed at less than keep_within times the best probe are measured in full.
std::expected<KernelChoice, Refusal> Autotuner::measure_candidates(const lower::Graph& graph,
                                                                   std::size_t node,
                                                                   std::span<const KernelChoice> candidates,
                                                                   const std::string& key,
                                                                   const std::stop_token& stop) {
  const TrialRelease release(trials_);
  auto probed = probe_candidates(graph, node, candidates, stop);
  if (!probed) return std::unexpected(probed.error());
  const std::vector<Measured>& probes = *probed;
  if (probes.size() == 1) {  // a single agreeing candidate: nothing to decide
    const KernelChoice& only = probes.front().choice;
    ++measured_;
    decisions_.push_back(std::format("node {} ({}): {} {}, the only matching one", node,
                                     graph.nodes[node].name, only.variant, tuning_text(only)));
    cache_[key] = {.choice = only,
                   .driver = profile_.driver_build,
                   .lowering = kLoweringVersion,
                   .ranking = ranking_text(only, {})};
    return only;
  }
  const double fastest = std::ranges::min_element(probes, {}, &Measured::median_us)->median_us;
  std::vector<Measured> measured;
  std::optional<Refusal> last_error;
  for (const Measured& p : probes) {
    if (p.median_us > options_.keep_within * fastest) {
      ++pruned_;
      continue;
    }
    if (stop.stop_requested()) return std::unexpected(Refusal{RefusalCode::Cancelled, "autotuner stopped"});
    auto m = timed(graph, node, p.choice, options_);
    if (!m) {
      last_error = m.error();
      continue;
    }
    m->output.reset();  // already compared at the probe
    measured.push_back(std::move(*m));
  }
  if (!remeasure_noisy(graph, node, measured, stop))
    return std::unexpected(Refusal{RefusalCode::Cancelled, "autotuner stopped"});
  std::vector<std::pair<KernelChoice, double>> times;
  times.reserve(measured.size());
  for (const Measured& m : measured) times.emplace_back(m.choice, m.median_us);
  // At close speed (less than 5 %, or two standard deviations of the fastest, at most 10 %), the variant with
  // float sums wins over the reduced precision one: precision then costs nothing, and a noise difference does
  // not decide.
  std::optional<double> full_precision_us;  // the best variant with float sums, to quantify the gain
  std::optional<Measured> best = pick_best(measured, full_precision_us);
  if (!best) {
    return std::unexpected(last_error.value_or(Refusal{RefusalCode::InputMismatch, "no candidate measured"}));
  }
  ++measured_;
  decisions_.push_back(std::format("node {} ({}): {} {}, {:.1f} ± {:.1f} µs among {} measured", node,
                                   graph.nodes[node].name, best->choice.variant, tuning_text(best->choice),
                                   best->median_us, best->spread_us, measured.size()));
  if (announced_precision(best->choice)) {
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

// --- Kernels timed in turn ---

std::vector<KernelChoice> Autotuner::rivals(const lower::Graph& graph, std::size_t node,
                                            std::span<const KernelChoice> candidates) const {
  if (!options_.duels || !options_.verify) return {};
  std::vector<KernelChoice> untried =
      challengers(profile_.target, candidates, conv_products(graph, node), options_.strict);
  if (options_.guard != nullptr)
    std::erase_if(untried, [&](const KernelChoice& c) { return options_.guard->barred(c.variant); });
  return untried;
}

bool Autotuner::enters(const lower::Graph& graph, std::size_t node, const KernelChoice& untried,
                       std::span<const KernelChoice> candidates) {
  if (options_.guard != nullptr && !options_.guard->enter(untried.variant)) {
    decisions_.push_back(std::format("node {} ({}): {} not tried, its trial cannot be written on disk", node,
                                     graph.nodes[node].name, untried.variant));
    return false;
  }
  const auto same = agrees_with_direct(graph, node, untried, candidates);
  if (same && *same) return true;
  note_rejected(graph, node, untried, same);
  return false;
}

std::expected<KernelChoice, Refusal> Autotuner::duel(const lower::Graph& graph, std::size_t node,
                                                     std::span<const KernelChoice> untried,
                                                     std::span<const KernelChoice> candidates,
                                                     std::span<const KernelChoice> all,
                                                     const std::string& key, const std::stop_token& stop) {
  if (const auto decided = duels_.find(key); decided != duels_.end()) {
    const std::optional<KernelChoice>& winner = decided->second.winner;
    if (!winner || !enters(graph, node, *winner, candidates))
      return known_choice(graph, node, candidates, all);
    if (announced_precision(*winner)) reduced_.push_back({.node = node, .variant = winner->variant});
    beaten_[node] = decided->second.known;
    return *winner;
  }
  std::vector<KernelChoice> entrants{known_choice(graph, node, candidates, all)};
  for (const KernelChoice& rival : untried)
    if (rival != entrants.front() && enters(graph, node, rival, candidates)) entrants.push_back(rival);
  if (entrants.size() == 1) return entrants.front();
  const auto us = timed_in_turn(graph, node, entrants, stop);
  if (!us && us.error().code == RefusalCode::Cancelled) return std::unexpected(us.error());
  if (!us) {
    note_rejected(graph, node, entrants.back(), std::unexpected(us.error()));
    return entrants.front();
  }
  const auto best = static_cast<std::size_t>(std::ranges::min_element(*us) - us->begin());
  const bool won = best != 0 && (*us)[best] * kPrecisionTie < us->front();
  const KernelChoice& kept = entrants[won ? best : 0];
  duels_[key] = {.known = entrants.front(), .winner = won ? std::optional(kept) : std::nullopt};
  std::string line = std::format("node {} ({}):", node, graph.nodes[node].name);
  for (std::size_t k = 0; k < entrants.size(); ++k)
    line += std::format(" {} {} in {:.1f} µs,", entrants[k].variant, tuning_text(entrants[k]), (*us)[k]);
  decisions_.push_back(line + std::format(" {} kept", kept.variant));
  if (!won) return kept;
  beaten_[node] = entrants.front();
  std::erase_if(reduced_, [node](const ReducedChoice& r) { return r.node == node; });
  if (announced_precision(kept)) {
    ReducedChoice reduced{.node = node, .variant = kept.variant, .chosen_us = (*us)[best]};
    if (!announced_precision(entrants.front())) reduced.full_precision_us = us->front();
    reduced_.push_back(std::move(reduced));
  }
  return kept;
}

std::size_t Autotuner::duels_won() const {
  return static_cast<std::size_t>(std::ranges::count_if(
      duels_ | std::views::values, [](const Duel& duel) { return duel.winner.has_value(); }));
}

std::vector<KernelChoice> Autotuner::known_choices(std::span<const KernelChoice> choices) const {
  std::vector<KernelChoice> known(choices.begin(), choices.end());
  for (const auto& [node, choice] : beaten_)
    if (node < known.size()) known[node] = choice;
  return known;
}

std::expected<std::vector<double>, Refusal> Autotuner::timed_in_turn(const lower::Graph& graph,
                                                                     std::size_t node,
                                                                     std::span<const KernelChoice> choices,
                                                                     const std::stop_token& stop) {
  // On the backend's pipelines: the output check has just built them all. As many passes as 40 ms hold, after
  // as many to warm the card up.
  constexpr double kMeasuredUs = 40'000.0;
  TunerOptions options{.warmup = 1, .passes = 1, .repeats = 1, .read_output = false};
  const auto first = measure_with(pipelines_, graph, node, choices.front(), options);
  if (!first) return std::unexpected(first.error());
  options.passes =
      static_cast<std::uint32_t>(std::clamp(kMeasuredUs / std::max(first->median_us, 1.0), 2.0, 24.0));
  options.warmup = options.passes;
  std::vector<double> us(choices.size(), 0.0);
  for (std::size_t turn = 0; turn < 2 * choices.size(); ++turn) {
    if (stop.stop_requested()) return std::unexpected(Refusal{RefusalCode::Cancelled, "autotuner stopped"});
    const std::size_t k = turn < choices.size() ? turn : (2 * choices.size()) - 1 - turn;
    const auto m = measure_with(pipelines_, graph, node, choices[k], options);
    if (!m) return std::unexpected(m.error());
    ++timings_;
    us[k] += m->median_us / 2.0;
  }
  return us;
}

bool Autotuner::remeasure_noisy(const lower::Graph& graph, std::size_t node, std::vector<Measured>& measured,
                                const std::stop_token& stop) {
  if (measured.empty()) return true;
  const Measured& quick = *std::ranges::min_element(measured, {}, &Measured::median_us);
  if (quick.spread_us <= kNoisy * quick.median_us) return true;
  const TunerOptions longer{
      .warmup = options_.warmup, .passes = options_.passes * 2, .repeats = options_.repeats};
  for (Measured& m : measured) {
    if (stop.stop_requested()) return false;
    if (auto again = timed(graph, node, m.choice, longer)) {
      again->output.reset();
      m = std::move(*again);
    }
  }
  return true;
}

// --- Measuring a candidate ---

std::expected<bool, Refusal> Autotuner::agrees_with_direct(const lower::Graph& graph, std::size_t node,
                                                           const KernelChoice& choice,
                                                           std::span<const KernelChoice> candidates) {
  if (choice.variant == "direct") return true;
  const auto direct = std::ranges::find(candidates, std::string_view("direct"), &KernelChoice::variant);
  // Nothing to compare with (the depthwise Conv only has its settings): like the deduced choice, the
  // end-to-end gate judges. Refused, the table's ranks gave way to the first setting, 1.4 to 1.6 times slower
  // on TemporalFix's depthwise Convs (autotune of the RX 6500).
  if (direct == candidates.end()) return true;
  const TunerOptions once{.warmup = 0, .passes = 1, .repeats = 1};
  if (!referenced_) {
    const auto reference = measure_with(pipelines_, graph, node, *direct, once);
    if (!reference) return std::unexpected(reference.error());
    const OutputBytes wanted = output_bytes(graph, node, *reference);
    reference_.assign(wanted.bytes.begin(), wanted.bytes.end());
    referenced_ = true;
  }
  const auto mine = measure_with(pipelines_, graph, node, choice, once);
  if (!mine) return std::unexpected(mine.error());
  const OutputBytes out = output_bytes(graph, node, *mine);
  return agrees(out, {.bytes = reference_, .type = out.type}, low_precision(choice));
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

  // New buffers for the node's tensors and the blobs, the latter written into a common staging buffer then
  // copied by the preparation; a dummy buffer.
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
  std::uint32_t buffers = 0;
  for (const Dispatch& d : program.dispatches) {
    for (const Binding& b : d.bindings) {
      if (b.kind != BindingKind::Tensor || tensors.contains(b.index)) continue;
      const std::uint64_t bytes = (lower::storage_bytes(graph.tensors[b.index]) + 3) / 4 * 4;
      auto buffer = Buffer::create(context_, memory_, bytes, MemoryUse::Device);
      if (!buffer) return std::unexpected(buffer.error());
      tensors.emplace(b.index, std::move(*buffer));
    }
    buffers += static_cast<std::uint32_t>(d.bindings.size());
  }
  const auto pipelines = pipelines_of(cache, program);
  if (!pipelines) return std::unexpected(pipelines.error());
  const auto view = [&](const Binding& b) {
    if (b.kind == BindingKind::Tensor) return tensors.at(b.index).view();
    if (b.kind == BindingKind::Blob) return blobs[b.index].view();
    if (b.kind == BindingKind::Scratch && scratch) return scratch->view();
    return dummy->view();
  };

  // The pattern of each input, nullptr for the tensors filled with zeros: an uninitialized input could carry
  // NaNs, and the output must be comparable from one candidate to the next.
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
  // The preparation: the zeros, then the blobs from the staging buffer and the pattern on each input, copied
  // period by period.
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

  // One pass: the node's dispatches, repeats times in a row.
  const std::uint32_t repeats = std::max<std::uint32_t>(1, options.repeats);
  std::vector<BufferView> views;
  const PassRecorder pass = [&](Recorder& recorder) -> Done {
    for (std::uint32_t r = 0; r < repeats; ++r) {
      for (std::size_t k = 0; k < program.dispatches.size(); ++k) {
        const Dispatch& d = program.dispatches[k];
        views.clear();
        for (const Binding& b : d.bindings) views.push_back(view(b));
        if (auto ok =
                recorder.dispatch(*(*pipelines)[k], views, {}, std::as_bytes(std::span(d.push)), d.groups);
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
  if (!options.read_output) return result;
  auto output = node_output(context_, memory_, graph, n.outputs[0], tensors);
  if (!output) return std::unexpected(output.error());
  result.output = std::move(*output);
  return result;
}

// --- Timed passes ---

// The preparation and a first pass go alone, timed on the host: their duration bounds the number of passes a
// submission then chains (TunerOptions::submit_budget). All in a single submission, the warm-up included,
// exceeded the driver's timeout on a small card: RX 6500 (RADV, Linux 7.2), card lost after 529 s of autotune
// of SPAN at 720p. Beyond TunerOptions::slow_pass, this first pass is the only measurement: a candidate that
// slow does not win, and warming it up again would cost seconds per candidate.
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
  // One pass without warm-up (output check): that one is enough.
  if (first > options.slow_pass || (options.warmup == 0 && options.passes <= 1)) {
    const double us = std::chrono::duration<double, std::micro>(first).count();
    return PassTimes{.samples = {us / std::max<std::uint32_t>(1, options.repeats)}};
  }
  if (stamped) return stamped_passes(shape, pass, options, first);
  return host_passes(shape, pass, options);
}

// By submissions of at most TunerOptions::submit_budget (estimated by the first pass), waited for one after
// the other so that the driver does not merge them into a single submission. Each sets a timestamp before its
// first pass and one after each: no interval covers the wait between two submissions.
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
  // With WAIT: the submission is finished, but MoltenVK only stores the timestamps a little later, in the
  // command buffer's completion callback; without it, it answers VK_NOT_READY.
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
      out.samples.push_back(
          ticks_to_ns(own[i], own[i + 1], {.period_ns = period_ns_, .valid_bits = valid_bits_}) / 1000.0 /
          repeats);
    }
  }
  return out;
}

// Without timestamps: one pass per submission, timed on the host.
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

// --- Timestamps ---

// Reversed timestamps measure nothing: the measurement is redone; only at the third failed reading of the
// session does it move to the host for this choice and the following ones (an isolated failure no longer
// changes the clock of all measurements). Equal timestamps (node shorter than the clock's resolution) are not
// a clock failure: more dispatches per pass, and, at the ceiling, the host for this choice only.
std::optional<TunerOptions> Autotuner::stamp_retry(std::span<const std::uint64_t> ticks,
                                                   const TunerOptions& options) {
  switch (check_stamps(ticks, valid_bits_)) {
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

StampCheck check_stamps(std::span<const std::uint64_t> ticks, std::uint32_t valid_bits) {
  const std::uint64_t mask = valid_bits >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << valid_bits) - 1;
  bool flat = false;
  for (std::size_t i = 1; i < ticks.size(); ++i) {
    const std::uint64_t step = (ticks[i] - ticks[i - 1]) & mask;
    if (step > mask / 2) return StampCheck::Backwards;
    flat = flat || step == 0;
  }
  return flat ? StampCheck::Flat : StampCheck::Ok;
}

}  // namespace kirari::gpu::vk::net
