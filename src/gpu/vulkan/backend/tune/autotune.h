// Autotuner of the Vulkan engine: for each node that has several variants (convolutions), keeps a variant
// whose output agrees with the direct kernel's (a driver whose cooperative matrices get it wrong does not
// break the image). Search order: user cache (per GPU and driver name, model and resolution, layer
// signature), preset table recorded on this card (tune/presets.h), then the default candidate; the table of
// another card is not taken without measurement. In TuneMode::Tables, nothing is timed: a table or default
// choice is only checked against the direct kernel, like a cache choice decided under another driver version;
// the default candidate is the one the family's rule deduces (tune/deduced.h). The player always sticks to
// that. In TuneMode::Full (--vk-autotune only), everything the cache does not know is measured, without the
// tables: each candidate is probed (one pass) then, if it is not far from the fastest, timed alone, on
// pseudo-random inputs, through timestamp queries: all its passes (warm-up included, several dispatches
// chained each) in one submission, a timestamp between two, and the median of the counted passes wins.
#pragma once

#include <algorithm>
#include <array>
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

class TrialGuard;  // tune/trial_guard.h

// Signature of a layer: operation, attributes and shapes, types and layouts of its tensors, without the
// values of the weights or the names.
std::uint64_t layer_signature(const lower::Graph& graph, std::size_t node);

// The version of the candidates in the cache key: that of all devices, followed by "q12" on those without
// matrices, whose tiles of 12 quads came after the measurements of the others.
std::string candidate_set(const Target& target);

// The inputs of a measurement: a pseudo-random value in [-1, 1] per element, hash of its index modulo the
// type's period, rounded to the type (float16 or float). A prime period: a shifted neighbour, row or plane
// does not read the same value there, so that a kernel that gets its neighbour, its padding or its channel
// wrong produces a mismatching image. 0 for the other types.
inline constexpr std::uint32_t kPatternPeriodF16 = 32749;  // 65,498 bytes
inline constexpr std::uint32_t kPatternPeriodF32 = 16381;  // 65,524 bytes
float tuning_input(lower::DataType type, std::uint64_t index);

// The reduced precision variants: float16 sums (*_acc16, *_f16p, cN_wino, relay, block_end). Their output is
// allowed a wider difference than that of float sums, per layer as well as end to end.
inline bool low_precision(const KernelChoice& c) {
  return c.variant.ends_with("_acc16") || c.variant.ends_with("_f16p") ||
         (c.variant.starts_with('c') && c.variant.ends_with("_wino")) || c.variant == "relay" ||
         c.variant == "block_end" || c.variant == "window_i8_f16" || c.variant == "dot4_i8_f16";
}

// The variants whose result rounds more than float16 storage with float sums: the reduced precision ones, and
// the Winograd forms in float sums (cN_wino, "c<C>_wino_f32", net/conv_cn_wino.h; resident with its first
// setting at 1, net/conv_resident.h; matrix_wino, net/conv_matrix_wino.h; lane_wino, net/conv_lane_wino.h;
// wino_resident, net/conv_resident_wino.h), whose transformed weights and input transform round in float16
// before the float sums. Those keep the per-layer tolerance and the strict gate of float sums (the end-to-end
// gate measures their loss against the float twin), but their loss is announced with the others
// (PrecisionNotice).
inline bool announced_precision(const KernelChoice& c) {
  return low_precision(c) || (c.variant.starts_with('c') && c.variant.ends_with("_wino_f32")) ||
         (c.variant == "resident" && !c.tuning.empty() && c.tuning.front() == 1) ||
         c.variant == "matrix_wino" || c.variant == "lane_wino" || c.variant == "wino_resident";
}

// The candidates with float sums (none of low_precision), plus coopmat_acc16 when kept_acc16: its sums are in
// float16, but under the end-to-end gate, the gate can send it back to its float tile (tune/gate.h,
// full_precision).
std::vector<KernelChoice> float_sums(std::span<const KernelChoice> candidates, bool kept_acc16 = false);

// What the timestamps of a measurement say. Reversed: the clock is wrong, the measurement is redone and, at
// the third reading, moves to the host for all following ones. Equal: the resolution of the driver's clock
// exceeds the pass's duration (small node), which does not incriminate the clock: more dispatches are chained
// per pass, and, at the ceiling, this choice alone is timed on the host. The differences are taken modulo
// 2^valid_bits (timestampValidBits): a counter that wraps between two stamps is not reversed; a difference
// past half the counter's range is.
enum class StampCheck : std::uint8_t { Ok, Backwards, Flat };
StampCheck check_stamps(std::span<const std::uint64_t> ticks, std::uint32_t valid_bits = 64);
inline constexpr std::uint32_t kMaxStampRepeats = 192;
// The dispatches per pass to try when the timestamps are equal: four times as many, up to the ceiling.
constexpr std::uint32_t longer_repeats(std::uint32_t repeats) {
  const std::uint32_t grown = std::max<std::uint32_t>(1, repeats) * 4;
  return grown > kMaxStampRepeats ? kMaxStampRepeats : grown;
}

// What the autotuner times. Tables, the default: nothing but the duels (TunerOptions::duels); the first
// launch on a recorded card otherwise only waits for the output check. Full: the full autotuner, the bench
// that fills the tables; no table serves there, so that each layer receives its measured ranks.
enum class TuneMode : std::uint8_t { Tables, Full };

struct TunerOptions {
  // Passes not counted: enough for the card, idle during the candidate's compilation, to ramp its frequency
  // back up (2 let an RTX 4070 Ti measure at low frequency and choose slower variants in playback: SPAN 720p
  // at 13–14 ms instead of 8).
  std::uint32_t warmup = 24;
  std::uint32_t passes = 9;   // measured passes: the median counts
  std::uint32_t repeats = 3;  // dispatches chained per pass
  // After a probe of each candidate (one pass), only those within this factor of the fastest are measured in
  // full.
  double keep_within = 2.0;
  // The strict gate (BuildRequest::strict), or no float16 sums (float_sums): the reduced precision variants
  // without a float-sum twin (every low_precision except coopmat_acc16) are not measured. The gate would
  // replace them with the reference kernel of their layer: a refused FP16 Winograd became a direct kernel
  // three times slower.
  bool strict = false;
  // "Check kernels" (BackendInit::kernel_check): each choice is compared with the direct kernel. Unchecked,
  // nothing is compared and the end-to-end gate does not run; with nothing left to judge a precision loss,
  // only the variants with float sums stay candidates, plus coopmat_acc16 outside the strict gate (SPAN,
  // Autotuner::choose).
  bool verify = true;
  // Tables, always at load time, table or not: an unknown layer takes the deduced choice (tune/deduced.h).
  // Full only on request (--vk-autotune, kTrialVkAutotune).
  TuneMode mode = TuneMode::Tables;
  // Tables: a large layer with kernels that no card of its family has measured (tune/deduced.h, challengers)
  // times them against the choice they would replace, once per signature, and keeps the fastest one. Without
  // the output check (verify), nothing runs before playback: no duel.
  bool duels = true;
  // The untried kernels are written there before their first run, and those it bars stay out (tune/
  // trial_guard.h). None: nothing survives a crash of the driver during a duel.
  TrialGuard* guard = nullptr;
  // The node's output read back (Measured::output); a timing alone does without.
  bool read_output = true;
  // Target duration of a measurement submission, and duration of a first pass beyond which it alone measures
  // the candidate (Autotuner::time_passes): far below the driver's timeout (amdgpu, Windows: 2 s), even when
  // the first, cold pass underestimates a following one.
  std::chrono::nanoseconds submit_budget = std::chrono::milliseconds(250);
  std::chrono::nanoseconds slow_pass = std::chrono::milliseconds(200);
};

// A measurement: the choice and its median, in microseconds per run of the node.
struct Measured {
  KernelChoice choice;
  double median_us = 0.0;
  double spread_us = 0.0;  // standard deviation of the passes
  // The node's output on the tuning_input inputs, read back: choose() compares it with the direct kernel's.
  std::optional<Buffer> output;
};

// A layer whose kept choice is announced (announced_precision), with its time gain: the median of the choice
// and that of the best variant without float16 rounding measured alongside (nothing: not measured, choice
// taken from the cache or float variant set aside at its probe). From a preset table, the two are the times
// the table recorded relative to its fastest rank (from_table): a gain measured on the table's card, not on
// this one. Serves to announce the loss accepted for speed.
struct ReducedChoice {
  std::size_t node = 0;
  std::string variant;
  double chosen_us = 0.0;
  std::optional<double> full_precision_us;
  bool from_table = false;
};

// The target of the lowering recipes (tune/deduced.h): without cN_wino first under the checked strict gate,
// whose float16 products make it fail on the whole piece (TemporalFix, RTX 4070 Ti: encoder 78.9 dB against
// 86.1 with reference kernels, window 74.1 against 85.3), and the whole piece then went to reference kernels
// (window +11.8 %).
Target lowering_recipe_target(Target target, const TunerOptions& options);

class Autotuner {
 public:
  // presets: the preset tables (the player's outside the tests). Those of another version of the candidates
  // or of the lowering are set aside here, one line of decisions() each.
  Autotuner(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, DeviceProfile profile,
            std::filesystem::path cache_file, TunerOptions options = {},
            std::span<const PresetTable> presets = preset_tables());

  // The best choice of the node among candidates (non-empty). scope distinguishes the model and the
  // resolution. Refusal: Cancelled (stop requested), those of the lowering and of the run.
  std::expected<KernelChoice, Refusal> choose(const lower::Graph& graph, std::size_t node,
                                              std::span<const KernelChoice> candidates,
                                              std::string_view scope, const std::stop_token& stop = {});

  // Creates together the pipelines that choose() will ask for to check these layers of a network, one list of
  // candidates per node (net/build.cpp): those of the direct kernel and of the choice tried first.
  void prepare(const lower::Graph& graph, std::span<const std::vector<KernelChoice>> candidates,
               std::string_view scope, const PipelineWatch& watch = {});

  // The layers are checked without any being measured: the player's openings (TuneMode::Tables), "Check
  // kernels" on.
  bool only_checks() const { return options_.verify && options_.mode == TuneMode::Tables; }

  // Measures a single choice (bench, tests). Refusal: those of the lowering and of the run.
  std::expected<Measured, Refusal> measure(const lower::Graph& graph, std::size_t node,
                                           const KernelChoice& choice);

  // Writes the cache, one entry per line: "key, variant, settings, driver version" and, for a measured layer,
  // "lowering version, ranks". A table or default choice is not written there: a newer table takes effect
  // without the cache hiding it. Refusal CacheIo.
  std::expected<void, Refusal> save() const;

  std::size_t measured() const { return measured_; }      // choices decided by measurement
  std::size_t timings() const { return timings_; }        // candidates timed (probe and measurement)
  std::size_t from_table() const { return from_table_; }  // choices from the family's table
  std::size_t defaulted() const { return defaulted_; }    // default candidate, for lack of a table
  std::size_t cached() const { return cached_; }          // choices read from the cache or a table
  std::size_t rejected() const { return rejected_; }      // candidates set aside: mismatching output
  std::size_t pruned() const { return pruned_; }          // candidates set aside at their probe
  // choices taken from another version of the driver or of the table, output checked again (counted in
  // cached)
  std::size_t reverified() const { return reverified_; }
  // Kinds of layers (one signature) whose known choice was timed against untried kernels (TunerOptions::
  // duels), and those where one of these won.
  std::size_t duels() const { return duels_.size(); }
  std::size_t duels_won() const;
  // These choices with each layer that an untried kernel won given back to the known choice it was timed
  // against: what the end-to-end gate falls back on (tune/gate.h).
  std::vector<KernelChoice> known_choices(std::span<const KernelChoice> choices) const;
  // Trial pipelines still alive: none between two layers (see trials_).
  std::size_t trial_pipelines() const { return trials_ ? trials_->size() : 0; }
  // One line per choice decided by measurement (layer, variant, median and standard deviation), and one per
  // preset table ignored (another version of the candidates or of the lowering), for the log.
  const std::vector<std::string>& decisions() const { return decisions_; }
  // A layer went back to its direct kernel because its check found no GPU memory: not a verdict on the
  // kernel.
  bool short_of_memory() const { return short_of_memory_; }
  // The layers whose choice is reduced precision, in the order choose() decided them.
  const std::vector<ReducedChoice>& reduced() const { return reduced_; }

 private:
  // --- Lookup without measurement (tune/autotune_lookup.cpp) ---
  // The layer's line in the user cache: the card and the driver's name, not its version, since a driver
  // update re-measures nothing; the version of the candidates, since an entry decided before a variant was
  // added is measured again. An entry decided without the check against the direct kernel (--no-kernel-check)
  // keeps to itself: never taken back unchecked once the check is on again.
  std::string cache_key(std::string_view scope, std::uint64_t signature) const;
  // The choice that choose() compares first with the direct kernel. Nothing: it compares none.
  std::optional<KernelChoice> first_checked(const lower::Graph& graph, std::size_t node,
                                            std::span<const KernelChoice> candidates,
                                            std::string_view scope) const;
  // The user cache's choice: as is under the same driver version; under another, its output checked again,
  // and nothing if it is reduced precision (its gain does not carry over from one driver to another).
  std::optional<KernelChoice> from_cache(const lower::Graph& graph, std::size_t node, const std::string& key,
                                         std::span<const KernelChoice> candidates);
  // The first of a table's ranks whose output agrees with the direct kernel. An announced choice takes the
  // gain `table` recorded at `signature` (table_gain).
  std::optional<KernelChoice> from_ranks(const lower::Graph& graph, std::size_t node,
                                         std::span<const KernelChoice> ranks,
                                         std::span<const KernelChoice> candidates, const PresetTable& table,
                                         std::uint64_t signature);
  // The input channels of a group of a Conv with several taps (0: a 1 × 1, or not a Conv).
  static std::uint32_t input_channels(const lower::Graph& graph, std::size_t node);
  // Those of a 1 × 1 Conv (0: another layer).
  static std::uint32_t pointwise_channels(const lower::Graph& graph, std::size_t node);
  // The largest stride of a Conv (1: another layer).
  static std::uint32_t conv_stride(const lower::Graph& graph, std::size_t node);
  // The products of a pass of a Conv, its output pixels, batch included, × its weights, or of a MatMul (0:
  // another layer).
  static std::uint64_t layer_products(const lower::Graph& graph, std::size_t node);
  // The output pixels of a layer, batch included (0: not an image).
  static std::uint64_t output_pixels(const lower::Graph& graph, std::size_t node);
  // The halo tiles of the deduced choice that go ahead of the tables, recorded without them: ahead of the
  // family's (own_table), or ahead of all (all_tables).
  struct HaloAhead {
    bool own_table = false;
    bool all_tables = false;
  };
  HaloAhead halo_ahead(const lower::Graph& graph, std::size_t node, std::span<const KernelChoice> candidates,
                       std::uint64_t pixels) const;
  // The ranks of the family's table to try, in order; nothing when the default choice goes ahead of them.
  // all: the candidates before `gated` set some aside.
  std::optional<std::vector<KernelChoice>> table_ranks(const lower::Graph& graph, std::size_t node,
                                                       std::span<const KernelChoice> candidates,
                                                       std::span<const KernelChoice> all) const;
  // What default_choice tries, in order: what a lowering recipe takes first in its place (tune/deduced.h),
  // then the deduced choice.
  std::vector<KernelChoice> default_order(const lower::Graph& graph, std::size_t node,
                                          std::span<const KernelChoice> candidates) const;
  // The choice of the table, or else the default one: nothing is timed.
  KernelChoice known_choice(const lower::Graph& graph, std::size_t node,
                            std::span<const KernelChoice> candidates, std::span<const KernelChoice> all);
  // The default candidate (the first); if its output differs from the direct kernel's, the direct kernel.
  KernelChoice default_choice(const lower::Graph& graph, std::size_t node,
                              std::span<const KernelChoice> candidates);

  // --- Measurement (tune/autotune.cpp) ---
  // Probes, measures and decides between the candidates; the choice and its ranks go to the cache.
  std::expected<KernelChoice, Refusal> measure_candidates(const lower::Graph& graph, std::size_t node,
                                                          std::span<const KernelChoice> candidates,
                                                          const std::string& key,
                                                          const std::stop_token& stop);
  // The untried kernels to time against the known choice (TunerOptions::duels); empty without one.
  std::vector<KernelChoice> rivals(const lower::Graph& graph, std::size_t node,
                                   std::span<const KernelChoice> candidates) const;
  // The fastest of `untried` whose output agrees, if it is faster than known_choice here, known_choice
  // otherwise. The first layer of a signature decides for the others, whose output is still checked on their
  // own weights. Nothing goes to the cache: another build (another driver, rule or table) times them again.
  // Refusal: Cancelled.
  std::expected<KernelChoice, Refusal> duel(const lower::Graph& graph, std::size_t node,
                                            std::span<const KernelChoice> untried,
                                            std::span<const KernelChoice> candidates,
                                            std::span<const KernelChoice> all, const std::string& key,
                                            const std::stop_token& stop);
  // The times of several settings in µs, each the mean of two measurements in the order a, b, c, c, b, a: a
  // frequency that climbs weighs on all. Refusal: Cancelled, those of the run.
  std::expected<std::vector<double>, Refusal> timed_in_turn(const lower::Graph& graph, std::size_t node,
                                                            std::span<const KernelChoice> choices,
                                                            const std::stop_token& stop);
  // Each candidate probed (one pass) and its output compared with the direct kernel's; the agreeing ones.
  std::expected<std::vector<Measured>, Refusal> probe_candidates(const lower::Graph& graph, std::size_t node,
                                                                 std::span<const KernelChoice> candidates,
                                                                 const std::stop_token& stop);
  // A measurement that times (probe, measurement, retry), counted in timings(), on the trial pipelines. The
  // output checks only go through measure_with, on the backend's.
  std::expected<Measured, Refusal> timed(const lower::Graph& graph, std::size_t node,
                                         const KernelChoice& choice, const TunerOptions& options);
  std::expected<Measured, Refusal> measure_with(PipelineCache& cache, const lower::Graph& graph,
                                                std::size_t node, const KernelChoice& choice,
                                                const TunerOptions& options);
  // The cache of the trial pipelines, created at the first measurement.
  std::expected<PipelineCache*, Refusal> trials();
  // Noisy measurements (standard deviation beyond kNoisy of the fastest's median) are redone once, with twice
  // as many passes; false if a stop is requested.
  bool remeasure_noisy(const lower::Graph& graph, std::size_t node, std::vector<Measured>& measured,
                       const std::stop_token& stop);
  // --- Timed passes (tune/autotune.cpp) ---
  using PassRecorder = std::function<Done(Recorder&)>;
  struct PassTimes {
    std::vector<double> samples;        // µs per repetition, of the counted passes (after the warm-up)
    std::optional<TunerOptions> retry;  // worthless timestamps: the measurement is redone with these options
  };
  // The preparation and the passes of a measurement, recorded by prepare and pass; shape: the descriptors of
  // a pass. Refusal: those of the recording, of the submission, of the wait and of the timestamps.
  std::expected<PassTimes, Refusal> time_passes(const DescriptorLimits& shape, const PassRecorder& prepare,
                                                const PassRecorder& pass, const TunerOptions& options);
  std::expected<PassTimes, Refusal> stamped_passes(const DescriptorLimits& shape, const PassRecorder& pass,
                                                   const TunerOptions& options,
                                                   std::chrono::nanoseconds first);
  std::expected<PassTimes, Refusal> host_passes(const DescriptorLimits& shape, const PassRecorder& pass,
                                                const TunerOptions& options);
  // The options of a retry of the measurement if its timestamps are worthless, otherwise nothing.
  std::optional<TunerOptions> stamp_retry(std::span<const std::uint64_t> ticks, const TunerOptions& options);
  // Does choice's output agree with that of a direct kernel among the candidates? True for a direct kernel,
  // and without a direct kernel among them (nothing to compare: the end-to-end gate judges).
  std::expected<bool, Refusal> agrees_with_direct(const lower::Graph& graph, std::size_t node,
                                                  const KernelChoice& choice,
                                                  std::span<const KernelChoice> candidates);
  // The same for an untried kernel; one that does not agree is noted (note_rejected).
  bool enters(const lower::Graph& graph, std::size_t node, const KernelChoice& untried,
              std::span<const KernelChoice> candidates);
  // A reused choice (cache, table, default) refused by this check: counted, and its reason in decisions()
  // (debug log at build time), without which a fallback to the direct kernel went unseen.
  void note_rejected(const lower::Graph& graph, std::size_t node, const KernelChoice& choice,
                     const std::expected<bool, Refusal>& same);
  Target recipe_target() const { return lowering_recipe_target(profile_.target, options_); }
  // The type's tuning_input pattern, uploaded at the first call then copied to each input; nullptr outside
  // float16 and float.
  std::expected<const Buffer*, Refusal> pattern(lower::DataType type);

  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  DeviceProfile profile_;
  std::filesystem::path cache_file_;
  TunerOptions options_;
  PresetSelection tables_;
  // Period and valid bits of the timestamps; period_ns 0: no timestamp queries, host measurement.
  double period_ns_ = 0.0;
  std::uint32_t valid_bits_ = 64;
  // Timestamp readings that do not advance: each is measured again; at the third, the measurement moves to
  // the host.
  std::uint32_t bad_stamps_ = 0;
  bool host_once_ =
      false;  // the next measurement is timed on the host, without changing the clock of the others
  std::vector<std::string> decisions_;
  std::vector<ReducedChoice> reduced_;
  struct Remembered {
    KernelChoice choice;
    std::string driver;  // DeviceProfile::driver_build under which its output was checked
    // For a measured layer only: the measurement's kLoweringVersion, and its ranks
    // ("variant/settings/relative time" separated by ";"), which tools/vk/presets_from_cache.py reads.
    std::uint32_t lowering = 0;
    std::string ranking;
  };
  std::map<std::string, Remembered> cache_;
  // The lines of the cache file, added to `into` without overwriting what it already contains.
  void read_cache(std::map<std::string, Remembered>& into) const;
  void load_cache() { read_cache(cache_); }
  std::size_t measured_ = 0;
  std::size_t cached_ = 0;
  std::size_t rejected_ = 0;
  bool short_of_memory_ = false;
  std::size_t pruned_ = 0;
  std::size_t reverified_ = 0;
  std::size_t timings_ = 0;
  std::size_t from_table_ = 0;
  std::size_t defaulted_ = 0;
  struct Duel {
    KernelChoice known;
    std::optional<KernelChoice> winner;  // the untried kernel that won
  };
  std::map<std::string, Duel> duels_;           // by cache_key
  std::map<std::size_t, KernelChoice> beaten_;  // by node, the known choice that an untried kernel replaced
  // The pipelines of the timed variants, apart from the backend's and returned after each measured layer,
  // with the VkPipelineCache that keeps their code: each variant of a layer is its own pipeline (its shapes
  // are specialization constants), and the driver keeps its own in RAM. In the backend's cache, they stayed
  // until the end (about 6 MB each under lavapipe: 1 GiB for SPAN b8f64, tens of GiB for a whole chain) and
  // went to the pipeline file. The kept choice is compiled once more for the engine.
  std::unique_ptr<PipelineCache> trials_;
  std::optional<Buffer> pattern_f16_;
  std::optional<Buffer> pattern_f32_;
  // The direct kernel's output, kept while the others of its layer run: on the host, out of the card's
  // budget, in memory that the next layers use again.
  std::vector<std::byte> reference_;
  bool referenced_ = false;  // agrees_with_direct has filled reference_ for the layer being chosen
};

}  // namespace kirari::gpu::vk::net
