// The autotuner's end-to-end gate: each chosen layer agrees with the direct kernel at its tolerance (1 % in
// float sums, 3 % at reduced precision, tune/autotune.cpp), but allowed differences add up from one layer to
// the next. The whole network is therefore replayed once, on a drawing (dark flat areas, fine lines, two
// shifted images and their grid for an interpolation network), against its twin computed entirely in float:
// the reference is the exact computation, not another float16 network. The floor is the PSNR of the reference
// kernels (the direct kernel of each layer, float sums, float16 storage) against this twin; the autotuner's
// choices pass if they lose at most kGateLossDb below it. Otherwise the reduced precision layers give up
// their place first (float sums for coopmat_acc16, reference kernel otherwise), then the whole network goes
// back to the reference kernels. When the float twin cannot be played (memory, operator without a float
// kernel), the earlier gate judges: quadratic difference to the reference kernels on noise, kNetworkDrift
// (kNetworkDriftLow if a layer is at reduced precision).
#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

inline constexpr double kNetworkDrift = 0.01;
inline constexpr double kNetworkDriftLow = 0.02;
// Loss allowed below the floor of the reference kernels, in dB. Image quality comes before speed: 0.5 dB, a
// rounding noise that stays under the threshold of what can be seen, and not the earlier 3 dB (the rounding
// noise × 1.4). Measured on lavapipe (docs/engines.md): float16 sums everywhere cost SPAN b5f48 4.8 dB on a
// real image, RIFE 4.25 0.1 dB: SPAN therefore keeps its float sums, RIFE can keep reduced precision if the
// gate lets it through.
inline constexpr double kGateLossDb = 0.5;
// Reference kernels that reproduce the twin byte for byte (float32 graph) give kGateExactDb (200 dB) at the
// floor; a variant that is not bit-exact (the order of the sums changes, K split) falls to about 100 dB and
// would be rejected for an invisible rounding difference. An exact floor therefore counts as
// kGateExactFloorDb in the verdict: far above any floor of a float16 network (75 to 82 dB), hence without
// effect on them.
inline constexpr double kGateExactDb = 200.0;
inline constexpr double kGateExactFloorDb = 90.0;
// Above this PSNR against the float computation, a loss cannot be seen, whatever the floor: the mean squared
// error stays under a quarter of a level out of 255. The 0.5 dB rule alone sent SPAN b5f48 back to float sums
// (70 dB against 75): on an Ada GeForce, the Tensor Cores in float sums run half as fast, SPAN runs at each
// displayed frame, and interpolation under Vulkan lost nearly half its frames per second compared with 0.10.3
// for an invisible difference.
inline constexpr double kGateInvisibleDb = 60.0;

// What the gate does with the autotuner's choices, from the PSNRs against the float twin: that of the
// reference kernels (the floor), that of the choices, and that of the same choices without reduced precision
// if they have any. Ordered from best to worst: the build keeps the lesser of two verdicts (backend.cpp,
// fallback of a table that the gate refuses).
enum class GateVerdict : std::uint8_t { Keep, FullPrecision, Reference };
static_assert(GateVerdict::Keep < GateVerdict::FullPrecision &&
              GateVerdict::FullPrecision < GateVerdict::Reference);
// `strict` ("Speed over precision" unchecked): only the kGateLossDb rule, without kGateInvisibleDb.
constexpr GateVerdict gate_verdict(double floor_db, double db, std::optional<double> full_precision_db,
                                   bool strict = false) {
  // A float32 graph (exact floor) keeps the strict rule: precision is wanted there.
  const bool exact = floor_db >= kGateExactDb;
  const double floor = exact ? kGateExactFloorDb : floor_db;
  const auto passes = [&](double got) {
    return got >= floor - kGateLossDb || (!exact && !strict && got >= kGateInvisibleDb);
  };
  if (passes(db)) return GateVerdict::Keep;
  if (full_precision_db && passes(*full_precision_db)) return GateVerdict::FullPrecision;
  return GateVerdict::Reference;
}

// The same graph, every float16 tensor turned into float: same weights, the whole computation in float.
lower::Graph float_twin(const lower::Graph& graph);

// The choices without reduced precision: coopmat_acc16 takes back the same tile in float sums (always offered
// alongside), the other reduced precision variants the reference kernel of their layer.
std::vector<KernelChoice> full_precision(std::span<const KernelChoice> choices,
                                         std::span<const KernelChoice> reference);

// The reference kernel of each node: the "direct" variant when the node offers it, otherwise the first of its
// candidates. Refusal: those of candidates().
std::expected<std::vector<KernelChoice>, Refusal> reference_choices(const lower::Graph& graph,
                                                                    const Target& target);

// The difference between the network's outputs with the `tuned` choices and with the `reference` choices,
// same inputs (tuning_input pattern brought to [0, 1]): the square root of Σ(a − b)² / Σ b² over all outputs;
// +∞ if a value is not finite. Refusal: those of the lowering, of the allocation and of the run.
std::expected<double, Refusal> network_drift(VkContext& context, MemoryAllocator& memory,
                                             PipelineCache& pipelines, const lower::Graph& graph,
                                             std::span<const KernelChoice> tuned,
                                             std::span<const KernelChoice> reference, const Target& target);

// Stop and progress of the gate: it replays the network three to four times, which lasts a few seconds on an
// RTX and much longer under lavapipe. The stop is read before each pipeline and between two replays; report
// receives a fraction of [from, to] as the pipelines are created, then at each set of choices judged.
struct GateWatch {
  std::stop_token stop;
  std::function<void(float fraction, const std::string& stage)> report;
  float from = 0.0F;
  float to = 1.0F;
};

// The gate's drawing, in [0, 1], at the row y and the column x of the channel c: dark flat areas, fine lines,
// gradients and grain.
float gate_drawing(std::int64_t c, std::int64_t y, std::int64_t x);

// The PSNR, against the float twin and on the gate's drawing, of the network's outputs with each of the given
// sets of choices, in their order. Refusal: those of the lowering, of the allocation and of the run.
struct Fidelity {
  std::vector<double> db;
};
std::expected<Fidelity, Refusal> network_fidelity(VkContext& context, MemoryAllocator& memory,
                                                  PipelineCache& pipelines, const lower::Graph& graph,
                                                  std::span<const std::vector<KernelChoice>> sets,
                                                  const Target& target, const GateWatch& watch = {});

struct Gated {
  std::vector<KernelChoice> choices;        // those that pass the gate
  bool against_float = false;               // judged against the float twin (db, floor_db), otherwise by
                                            // drift
  double db = 0.0;                          // PSNR of choices against the float twin
                                            // (Reference: of those refused)
  double floor_db = 0.0;                    // that of the reference kernels
  double drift = 0.0;                       // earlier gate: the difference of the autotuner's choices
  std::optional<Refusal> unjudged;          // why the float twin was not played
  std::string fallback;                     // empty: kept as is; otherwise what was taken back
  GateVerdict verdict = GateVerdict::Keep;  // what choices became: kept, float sums, reference
};

// What the gate keeps, from the figures of network_fidelity: gated, the autotuner's choices, still to be
// judged; sets, those that were played, the reference kernels, those choices and, when they hold reduced
// precision, their float sums (full_precision); played_db, one figure for each. A finite floor is expected.
Gated settle_gate(Gated gated, std::vector<std::vector<KernelChoice>> sets, std::span<const double> played_db,
                  bool strict = false);

// The notice to give the user when layers stay at reduced precision after the gate: their number, the loss
// against the float computation and the time gain measured by the autotuner (`measured`, its records; "not
// measured" for a layer taken from the cache). Empty without a reduced precision layer.
std::string reduced_precision_notice(std::string_view model, std::span<const KernelChoice> choices,
                                     const Gated& gated, std::span<const ReducedChoice> measured);

// The same notice, in figures, for the interface (gpu::Artifact::reduced): the player turns it into a
// sentence.
PrecisionNotice precision_notice(std::span<const KernelChoice> choices, const Gated& gated,
                                 std::span<const ReducedChoice> measured);

// The notice of a fused engine (RIFE, DistilDRBA, TemporalFix), from those of its pieces: the layers added
// up, the worst loss, and the smallest gain (the whole gains at least that much on its announced layers). A
// loss or a gain is measured only if it is for every piece that has something to announce.
PrecisionNotice merge_notices(const PrecisionNotice& whole, const PrecisionNotice& piece);

// The autotuner's choices if they pass the gate; otherwise those that pass it (see above).
std::expected<Gated, Refusal> gate_network(VkContext& context, MemoryAllocator& memory,
                                           PipelineCache& pipelines, const lower::Graph& graph,
                                           std::vector<KernelChoice> tuned, const Target& target,
                                           const GateWatch& watch = {}, bool strict = false);

}  // namespace kirari::gpu::vk::net
