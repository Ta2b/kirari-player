// The autotuner's end-to-end gate: each chosen layer agrees with the direct kernel at its tolerance (1 % in
// float sums, 3 % at reduced precision, tune/autotune.cpp), but allowed differences add up from one layer to
// the next. The whole network is therefore replayed once, on a drawing (dark flat areas, fine lines, two
// shifted images and their grid for an interpolation network), against its twin computed entirely in float:
// the reference is the exact computation, not another float16 network. The floor is the PSNR of the reference
// kernels (the direct kernel of each layer, float sums, float16 storage) against this twin; the autotuner's
// choices pass if they lose at most kGateLossDb below it, or if what they add to its error cannot be seen
// (added_error_db). Otherwise (gate_order) the layers that a kernel without any record won go back to the
// choice known before it, from the input on, then the reduced precision layers give up their place (float
// sums for coopmat_acc16, reference kernel otherwise), then the whole network goes back to the reference
// kernels. When the float twin cannot be played (memory, operator without a float kernel), the earlier gate
// judges: quadratic difference to the reference kernels on noise, kNetworkDrift (kNetworkDriftLow if a layer
// is at reduced precision).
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
#include "gpu/vulkan/compute/buffer.h"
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
// Above this PSNR, what the choices add to the error of the reference kernels cannot be seen, whatever the
// floor: its mean square stays under a quarter of a level out of 255. The 0.5 dB rule alone sent SPAN b5f48
// back to float sums (70 dB against 75): on an Ada GeForce, the Tensor Cores in float sums run half as fast,
// SPAN runs at each displayed frame, and interpolation under Vulkan lost nearly half its frames per second
// compared with 0.10.3 for an invisible difference.
inline constexpr double kGateInvisibleDb = 60.0;
// The same for an upscaler, whose output goes to the screen and feeds no other network. The gate's drawing is
// harsher than pictures: at 55 dB on it, the kernels in waves of SPAN Sharp1 Performance keep 70 to 80 dB on
// drawings of 1080 lines shown in 4K and 66 on dense lines, no value off by more than two levels
// (docs/engines.md).
inline constexpr double kGateUpscalerDb = 55.0;
// The same under the strict gate, whose networks feed one another: a mean error of a fortieth of a level, for
// a network whose reference kernels are themselves above kGateInvisibleDb. The 0.5 dB rule alone refused
// block 1 of RIFE 4.22 lite at 92.7 dB, its reference kernels being at 93.7.
inline constexpr double kGateStrictDb = 80.0;
// What the choices add may also be four times (6 dB) what the reference kernels lose. A network that warps an
// image has a low floor of its own, that kernels of the same precision move by some dB either way: on an L4,
// GMFSS's IFNet at 288 × 480 has 58.7 dB with the reference kernels, 60.0 with three layers read from planes
// and 54.0 with its products on matrices, all in float sums. The kGateInvisibleDb rule alone sent it back to
// the reference kernels: 12.1 ms instead of 3.3.
inline constexpr double kGateOwnDb = 6.0;

// What choices at db against the float twin add to the error of the reference kernels, at floor_db, as a
// PSNR: the two errors, of independent roundings, add up in power. A network that warps an image has a low
// floor of its own: 57.5 dB for GMFSS's IFNet, whose choices at 56.4 add an error of 62.9 dB. kGateExactDb if
// they add none.
double added_error_db(double floor_db, double db);

// Whether choices at db against the float twin pass, the reference kernels being at floor_db. strict: "Speed
// over precision" unchecked. invisible_db: what nobody sees in this network, without strict.
bool passes_gate(double floor_db, double db, bool strict = false, double invisible_db = kGateInvisibleDb);

// What the autotuner's choices became. Ordered from best to worst: the build keeps the lesser of two verdicts
// (backend.cpp, fallback of a table that the gate refuses).
enum class GateVerdict : std::uint8_t {
  Keep,           // as they were
  GivenBack,      // layers won by an untried kernel given back to their known choice
  FullPrecision,  // no reduced precision left
  Reference       // the reference kernels everywhere
};

// Choices that the gate may keep, and what the network has then become.
struct GateSet {
  std::vector<KernelChoice> choices;
  GateVerdict verdict = GateVerdict::Keep;
};

// The same graph, every float16 tensor turned into float: same weights, the whole computation in float.
lower::Graph float_twin(const lower::Graph& graph);

// The choices without reduced precision: coopmat_acc16 and matrix_wino_acc16 take back the same tile in float
// sums (always offered alongside), the other reduced precision variants the reference kernel of their layer.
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

// The gate's drawing in the inputs of a network, on the device, in the order of graph.inputs.
std::expected<std::vector<Buffer>, Refusal> gate_inputs(VkContext& context, MemoryAllocator& memory,
                                                        const lower::Graph& graph);

// Stop and progress of the gate: it replays the network three times, and up to eight when it refuses, which
// lasts a few seconds on an RTX and much longer under lavapipe. The stop is read before each pipeline and
// between two replays; report receives a fraction of [from, to] as the pipelines are created, then at each
// set of choices judged.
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
// next: the sets to play after those, one at a time, each asked for with the figures so far, until nullptr;
// one that cannot be played counts as −∞.
struct Fidelity {
  std::vector<double> db;
};
using NextSet = std::function<const std::vector<KernelChoice>*(std::span<const double> db)>;
std::expected<Fidelity, Refusal> network_fidelity(VkContext& context, MemoryAllocator& memory,
                                                  PipelineCache& pipelines, const lower::Graph& graph,
                                                  std::span<const std::vector<KernelChoice>> sets,
                                                  const Target& target, const GateWatch& watch = {},
                                                  const NextSet& next = {});

// The same for programs of the graph already lowered, in their order.
std::expected<std::vector<double>, Refusal> program_fidelity(VkContext& context, MemoryAllocator& memory,
                                                             PipelineCache& pipelines,
                                                             const lower::Graph& graph, const Target& target,
                                                             std::vector<Program> programs);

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
  GateVerdict verdict = GateVerdict::Keep;  // what choices became
};

// The sets that the gate judges in turn, up to the first that passes: the autotuner's choices; the same with
// float sums where the matrix Winograd has float16 ones, for the first half of these layers, then for all;
// then with the layers where `known` (one choice per node, or none) differs given back to it, a quarter of
// them more from one set to the next; the last of these without reduced precision, if it has any. From the
// input on: what the first layers lose, the others amplify. SPAN b5f48 Sharp1 on the drawing at 512 ×
// 256: 53.9 dB with Winograd F(4×4) in float sums on its seventeen layers, 56.7 with the first five given
// back, 64.0 with nine.
std::vector<GateSet> gate_order(std::span<const KernelChoice> tuned, std::span<const KernelChoice> known,
                                std::span<const KernelChoice> reference);

// What the gate keeps, from the figures of network_fidelity: played_db, that of the reference kernels,
// finite, then those of the first sets of order, the first one at least.
Gated settle_gate(std::vector<GateSet> order, std::vector<KernelChoice> reference,
                  std::span<const double> played_db, bool strict = false);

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

// The autotuner's choices if they pass the gate; otherwise those that pass it (see above). known: what the
// layers that an untried kernel won can be given back to (Autotuner::known_choices).
std::expected<Gated, Refusal> gate_network(VkContext& context, MemoryAllocator& memory,
                                           PipelineCache& pipelines, const lower::Graph& graph,
                                           std::vector<KernelChoice> tuned, const Target& target,
                                           const GateWatch& watch = {}, bool strict = false,
                                           std::span<const KernelChoice> known = {});

}  // namespace kirari::gpu::vk::net
