// Build and reload of the Vulkan engine's networks. build_network imports the ONNX, fixes the input shape,
// applies the lower passes, chooses a kernel per node (autotuner or default choice) and lowers the graph:
// every refusal comes here, never at run time. check_artifact says without lowering anything whether an
// artifact read back was made for this device, these shaders and this version of the lowering.
#pragma once

#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <span>
#include <stop_token>
#include <string>

#include "core/types.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/artifact.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

struct BuildRequest {
  std::filesystem::path onnx;
  std::string model_id;
  std::string model_sha256;
  lower::Dims input_shape;  // NCHW of the input of a single-input model; H and W of the free inputs of the
                            // others
  bool fp16 = true;         // false: all tensors in float
  bool strict = false;      // the strict gate (BackendOptions::strict_precision): another artifact
  bool float_sums = false;  // no float16 sums, as under the strict gate, but the ordinary one judges
  bool unchecked = false;   // "Check kernels" unchecked (TunerOptions::verify): another artifact
  // The input that only Convs read already arrives in Nhwc16, written that way by the caller (the glue of
  // fused RIFE, nets/rife/fused_engine.cpp): neither copy nor Nchw input.
  bool nhwc_input = false;
  // > 0: the first Conv split on this number of input channels (net/head_split.h), fixed part (head_fixed) or
  // remainder; an Nhwc16 input (nhwc_input) is then split whatever its width, and the remainder's rounded up
  // to 16 channels, with zero weights. The fixed part passes from one to the other in Nhwc16.
  int head_channels = 0;
  bool head_fixed = false;
  // The first Conv and its LeakyRelu removed (net/head_split.h, drop_head): the glue of fused RIFE computes
  // them itself; the input is their output, Nhwc16 whatever its width with nhwc_input.
  bool head_dropped = false;
  // > 0: the output reduced to its first channels (net/head_split.h, keep_output_channels).
  int output_channels = 0;
  // The final ConvTranspose removed (net/head_split.h, drop_tail): the end of fused RIFE computes it itself;
  // the output is its input.
  bool tail_dropped = false;
  // > 0: the output stored by phases in groups of that many channels, declared Nhwc16 (net/head_split.h,
  // output_by_phase): the blocks of fused RIFE that a glue reads.
  int output_phase_group = 0;
  // The output declared Nhwc16 when the Conv that writes it allows it (lower::outputs_as_nhwc_external): F of
  // the last block of fused RIFE, which the matrix end reads by packs of eight channels.
  bool nhwc_output = false;
  // A network with branches, GMFSS's GridNet: its layers by runs of the same size where they may run in waves
  // (lower::run_by_size), two by two elsewhere (lower::pair_branches).
  bool branches = false;
};

using BuildReport = std::function<void(float fraction, const std::string& stage)>;

// Where the bar stands once the layers are chosen: the end-to-end gate has the rest. By the time of a first
// opening on an L4 (SPAN b5f48 and RIFE 4.25 at 1080p): 33 % for the pipelines of the layer checks, 22 % for
// the checks, 45 % for the gate. A tuner that measures the layers spends minutes on them, seconds on the
// gate.
float layers_share(const Autotuner* tuner);

// Refusal: those of lower (import, shapes, passes), InputMismatch (model with several inputs),
// FeatureUnavailable (float16 without 16-bit storage), OperatorUnknown and ShapeInvalid of the lowering,
// Cancelled (stop requested), those of the autotuner. Null tuner: default choices. The caller saves the
// tuner's measurements (Autotuner::save): a cache that cannot be written does not cost the network.
std::expected<ArtifactData, Refusal> build_network(const BuildRequest& request, const DeviceProfile& profile,
                                                   Autotuner* tuner, const BuildReport& report,
                                                   const std::stop_token& stop);

// The engine's passes on a graph with known shapes: grid of the GridSamples in float, lower passes
// (ConvTransposes rewritten for the cooperative matrices), requested precision, Casts between floats removed,
// reductions moved up. What prepare_graph plays after shape inference; kirari_onnx_info --vulkan also calls
// it, to describe the graph that runs. fold_casts = false keeps the Casts between floats: the graph stays
// executable by the interpreter, which requires equal types.
std::expected<void, Refusal> engine_passes(lower::Graph& graph, const std::string& model_id, bool fp16,
                                           const Target& target, bool fold_casts = true,
                                           bool nhwc_input = false, bool nhwc_any_width = false,
                                           bool nhwc_output = false);

// The graph of the ONNX model request.onnx, imported, at this shape, optimized, in the requested precision.
std::expected<lower::Graph, Refusal> prepare_graph(const BuildRequest& request, const Target& target);

// SPIR-V hashes of the shaders that the program uses, one per name.
std::vector<ShaderHash> shader_hashes(std::span<const Dispatch> dispatches);

// What can be checked without storing a single weight: versions, device, shaders, valid graph, one choice per
// node among today's candidates. Refusal: DeviceMismatch (artifact of another device or driver),
// FormatVersion (another lowering, other shaders, unknown choice), those of lower::validate and of
// candidates.
std::expected<void, Refusal> check_artifact(const ArtifactData& data, const DeviceProfile& profile);

// Cache key of the artifact: model, shape, precision, device and versions.
std::uint64_t artifact_key(const BuildRequest& request, const DeviceProfile& profile);

// Atomic write (core::write_atomic: temporary written to disk, then rename) and read. Refusal CacheIo.
std::expected<void, Refusal> write_file(const std::filesystem::path& path, std::span<const std::byte> bytes);
// Removes from the folder the temporaries that an interrupted write left (an artifact is tens of MB), if they
// are older than older_than: a recent temporary may be that of another writer at work. Returns the number of
// files removed; a missing or unreadable folder is not an error.
int purge_stale_temporaries(const std::filesystem::path& folder,
                            std::chrono::seconds older_than = std::chrono::hours(1));
std::expected<std::vector<std::byte>, Refusal> read_file(const std::filesystem::path& path);

// Removes from the folder the artifacts that nothing will read again on this machine: those of another
// format, and those of this card under the same driver but of another version of it or of another lowering
// (the key of an artifact contains both: an update builds new ones). The artifacts of another card or of a
// trial that changes the key (":no-matrix"…) stay. Reads the first bytes of each file. Returns the number of
// files removed and their bytes.
struct Purged {
  int files = 0;
  std::uintmax_t bytes = 0;
};
Purged purge_stale_artifacts(const std::filesystem::path& folder, const DeviceProfile& profile);

// The bound of the cache, which valid artifacts would otherwise fill without limit: one per network, work
// size, variant and card. A library that mixes 1080p, 720p and cinema crops leaves several GB in a few
// months (about 90 MB per artifact). Per network (the name before the key), the kArtifactsKept most recently
// served stay (four work sizes, each in two variants, as kDerivedSizesKept keeps four derived sizes), and
// none that has not served for kArtifactUnusedFor: those of a derived model removed since, or of a card no
// longer there. The date served is the file's, refreshed at each reuse (touch_artifact).
inline constexpr std::size_t kArtifactsKept = 8;
inline constexpr std::chrono::hours kArtifactUnusedFor{24 * 90};
Purged purge_unused_artifacts(const std::filesystem::path& folder, std::size_t keep = kArtifactsKept,
                              std::chrono::hours unused_for = kArtifactUnusedFor);
// The artifact has just served: its date moves to now. A failure is ignored (read-only cache).
void touch_artifact(const std::filesystem::path& path);

}  // namespace kirari::gpu::vk::net
