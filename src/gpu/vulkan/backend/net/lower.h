// Lowering of an optimized lower graph to the GLSL kernels of the Vulkan engine: one kernel choice per node,
// then the dispatches and the blobs of the program (net/program.h). An operator without a kernel, a shape
// outside the kernels or a precision that the device does not support are refused here, at build time, never
// at run time.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/backend/net/band.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/program.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

namespace detail {
struct ConvConstants;
struct WinoConv;
}  // namespace detail

// Version of the lowering, recorded in the autotuner's measurements and preset tables (tune/presets.h):
// changes only when a change makes the recorded timings meaningless (another weight layout, a new binding,
// other variants under the same name). A change of the shaders, constants or graph passes that only rebuilds
// the programs goes to kArtifactVersion (net/artifact.h) instead. History (14: inputs read by Convs copied
// into Nhwc16, and cN_wino Winograd at 16, 32 and 48 channels, which earlier artifacts never measured; 15:
// coopmat with weights by tiles and coopmat K split, a seventh binding; 16: ConvTranspose as Conv also
// without cooperative matrices; 17: 8- and 16-byte float16 writes of the direct, INT8 and transposed Convs,
// uvec4 reads of Winograd, timings the autotuner never measured; 18: Nhwc16 copy of inputs, bounded at 4 MB
// then, at 64 MiB now: lower/pass_layout.cpp, kNhwcCopyMaxBytes, which the artifacts follow through
// kArtifactVersion 25); an artifact of another version is refused at load time.
inline constexpr std::uint32_t kLoweringVersion = 18;

// Candidate variants of a node, the first being the default; only one for operations without settings.
// Refusal OperatorUnknown: operator without a Vulkan kernel.
std::expected<std::vector<KernelChoice>, Refusal> candidates(const lower::Graph& graph, std::size_t node,
                                                             const Target& target);

// Builds a program node by node; serves lower() and the autotuner, which times a single node. With aliases
// (net/alias.h), the copies they make useless are not emitted.
class Lowerer {
 public:
  Lowerer(const lower::Graph& graph, const Target& target, std::vector<lower::Alias> aliases = {})
      : graph_(graph), target_(target), aliases_(std::move(aliases)) {}

  // Adds the node's dispatches and blobs. Refusal: OperatorUnknown (operator without a kernel), InputMismatch
  // (unknown choice for this operator), ShapeInvalid (shape or parameter outside the kernels),
  // FeatureUnavailable (float16 without 16-bit storage, fp16 compute or cooperative matrices missing).
  std::expected<void, Refusal> node(std::size_t index, const KernelChoice& choice);

  // Fusions between nodes (lower() only: the autotuner times a single node): SPAN's end-of-block gate into
  // the 3 × 3 that precedes it (net/conv_gate.h), what follows an InstanceNormalization into its last pass
  // (net/instance_norm.h), a separable layer (net/conv_separable.h). choices: those of all the nodes, which
  // the lowerer refers to.
  void fuse_across_nodes(std::span<const KernelChoice> choices) {
    fuse_ = true;
    choices_ = choices;
  }
  // The kernels among these choices, one per node, that compute the node before theirs as well
  // (net/two_nodes.h): that one is absorbed, and what it reads is stored apart. Before the first node;
  // refusal: FeatureUnavailable.
  std::expected<void, Refusal> take_two_nodes(std::span<const KernelChoice> choices);
  // The dispatches that compute any rows of their output, in the order of the program.
  std::span<const BandDispatch> bands() const { return bands_; }

  Program take() {
    program_.aliases = std::move(aliases_);
    return std::move(program_);
  }
  const Program& program() const { return program_; }

 private:
  // A bound tensor: its binding, its rank-4 view and its type (0 float, 1 float16).
  struct Bound {
    Binding binding;
    Desc4 desc;
    std::uint32_t type = 0;
    const lower::Tensor* tensor = nullptr;
  };

  // any_rank: an Nchw tensor of rank 5 to 8 seen flat (1, 1, 1, elements), for net_strided.comp and
  // concat_high_rank.
  std::expected<Bound, Refusal> bind(lower::TensorId id, bool any_rank = false);
  // Is the node's output a view of its first input (nothing to emit)?
  bool viewed(const lower::Node& node) const;
  std::uint32_t add_blob(std::vector<std::byte> bytes);
  std::expected<std::string, Refusal> shader(std::string_view base, std::span<const Bound> tensors) const;
  void emit(std::size_t node, std::string shader, std::vector<std::uint32_t> constants,
            std::vector<Binding> bindings, std::vector<std::uint32_t> push,
            std::array<std::uint32_t, 3> groups);
  // A dispatch of one group per unit of the card, by rows of its output; band.dispatch is filled in here.
  void emit_band(std::size_t node, std::string shader, std::vector<std::uint32_t> constants,
                 std::vector<Binding> bindings, BandDispatch band, std::uint32_t groups = 0);
  void emit_linear(std::size_t node, std::string shader, std::vector<std::uint32_t> constants,
                   std::vector<Binding> bindings, std::vector<std::uint32_t> push, std::uint64_t count);

  std::expected<void, Refusal> unary(std::size_t index);
  std::expected<void, Refusal> binary(std::size_t index);
  std::expected<void, Refusal> concat(std::size_t index);
  // Rank 5 to 8, one copy per input: GMFlow's window coordinates, too large for folding from 1080p on.
  std::expected<void, Refusal> concat_high_rank(std::size_t index);
  // The Concat of the four phases of a stride-2 ConvTranspose read only by a DCR 2 × 2 DepthToSpace: both in
  // one pass (net_phase_space.comp), the DepthToSpace absorbed. Nothing if the pattern is not there.
  std::optional<std::expected<void, Refusal>> phase_space(std::size_t index);
  std::expected<void, Refusal> split(std::size_t index);
  std::expected<void, Refusal> slice(std::size_t index);
  std::expected<void, Refusal> transpose(std::size_t index);
  std::expected<void, Refusal> depth_space(std::size_t index);
  std::expected<void, Refusal> pad(std::size_t index);
  std::expected<void, Refusal> resize(std::size_t index);
  // The fused end of the luma models (lower::fuse_luma_chroma): net_luma_chroma.comp.
  std::expected<void, Refusal> luma_chroma(std::size_t index);
  std::expected<void, Refusal> grid_sample(std::size_t index);
  std::expected<void, Refusal> reduce(std::size_t index);
  std::expected<void, Refusal> cum_sum(std::size_t index);
  std::expected<void, Refusal> expand(std::size_t index);
  std::expected<void, Refusal> average_pool(std::size_t index);
  // A node of the "default" variant, outside the convolutions.
  std::expected<void, Refusal> plain_node(std::size_t index);
  // The GMFlow operations outside the image kernels: MatMul, Gather, comparisons, Where, normalizations.
  std::expected<void, Refusal> transformer(std::size_t index);
  // GMFlow's transformer (net/lower_matrix.cpp): MatMul, then Softmax and the normalizations.
  std::expected<void, Refusal> mat_mul(std::size_t index);
  std::expected<void, Refusal> mat_mul_matrix(std::size_t index);  // net/mat_mul_matrix.h
  // The two factors of a MatMul and their product, whose shapes agree.
  std::expected<std::array<Bound, 3>, Refusal> product(std::size_t index);
  std::expected<void, Refusal> normalize(std::size_t index);
  // InstanceNormalization by lines of eight float16 channels, with the nodes that follow it
  // (net/instance_norm.h); false, nothing being emitted, where x or y does not allow it.
  std::expected<bool, Refusal> instance_norm(std::size_t index, const Bound& x, const Bound& y);
  // net_strided.comp (net/lower_strided.cpp): rank 5 to 8, Gather of affine indices, comparisons, Where.
  struct StridedArgs {
    lower::Dims dims;  // the output, contiguous
    std::uint32_t base_a = 0;
    std::uint32_t base_b = 0;
    float value = 0.0F;
    std::vector<std::int64_t> sa;  // stride of a per output axis
    std::vector<std::int64_t> sb;
  };
  // A node of these operations that touches a tensor of rank 5 to 8.
  bool takes_strided(const lower::Node& node) const;
  std::expected<void, Refusal> emit_strided(std::size_t index, const Bound& a, const Bound& b, const Bound& y,
                                            std::uint32_t op, const StridedArgs& args);
  std::expected<void, Refusal> strided(std::size_t index);
  std::expected<void, Refusal> gather(std::size_t index);
  std::expected<void, Refusal> compare(std::size_t index);
  std::expected<void, Refusal> where(std::size_t index);
  std::expected<void, Refusal> where_computed(std::size_t index, float value, bool first_scalar);
  std::expected<void, Refusal> logic(std::size_t index);  // Not and And, booleans stored as 0 and 1
  std::expected<void, Refusal> tile(std::size_t index);
  // The epilogue of a Conv, common to its variants: constants receives the activation and, with a residual or
  // a gate (Epilogue::gate), the shape of that tensor, bound and returned (empty binding without it);
  // tensors, if given, also receives it (the type of the tensors chooses the shader).
  std::expected<Binding, Refusal> conv_residual(const lower::Node& n, const lower::Epilogue& e,
                                                detail::ConvConstants& constants,
                                                std::vector<Bound>* tensors = nullptr);
  // The epilogue's PRelu slope, stored as a blob of channels floats; empty binding without PRelu.
  std::expected<Binding, Refusal> prelu_slope(const lower::Node& n, const lower::Epilogue& e,
                                              std::uint32_t channels);
  // SPAN's end-of-block gate, computed by the 3 × 3 Conv before it (net/conv_gate.h): the tensor it adds to
  // that Conv's output, bound, its shape in constants.
  std::expected<Binding, Refusal> gate_residual(const lower::Node& gate, detail::ConvConstants& constants);
  // The nodes, each the only reader of the one before it and the first of `node`, are computed by the
  // dispatch of `node`: they emit nothing, and the tensors in between are never written.
  void absorb(std::size_t node, std::span<const std::size_t> nodes);
  // The kernel of the chosen variant: direct, coopmat, coopmat_m8, cN_wino, winograd_tiles, resident,
  // held_sums, held_wino, matrix_wino, lane_wino, relay, block_end, from_image or joined.
  std::expected<void, Refusal> conv_variant(std::size_t index, const KernelChoice& choice);
  std::expected<void, Refusal> conv(std::size_t index, const KernelChoice& choice);
  std::expected<void, Refusal> conv_matrix(std::size_t index, const KernelChoice& choice);
  // K split: the sum of the split partial slices of the work buffer and the epilogue (net_conv_reduce,
  // constants of the direct Conv), after the split Conv; io: {x, bias, slope, residual, y}.
  std::expected<void, Refusal> reduce_split(std::size_t index, std::span<const Bound> tensors,
                                            std::vector<std::uint32_t> constants,
                                            const std::array<Binding, 5>& io, std::uint64_t outputs,
                                            std::uint32_t split);
  // coopmat_m8 variant, on products of eight rows (net/conv_m8.cpp).
  std::expected<void, Refusal> conv_matrix_m8(std::size_t index, const KernelChoice& choice);
  // The outermost pixels of a joined Conv, after the variant that wrote the others (net/conv_rim.cpp).
  std::expected<void, Refusal> conv_rim(std::size_t index);
  // planes variant, from an image stored in planes (net/conv_planes.cpp).
  std::expected<void, Refusal> conv_planes(std::size_t index, const KernelChoice& choice);
  // cN_wino variants, vertical Winograd F(2,3) of the 3 × 3 from 16 to 64 channels (net/conv_cn_wino.cpp).
  std::expected<void, Refusal> conv_cn_wino(std::size_t index, const KernelChoice& choice);
  // winograd_tiles variants, several F(2×2, 3×3) tiles per invocation (net/conv_wino_tiles.cpp).
  std::expected<void, Refusal> conv_wino_tiles(std::size_t index, const KernelChoice& choice);
  // matrix_resident variants, weights kept in the registers of the subgroups
  // (net/conv_resident_matrix.cpp).
  std::expected<void, Refusal> conv_resident_matrix(std::size_t index, const KernelChoice& choice);
  // held_sums variant, the same whose subgroups have roles (net/conv_held_sums.cpp).
  std::expected<void, Refusal> conv_held_sums(std::size_t index, const KernelChoice& choice);
  // wino_resident variants, the same by Winograd (net/conv_resident_wino.cpp).
  std::expected<void, Refusal> conv_resident_wino(std::size_t index, const KernelChoice& choice);
  // resident variants, weights kept in the registers of a subgroup (net/conv_resident.cpp).
  std::expected<void, Refusal> conv_resident(std::size_t index, const KernelChoice& choice);
  // held_wino variant, a Winograd whose weights stay in the registers of a group (net/conv_held_wino.cpp).
  std::expected<void, Refusal> conv_held_wino(std::size_t index, const KernelChoice& choice);
  // held_stride variant, a 3 × 3 of stride 2, likewise (net/conv_held_stride.cpp).
  std::expected<void, Refusal> conv_held_stride(std::size_t index, const KernelChoice& choice);
  // depthwise_run variant, each point of a depthwise 3 × 3 read once (net/conv_depthwise.cpp).
  std::expected<void, Refusal> conv_depthwise(std::size_t index, const KernelChoice& choice);
  // The separable layer that the node begins and that `end` ends (net/conv_separable.cpp).
  std::expected<void, Refusal> conv_separable(std::size_t index, std::size_t end);
  // What matrix_wino and lane_wino lower alike (net/wino_conv.h): the tensors of the Conv, those of SPAN's
  // gate where gate_fits lets the same dispatch compute it, constants 0 to 40, of which settings gives 30,
  // 31, 32 and 35; then the dispatch, which absorbs that gate.
  std::expected<detail::WinoConv, Refusal> wino_conv(std::size_t index, bool gate_fits,
                                                     const std::array<std::uint32_t, 4>& settings);
  void emit_wino(std::size_t index, detail::WinoConv conv, std::string_view shader,
                 std::vector<std::byte> weights, std::vector<std::byte> biases,
                 std::vector<std::uint32_t> push, const std::array<std::uint32_t, 3>& groups);
  // matrix_wino variants, Winograd F(4×4, 3×3) on cooperative matrices (net/conv_matrix_wino.cpp).
  std::expected<void, Refusal> conv_matrix_wino(std::size_t index, const KernelChoice& choice);
  // window and enlarge variants, a window of the input per group on matrices (net/conv_window.cpp).
  std::expected<void, Refusal> conv_window_matrix(std::size_t index, const KernelChoice& choice);
  // Native INT8-in-VRAM 2D convolution on Nhwc16 tensors (net/conv_window_i8.cpp).
  std::expected<void, Refusal> conv_window_i8(std::size_t index);
  // Dynamic on-the-fly INT8 WMMA 2D convolution on FP16 Nhwc16 tensors (net/conv_window_i8.cpp).
  std::expected<void, Refusal> conv_window_i8_f16(std::size_t index);
  // Portable non-matrix dynamic INT8 dotPacked4x8EXT 2D convolution on FP16 Nhwc16 tensors.
  std::expected<void, Refusal> conv_dot4_i8_f16(std::size_t index);
  // Symmetric INT8 quantization/dequantization of Nhwc16 activations.
  std::expected<void, Refusal> quantize(std::size_t index);
  std::expected<void, Refusal> dequantize(std::size_t index);
  // lane_wino variants, the same Winograd with one tile per lane (net/conv_lane_wino.cpp).
  std::expected<void, Refusal> conv_lane_wino(std::size_t index, const KernelChoice& choice);
  // The kernels of SPAN's blocks with their weights in registers (net/conv_relay.cpp).
  std::expected<void, Refusal> conv_relay(std::size_t index);
  std::expected<void, Refusal> conv_block_end(std::size_t index);
  // The end of a block, both nodes (net/relay_end.cpp).
  std::expected<void, Refusal> conv_relay_end(std::size_t index);
  // What the groups of these kernels share, where a CPU driver has it in a buffer.
  Binding relay_scratch();
  // The layers at both ends of these blocks, with the node before each (net/conv_ends.cpp).
  std::expected<void, Refusal> conv_ends(std::size_t index);
  std::expected<void, Refusal> conv_transpose(std::size_t index, const KernelChoice& choice);

  const lower::Graph& graph_;
  Target target_;
  std::vector<lower::Alias> aliases_;
  Program program_;
  std::map<lower::TensorId, std::uint32_t> constants_;  // constants already stored as a blob
  bool fuse_ = false;
  std::span<const KernelChoice> choices_;  // with fuse_
  std::vector<bool> absorbed_;             // nodes computed by the fusion of an earlier node: nothing to emit
  std::vector<BandDispatch> bands_;
};

// The whole program: one choice per node, in graph order, with the aliases that target.storage_alignment
// allows. waves: turns of the chain of layers that runs in waves (net/wave_program.h), 1 to run every layer
// whole. Refusal, besides those of the nodes: InputMismatch for a number of waves that the program does not
// take.
std::expected<Program, Refusal> lower(const lower::Graph& graph, std::span<const KernelChoice> choices,
                                      const Target& target, std::uint32_t waves = 1);

// The default choices (first candidate of each node).
std::expected<std::vector<KernelChoice>, Refusal> default_choices(const lower::Graph& graph,
                                                                  const Target& target);

}  // namespace kirari::gpu::vk::net
