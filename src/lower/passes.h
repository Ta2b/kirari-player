// Passes on the IR, after shape inference. Each one preserves the interpreter's outputs (up to FP32 rounding)
// and the topological order of the nodes, except: fold_float_casts, which writes a graph for the engine's
// typed kernels and not for the interpreter (see below); and, up to float16 rounding, the weight fusions in
// half precision (fuse_conv_bias with round_half) and fuse_luma_chroma.
#pragma once

#include <expected>

#include "core/types.h"
#include "lower/ir.h"

namespace kirari::lower {

struct OptimizeOptions {
  std::int64_t transpose_conv_channels = 0;      // > 0: transposes_as_convs, before the fusions
  bool transpose_phases = false;                 // and one Conv without zeros per phase when it pays off,
  std::int64_t transpose_phases_min_pixels = 0;  // on an input of at least this many pixels
  bool transpose_whole = false;                  // but a single Conv where one kernel skips its zeros
  bool input_nhwc = false;                       // inputs_as_nhwc, just before assign_layout, and
                                                 // conv_inputs_as_nhwc after it
  std::int64_t input_nhwc_min_channels = 0;      // for an input of at least this many channels (both)
  bool input_nhwc_external = false;              // inputs_as_nhwc_external instead, after assign_layout
  bool output_nhwc_external = false;             // outputs_as_nhwc_external, after assign_layout
  bool float16 = true;                           // false: computed in float, fused weights not rounded
};

// Channels below which a tensor stays in Nchw: stored in groups of 16, the flow (2), an image (3) or a mask
// (1) would read and write 5 to 16 times their useful bytes.
inline constexpr std::int64_t kNhwcMinChannels = 8;

// All the values folded in a graph, in bytes as the host stores them: the intermediate ones are only freed at
// the end. GMFSS's pair takes the most of the player's networks, 596 MiB at the largest frame whose window
// masks still fold (537 at 1280 × 768).
inline constexpr std::uint64_t kMaxFoldedBytes = std::uint64_t{640} << 20U;

// Work of all the convolutions, products and samplings folded in a graph (output × largest input): beyond
// this, the next ones stay at run time rather than freezing the loading of a hostile model on a single core.
inline constexpr std::uint64_t kMaxFoldedWork = std::uint64_t{1} << 32U;

// Constant folding: a node whose inputs are all constant, or a Shape of a known shape, becomes a constant,
// unless its value would be too large or exceed what is left of budget (bytes) or of work. Such nodes that
// compute the same thing are one. Returns the number of nodes folded or repeated.
std::expected<int, Refusal> fold_constants(Graph& graph, std::uint64_t budget = kMaxFoldedBytes,
                                           std::uint64_t work = kMaxFoldedWork);

// Constants of the same type, shape and bits: a single tensor, for all their readers. Returns the number of
// constants removed. After the fusions, which write new weights.
int merge_constants(Graph& graph);

// The nodes that depend on no graph input and write no graph output, first and in the same order: an engine
// runs them once (graph.h, constant_prefix). Returns their number.
int constant_nodes_first(Graph& graph);

// The nodes of a network with branches two by two, whenever two of them can run whatever the order: the one
// with the longest chain behind it first. The constant ones keep their place at the head. Returns how many
// have a neighbour that does not wait for them. The tensors of a branch live longer: for a network whose
// layers are short beside the wait between two of them.
int pair_branches(Graph& graph);

// The nodes of a network with branches by runs that write tensors of the same size, as long as they can be:
// what waves (gpu/vulkan/backend/net/wave_program.h) go through. The constant ones keep their place at the
// head.
void run_by_size(Graph& graph);

// Removes the nodes none of whose outputs reaches a graph output, then the orphan tensors.
int eliminate_dead_code(Graph& graph);

// Removes Identity and no-op nodes: Cast to the same type (except F16, where it rounds), Reshape, Unsqueeze
// or Squeeze that keep the shape, Expand or Tile that repeat nothing, identity Transpose, whole Slice, zero
// Pad, Resize of scale 1, Concat of one input, Split of one output.
int eliminate_identities(Graph& graph);

// Recognizes rank-6 Reshape, Transpose, Reshape: PyTorch's pixel_shuffle and pixel_unshuffle (CRD), or their
// ONNX equivalents (DCR), as DepthToSpace and SpaceToDepth.
int fuse_pixel_shuffles(Graph& graph);

// GridSample whose grid comes out of a Transpose (0, 2, 3, 1), the one of warp in RIFE: the grid is read from
// the [N, 2, H, W] tensor before it (GridSampleAttrs::grid_nchw), without a copy.
int fold_grid_transposes(Graph& graph);

// Conv followed by Add, Sub, Mul or Div by a per-channel constant: fused into the Conv's weights and bias.
// round_half: float16 weights and bias are rounded to binary16 after fusion (a graph computed in float16);
// false for a graph the engine will compute in float.
int fuse_conv_bias(Graph& graph, bool round_half = true);

// Sub(Relu(x), Mul(slope, Relu(Neg(x)))) with a single constant slope, how GMFSS's graphs write each PReLU of
// their fusion, feature and metric networks: LeakyRelu(x), the same values. It enters a Conv's epilogue like
// any other activation, and Neg, which no Nhwc16 tensor goes through, no longer keeps the network in Nchw,
// away from the kernels that read whole tiles. The nodes it no longer needs leave with eliminate_dead_code.
int fuse_leaky_relus(Graph& graph);

// Conv followed by an Add with an activation of the same shape: the residual enters the epilogue.
int fuse_residuals(Graph& graph);

// Conv followed by Relu, LeakyRelu, PRelu, Sigmoid, Tanh or Clip: the activation enters the epilogue.
int fuse_activations(Graph& graph);

// Gate of SPAN's blocks, Mul(Add(x, r), Conv(x)) where the Conv keeps x's shape: the Mul and the Add enter
// the Conv's epilogue (Epilogue::gate). After fuse_activations: the Conv's activation (Tanh in SPAN) is
// already there. Two dispatches and two tensors fewer per block.
int fuse_gates(Graph& graph);

// DepthToSpace that is the single reader of a Conv (the end of SPAN, a rewritten ConvTranspose): the Conv
// writes each value at its place in the rearranged output (Epilogue::space). One dispatch and one read and
// write of the largest image fewer.
int fuse_spaces(Graph& graph);

// 3 × 3 Conv without an activation whose fused DepthToSpace of two by two goes to a last 3 × 3 Conv alone, up
// to four channels: one 5 × 5 Conv that writes the enlarged image, when it at least halves the products
// (pass_join.cpp; the outermost pixels have weights of their own, kConvRim). round_half: a graph that stays
// in float16 holds the joined weights rounded, like the GPU. Returns the number of pairs joined.
int join_last_convs(Graph& graph, bool round_half);

// LeakyRelu that only Convs read, as their image, and that no Conv took in its epilogue: its source has other
// readers, like that of a residual block that activates before it convolves (GMFSS's GridNet, feature and
// metric networks). Each reader applies it as it reads the source (ConvAttrs::in_slope): one pass over the
// image and one image written fewer. Not on a wide image that the network's caller holds in planes: its Convs
// would leave their fast kernels to read it. After fuse_activations and fuse_gates.
int fuse_input_activations(Graph& graph, const OptimizeOptions& options);

// End of luma models wrapped in RGB (tools/upscale/wrap_luma_rgb.py, ArtCNN): Clip(Add(Resize(rgb −
// Concat(Y', Y', Y')), Concat(L, L, L))), Y' a 1 × 1 Conv of rgb without bias, half-pixel linear Resize ×2, L
// the upscaled luma or its Clip with constant bounds, becomes a LumaChroma node (lower/ir.h) in place of the
// final Clip; the nodes that became dead leave with eliminate_dead_code. Y''s Conv stays for its other
// reader, the network. One read of rgb and of L, one write of the output, instead of seven passes of which
// four on the upscaled image.
int fuse_luma_chroma(Graph& graph);

// Stores in Nhwc16 the internal rank-4 activations that all their nodes can read and write that way; a node
// keeps a single layout for its internal activations. Graph inputs and outputs stay in Nchw. Returns the
// number of Nhwc16 tensors.
int assign_layout(Graph& graph);

// Removes the Casts between float and float16 that an engine with typed kernels does by itself, when each
// kernel reads and writes each tensor in its own type and computes in FP32 (Vulkan). Toward float, the
// conversion is exact: readers other than convolutions read the source. Toward float16, the producer of the
// result, if it is its only reader and is not a convolution, writes it itself in float16, with the same
// rounding. A Cast between equal types disappears. Outside optimize(): the interpreter only rounds at Casts,
// and the resulting graph can no longer be executed by it when a removed Cast fed a binary operator (Add,
// Sub, Mul…) that also reads an operand of the other type: infer_binary requires equal types. The folded
// graph is the one of the engine's typed kernels, not the interpreter's; to execute it, do not call this
// pass. Returns the number of Casts removed.
int fold_float_casts(Graph& graph);

// Each GridSample's grid in float: its sum base + flow × step, the Casts that round its terms and everything
// that carries it to GridSample (Cast, Transpose, Concat) leave float16. A normalized coordinate in [-1, 1]
// only has 11 bits there: a step of 0.31 pixel at 1280 wide, 0.47 at 1920, on the outer half of the image.
// The FP16 graph of DistilDRBA's first exports keeps this sum in float16; RIFE's and the re-exported
// DistilDRBA already have it in float (tools/rife/convert_rife_fp16.py), the pass changes nothing there. The
// flow stays float16 data, even when it comes out of a Cast: only the Cast of a step computed from constants
// is lifted. A tensor of the chain that something else also reads (a Conv, a graph output) keeps its float16
// for them; the chain reads a float copy. After infer_shapes (the activations' types) and before optimize:
// otherwise constant folding would round the base through its Cast. Returns the number of tensors moved to
// float.
int promote_grid_chains(Graph& graph);

// GMFlow's flows in float up to their last subtraction: where the softmax of a token weighs positions, minus
// the token's own (Sub(MatMul(Softmax, positions), own)). The two are large and nearly equal: a float16 sum
// beyond 128 is known to an eighth of a cell, half a pixel of the image that GMFlow reads, and the small
// difference keeps all of it. The sum and the difference leave float16, and with them the weights when there
// are few of them; the flow that comes out of it stays float16 data. GMFSS under Vulkan against ONNX Runtime
// in FP32, the worst of three images of a drawn scene (NVIDIA T4): 45.2 → 53.9 dB at 640 × 360, 53.5 → 61.9
// at 1280 × 720, 51.1 → 56.6 at 1920 × 1080. After infer_shapes, which it calls for again. Returns the number
// of tensors moved to float.
int promote_position_sums(Graph& graph);

// Stride-s ConvTranspose (s ≥ 2) without groups, whose output is s times the input: stride-1 Conv with s² ×
// cout channels (at most max_channels) followed by a DepthToSpace, into which a DepthToSpace that is the
// output's single reader fuses. For an engine where only Convs go through cooperative matrices
// (OptimizeOptions). Returns the number of ConvTranspose rewritten. phases: when the zero taps of the phases
// exceed 40% of the single Conv (4 × 4 kernel of stride 2: 4 useful taps out of 9 per phase), s² Convs
// without zeros, one per phase, of cout channels each (at most max_channels), concatenated in DCR order then
// a DepthToSpace of block s; the DepthToSpace that is the output's single reader then stays in place. whole:
// a 4 × 4 of stride 2 and pads 1 between whole sixteens of channels stays a single Conv, whatever
// max_channels, for a backend that skips its zeros and writes the enlarged image (net/conv_window.h);
// except where a DepthToSpace or a SpaceToDepth reads its output.
int transposes_as_convs(Graph& graph, std::int64_t max_channels, bool phases = false,
                        std::int64_t phases_min_pixels = 0, bool whole = false);

// DepthToSpace followed by the SpaceToDepth of the same block and order that alone reads it: the two cancel
// out, the producer of the DepthToSpace's input writes the SpaceToDepth's output (its shape). A ConvTranspose
// whose phases are wanted stored along the channels (net/head_split.h, phase_major_output): rewritten as Conv
// then DepthToSpace (transposes_as_convs), it writes its phases without rearrangement. Returns the number of
// pairs removed.
int cancel_space_pairs(Graph& graph);

// Gather of known indices on an activation: Slices, joined by a Concat (non-consecutive indices) or followed
// by a Reshape (scalar index). Returns the number of Gathers rewritten (pass_rank.cpp).
int gathers_as_slices(Graph& graph);

// Tile whose every repeated axis is 1 (GMFSS's time extended to a plane): an Expand, which Vulkan can do.
// Returns the number of Tiles rewritten (pass_rank.cpp).
int tiles_as_expands(Graph& graph);

// Rank-5 tensors with a leading 1 (TemporalFix) brought down to rank 4, nodes rewired; all or nothing,
// checked by infer_shapes. Returns the number of tensors brought down (pass_rank.cpp).
int squeeze_unit_batch(Graph& graph);

// Float rank-4 graph input with at least kNhwcMinChannels channels, that only Convs read as
// an image: an Identity copies it just before its first reader, and assign_layout stores the copy in Nhwc16.
// The Convs then read it in the layout of the fast variants (cooperative matrices, Winograd) instead of the
// direct kernel on planes, like the X_2 packing of DistilDRBA's CUDA engine. One more copy of the input per
// pass. Returns the number of inputs copied.
int inputs_as_nhwc(Graph& graph, std::int64_t min_channels = 0);
// A value of the network that stays in Nchw, because of its other readers or of what writes it, from 64
// channels on: the Convs that read it as an image read an Nhwc16 copy instead. After assign_layout; the
// number of values copied.
int conv_inputs_as_nhwc(Graph& graph);
// The inputs of inputs_as_nhwc (whatever their size in bytes) declared as Nhwc16, without a copy: the caller
// writes them that way. After assign_layout; the number of inputs declared.
int inputs_as_nhwc_external(Graph& graph, std::int64_t min_channels = 0);
// Float rank-4 graph output with at least kNhwcMinChannels channels, written by a Conv or
// by a Concat whose inputs are in Nhwc16: declared as Nhwc16, which the caller reads that way. The Concat's
// inputs are written there in place, as channel slices (net/alias.cpp). After assign_layout; the number of
// outputs declared.
int outputs_as_nhwc_external(Graph& graph);

struct PassStats {
  int folded = 0;
  int dead = 0;
  int identities = 0;
  int pixel_shuffles = 0;
  int bias = 0;
  int leaky_relus = 0;
  int residuals = 0;
  int activations = 0;
  int gates = 0;
  int spaces = 0;
  int joined = 0;
  int input_activations = 0;
  int luma_chroma = 0;
  int grid_transposes = 0;
  int transposes = 0;
  int nhwc = 0;
  int input_copies = 0;
  int gathers = 0;
  int ranks = 0;
  int tiles = 0;
  int space_pairs = 0;
  int constants = 0;
};

// All passes, in order. Requires known shapes (infer_shapes). Refuses a graph of too many nodes once its
// constants are folded (kMaxFusedNodes): the fusions would hold up the opening of the video.
std::expected<PassStats, Refusal> optimize(Graph& graph, const OptimizeOptions& options = {});

}  // namespace kirari::lower
