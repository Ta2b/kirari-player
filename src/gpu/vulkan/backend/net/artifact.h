// Artifact of the Vulkan engine: what build() writes into the cache folder and load() reads back. Versioned
// binary format, little-endian, ended by an xxHash64 sum (core/xxh64.h) of everything before it: the
// optimized IR (tensors, constants, nodes and attributes), the kernel choice of each node, the dispatches
// (shaders, specialization constants, bindings, push, groups) and the hash of the SPIR-V of each shader used.
// An artifact of another version of the format, of the lowering or of the shaders is refused at load time: it
// is rebuilt.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/vulkan/backend/net/program.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// 2: GridSampleAttrs::grid_nchw; 3: Dispatch::subgroup; 4: Epilogue::gate and space; 5: ConvAttrs::in_quant
// and out_quant (FP8 E4M3); 6: end-to-end gate at 1 %, the artifacts passed at 10 % are rebuilt; 7: gate at
// 0.5 dB, the artifacts passed at a 3 dB loss are rebuilt; 8: the reduced precision notice
// (ArtifactData::notice), earlier artifacts are rebuilt to receive it; 9: a loss kept above 60 dB against
// float (kGateInvisibleDb), the artifacts sent back to float sums by the 0.5 dB rule alone are rebuilt; 10:
// ConvAttrs::quant_grid and the FakeQuantInt8 operation (INT8 under Vulkan); 11: the TemporalFix operations
// (CumSumAttrs, FillAttrs) and net_reduce.comp, which replaces net_reduce_mean.comp; 12: large reductions in
// one group per output (net_reduce.comp, GROUP); 13: SPAN's gate fused into the c64_wino 3 × 3 that precedes
// it; 14: large reductions with few outputs in two stages (net_reduce.comp, GROUP 2 and 3); 15: the phases of
// a ConvTranspose and their DepthToSpace in one pass (net_phase_space.comp); 16: ArtCNN computed in FP16
// (net/build.cpp, demote_to_half); 17: FP8 removed (ConvAttrs::quant_grid and the FakeQuantE4M3 operation go,
// the following operation numbers shift); 18: the deduced choice of a coopmat on a small grid fills the card
// (net/conv_matrix.h, matrix_fill_first), the artifacts built on the old choice are rebuilt; 19: without
// matrices, ConvTranspose in phases on a large input and Winograd tiles of all rows in a row (another
// dispatch); c64_wino first on a small grid and direct kernel first under 4 output channels (the tables,
// measured on the unchanged matrix variants, keep their lowering version); 20: without matrices, the deduced
// choice follows the grid size (tune/deduced.h); 21: four pixels per invocation on a large grid at 64
// channels and more only; 22: never for a 1 × 1; 23: eight quads for a 1 × 1; 24: twins in float sums by
// default; 25: Nhwc16 input copy by packs of eight channels, up to 64 MiB; 26: Conv by tiles without matrices
// on small grids; 27: and on large ones; 28: coopmat 2,2,0,0,0,2 on small grids; 29: per-channel Conv; 30:
// Nhwc16 copy of wide inputs without matrices; 31: halo tiles deduced on large grids with matrices; 32: halo
// tiles with split channels on small grids; 33: cN_wino in float16 sums ahead of the halo tiles on large
// grids; 34: six-part c96_wino_f32 first; 35: without matrices, the 1 × 1 by tiles; 36: and from 32 channels
// on a medium grid; 37: under one quad of outputs, the one-pixel direct kernel; 38: end of ArtCNN fused
// (LumaChroma); 39: xxHash64 sum; 40: deduced choices when those of the table fail the gate; 41: last piece
// of fused RIFE without its final ConvTranspose (without matrices); 42: 2 × 4 halo tiles for grids of 2^14 to
// 2^18 pixels, ahead of the tables under the strict gate; 43: output of the other blocks stored by phases, as
// the glue reads it; 44: c96_wino with 16 columns per group; 45: block 2 of fused DistilDRBA without its
// final ConvTranspose (with matrices); 46: blocks of fused RIFE without their final ConvTranspose (with
// matrices); 47: stride-2 halo tiles of the block heads on small grids; 48: ArtifactData::strict and
// half_storage, PrecisionNotice::gain_from_table and half_storage (a reloaded artifact is judged by the gate
// of its build; the float16 computation of a float32 network is announced); 49: INT8 removed
// (ConvAttrs::in_quant and out_quant, the FakeQuantInt8 operation and their constants in the Conv kernels go,
// the following operation numbers shift); 50: off the tables, the deduced choice takes float16 sums again
// (coopmat_acc16, cN_wino, packed fp16), and SPAN with the kernels unchecked keeps coopmat_acc16: the
// artifacts built on float sums are rebuilt; 51: the nodes that depend on no input come first, once each, and
// equal constants are one tensor; 52: GMFlow weighs positions in float (lower::promote_position_sums); 53:
// LeakyRelus of five nodes in one (lower::fuse_leaky_relus), which opens Nhwc16 to GMFSS's networks, and
// matrix products by rows of four values; 54: without matrices, the Conv by tiles from sixteen input channels
// on, in settings of its own on NVIDIA's driver; 55: the gate gives the layers of an untried kernel back to
// their known one, and under the strict rule keeps a loss above 80 dB (kGateStrictDb): the artifacts sent
// back to the reference kernels are rebuilt; 57: without matrices, the Winograd whose weights stay in the
// registers of a group enters the duels (net/conv_held_wino.h); 58: InstanceNormalization by lines, with what
// follows it (net/instance_norm.h), and the Conv of an input in planes (net/conv_planes.h); 59:
// ArtifactData::waves; 61: a separable layer in one launch (net/conv_separable.h), whose buffers its shader
// reaches by address; 62: the LeakyRelus that only Convs read go into them (ConvAttrs::in_slope), and the
// gate judges what the choices add to the error of the reference kernels (added_error_db): the artifacts sent
// back to those are rebuilt; 63: Program::together, a kernel that computes the layer before its own as well
// (net/conv_ends.h); 64: without matrices, the Conv of stride 2 whose weights stay in the registers of a
// group (net/conv_held_stride.h), smaller layers in the duels of NVIDIA's cards, and the fixed part of a
// split head in Nhwc16; 65: `resident` without loops that Mesa 25.2 leaves, the layers whose duels it lost
// there are timed again; 66: the 3 × 3 and the gate that end a block of SPAN in one launch (net/relay_end.h),
// and 55 dB for the waves of an upscaler (kGateUpscalerDb): the choices of waves are made again;
// 67: the 3 × 3 that keep their sums in registers (net/conv_held_sums.h), smaller layers in the duels of the
// cards with matrix lanes, and DistilDRBA's glues and ends out of its blocks; 68: GMFSS's IFNet in four
// blocks; 69: the last two Convs of an enlarged image are one (lower/pass_join.cpp), and
// on RADV's matrices a ConvTranspose is one Conv with its DepthToSpace (net/conv_window.h); 70: the Convs
// of a wide value kept in planes read an Nhwc16 copy (lower::conv_inputs_as_nhwc), Erf goes through Nhwc16,
// held_sums takes any number of input channels, and the MatMuls of float16 factors have a kernel on matrices
// (net/mat_mul_matrix.h); 71: the Winograd on matrices of layers with more inputs than outputs, by parts
// (net/conv_matrix_wino.h), whose duels are run again; 72: the windows of a small image share their output
// channels between groups (net/conv_window.h); 73: the Winograd on matrices likewise
// (net/conv_matrix_wino.h); 74: the matrices of shared memory in the order of the lanes
// (net_matrix_columns.glsl), whose duels are run again; 75: outputs written in the place of
// their residual (net/in_place.h); 76: a separable layer in one launch without matrices
// (net/conv_separable.h), and the duels of the weights kept in registers run again; 77: those of the last
// layers into an image twice as large (net/conv_held_wino.h); 78: a separable layer in one launch on the
// matrices of RADV (net/conv_separable.h); 79: native symmetric INT8 Q/DQ tensors and convolutions
inline constexpr std::uint32_t kArtifactVersion = 79;

struct ShaderHash {
  std::string shader;
  std::uint64_t hash = 0;  // FNV-1a 64 of the SPIR-V words
  friend bool operator==(const ShaderHash&, const ShaderHash&) = default;
};

struct ArtifactData {
  std::uint32_t lowering = 0;  // kLoweringVersion at build time
  std::string model_id;
  std::string model_sha256;
  std::string device_key;     // DeviceProfile::key
  bool fp16 = true;           // requested precision (ModelSpec::precision)
  bool strict = false;        // the gate of the build (BuildRequest::strict): a reloaded program replays it
  bool half_storage = false;  // a float32 network computed in float16 (net/build.cpp, demote_to_half)
  lower::Graph graph;
  std::vector<KernelChoice> choices;  // one per node
  std::uint32_t waves = 1;            // that these choices run in (net/wave_program.h)
  std::vector<Dispatch> dispatches;   // the program without its blobs
  std::vector<ShaderHash> shaders;
  PrecisionNotice notice;  // the kept reduced precision, shown on screen at each launch
  // Builds in a row whose gate lacked the memory of its float twin, 0 once it has played it: the kernels were
  // only compared with the reference ones, a wider rule. Written at the end, only when it is not 0.
  std::uint32_t unjudged = 0;
  // Not serialized: kernels decided without their check, for lack of GPU memory. The shortage passes (a game
  // open for a while), so they serve this playback and are not written.
  bool short_of_memory = false;
};

std::uint64_t spirv_hash(std::span<const std::uint32_t> words);

std::vector<std::byte> serialize(const ArtifactData& data);

// Refusal: HashMismatch (wrong sum), FormatVersion (another version of the format), CacheIo (truncated bytes
// or value outside its enumeration). In every case the artifact is rebuilt.
std::expected<ArtifactData, Refusal> deserialize(std::span<const std::byte> bytes);

// An artifact's buffer, read on its first bytes without checking the sum: the format, and under the current
// format the lowering and the device (ArtifactData::device_key). Nothing: not an artifact, or truncated
// start.
struct ArtifactStamp {
  std::uint32_t version = 0;
  std::uint32_t lowering = 0;  // 0 outside the current format
  std::string device_key;      // empty outside the current format
};
std::optional<ArtifactStamp> read_stamp(std::span<const std::byte> head);

}  // namespace kirari::gpu::vk::net
