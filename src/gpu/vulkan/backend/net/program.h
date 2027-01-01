// Program of a network: a lower graph lowered to the GLSL kernels of the Vulkan engine.
//
// Each IR node receives a kernel choice (KernelChoice: variant and settings, chosen by default or by the
// autotuner), then becomes one or more dispatches: embedded shader, specialization constants, bound buffers,
// push_constant block and number of groups. The weights stored for the chosen kernel form blobs, uploaded
// once at load time. The lowering is deterministic: the same IR and the same choices give the same program,
// which load() checks against the artifact.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "lower/memory_plan.h"

namespace kirari::gpu::vk::net {

// What a dispatch binds to a binding: a tensor of the graph (input, output or activation of the arena), a
// blob of the program, a small dummy buffer for a binding the shader does not use, the program's work buffer
// (Program::scratch_bytes: the partial sums of the K split), shared by all its dispatches, or a ring of rows
// (Program::rings).
enum class BindingKind : std::uint8_t { Tensor, Blob, Dummy, Scratch, Ring };

struct Binding {
  BindingKind kind = BindingKind::Dummy;
  std::uint32_t index = 0;  // tensor identifier, rank of the blob or of the ring
  friend bool operator==(const Binding&, const Binding&) = default;
};

struct Dispatch {
  std::uint32_t node = 0;  // IR node it comes from
  std::string shader;      // embedded name, variant included ("net_conv_f16")
  std::vector<std::uint32_t> constants;
  std::vector<Binding> bindings;
  std::vector<std::uint32_t> push;  // words of the push_constant block
  std::array<std::uint32_t, 3> groups{1, 1, 1};
  std::uint32_t subgroup = 0;  // required subgroup size; 0: the driver's
  // The shader reaches its buffers by address: those of the bindings open the push_constant block, eight
  // bytes each, before the words of push. It writes the last one and reads the others.
  bool by_address = false;
  friend bool operator==(const Dispatch&, const Dispatch&) = default;
};

// Kernel chosen for a node: the variant ("direct", "direct_f16p", "coopmat"…) and its settings (for a direct
// Conv: quads, group width; for coopmat: tiles).
struct KernelChoice {
  std::string variant;
  std::vector<std::uint32_t> tuning;
  friend bool operator==(const KernelChoice&, const KernelChoice&) = default;
};

struct Program {
  std::vector<Dispatch> dispatches;
  std::vector<std::vector<std::byte>> blobs;  // stored weights, biases, constants read by the kernels
  std::vector<lower::Alias> aliases;          // one per tensor (net/alias.h), or empty: none
  std::uint64_t scratch_bytes = 0;            // work buffer (BindingKind::Scratch); 0: none
  // The nodes that run in waves (net/wave_program.h), with the tensors that the rings hold, and the bytes of
  // each ring; empty: every node runs whole.
  std::vector<lower::Together> together;
  std::vector<std::uint64_t> rings;
};

// What the device allows the kernels.
struct Target {
  bool f16_storage = false;  // float16 tensors ("_f16" variants)
  bool f16_math = false;     // fp16 compute ("_f16p")
  // Cooperative matrices in 16 × 16 × 16 tiles offered (family and driver, see device/family.h).
  bool matrix_units = false;
  // And first among the candidates, default choice without the autotuner, and in the glues of the fused
  // networks: an identified family; false for a device whose family is unknown (matrix_units_unlisted), whose
  // layers still take them by the deduced choice, under the autotuner's check.
  bool matrix_first = false;
  // 16 × 16 × 16 tiles with float16 sums also advertised (coopmat_acc16 variant, twice as fast on GeForce,
  // kept only if its output agrees).
  bool matrix_f16_acc = false;
  // Lanes of the products of eight rows offered to the Convs (net/conv_m8.h), 0 without them: Intel's XMX, 16
  // for 8 × 16 × 16 (Arc B, Lunar Lake), 8 for 8 × 8 × 16 (Arc A), f16 × f16 → f32, in subgroups of that
  // size, on a card without the 16 × 16 × 16 tile, by driver (device/profile.h, take_matrix_m8).
  std::uint32_t matrix_m8 = 0;
  // The packed fp16 settings (pixels, subgroup, K split) also offered in float sums, which the strict gate
  // and the unchecked verification keep (net/conv_float_twins.h); false in a few tests.
  bool float_twins = true;
  // Trial --vk-weights-columns: the weights of the coopmat and cN_wino variants stored in columns in each 16
  // × 16 tile (net/weights.h, matrix_weights_columns), read that way (B_COLS); set only on the families where
  // each lane reads one column of B (device/family.h, matrix_b_columns_suited).
  bool weights_columns = false;
  // Lowering recipes (docs/engines.md), set by the backend on cooperative matrices (take_lowering_recipes);
  // separate artifacts and measurements (device/profile.h, set_lowering_recipe). Off here: the tests compare
  // with and without. tile_weights: the coopmat variant that the table or the deduced choice takes gives way
  // to its twin with weights by tiles (tune/deduced.h, recipe_choice). wino_cn (NVIDIA): the cN_wino widths
  // at 96 channels and in float sums offered, and cN_wino taken instead of the table or the deduced choice,
  // except at 64 channels. store16: the coopmat epilogue through shared memory writes eight channels at once
  // (constant 42).
  bool tile_weights = false;
  bool wino_cn = false;
  bool store16 = false;
  // float16 sums of a 16 × 16 tile stored one per 32-bit register (WMMA of RDNA 3 in wave32: 8 VGPRs per
  // tile, against 4 on RDNA 4): the cN_wino settings with more than two output tiles per subgroup spill their
  // registers there (net/conv_cn_wino.h).
  bool matrix_f16_sums_wide = false;
  // The products of our own kernels on matrices take eight inputs at a time, not sixteen (net/matrix_form.h).
  bool matrix_by_eight = false;
  // The lanes hold the matrices as NVIDIA's driver spreads them (device/matrix_lanes.h) and the shaders reach
  // buffers by address: the separable layers in one launch (net/conv_separable.h).
  bool matrix_lanes = false;
  // Intel Gen12 (Xe-LP, Xe-LPG, Alchemist): 128 registers of 32 bytes per thread, in SIMD8 at best for these
  // kernels. The direct kernel in float sums with four pixels per invocation (tune/deduced.h) spills there on
  // almost every layer (72 to 121 registers, Mesa 26.3.1's brw, drm-shim, [.isa_audit_candidates]); with two
  // pixels, never. Xe2 does not spill.
  bool direct_two_pixels = false;
  // Intel, 64 to 128 registers of 32 bits per lane, and Apple, 128 on M1 and 96 on M4 (metal-tt), against 256
  // elsewhere. The kernels that keep their weights there hold fewer of them, or would spill them.
  bool few_registers = false;
  // NVIDIA's driver: without matrices, the tiled conv takes the layers of 16 to 31 input channels too, in
  // settings of its own (tune/deduced.cpp), and the inputs of fewer than 64 channels that a caller writes are
  // asked in Nhwc16, which it reads (net/build.cpp). The direct kernel stores the sums of its loops in local
  // memory there.
  bool nvidia_tiles = false;
  // Trial KIRARI_AB_VK_F16P_FLUSH: input channels summed in float16 before each flush to float in the direct
  // kernel in packed fp16 (net_conv.glsl, FLUSH); 0: the earlier flush (8 channels per uvec4 read, 16
  // otherwise).
  std::uint32_t f16p_flush = 0;
  // Trial KIRARI_AB_VK_F16_DOT2: the tiled variant with paired float16 products and float sums
  // (net_conv_tiled_dot2_f16, VK_VALVE_shader_mixed_float_dot_product), same settings, weights in float16
  // (BlobType::F16, like packed fp16). f16_dot2_glsl: the same variant written in ordinary GLSL
  // (net_conv_tiled_dot2g_f16), without the extension, which AMD's compiler fuses itself (AMD drivers other
  // than RADV).
  bool f16_dot2 = false;
  bool f16_dot2_glsl = false;
  // The Convs with stride 1 whose weights stay in the registers of a subgroup (net/conv_resident.h) or of a
  // group (net/conv_held_wino.h) offered: cards without cooperative matrices, by driver (device/profile.h,
  // take_resident).
  bool resident = false;
  // The same on floats, the 3 × 3 only, for the cards that store halves without computing them (GeForce GTX 9
  // and 10; device/profile.h, take_resident_floats).
  bool resident_floats = false;
  // The 3 × 3 Convs with stride 1 through Winograd F(4×4), one tile per lane, offered (net/conv_lane_wino.h):
  // cards without cooperative matrices whose lanes share registers, by driver (device/profile.h,
  // take_lane_wino).
  bool lane_wino = false;
  // The 3 × 3 Convs with stride 1 through Winograd F(4×4) on 16 × 16 × 16 matrices offered
  // (net/conv_matrix_wino.h). matrix_float_pace: float sums cost no more than float16 ones, as on RDNA 3
  // by its compiler; on an R9700 (RDNA 4) they take 8 to 18 % longer. matrix_columns_held: each lane has a
  // half column of the sums in its registers (net_matrix_columns.glsl).
  bool matrix_wino = false;
  bool matrix_float_pace = false;
  bool matrix_columns_held = false;
  // Native INT8-in-VRAM 16x16x16 s8->s32 convolutions (net/conv_window_i8.h): RDNA 4 / RADV.
  bool matrix_i8_columns = false;
  // Non-matrix dynamic INT8 4x s8->s32 dot products (VK_KHR_shader_integer_dot_product / dotPacked4x8EXT).
  bool integer_dot_product = false;
  // The other Convs on the same matrices, a window of the input per group (net/conv_window.h), taken with
  // matrix_wino, or alone (device/profile.h, take_matrix_window).
  bool matrix_window = false;
  // The Convs whose weights stay in the registers of the subgroups offered, on 16 × 16 × 16 matrices
  // (net/conv_resident_matrix.h) and by Winograd F(2×2) (net/conv_resident_wino.h), by driver
  // (device/profile.h, take_matrix_resident).
  bool matrix_resident = false;
  // The kernels of SPAN's blocks that keep their weights in the registers of a whole unit of the card offered
  // (net/conv_relay.h): one group for each of its compute_units.
  bool relay = false;
  std::uint32_t subgroup_size = 0;
  // Subgroup sizes that a dispatch can require; 0: none (the driver chooses).
  std::uint32_t subgroup_min = 0;
  std::uint32_t subgroup_max = 0;
  std::uint32_t max_push_constants = 128;
  std::uint32_t max_shared_memory = 16384;
  std::uint32_t compute_units = 0;  // DeviceCaps::compute_units
  std::uint32_t max_workgroup_invocations = 128;
  std::uint32_t max_workgroup_count_x = 65535;  // maxComputeWorkGroupCount[0]: groups of a dispatch in x
  // The inputs of a Concat on Nhwc16 channels written by their Conv directly into their slice (net/alias.h);
  // false: each input is copied.
  bool concat_in_place = true;
  // The outputs of a Split on Nhwc16 channels read in their input (net/alias.h); false: copied.
  bool split_views = true;
  std::uint32_t storage_alignment = 256;  // minStorageBufferOffsetAlignment: offset of a bound view
};

}  // namespace kirari::gpu::vk::net
