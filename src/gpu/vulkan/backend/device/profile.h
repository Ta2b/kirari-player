// Profile of a device for the network engine: family, driver, matrix units and what the kernels can do there
// (net::Target), plus the key of the caches (autotuner, artifacts).
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "gpu/vulkan/backend/device/family.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/compute/context.h"

namespace kirari::gpu::vk {

// What a lane holds of a 16 × 16 factor B and of the sums, for the kernels that go through them by half
// columns (kernels/glsl/gmflow_columns.glsl).
enum class MatrixColumns : std::uint8_t {
  None,    // no product of 16 × 16 × 16 in subgroups of 32, or a card with matrix_lanes
  Stored,  // unknown: the half columns go through shared memory
  Held,    // a half column: RADV on RDNA 4
};

struct DeviceProfile {
  GpuFamily family = GpuFamily::Unknown;
  DriverKind driver = DriverKind::Other;
  // float16 × float16 + float32 product in 16 × 16 × 16 per subgroup, enabled on the VkDevice.
  bool matrix_hardware = false;
  bool matrix_allowed = false;   // family and driver outside the exclusion list (matrix_units_excluded)
  bool matrix_unlisted = false;  // unknown family: only where a check follows (matrix_units_unlisted)
  std::string matrix_shapes;     // tiles advertised by the driver ("16×16×16 f16→f32, …"), or empty
  // NVIDIA's RTX cards under their driver, with what the kernels take that keep to a processor and load their
  // matrices lane by lane (device/matrix_lanes.h, nets/gmfss/transformer_matrix.h).
  bool matrix_lanes = false;
  MatrixColumns matrix_columns = MatrixColumns::None;
  // Under MatrixColumns::Held, the products of 16 × 16 × 16 in 8-bit integers, twice as fast as those of
  // float16 on RDNA 4: GMFlow compares its queries and its keys with them (nets/gmfss/transformer_columns.h).
  bool matrix_bytes = false;
  // Lanes of the products of eight rows that the driver advertises and a subgroup can hold, 16 or 8; 0: none,
  // or a card with the 16 × 16 × 16 tile (take_matrix_m8).
  std::uint32_t matrix_m8_lanes = 0;
  // The products that ArtCNN's kernel for matrix units (nets/artcnn/plan.h) and those of SPAN's blocks
  // (take_relay) do, in NVIDIA's driver only, for which they are written: MatrixTiles::f16_thin, and shuffles
  // between the lanes of a subgroup.
  bool matrix_thin = false;
  net::Target target;
  // "10de:2782:NVIDIA:615.78.08:9a13a200": vendor, device, name, readable version and driverVersion of the
  // driver. The artifacts are tied to it: rebuilt at each driver, which costs little as long as the autotuner
  // finds its measurements again.
  std::string key;
  // "10de:2782:NVIDIA": the same card under the same driver, from one version to the next. The autotuner's
  // measurements are tied to it; driver_build says under which version each one was checked.
  std::string stable_key;
  std::string driver_build;  // "615.78.08:9a13a200"
};

// The card seen without cooperative matrices (kTrialVkNoMatrix): separate targets and keys.
void drop_matrices(DeviceProfile& profile);
// The weights of the coopmat and cN_wino variants in columns (kTrialVkWeightsColumns), only where the family
// suits it (matrix_b_columns_suited): separate target and keys. Returns true if it was set.
bool allow_weights_columns(DeviceProfile& profile);
// A lowering recipe (Target::tile_weights, wino_cn, store16) set: target, and keys suffixed with ":<suffix>"
// (artifacts and autotuner cache apart, the family's table stays).
void set_lowering_recipe(DeviceProfile& profile, bool net::Target::* flag, std::string_view suffix);
// The lowering recipes (docs/engines.md), on cooperative matrices only, keys apart from the earlier ones
// (artifacts and autotuner cache do not mix): 16-byte writes and weights by tiles everywhere (same output to
// the bit); cN_wino first on NVIDIA Ada only, the only family measured (ABBA on RTX 4070 Ti: SPAN b5f48 −6 %,
// TemporalFix −11 %, DistilDRBA −5 %), except at 64 channels (tune/deduced.h). The player always sets them
// (VulkanBackend::take_trials); so does a bench outside the player, to choose as it does.
void take_lowering_recipes(DeviceProfile& profile);
// Convs with paired float16 products (Target::f16_dot2), with float16 compute: where the device has enabled
// VK_VALVE_shader_mixed_float_dot_product (extension), or in ordinary GLSL (glsl, under the AMD driver,
// forced by KIRARI_AB_VK_F16_DOT2=1; always under KosmicKrisp, where a product costs the same in float16 and
// in float: the float sums of the kernels below come free). False and nothing set without float16 compute or
// either of them. The player's default (glsl false) also holds for a bench.
bool take_f16_dot2(DeviceProfile& profile, bool extension, bool glsl = false);
// The convs whose weights stay in the registers of a subgroup or of a group (Target::resident,
// net/conv_resident.h, net/conv_held_wino.h), on a card without cooperative matrices, with float16 compute,
// subgroups of 32 or 64 that can be required and shuffles between their lanes. By default under RADV, whose
// compiler reads the other lane within the product, and under NVIDIA's driver (GTX 16; a T4 without its
// matrices, SPAN at 1080p in half the time), and under KosmicKrisp, whose lanes pass a register to any other
// of their subgroup; elsewhere only when forced (KIRARI_AB_VK_RESIDENT=1), until a card has shown what its
// compiler makes of the shuffles. False and nothing set otherwise.
bool take_resident(DeviceProfile& profile, bool subgroup_shuffle, bool forced = false);

// The Winograd of net/conv_held_wino.h on floats (Target::resident_floats): cards without cooperative
// matrices that store halves and compute none, under NVIDIA's driver by default (GeForce GTX 9 and 10).
bool take_resident_floats(DeviceProfile& profile, bool forced = false);
// The 3 × 3 convs through Winograd F(4×4) with one tile per lane (Target::lane_wino, net/conv_lane_wino.h):
// without cooperative matrices, with float16 compute and subgroups of 32 or 64 that a dispatch can require.
// By default under RADV, which reads a weight that all lanes need once, into their shared registers;
// elsewhere only when forced (KIRARI_AB_VK_LANE_WINO=1): NVIDIA's lanes read it one by one, Apple's compiler
// spills 530 to 1,100 bytes per lane on M1 and M4 (tools/vk/metal_registers.py) and takes up to ten seconds
// on each, and AMD's own compiler has to be seen on a card. False and nothing set otherwise.
bool take_lane_wino(DeviceProfile& profile, bool forced = false);
// The 3 × 3 convs through Winograd F(4×4) on cooperative matrices (Target::matrix_wino,
// net/conv_matrix_wino.h), on tiles of 16 × 16 × 16 in subgroups of 32. By default under RADV, where each
// large layer times it against its known kernel; elsewhere only when forced (KIRARI_AB_VK_MATRIX_WINO=1):
// a T4 and an L4 keep their own kernels. False and nothing set otherwise.
bool take_matrix_wino(DeviceProfile& profile, bool forced = false);
// Without that Winograd, the other Convs on the same matrices (Target::matrix_window, net/conv_window.h),
// under NVIDIA's driver: each large layer times them against its known kernel, and the ConvTransposes that
// they take write their enlarged image in place. False and nothing set otherwise.
bool take_matrix_window(DeviceProfile& profile);
// The Convs whose weights stay in the registers of the subgroups, on tiles of 16 × 16 × 16 in subgroups of 32
// (Target::matrix_resident, net/conv_resident_matrix.h). By default under NVIDIA's driver, where each large
// layer times them against its known kernel; elsewhere only when forced (KIRARI_AB_VK_MATRIX_RESIDENT=1):
// AMD's cards keep half as many tiles in registers. False and nothing set otherwise.
bool take_matrix_resident(DeviceProfile& profile, bool forced = false);
// The convs on products of eight rows (Target::matrix_m8, net/conv_m8.h), those of Intel's XMX, where the
// driver offers no tile of 16 × 16 × 16. By default under Mesa's driver, whose compiler fits them in the
// registers of Arc A, Arc B and Lunar Lake: each large layer times them against its known kernel, as nobody
// has on such a card. Elsewhere only when forced (KIRARI_AB_VK_MATRIX_M8=1). False and nothing set otherwise.
bool take_matrix_m8(DeviceProfile& profile, bool forced = false);
// The kernels of SPAN's blocks that keep their weights in the registers of a whole unit of the card
// (Target::relay, net/conv_relay.h), on products of 16 × 8 × 16 in float16 (matrix_thin), of 16 × 8 × 8 on an
// RTX 20 (Target::matrix_by_eight). They count on how a GeForce spreads its matrices over its lanes, and on
// its 48 KB of shared memory: the RTX cards under NVIDIA's driver, where each large layer times them against
// its known kernel; without the count of the units of the card, never. False and nothing set otherwise.
bool take_relay(DeviceProfile& profile);
// The float16 sums of the direct kernel in packed fp16 flushed every channels channels (16, 32 or 64, bench
// variable KIRARI_AB_VK_F16P_FLUSH): separate target and keys.
void set_f16p_flush(DeviceProfile& profile, std::uint32_t channels);

DeviceProfile profile_device(const VkContext& context);

// The product tiles per subgroup that the driver advertises
// (vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) and that a kernel uses: 16 × 16 × 16 with float sums
// (net_conv_coopmat.glsl) or float16 sums (_acc16), 8 × 16 × 16 and 8 × 8 × 16 with float sums
// (net_conv_m8.glsl), 16 × 8 × 16 and 16 × 8 × 8 with float16 sums (artcnn_matrix.glsl,
// net_matrix_lanes.glsl), 16 × 16 × 32 in 8-bit integers with 32-bit sums (gmflow_attention_matrix.comp); FP8
// in 16 × 16 × 16 only places a card in its family (device/family.h, family_from_tiles).
struct MatrixTiles {
  bool f32_sums = false;
  bool f16_sums = false;
  bool s8_s32_sums = false;
  bool s8_columns = false;  // the same in 16 × 16 × 16: RADV
  bool f8_e4m3 = false;     // FP8 E4M3 × E4M3 → float32 (VK_EXT_shader_float8) : RDNA 4, Blackwell
  // float16 × float16 → float32 in 8 × N × 16, Intel's XMX under ANV: N, 16 on Xe2 and 8 on Arc A (DG2); 0
  // without it.
  std::uint32_t m8_columns = 0;
  bool f16_thin = false;  // float16 × float16 → float16 for eight outputs, from sixteen inputs and from eight
  bool by_eight = false;  // float16 × float16 in 16 × 8 × 8, to float32 and to float16
  std::string shapes;     // all of the driver's, for the log
};
MatrixTiles matrix_tiles(std::span<const VkCooperativeMatrixPropertiesKHR> properties);

}  // namespace kirari::gpu::vk
