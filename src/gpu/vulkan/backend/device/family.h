// GPU families and the allow list of the matrix units. The family is deduced from the PCI identifiers
// (vendor, device), never from the name; the driver is read from VkPhysicalDeviceDriverProperties. The matrix
// units only serve on a qualified family and driver: a driver that gets it wrong does not break the image.
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace kirari::gpu::vk {

enum class GpuFamily : std::uint8_t {
  Unknown,
  Software,      // lavapipe, SwiftShader: CPU
  NvidiaPascal,  // GTX 10: float16 compute at 1/64, INT8 through dp4a
  NvidiaTuring,
  NvidiaAmpere,
  NvidiaAda,
  NvidiaBlackwell,
  AmdBeforeRdna3,
  AmdRdna3,
  AmdRdna4,
  IntelXeLp,   // Tiger Lake to Raptor Lake (UHD 770, Iris Xe), DG1
  IntelXeLpg,  // Meteor Lake and Arrow Lake (integrated Arc of the Core Ultra 100 and 200)
  IntelAlchemist,
  IntelXe2,
  Apple,  // Apple M chips under MoltenVK
};

std::string_view name(GpuFamily family);

// cpu: VkPhysicalDeviceType is VK_PHYSICAL_DEVICE_TYPE_CPU. device_name: an AMD device outside the known
// ranges is recognized by the chip RADV names ("(RADV NAVI48)", "(RADV GFX1150)").
GpuFamily detect_family(std::uint32_t vendor_id, std::uint32_t device_id, bool cpu,
                        std::string_view device_name = {});

// The family revised from the tiles the driver advertises, for an AMD device outside the PCI ranges that RADV
// does not name (AMD's Windows driver, a chip newer than the tables): detect_family places it before RDNA3,
// without matrix units. FP8 E4M3 tiles only exist from RDNA 4 on: it is placed there. The single float16 16 ×
// 16 × 16 tile makes it an unknown family: the matrix units are offered to the autotuner, which checks and
// measures them (matrix_units_unlisted), instead of being set aside. A chip that RADV names keeps its family.
GpuFamily family_from_tiles(GpuFamily family, std::string_view device_name, bool f16_tile, bool e4m3_tile);

// Known drivers, from VkPhysicalDeviceDriverProperties::driverName.
enum class DriverKind : std::uint8_t {
  Other,
  NvidiaProprietary,
  Radv,
  AmdProprietary,
  IntelMesa,
  IntelWindows
};
DriverKind driver_kind(std::string_view driver_name);

// Matrix units: decided on the tiles the driver advertises
// (vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR, device/profile.cpp) and on the output of each layer,
// checked by the autotuner; a single exclusion list sets aside the devices and drivers known to advertise
// them wrongly (AMD before RDNA3, Intel without XMX, CPU, NVIDIA outside the proprietary driver...).
// matrix_units_excluded gives the reason. Intel Alchemist and Xe2 are not excluded. The Xe2 advertise an
// 8×16×16 tile under ANV: the coopmat_m8 variant (net/conv_m8.h, Target::matrix_m8), which only the autotuner
// picks, in subgroups of 16. The Arc A (DG2) advertise 8×8×16 there (N = 8), which no kernel tiles yet.
std::optional<std::string_view> matrix_units_excluded(GpuFamily family, DriverKind driver);
bool matrix_units_allowed(GpuFamily family, DriverKind driver);

// The INT8 graphs (INT8 variant of SPAN, Performance level): only where the INT8 tiles run twice as fast as
// the float16 tiles, according to the vendors' data sheets: RDNA 4 and GeForce Turing to Ada. RDNA 3 runs
// INT8 at the float16 rate (122.8 INT8 TOPS as FP16 TFLOPS on RX 7900 XTX): INT8 would lose quality there for
// no gain. No RTX 50 and no unknown family (an RTX 50 can fall outside the ranges of the tables). The INT8
// tiles stay offered to the autotuner wherever the driver advertises them (Target::matrix_i8).
bool int8_graphs_allowed(GpuFamily family);

// The same INT8 graphs without tiles, through dot4 products (Target::int_dot4, net/conv_dot4.h): where the
// data sheets give INT8 in dot4 at twice packed float16, RDNA 1 and 2, placed in AmdBeforeRdna3 with GCN and
// Vega, and GTX 16 (Turing without tensor cores); GTX 10 (Pascal, dp4a of sm_61), whose float16 compute is
// worthless and where INT8 is the only fast path. Deduced from the data sheets, not measured: none of these
// cards on the bench. The driver must also report the products as accelerated
// (DeviceCaps::int_dot4_accelerated): that alone sets aside Navi 10, which does not accelerate them, and the
// other chips of the family without dot4. Finally the --vk-int8-dot4 trial must open them (kTrialVkInt8Dot4).
bool int8_dot4_graphs_allowed(GpuFamily family);

// The families where each lane of a matrix product reads one column of the B matrix (WMMA of RDNA 3 and 4,
// GPUOpen): weights stored in columns are read there by 16-byte blocks instead of half by half (trial
// --vk-weights-columns, net::Target::weights_columns). Compiled by ACO on null RADV devices (gfx1152,
// gfx1201), not measured; AMD's Windows driver compiles differently.
bool matrix_b_columns_suited(GpuFamily family);

// The vertical cN_wino Winograd first among the C → C 3 × 3 (net::Target::wino_cn): measured as a win on Ada
// only (ABBA on the RTX 4070 Ti), so Ada only. Winograd is not bit-identical: another family takes it once an
// ABBA measures it there.
bool cn_wino_first_suited(GpuFamily family);

// Allowed on an unknown family (chip outside the PCI ranges): offered and checked by the autotuner, never
// first among the candidates.
bool matrix_units_unlisted(GpuFamily family, DriverKind driver);

}  // namespace kirari::gpu::vk
