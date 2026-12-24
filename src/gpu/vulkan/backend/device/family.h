// GPU families and the exclusion list of the matrix units. The family is deduced from the PCI identifiers
// (vendor, device), then, for an AMD device outside their ranges, from the chip RADV names and the tiles its
// driver advertises; the driver is read from VkPhysicalDeviceDriverProperties. The matrix units are offered
// everywhere but on the families and drivers known to advertise them wrongly: an unknown family gets them
// too, behind the other kernels, and the check of each layer judges their output.
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace kirari::gpu::vk {

enum class GpuFamily : std::uint8_t {
  Unknown,
  Software,      // lavapipe, SwiftShader: CPU
  NvidiaPascal,  // GTX 10: float16 compute at 1/64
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

// The family revised from the tiles the driver advertises, for an AMD device outside the PCI ranges and the
// chips RADV is known to name (AMD's Windows driver, a chip newer than the tables): detect_family places it
// before RDNA3, without matrix units. FP8 E4M3 tiles only exist from RDNA 4 on: it is placed there. The
// single float16 16 × 16 × 16 tile makes it an unknown family: the matrix units are offered to the autotuner,
// which checks and measures them (matrix_units_unlisted), instead of being set aside. A chip before RDNA3
// that RADV names keeps its family: it advertises tiles there without a matrix unit.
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

// The families where each lane of a matrix product reads one column of the B matrix (WMMA of RDNA 3 and 4,
// GPUOpen): weights stored in columns are read there by 16-byte blocks instead of half by half (trial
// --vk-weights-columns, net::Target::weights_columns). Compiled by ACO on null RADV devices (gfx1152,
// gfx1201), not measured; AMD's Windows driver compiles differently.
bool matrix_b_columns_suited(GpuFamily family);

// The vertical cN_wino Winograd first among the C → C 3 × 3 (net::Target::wino_cn): measured as a win on Ada
// only (ABBA on the RTX 4070 Ti), so Ada only. Winograd is not bit-identical: another family takes it once an
// ABBA measures it there.
bool cn_wino_first_suited(GpuFamily family);

// Allowed on an unknown family (chip outside the PCI ranges): its layers take the matrix units like those of
// a known family (tune/deduced.h), each checked against its direct kernel, which stays first among the
// candidates; the glues of the fused networks, which nothing checks, do not (fused_glue_matrix_subgroup).
bool matrix_units_unlisted(GpuFamily family, DriverKind driver);

}  // namespace kirari::gpu::vk
