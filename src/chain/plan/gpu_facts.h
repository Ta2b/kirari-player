// The rendering GPU as the display opened it, and what follows from it without interface text: AMD matrix
// units, the system as core::recommend_engines sees it, NVIDIA driver version. The chain plan (gpu_tier,
// model_choice) and the wizard (first_run.h) read it.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "core/engines.h"
#include "core/gpu_device.h"

namespace kirari::app::play {

// The rendering GPU, as the display opened it.
struct GpuFacts {
  std::string name;  // "NVIDIA GeForce RTX 4070 Ti"
  std::string
      driver;  // driver version (VkPhysicalDeviceProperties::driverVersion, in decimal); empty: unknown
  GpuVendor vendor = GpuVendor::Other;
  std::uint64_t vram_bytes = 0;
  std::uint64_t host_visible_vram_bytes = 0;  // host-visible VRAM heap: all the VRAM with Resizable BAR
  // Matrix units as the Vulkan backend uses them (matrix_units_of): a 16 × 16 × 16 float16 tile with float
  // sums, on a card and driver it does not set aside.
  bool tensor_cores = false;  // NVIDIA under its own driver: an RTX
  bool wmma = false;          // AMD RDNA3 or RDNA4
  bool mesa_nvk = false;      // NVIDIA card under NVK, without NVIDIA's driver
  bool xmx = false;           // Intel with XMX units (Arc A and B, Lunar Lake)
  // VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: an iGPU whatever its name, and whatever the shared memory its
  // driver announces as a DEVICE_LOCAL heap (several GiB under Mesa).
  bool integrated = false;
};

struct MatrixUnits {
  bool tensor_cores = false;
  bool wmma = false;
  bool xmx = false;
};

// The single rule for matrix units, the Vulkan backend's (gpu/vulkan/backend/device/profile.cpp,
// matrix_hardware; family.cpp, the exclusion list): the driver offers the 16 × 16 × 16 float16 tile with
// float sums (tile16), and the card has units the backend uses. The 8 × 16 × 16 tile of Xe2 is a trial
// (--vk-coopmat-m8) and the 8 × 8 × 16 tile of the Arc A has no kernel: neither counts. NVIDIA under NVK is
// excluded by the backend.
MatrixUnits matrix_units_of(GpuVendor vendor, std::string_view gpu_name, bool tile16, bool mesa_nvk);

// Does the AMD card have matrix units (WMMA: RDNA3, RDNA4)? By the driver name: the chip under RADV ("(RADV
// GFX1201)"), the product elsewhere ("RX 9070 XT").
bool amd_matrix_cores(std::string_view gpu_name);
// Does the Intel card have XMX units that the Vulkan backend uses (Alchemist, Xe2)? By the name: the chip
// under Mesa ("(DG2)", "(BMG …)", "(LNL)"), the product elsewhere ("Arc A770", "Arc B580", "Arc 140V"). The
// Xe-LPG iGPUs (Meteor Lake, Arrow Lake) have none for the backend (device/family.cpp).
bool intel_matrix_cores(std::string_view gpu_name);
// Matrix units that the networks use: without them, SPAN and GMFSS do not hold playback (auto_config.h:
// Machine::matrices).
constexpr bool matrix_units(const GpuFacts& gpu) {
  return gpu.tensor_cores || gpu.wmma || gpu.xmx;
}

core::SystemInfo system_of(const GpuFacts& gpu, core::Os os);
// The NVIDIA driver that the shipped CUDA module needs (CUDA 13), and the driver version read (major, minor);
// nothing outside NVIDIA, under NVK (Mesa version) or without a readable version.
inline constexpr int kCudaDriverMajor = 580;
std::optional<std::pair<int, int>> nvidia_driver(const GpuFacts& gpu);
// The CUDA 13 minimum with its minor, from the "minimum driver version" table of the CUDA 13.0 release notes:
// 580.65 on Linux, 580.88 on Windows (to check again with a 580.65 to 580.87 driver on Windows, which the
// wizard refuses for CUDA: ui/first_run.cpp).
#ifdef __linux__
inline constexpr std::pair<int, int> kCudaDriverMinimum{kCudaDriverMajor, 65};
#else
inline constexpr std::pair<int, int> kCudaDriverMinimum{kCudaDriverMajor, 88};
#endif

}  // namespace kirari::app::play
