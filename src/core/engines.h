// Engine choice at first launch, and from Settings (docs/engines.md).
//
// Vulkan ships everywhere; CUDA ships in the player archive for NVIDIA RTX cards. recommend_engines() returns
// the preselection, the badges and the reason for each row. Pure function: GPU detection (through Vulkan)
// happens elsewhere.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/gpu_device.h"

namespace kirari::core {

enum class Os : std::uint8_t { Windows, Linux, MacOs };
// The system this player is built for.
#if defined(_WIN32)
inline constexpr Os kHostOs = Os::Windows;
#elif defined(__APPLE__)
inline constexpr Os kHostOs = Os::MacOs;
#else
inline constexpr Os kHostOs = Os::Linux;
#endif
using GpuVendor = kirari::GpuVendor;  // deduced from the PCI identifier (core/gpu_device.h)

struct GpuInfo {
  GpuVendor vendor = GpuVendor::Other;
  std::string name;
  std::uint64_t vram_bytes = 0;
  bool tensor_cores = false;  // cooperative matrices (NVIDIA RTX; not the GTX 16xx, Turing without them)
};

struct SystemInfo {
  Os os = Os::Windows;
  std::vector<GpuInfo> gpus;  // the first one is the rendering GPU
};

// Vulkan, shipped everywhere, and CUDA, our native kernels for NVIDIA RTX cards. Old engines are recognized
// and dropped silently (retired_engine, engine_names.h). Every GPU other than RTX goes through Vulkan
// (docs/engines.md).
enum class EngineId : std::uint8_t {
  Vulkan,
  Cuda,
};

enum class Delivery : std::uint8_t {
  Bundled,   // shipped with the player, cannot be uninstalled
  Download,  // downloaded from the hashed index
};

enum class Badge : std::uint8_t {
  Recommended,
  Compatibility,
  NvidiaOnly,
  AmdOnly,
  IntelOnly,
  AppleOnly,
  WindowsOnly,
  LinuxOnly,
};

// Why a row is preselected, offered or greyed out.
enum class Reason : std::uint8_t {
  AlwaysIncluded,
  FastestForThisGpu,
  CompareWithVulkan,  // an engine on trial, useful if Vulkan measures worse
  NoMatchingGpu,
};

struct EngineOffer {
  EngineId id;
  Delivery delivery;
  std::vector<Badge> badges;
  Reason reason;
  bool relevant = false;     // false: greyed out, installable in advanced mode
  bool preselected = false;  // checked by default
};

// One row per known engine, in display order.
std::vector<EngineOffer> recommend_engines(const SystemInfo& system);

}  // namespace kirari::core
