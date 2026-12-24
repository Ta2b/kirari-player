// The rendering GPU and what follows from it; the contract is in gpu_facts.h.
#include "chain/plan/gpu_facts.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>

#include "core/text.h"

namespace kirari::app::play {

bool amd_matrix_cores(std::string_view gpu_name) {
  const std::string name = core::ascii_lower(gpu_name);
  // RADV names the chip: NAVI3x for RDNA3, GFX1200 and GFX1201 for RDNA4 (Mesa gives them no code name). Of
  // the RDNA3 APUs, only Strix Halo (GFX1151) counts: Phoenix (GFX1103), Strix Point (GFX1150) and Krackan
  // (GFX1152) have the instruction without the power that makes a heavy network preferable.
  // A chip RADV names otherwise ("(RADV GFX1100)" instead of NAVI31) falls back on the product rule below.
  constexpr std::array kWmmaChips{"navi31", "navi32", "navi33", "gfx1151", "gfx12"};
  if (name.contains("(radv ") &&
      std::ranges::any_of(kWmmaChips, [&](std::string_view chip) { return name.contains(chip); }))
    return true;
  // The Radeon PRO W7000, and the RDNA 4 of the Radeon AI PRO, whose name says "R9" and not "RX 9".
  if (name.contains("pro w7") || name.contains("r9700") || name.contains("r9600")) return true;
  // Strix Halo under the AMD driver: "AMD Radeon(TM) 8060S Graphics", the RADV GFX1151 above.
  if (name.contains("8060s") || name.contains("8050s") || name.contains("8040s")) return true;
  // The AMD driver only gives the product: all RX 7000 (laptops included) and 9000.
  for (std::size_t at = name.find("rx "); at != std::string::npos; at = name.find("rx ", at + 1)) {
    const std::string_view model = std::string_view(name).substr(at + 3);
    if (model.size() >= 4 && (model[0] == '7' || model[0] == '9') &&
        std::isdigit(static_cast<unsigned char>(model[1])))
      return true;
  }
  return false;
}

bool intel_matrix_cores(std::string_view gpu_name) {
  std::string name = core::ascii_lower(gpu_name);
  for (const std::string_view mark : {"(tm)", "(r)"}) {
    for (std::size_t at = name.find(mark); at != std::string::npos; at = name.find(mark))
      name.erase(at, mark.size());
  }
  constexpr std::array kXmxMarks{"(dg2", "(bmg", "(lnl", "130v", "140v"};
  if (std::ranges::any_of(kXmxMarks, [&](std::string_view mark) { return name.contains(mark); })) return true;
  // Intel's driver only gives the product: Arc A and B, Pro included ("Arc Pro A60").
  for (const std::string_view series : {"arc a", "arc b", "arc pro a", "arc pro b"}) {
    const std::size_t at = name.find(series);
    if (at != std::string::npos && at + series.size() < name.size() &&
        std::isdigit(static_cast<unsigned char>(name[at + series.size()])))
      return true;
  }
  return false;
}

MatrixUnits matrix_units_of(GpuVendor vendor, std::string_view gpu_name, bool tile16, bool mesa_nvk) {
  if (!tile16) return {};
  return MatrixUnits{.tensor_cores = vendor == GpuVendor::Nvidia && !mesa_nvk,
                     .wmma = vendor == GpuVendor::Amd && amd_matrix_cores(gpu_name),
                     .xmx = vendor == GpuVendor::Intel && intel_matrix_cores(gpu_name)};
}

core::SystemInfo system_of(const GpuFacts& gpu, core::Os os) {
  return core::SystemInfo{.os = os,
                          .gpus = {core::GpuInfo{.vendor = gpu.vendor,
                                                 .name = gpu.name,
                                                 .vram_bytes = gpu.vram_bytes,
                                                 .tensor_cores = gpu.tensor_cores}}};
}

std::optional<std::pair<int, int>> nvidia_driver(const GpuFacts& gpu) {
  if (gpu.vendor != GpuVendor::Nvidia || gpu.mesa_nvk || gpu.driver.empty()) return std::nullopt;
  std::uint64_t raw = 0;
  for (const char c : gpu.driver) {
    if (c < '0' || c > '9') return std::nullopt;
    raw = (raw * 10) + static_cast<std::uint64_t>(c - '0');
    if (raw > 0xffffffffULL) return std::nullopt;
  }
  // NVIDIA encodes driverVersion as 10.8.8.6 bits: 580.82 is (580 << 22) | (82 << 14).
  return std::pair{static_cast<int>(raw >> 22U), static_cast<int>((raw >> 14U) & 0xffU)};
}

}  // namespace kirari::app::play
