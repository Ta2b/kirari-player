// Le GPU de rendu et ce qui s'en déduit ; le contrat est dans gpu_facts.h.
#include "chain/plan/gpu_facts.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>

#include "core/text.h"

namespace kirari::app::play {

bool amd_matrix_cores(std::string_view gpu_name) {
  const std::string name = core::ascii_lower(gpu_name);
  // RADV nomme la puce : NAVI3x pour RDNA3, GFX1200 et GFX1201 pour RDNA4 (Mesa ne leur donne
  // pas de nom de code). Des APU RDNA3, seule Strix Halo (GFX1151) compte : Phoenix (GFX1103), Strix Point
  // (GFX1150) et Krackan (GFX1152) ont l'instruction sans la puissance qui fait préférer un réseau lourd.
  constexpr std::array kWmmaChips{"navi31", "navi32", "navi33", "gfx1151", "gfx12"};
  if (name.contains("(radv ")) {
    return std::ranges::any_of(kWmmaChips, [&](std::string_view chip) { return name.contains(chip); });
  }
  if (name.contains("pro w7") || name.contains("r9700")) return true;
  // Le pilote AMD ne donne que le produit : toutes les RX 7000 (portables comprises) et 9000.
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
  // Le pilote d'Intel ne donne que le produit : Arc A et B, Pro compris (« Arc Pro A60 »).
  for (const std::string_view series : {"arc a", "arc b", "arc pro a", "arc pro b"}) {
    const std::size_t at = name.find(series);
    if (at != std::string::npos && at + series.size() < name.size() &&
        std::isdigit(static_cast<unsigned char>(name[at + series.size()])))
      return true;
  }
  return false;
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
  // NVIDIA code driverVersion en 10.8.8.6 bits : 580.82 vaut (580 << 22) | (82 << 14).
  return std::pair{static_cast<int>(raw >> 22U), static_cast<int>((raw >> 14U) & 0xffU)};
}

}  // namespace kirari::app::play
