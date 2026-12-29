#include "gpu/vulkan/backend/device/family.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>

#include "core/gpu_device.h"

namespace kirari::gpu::vk {
namespace {

struct Range {
  std::uint32_t first;
  std::uint32_t last;
  GpuFamily family;
};

// PCI device identifiers per chip (from pci.ids), from oldest to newest.
constexpr Range kNvidia[] = {
    {0x15F0, 0x15FF, GpuFamily::NvidiaPascal},     // GP100
    {0x1B00, 0x1D7F, GpuFamily::NvidiaPascal},     // GP102 to GP108
    {0x1E00, 0x1FFF, GpuFamily::NvidiaTuring},     // TU102, TU104, TU106, TU117
    {0x2080, 0x20FF, GpuFamily::NvidiaAmpere},     // GA100
    {0x2180, 0x21FF, GpuFamily::NvidiaTuring},     // TU116
    {0x2200, 0x25FF, GpuFamily::NvidiaAmpere},     // GA102 to GA107
    {0x2680, 0x28FF, GpuFamily::NvidiaAda},        // AD102 to AD107
    {0x2B00, 0x2FFF, GpuFamily::NvidiaBlackwell},  // GB202 to GB207
};
constexpr Range kAmd[] = {
    {0x7440, 0x745F, GpuFamily::AmdRdna3},  // Navi 31
    {0x7460, 0x747F, GpuFamily::AmdRdna3},  // Navi 32
    {0x7480, 0x749F, GpuFamily::AmdRdna3},  // Navi 33
    {0x15BF, 0x15BF, GpuFamily::AmdRdna3},  // Phoenix
    {0x15C8, 0x15C8, GpuFamily::AmdRdna3},  // Phoenix 2
    {0x1900, 0x1901, GpuFamily::AmdRdna3},  // Hawk Point
    {0x150E, 0x150E, GpuFamily::AmdRdna3},  // Strix
    {0x1114, 0x1114, GpuFamily::AmdRdna3},  // Krackan
    {0x1586, 0x1586, GpuFamily::AmdRdna3},  // Strix Halo
    {0x7550, 0x755F, GpuFamily::AmdRdna4},  // Navi 48
    {0x7590, 0x759F, GpuFamily::AmdRdna4},  // Navi 44
};
constexpr Range kIntel[] = {
    {0x4680, 0x46DF, GpuFamily::IntelXeLp},       // Alder Lake S, P and N
    {0x4905, 0x4909, GpuFamily::IntelXeLp},       // DG1
    {0x4C80, 0x4C9F, GpuFamily::IntelXeLp},       // Rocket Lake
    {0x5690, 0x56CF, GpuFamily::IntelAlchemist},  // DG2, Arc A and Flex
    {0x7D40, 0x7D7F, GpuFamily::IntelXeLpg},      // Meteor Lake, Arrow Lake H and U
    {0x7DC0, 0x7DDF, GpuFamily::IntelXeLpg},      // Meteor Lake, Arrow Lake H
    {0x9A40, 0x9AFF, GpuFamily::IntelXeLp},       // Tiger Lake
    {0xA720, 0xA7AF, GpuFamily::IntelXeLp},       // Raptor Lake S and P (UHD 770)
    {0x6400, 0x64FF, GpuFamily::IntelXe2},        // Lunar Lake
    {0xE200, 0xE2FF, GpuFamily::IntelXe2},        // Battlemage
};

template <std::size_t N>
GpuFamily find(const Range (&ranges)[N], std::uint32_t device, GpuFamily otherwise) {
  for (const Range& r : ranges) {
    if (device >= r.first && device <= r.last) return r.family;
  }
  return otherwise;
}

// The chip RADV puts in parentheses ("NAVI48)"); empty for another driver.
std::string_view radv_chip(std::string_view device_name) {
  constexpr std::string_view kOpen = "(RADV ";
  const std::size_t at = device_name.find(kOpen);
  return at == std::string_view::npos ? std::string_view{} : device_name.substr(at + kOpen.size());
}

template <std::size_t N>
bool starts_with_any(std::string_view chip, const std::array<std::string_view, N>& names) {
  return std::ranges::any_of(names, [chip](std::string_view name) { return chip.starts_with(name); });
}

// The names Mesa gives its chips (ac_get_family_name). RDNA3 with its APUs, 3.5 included; the chips before it
// are a closed list: a name in none of the three is a chip newer than this table.
constexpr std::array<std::string_view, 3> kRadvRdna3{"NAVI3", "GFX11", "PHOENIX"};
constexpr std::array<std::string_view, 2> kRadvRdna4{"NAVI4", "GFX12"};
constexpr std::array<std::string_view, 27> kRadvBeforeRdna3{
    "TAHITI", "PITCAIRN", "VERDE",   "OLAND", "HAINAN", "BONAIRE", "KAVERI",  "KABINI",    "HAWAII",
    "TONGA",  "ICELAND",  "CARRIZO", "FIJI",  "STONEY", "POLARIS", "VEGA",    "RAVEN",     "RENOIR",
    "MI100",  "MI200",    "GFX9",    "GFX10", "NAVI1",  "NAVI2",   "VANGOGH", "REMBRANDT", "RAPHAEL"};

// The family of the chip RADV names; the rest, or another driver, stays before RDNA3.
GpuFamily radv_family(std::string_view device_name) {
  const std::string_view chip = radv_chip(device_name);
  if (starts_with_any(chip, kRadvRdna3)) return GpuFamily::AmdRdna3;
  if (starts_with_any(chip, kRadvRdna4)) return GpuFamily::AmdRdna4;
  return GpuFamily::AmdBeforeRdna3;
}

}  // namespace

std::string_view name(GpuFamily family) {
  switch (family) {
    case GpuFamily::Unknown:
      return "unknown";
    case GpuFamily::Software:
      return "software";
    case GpuFamily::NvidiaPascal:
      return "NVIDIA Pascal";
    case GpuFamily::NvidiaTuring:
      return "NVIDIA Turing";
    case GpuFamily::NvidiaAmpere:
      return "NVIDIA Ampere";
    case GpuFamily::NvidiaAda:
      return "NVIDIA Ada";
    case GpuFamily::NvidiaBlackwell:
      return "NVIDIA Blackwell";
    case GpuFamily::AmdBeforeRdna3:
      return "AMD before RDNA3";
    case GpuFamily::AmdRdna3:
      return "AMD RDNA3";
    case GpuFamily::AmdRdna4:
      return "AMD RDNA4";
    case GpuFamily::IntelXeLp:
      return "Intel Xe-LP";
    case GpuFamily::IntelXeLpg:
      return "Intel Xe-LPG";
    case GpuFamily::IntelAlchemist:
      return "Intel Alchemist";
    case GpuFamily::IntelXe2:
      return "Intel Xe2";
    case GpuFamily::Apple:
      return "Apple";
  }
  return "unknown";
}

GpuFamily detect_family(std::uint32_t vendor_id, std::uint32_t device_id, bool cpu,
                        std::string_view device_name) {
  if (cpu) return GpuFamily::Software;
  switch (vendor_id) {
    case pci::kNvidia:
      return find(kNvidia, device_id, GpuFamily::Unknown);
    case pci::kAmd:
      return find(kAmd, device_id, radv_family(device_name));
    case pci::kIntel:
      return find(kIntel, device_id, GpuFamily::Unknown);
    case pci::kApple:
      return GpuFamily::Apple;
    default:
      return GpuFamily::Unknown;
  }
}

GpuFamily family_from_tiles(GpuFamily family, std::string_view device_name, bool f16_tile, bool e4m3_tile) {
  if (family != GpuFamily::AmdBeforeRdna3 || starts_with_any(radv_chip(device_name), kRadvBeforeRdna3))
    return family;
  if (e4m3_tile) return GpuFamily::AmdRdna4;
  return f16_tile ? GpuFamily::Unknown : family;
}

DriverKind driver_kind(std::string_view driver_name) {
  if (driver_name == "NVIDIA") return DriverKind::NvidiaProprietary;
  if (driver_name == "radv") return DriverKind::Radv;
  if (driver_name == "AMD proprietary driver" || driver_name == "AMD open-source driver") {
    return DriverKind::AmdProprietary;
  }
  if (driver_name.starts_with("Intel open-source Mesa")) return DriverKind::IntelMesa;
  if (driver_name.starts_with("Intel Corporation")) return DriverKind::IntelWindows;
  if (driver_name == "KosmicKrisp" || driver_name == "MoltenVK") return DriverKind::KosmicKrisp;
  return DriverKind::Other;
}

namespace {

bool nvidia(GpuFamily f) {
  return f == GpuFamily::NvidiaPascal || f == GpuFamily::NvidiaTuring || f == GpuFamily::NvidiaAmpere ||
         f == GpuFamily::NvidiaAda || f == GpuFamily::NvidiaBlackwell;
}

bool amd(GpuFamily f) {
  return f == GpuFamily::AmdBeforeRdna3 || f == GpuFamily::AmdRdna3 || f == GpuFamily::AmdRdna4;
}

// The exclusion list: only the devices and drivers known to advertise the extension without using it well.
// Everything else is decided on the advertised tiles (device/profile.cpp) and the autotuner.
struct MatrixExclusion {
  bool (*matches)(GpuFamily, DriverKind);
  std::string_view why;
};
constexpr std::array kMatrixExclusions{
    MatrixExclusion{[](GpuFamily f, DriverKind) { return f == GpuFamily::Software; }, "CPU: emulated tiles"},
    MatrixExclusion{[](GpuFamily f, DriverKind) { return f == GpuFamily::AmdBeforeRdna3; },
                    "AMD before RDNA3: the driver announces the extension without a matrix unit"},
    MatrixExclusion{
        [](GpuFamily f, DriverKind) { return f == GpuFamily::IntelXeLp || f == GpuFamily::IntelXeLpg; },
        "Intel Xe-LP and Xe-LPG: no XMX units"},
    MatrixExclusion{[](GpuFamily f, DriverKind) { return f == GpuFamily::NvidiaPascal; },
                    "NVIDIA Pascal: no tensor cores"},
    MatrixExclusion{[](GpuFamily f, DriverKind) { return f == GpuFamily::Apple; },
                    "Apple: cooperative matrices not qualified"},
    MatrixExclusion{[](GpuFamily f, DriverKind d) { return nvidia(f) && d != DriverKind::NvidiaProprietary; },
                    "NVIDIA outside the proprietary driver (nouveau, NVK): to qualify"},
    MatrixExclusion{[](GpuFamily f, DriverKind d) { return amd(f) && d == DriverKind::Other; },
                    "AMD under an unknown driver: to qualify"},
};

}  // namespace

std::optional<std::string_view> matrix_units_excluded(GpuFamily family, DriverKind driver) {
  for (const MatrixExclusion& e : kMatrixExclusions) {
    if (e.matches(family, driver)) return e.why;
  }
  return std::nullopt;
}

bool matrix_units_allowed(GpuFamily family, DriverKind driver) {
  return !matrix_units_excluded(family, driver);
}

bool matrix_units_unlisted(GpuFamily family, DriverKind driver) {
  return family == GpuFamily::Unknown && matrix_units_allowed(family, driver);
}

bool matrix_b_columns_suited(GpuFamily family) {
  return family == GpuFamily::AmdRdna3 || family == GpuFamily::AmdRdna4;
}

bool cn_wino_first_suited(GpuFamily family) {
  return family == GpuFamily::NvidiaAda;
}

}  // namespace kirari::gpu::vk
