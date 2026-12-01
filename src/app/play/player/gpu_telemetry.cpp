// Télémétrie de la carte : le contrat est dans gpu_telemetry.h ; ici, les textes et lectures pures, puis le
// relevé par NVML (chargée à l'exécution) ou par sysfs amdgpu.
#include "app/play/player/gpu_telemetry.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string_view>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "core/charconv.h"
#include "core/clock.h"
#include "core/dir_entries.h"
#include "core/dynamic_library.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX  // déjà posé par CMakeLists.txt : redéfini, MSVC avertit (C4005)
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace kirari::app::play {

// --- Textes et lectures pures ---

namespace {

// Raisons d'écrêtage d'NVML (nvmlClocksThrottleReason*).
constexpr std::uint64_t kSoftwarePowerCap = 0x4;
constexpr std::uint64_t kHardwareSlowdown = 0x8;
constexpr std::uint64_t kSoftwareThermal = 0x20;
constexpr std::uint64_t kHardwareThermal = 0x40;
constexpr std::uint64_t kPowerBrake = 0x80;

}  // namespace

std::string nvml_uuid_text(const DeviceUuid& uuid) {
  std::string text = "GPU-";
  for (std::size_t i = 0; i < uuid.size(); ++i) {
    if (i == 4 || i == 6 || i == 8 || i == 10) text += '-';
    text += std::format("{:02x}", uuid[i]);
  }
  return text;
}

std::string throttle_text(std::uint64_t mask) {
  std::string text;
  const auto add = [&](std::uint64_t bit, const char* what) {
    if ((mask & bit) == 0) return;
    if (!text.empty()) text += " + ";
    text += what;
  };
  add(kSoftwarePowerCap, i18n::tr("power limit"));
  add(kHardwareSlowdown, i18n::tr("hardware slowdown"));
  add(kSoftwareThermal | kHardwareThermal, i18n::tr("heat"));
  add(kPowerBrake, i18n::tr("power brake"));
  return text;
}

namespace {
struct GpuRange {
  std::mutex mutex;
  unsigned min_mhz = 0;
  unsigned max_mhz = 0;
  unsigned min_c = 0;
  unsigned max_c = 0;
  bool any = false;
};
GpuRange& gpu_range() {
  static GpuRange range;
  return range;
}
}  // namespace

void note_gpu_range(const GpuSample& s) {
  GpuRange& r = gpu_range();
  const std::scoped_lock lock(r.mutex);
  if (!r.any) {
    r.min_mhz = r.max_mhz = s.sm_mhz;
    r.min_c = r.max_c = s.temperature_c;
    r.any = true;
    return;
  }
  r.min_mhz = std::min(r.min_mhz, s.sm_mhz);
  r.max_mhz = std::max(r.max_mhz, s.sm_mhz);
  r.min_c = std::min(r.min_c, s.temperature_c);
  r.max_c = std::max(r.max_c, s.temperature_c);
}

std::string take_gpu_range_text() {
  GpuRange& r = gpu_range();
  const std::scoped_lock lock(r.mutex);
  if (!r.any) return {};
  r.any = false;
  return std::format("GPU : horloge {} à {} MHz, température {} à {} °C",  // i18n-ok : journal
                     r.min_mhz, r.max_mhz, r.min_c, r.max_c);
}

std::string telemetry_line(const GpuSample& s) {
  // L'horloge maximale inconnue (appel NVML en échec, C11-12) n'est pas un « / 0 ».
  std::string line = s.sm_max_mhz > 0 ? std::format("GPU {} / {} MHz", s.sm_mhz, s.sm_max_mhz)
                                      : std::format("GPU {} MHz", s.sm_mhz);
  if (s.pstate >= 0) line += std::format(" · P{}", s.pstate);
  if (s.power_limit_mw > 0)
    line += std::format(" · {} / {} W", s.power_mw / 1000, s.power_limit_mw / 1000);
  else if (s.power_mw > 0)
    line += std::format(" · {} W", s.power_mw / 1000);
  line += std::format(" · {} °C · {} %", s.temperature_c, s.gpu_percent);
  if (s.pcie_generation > 0) line += std::format(" · PCIe {} x{}", s.pcie_generation, s.pcie_width);
  if (s.vram_total_mib > 0) {
    std::string vram = std::format("{:.1f} / {:.1f}", static_cast<double>(s.vram_used_mib) / 1024.0,
                                   static_cast<double>(s.vram_total_mib) / 1024.0);
    // La virgule décimale et l'unité de la langue de l'interface (A11-14) : « 7,2 / 12,0 Go », « 7.2 / 12.0
    // GB ».
    std::ranges::replace(vram, '.', i18n::decimal_point());
    line += std::format(" · VRAM {} {}", vram, i18n::tr("GB"));
  }
  if (const std::string why = throttle_text(s.throttle); !why.empty()) line += " · " + why;
  return line;
}

DpmClocks parse_amdgpu_dpm(std::string_view text) {
  DpmClocks clocks;
  std::size_t at = 0;
  while (at < text.size()) {
    std::size_t end = text.find('\n', at);
    if (end == std::string_view::npos) end = text.size();
    const std::string_view line = text.substr(at, end - at);
    at = end + 1;
    const std::size_t colon = line.find(':');
    if (colon == std::string_view::npos) continue;
    unsigned mhz = 0;
    bool any = false;
    for (std::size_t i = colon + 1; i < line.size() && (line[i] == ' ' || (line[i] >= '0' && line[i] <= '9'));
         ++i) {
      if (line[i] == ' ') {
        if (any) break;
        continue;
      }
      mhz = (mhz * 10) + static_cast<unsigned>(line[i] - '0');
      any = true;
    }
    if (!any) continue;
    clocks.max_mhz = std::max(clocks.max_mhz, mhz);
    if (line.ends_with('*')) clocks.current_mhz = mhz;
  }
  return clocks;
}

unsigned parse_pcie_generation(std::string_view text) {
  double gts = 0.0;
  const auto [end, error] = core::from_chars(text.data(), text.data() + text.size(), gts);
  if (error != std::errc{} || end == text.data()) return 0;
  // Débits par voie : 2,5 / 5 / 8 / 16 / 32 / 64 GT/s pour les générations 1 à 6.
  constexpr std::array<double, 6> kRates{2.5, 5.0, 8.0, 16.0, 32.0, 64.0};
  for (std::size_t i = 0; i < kRates.size(); ++i) {
    if (gts >= kRates[i] - 0.01 && gts <= kRates[i] + 0.01) return static_cast<unsigned>(i + 1);
  }
  return 0;
}

std::string telemetry_warning(const GpuSample& s) {
  if (s.sm_max_mhz > 0 && s.gpu_percent > 80 && s.sm_mhz * 10 < s.sm_max_mhz * 7)
    return i18n::tr_format("low clocks under load ({} of {} MHz): \"maximum performance\" mode?", s.sm_mhz,
                           s.sm_max_mhz);
  return {};
}

bool nvidia_driver_older_than(std::string_view version, int major, int minor, int patch) {
  std::array<int, 3> parts{};
  std::size_t index = 0;
  bool any = false;
  for (const char c : version) {
    if (c >= '0' && c <= '9') {
      parts[index] = parts[index] * 10 + (c - '0');
      any = true;
    } else if (c == '.' && index + 1 < parts.size() && any) {
      ++index;
    } else {
      break;
    }
  }
  if (!any) return false;
  return parts < std::array<int, 3>{major, minor, patch};
}

SmoothMotionBlock smooth_motion_block(std::string_view gpu_name, std::string_view driver) {
  std::string name;
  for (const char c : gpu_name) name.push_back(c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c);
  const auto has = [&](std::string_view part) { return name.find(part) != std::string::npos; };
  // « rtx a4000 », « rtx a5000 » : Ampere ; « rtx 2000 ada », « rtx pro 6000 blackwell » restent permis.
  const std::size_t rtx_a = name.find("rtx a");
  const bool ampere_pro = rtx_a != std::string::npos && rtx_a + 5 < name.size() && name[rtx_a + 5] >= '0' &&
                          name[rtx_a + 5] <= '9';
  // « RTX 2000 Ada », « RTX PRO 4000 Blackwell » : Ada et Blackwell, quel que soit le numéro.
  if (has("rtx 50") || has("blackwell"))
    return nvidia_driver_older_than(driver, 580, 65, 6) ? SmoothMotionBlock::Driver : SmoothMotionBlock::None;
  if (has("ada"))
    return nvidia_driver_older_than(driver, 580, 82, 7) ? SmoothMotionBlock::Driver : SmoothMotionBlock::None;
  if (has("gtx") || has("rtx 20") || has("rtx 30") || ampere_pro || has("quadro") || has("titan") ||
      has("tesla"))
    return SmoothMotionBlock::Gpu;
  if (nvidia_driver_older_than(driver, 580, 82, 7)) return SmoothMotionBlock::Driver;
  return SmoothMotionBlock::None;
}

std::optional<double> millijoules_per_frame(std::uint64_t start_mj, std::uint64_t end_mj,
                                            std::int64_t frames) {
  if (start_mj == 0 || end_mj <= start_mj || frames <= 0) return std::nullopt;
  return static_cast<double>(end_mj - start_mj) / static_cast<double>(frames);
}

// --- Relevé : NVML ou sysfs amdgpu ---

#if defined(__linux__) || defined(_WIN32)

namespace {

using Handle = struct NvmlDevice*;
struct Utilization {
  unsigned gpu;
  unsigned memory;
};

struct NvmlMemory {
  unsigned long long total;
  unsigned long long free;
  unsigned long long used;
};

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr int kClockSm = 1;
constexpr int kClockMem = 2;
constexpr std::int64_t kRefreshUs = 500'000;

#if defined(__linux__)
std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path);
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

// Un entier de sysfs, 0 s'il manque ou ne se lit pas.
std::uint64_t read_number(const std::filesystem::path& path, int base = 10) {
  const std::string text = read_text(path);
  std::string_view digits = text;
  while (!digits.empty() && (digits.front() == ' ' || digits.front() == '\n')) digits.remove_prefix(1);
  if (base == 16 && digits.starts_with("0x")) digits.remove_prefix(2);  // sysfs écrit « 0x1002 »
  std::uint64_t value = 0;
  const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), value, base);
  return error == std::errc{} ? value : 0;
}

// Le dossier sysfs de la carte AMD (vendeur 0x1002, ce deviceID) ; vide si introuvable. Plusieurs
// cartes identiques : la première (l'UUID Vulkan ne se retrouve pas dans sysfs).
std::filesystem::path find_amd_card(std::uint32_t pci_device) {
  std::error_code error;
  for (const auto& entry : core::dir_entries("/sys/class/drm", error)) {
    const std::string name = entry.path().filename().string();
    if (!name.starts_with("card") || name.find('-') != std::string::npos) continue;
    const std::filesystem::path device = entry.path() / "device";
    if (read_number(device / "vendor", 16) == pci::kAmd && read_number(device / "device", 16) == pci_device)
      return device;
  }
  return {};
}

#endif

}  // namespace

struct GpuTelemetry::Impl {
  std::optional<DynamicLibrary> library;
  std::filesystem::path amd_card;  // sysfs amdgpu (Linux), à la place de NVML
  std::filesystem::path amd_hwmon;
  int (*shutdown)() = nullptr;
  Handle device = nullptr;
  int (*clock)(Handle, int, unsigned*) = nullptr;
  int (*max_clock)(Handle, int, unsigned*) = nullptr;
  int (*pstate)(Handle, int*) = nullptr;
  int (*power)(Handle, unsigned*) = nullptr;
  int (*power_limit)(Handle, unsigned*) = nullptr;
  int (*temperature)(Handle, int, unsigned*) = nullptr;
  int (*utilization)(Handle, Utilization*) = nullptr;
  int (*pcie_generation)(Handle, unsigned*) = nullptr;
  int (*pcie_width)(Handle, unsigned*) = nullptr;
  int (*throttle)(Handle, unsigned long long*) = nullptr;
  int (*memory)(Handle, NvmlMemory*) = nullptr;
  int (*energy)(Handle, unsigned long long*) = nullptr;
  std::optional<GpuSample> last;
  std::int64_t last_us = 0;
  std::mutex sample_mutex;  // sample() est appelé du fil « stats » et de la boucle (A11-08)

  Impl() = default;
  explicit Impl(DynamicLibrary lib) : library(std::move(lib)) {}
  ~Impl() {
    if (shutdown != nullptr) shutdown();
  }
};

GpuTelemetry::GpuTelemetry(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GpuTelemetry::~GpuTelemetry() = default;

std::unique_ptr<GpuTelemetry> GpuTelemetry::open(const GpuDevice& device) {
#if defined(__linux__)
  if (device.vendor() == GpuVendor::Amd) {
    const std::filesystem::path card = find_amd_card(device.pci_device);
    if (card.empty()) return nullptr;
    auto impl = std::make_unique<Impl>();
    impl->amd_card = card;
    std::error_code error;
    for (const auto& entry : core::dir_entries(card / "hwmon", error)) {
      impl->amd_hwmon = entry.path();
      break;
    }
    return std::unique_ptr<GpuTelemetry>(new GpuTelemetry(std::move(impl)));
  }
#endif
  if (device.vendor() != GpuVendor::Nvidia) return nullptr;
  // Une bibliothèque du pilote s'ouvre par son chemin absolu (dynamic_library.h).
  std::optional<DynamicLibrary> library;
#if defined(_WIN32)
  // nvml.dll vient du pilote, dans le dossier système.
  std::array<wchar_t, MAX_PATH> system{};
  const UINT length = GetSystemDirectoryW(system.data(), static_cast<UINT>(system.size()));
  if (length == 0 || length >= system.size()) return nullptr;
  if (auto opened = DynamicLibrary::open(std::filesystem::path(system.data()) / "nvml.dll")) {
    library.emplace(std::move(*opened));
  }
#else
  // Les dossiers où les distributions la rangent.
  static constexpr std::array<const char*, 6> kFolders{
      "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib", "/usr/lib/nvidia", "/usr/lib/wsl/lib", "/lib64"};
  for (const char* folder : kFolders) {
    const std::filesystem::path path = std::filesystem::path(folder) / "libnvidia-ml.so.1";
    std::error_code error;
    if (!std::filesystem::exists(path, error)) continue;
    if (auto opened = DynamicLibrary::open(path)) {
      library.emplace(std::move(*opened));
      break;
    }
  }
#endif
  if (!library) return nullptr;
  auto impl = std::make_unique<Impl>(std::move(*library));
  const DynamicLibrary& lib = *impl->library;
  const auto init = lib.symbol<int()>("nvmlInit_v2");
  const auto shutdown = lib.symbol<int()>("nvmlShutdown");
  const auto by_uuid = lib.symbol<int(const char*, Handle*)>("nvmlDeviceGetHandleByUUID");
  if (!init || !shutdown || !by_uuid || (*init)() != 0) return nullptr;
  impl->shutdown = *shutdown;
  const std::string uuid = nvml_uuid_text(device.uuid);
  if ((*by_uuid)(uuid.c_str(), &impl->device) != 0) return nullptr;
  const auto bind = [&](auto& slot, const char* name) {
    using Fn = std::remove_pointer_t<std::remove_reference_t<decltype(slot)>>;
    if (auto found = lib.symbol<Fn>(name)) slot = *found;
  };
  bind(impl->clock, "nvmlDeviceGetClockInfo");
  bind(impl->max_clock, "nvmlDeviceGetMaxClockInfo");
  bind(impl->pstate, "nvmlDeviceGetPerformanceState");
  bind(impl->power, "nvmlDeviceGetPowerUsage");
  bind(impl->power_limit, "nvmlDeviceGetEnforcedPowerLimit");
  bind(impl->temperature, "nvmlDeviceGetTemperature");
  bind(impl->utilization, "nvmlDeviceGetUtilizationRates");
  bind(impl->pcie_generation, "nvmlDeviceGetCurrPcieLinkGeneration");
  bind(impl->pcie_width, "nvmlDeviceGetCurrPcieLinkWidth");
  bind(impl->throttle, "nvmlDeviceGetCurrentClocksThrottleReasons");
  bind(impl->memory, "nvmlDeviceGetMemoryInfo");
  bind(impl->energy, "nvmlDeviceGetTotalEnergyConsumption");
  if (impl->clock == nullptr) return nullptr;
  return std::unique_ptr<GpuTelemetry>(new GpuTelemetry(std::move(impl)));
}

std::optional<GpuSample> GpuTelemetry::sample(std::int64_t host_us, bool fresh) {
  Impl& i = *impl_;
  // Le fil « stats » et la boucle (énergie de fin de lecture) relèvent tous deux (A11-08).
  const std::scoped_lock lock(i.sample_mutex);
  if (!fresh && i.last && host_us - i.last_us < kRefreshUs) return i.last;
  GpuSample s;
#if defined(__linux__)
  if (!i.amd_card.empty()) {
    const DpmClocks core = parse_amdgpu_dpm(read_text(i.amd_card / "pp_dpm_sclk"));
    s.sm_mhz = core.current_mhz;
    s.sm_max_mhz = core.max_mhz;
    s.mem_mhz = parse_amdgpu_dpm(read_text(i.amd_card / "pp_dpm_mclk")).current_mhz;
    s.gpu_percent = static_cast<unsigned>(read_number(i.amd_card / "gpu_busy_percent"));
    if (!i.amd_hwmon.empty()) {
      // En microwatts et en millidegrés.
      const std::uint64_t watts = read_number(i.amd_hwmon / "power1_average") != 0
                                      ? read_number(i.amd_hwmon / "power1_average")
                                      : read_number(i.amd_hwmon / "power1_input");
      s.power_mw = static_cast<unsigned>(watts / 1000);
      s.power_limit_mw = static_cast<unsigned>(read_number(i.amd_hwmon / "power1_cap") / 1000);
      s.temperature_c = static_cast<unsigned>(read_number(i.amd_hwmon / "temp1_input") / 1000);
    }
    s.vram_total_mib = static_cast<unsigned>(read_number(i.amd_card / "mem_info_vram_total") / kMiB);
    s.vram_used_mib = static_cast<unsigned>(read_number(i.amd_card / "mem_info_vram_used") / kMiB);
    s.pcie_generation = parse_pcie_generation(read_text(i.amd_card / "current_link_speed"));
    if (s.pcie_generation > 0)
      s.pcie_width = static_cast<unsigned>(read_number(i.amd_card / "current_link_width"));
    i.last = s;
    i.last_us = host_us;
    return s;
  }
#endif
  // Un champ n'est écrit que si son appel réussit (NVML_SUCCESS, C11-12). L'horloge du cœur en échec (GPU
  // perdu, pilote en réinitialisation) : aucun relevé, l'OSD se tait au lieu d'afficher des zéros.
  if (i.clock(i.device, kClockSm, &s.sm_mhz) != 0) {
    i.last.reset();
    return std::nullopt;
  }
  const auto read = [&](auto fn, auto& into, auto... args) {
    std::remove_reference_t<decltype(into)> value{};
    if (fn != nullptr && fn(i.device, args..., &value) == 0) into = value;
  };
  read(i.clock, s.mem_mhz, kClockMem);
  read(i.max_clock, s.sm_max_mhz, kClockSm);
  int pstate = -1;
  read(i.pstate, pstate);
  // P0 à P15 ; NVML_PSTATE_UNKNOWN (32) reste inconnu, et non « P32 ».
  if (pstate >= 0 && pstate <= 15) s.pstate = pstate;
  read(i.power, s.power_mw);
  read(i.power_limit, s.power_limit_mw);
  read(i.temperature, s.temperature_c, 0);
  Utilization usage{};
  read(i.utilization, usage);
  s.gpu_percent = usage.gpu;
  read(i.pcie_generation, s.pcie_generation);
  if (s.pcie_generation > 0) read(i.pcie_width, s.pcie_width);
  NvmlMemory memory{};
  read(i.memory, memory);
  s.vram_total_mib = static_cast<unsigned>(memory.total / kMiB);
  s.vram_used_mib = static_cast<unsigned>(memory.used / kMiB);
  unsigned long long mask = 0;
  read(i.throttle, mask);
  s.throttle = mask;
  unsigned long long total = 0;
  read(i.energy, total);
  s.energy_mj = total;
  i.last = s;
  i.last_us = host_us;
  return s;
}

#else  // ni Linux ni Windows

struct GpuTelemetry::Impl {};
GpuTelemetry::GpuTelemetry(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GpuTelemetry::~GpuTelemetry() = default;
std::unique_ptr<GpuTelemetry> GpuTelemetry::open(const GpuDevice&) {
  return nullptr;
}
std::optional<GpuSample> GpuTelemetry::sample(std::int64_t /*host_us*/, bool /*fresh*/) {
  return std::nullopt;
}

#endif

// --- Ouverture sur un fil à part ---

LateTelemetry::LateTelemetry(GpuDevice device)
    : thread_([this, device = std::move(device)] {
        telemetry_ = GpuTelemetry::open(device);
        if (telemetry_) energy_start_mj_ = telemetry_->energy_mj(host_now_us());
        ready_.store(true, std::memory_order_release);
      }) {}

LateTelemetry::~LateTelemetry() {
  if (thread_.joinable()) thread_.join();
}

}  // namespace kirari::app::play
