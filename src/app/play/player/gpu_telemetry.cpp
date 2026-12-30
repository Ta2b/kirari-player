// Card telemetry: the contract is in gpu_telemetry.h; here, the texts and pure readings, then the sampling
// through NVML (loaded at run time) or through amdgpu sysfs.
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
#include "app/play/player/gpu_counters.h"
#include "app/play/system/background_thread.h"
#include "core/charconv.h"
#include "core/clock.h"
#include "core/dir_entries.h"
#include "core/dynamic_library.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX  // already set by CMakeLists.txt: redefined, MSVC warns (C4005)
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace kirari::app::play {

// --- Texts and pure readings ---

namespace {

// NVML throttling reasons (nvmlClocksThrottleReason*).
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
  if (s.sm_mhz == 0) return;  // Windows counters: neither clock nor temperature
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
  return std::format("GPU: clock {} to {} MHz, temperature {} to {} °C",  // i18n-ok: log
                     r.min_mhz, r.max_mhz, r.min_c, r.max_c);
}

std::string video_memory_text(std::uint64_t used_bytes, std::uint64_t total_bytes) {
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  return i18n::tr_format("{:.1f} / {:.1f} GB", static_cast<double>(used_bytes) / kGiB,
                         static_cast<double>(total_bytes) / kGiB);
}

std::vector<OsdLine> telemetry_lines(const GpuSample& s, bool memory) {
  OsdLine card{.fields = {{i18n::tr("Graphics card"), std::format("{} %", s.gpu_percent)}}};
  if (s.temperature_c > 0)
    card.fields.push_back({i18n::tr("Temperature"), std::format("{} °C", s.temperature_c)});
  if (s.power_limit_mw > 0)
    card.fields.push_back(
        {i18n::tr("Power"), std::format("{} / {} W", s.power_mw / 1000, s.power_limit_mw / 1000)});
  else if (s.power_mw > 0)
    card.fields.push_back({i18n::tr("Power"), std::format("{} W", s.power_mw / 1000)});
  OsdLine details{.detail = true};
  // Windows counters (AMD, Intel) only give the load and video memory. An unknown maximum clock (NVML call
  // failed) is not a "/ 0".
  if (s.sm_mhz > 0) {
    std::string clock = s.sm_max_mhz > 0 ? std::format("{} / {} MHz", s.sm_mhz, s.sm_max_mhz)
                                         : std::format("{} MHz", s.sm_mhz);
    if (s.pstate >= 0) clock += std::format(" (P{})", s.pstate);
    details.fields.push_back({i18n::tr("Clock"), std::move(clock)});
  }
  if (s.pcie_generation > 0)
    details.fields.push_back({"PCIe", std::format("{} x{}", s.pcie_generation, s.pcie_width)});
  if (std::string why = throttle_text(s.throttle); !why.empty())
    details.fields.push_back({i18n::tr("Throttled"), std::move(why)});
  std::vector<OsdLine> lines{std::move(card)};
  if (!details.fields.empty()) lines.push_back(std::move(details));
  if (memory && s.vram_total_mib > 0)
    lines.push_back(
        {.fields = {{i18n::tr("Video memory"), video_memory_text(std::uint64_t{s.vram_used_mib} << 20U,
                                                                 std::uint64_t{s.vram_total_mib} << 20U)}},
         .detail = true});
  return lines;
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
  // Per-lane rates: 2.5 / 5 / 8 / 16 / 32 / 64 GT/s for generations 1 to 6.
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

std::optional<double> millijoules_per_frame(std::uint64_t start_mj, std::uint64_t end_mj,
                                            std::int64_t frames) {
  if (start_mj == 0 || end_mj <= start_mj || frames <= 0) return std::nullopt;
  return static_cast<double>(end_mj - start_mj) / static_cast<double>(frames);
}

// --- Sampling: NVML or amdgpu sysfs ---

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
// A sysfs integer, 0 if it is missing or does not read.
std::uint64_t read_number(const std::filesystem::path& path, int base = 10) {
  const std::string text = sysfs_text(path);
  std::string_view digits = text;
  while (!digits.empty() && (digits.front() == ' ' || digits.front() == '\n')) digits.remove_prefix(1);
  if (base == 16 && digits.starts_with("0x")) digits.remove_prefix(2);  // sysfs writes "0x1002"
  std::uint64_t value = 0;
  const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), value, base);
  return error == std::errc{} ? value : 0;
}

#endif

}  // namespace

#if defined(__linux__)

std::string sysfs_text(const std::filesystem::path& path) {
  std::ifstream in(path);
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

std::filesystem::path amd_card_folder(std::uint32_t pci_device) {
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

struct GpuTelemetry::Impl {
  std::optional<DynamicLibrary> library;
  std::filesystem::path amd_card;  // amdgpu sysfs (Linux), in place of NVML
  std::filesystem::path amd_hwmon;
  std::unique_ptr<WindowsGpuCounters> counters;  // PDH (Windows), in place of NVML outside NVIDIA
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
  std::mutex sample_mutex;  // sample() is called from the "stats" thread and the loop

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
    const std::filesystem::path card = amd_card_folder(device.pci_device);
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
#if defined(_WIN32)
  if (device.vendor() != GpuVendor::Nvidia) {
    if (!device.luid) return nullptr;
    auto counters = WindowsGpuCounters::open(*device.luid);
    if (!counters) return nullptr;
    auto impl = std::make_unique<Impl>();
    impl->counters = std::move(counters);
    return std::unique_ptr<GpuTelemetry>(new GpuTelemetry(std::move(impl)));
  }
#endif
  if (device.vendor() != GpuVendor::Nvidia) return nullptr;
  // A driver library is opened by its absolute path (dynamic_library.h).
  std::optional<DynamicLibrary> library;
#if defined(_WIN32)
  // nvml.dll comes from the driver, in the system folder.
  std::array<wchar_t, MAX_PATH> system{};
  const UINT length = GetSystemDirectoryW(system.data(), static_cast<UINT>(system.size()));
  if (length == 0 || length >= system.size()) return nullptr;
  if (auto opened = DynamicLibrary::open(std::filesystem::path(system.data()) / "nvml.dll")) {
    library.emplace(std::move(*opened));
  }
#else
  // The folders where distributions store it.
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
  // The "stats" thread and the loop (end-of-playback energy) both sample.
  const std::scoped_lock lock(i.sample_mutex);
  if (!fresh && i.last && host_us - i.last_us < kRefreshUs) return i.last;
  GpuSample s;
#if defined(__linux__)
  if (!i.amd_card.empty()) {
    const DpmClocks core = parse_amdgpu_dpm(sysfs_text(i.amd_card / "pp_dpm_sclk"));
    s.sm_mhz = core.current_mhz;
    s.sm_max_mhz = core.max_mhz;
    s.mem_mhz = parse_amdgpu_dpm(sysfs_text(i.amd_card / "pp_dpm_mclk")).current_mhz;
    s.gpu_percent = static_cast<unsigned>(read_number(i.amd_card / "gpu_busy_percent"));
    if (!i.amd_hwmon.empty()) {
      // In microwatts and millidegrees.
      const std::uint64_t watts = read_number(i.amd_hwmon / "power1_average") != 0
                                      ? read_number(i.amd_hwmon / "power1_average")
                                      : read_number(i.amd_hwmon / "power1_input");
      s.power_mw = static_cast<unsigned>(watts / 1000);
      s.power_limit_mw = static_cast<unsigned>(read_number(i.amd_hwmon / "power1_cap") / 1000);
      s.temperature_c = static_cast<unsigned>(read_number(i.amd_hwmon / "temp1_input") / 1000);
    }
    s.vram_total_mib = static_cast<unsigned>(read_number(i.amd_card / "mem_info_vram_total") / kMiB);
    s.vram_used_mib = static_cast<unsigned>(read_number(i.amd_card / "mem_info_vram_used") / kMiB);
    s.pcie_generation = parse_pcie_generation(sysfs_text(i.amd_card / "current_link_speed"));
    if (s.pcie_generation > 0)
      s.pcie_width = static_cast<unsigned>(read_number(i.amd_card / "current_link_width"));
    i.last = s;
    i.last_us = host_us;
    return s;
  }
#endif
#if defined(_WIN32)
  if (i.counters) {
    i.last = i.counters->sample();
    i.last_us = host_us;
    return i.last;
  }
#endif
  // A field is only written if its call succeeds (NVML_SUCCESS). The core clock failing (GPU lost, driver
  // resetting): no sample, the OSD goes quiet instead of showing zeros.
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
  // P0 to P15; NVML_PSTATE_UNKNOWN (32) stays unknown, and not "P32".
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

#else  // neither Linux nor Windows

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

// --- Opening on a separate thread ---

LateTelemetry::LateTelemetry(GpuDevice device) {
  // Through start_thread: named, at base priority, an exception from the opening logged rather than
  // std::terminate, and a thread the system refuses leaves the OSD without telemetry instead of stopping the
  // chain.
  thread_ = background_thread("telemetry", [this, device = std::move(device)](const std::stop_token&) {
    telemetry_ = GpuTelemetry::open(device);
    if (telemetry_) energy_start_mj_ = telemetry_->energy_mj(host_now_us());
    ready_.store(true, std::memory_order_release);
  });
}

LateTelemetry::~LateTelemetry() {
  if (thread_.joinable()) thread_.join();
}

}  // namespace kirari::app::play
