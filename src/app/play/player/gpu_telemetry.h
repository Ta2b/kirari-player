// Card telemetry during playback: clocks, performance state, power, temperature, load, PCIe link and active
// limits, read through NVML (libnvidia-ml.so.1, provided by the driver: nothing to redistribute). On an AMD
// card under Linux, the same measurements come from sysfs (amdgpu: gpu_busy_percent, pp_dpm_sclk, hwmon);
// under Windows, the load and video memory of an AMD or Intel card come from the system's counters
// (gpu_counters.h). Absent otherwise, an Intel card under Linux included (i915 and xe give frequencies and
// energy in sysfs and hwmon, not read yet): the OSD and the problem reports do without.
//
// Used to see what used to be read by hand with nvidia-smi: does the card drop P-state, or cap on power,
// during a heavy playback?
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "app/play/session/osd_line.h"
#include "core/gpu_device.h"

namespace kirari::app::play {

struct GpuSample {
  unsigned sm_mhz = 0;
  unsigned sm_max_mhz = 0;
  unsigned mem_mhz = 0;
  int pstate = -1;  // 0 to 15; -1: unknown
  unsigned power_mw = 0;
  unsigned power_limit_mw = 0;
  unsigned temperature_c = 0;
  unsigned gpu_percent = 0;
  unsigned pcie_generation = 0;
  unsigned pcie_width = 0;
  unsigned vram_used_mib = 0;
  unsigned vram_total_mib = 0;  // 0: unknown
  std::uint64_t throttle = 0;   // mask of NVML throttling reasons
  std::uint64_t energy_mj = 0;  // total energy since the driver loaded (NVML, Volta and later); 0: unknown
};

// Millijoules per new frame between two samples of the energy counter. Nothing if a sample is missing (0), if
// the counter goes back or if no frame is new.
std::optional<double> millijoules_per_frame(std::uint64_t start_mj, std::uint64_t end_mj,
                                            std::int64_t frames);

// The UUID of a Vulkan device as NVML names it: "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx".
std::string nvml_uuid_text(const DeviceUuid& uuid);

// The throttling reasons that matter for playback (power, heat, hardware slowdown), in plain words, separated
// by "+"; empty: none. Idle and application clocks are normal and do not count.
std::string throttle_text(std::uint64_t mask);

// The card in the statistics: a section, its load, temperature and power, then its clock and its PCIe link.
// What was not read is left out. memory: with the video memory.
std::vector<OsdLine> telemetry_lines(const GpuSample& sample, bool memory);
// "7.2 / 12.0 GB", with the interface's decimal separator.
std::string video_memory_text(std::uint64_t used_bytes, std::uint64_t total_bytes);

// A warning when the card is underclocked while it is loaded (SM clock under 70 % of the maximum at more than
// 80 % load); empty otherwise. Throttling can already be read in the line.
std::string telemetry_warning(const GpuSample& sample);

// The extremes of a playback's samples (frequency, temperature), for the log's end line. note_gpu_range keeps
// a sample; take_gpu_range_text returns "GPU …" and starts again from zero; empty: no sample.
void note_gpu_range(const GpuSample& sample);
std::string take_gpu_range_text();

// A line of the amdgpu driver's pp_dpm_sclk or pp_dpm_mclk ("0: 500Mhz \n1: 1900Mhz \n2: 2900Mhz * "): the
// current clock (the starred line) and the highest, in MHz; 0 and 0 if the text does not read.
struct DpmClocks {
  unsigned current_mhz = 0;
  unsigned max_mhz = 0;
};
DpmClocks parse_amdgpu_dpm(std::string_view text);

#if defined(__linux__)
// The sysfs folder of the AMD card of this deviceID ("/sys/class/drm/card1/device"); empty if not found.
// Several identical cards: the first (the Vulkan UUID cannot be found in sysfs).
std::filesystem::path amd_card_folder(std::uint32_t pci_device);
// A sysfs file; empty if it does not read.
std::string sysfs_text(const std::filesystem::path& path);
#endif

// The PCIe generation of a sysfs current_link_speed ("16.0 GT/s PCIe": 4); 0 if the text does not read.
unsigned parse_pcie_generation(std::string_view text);

class GpuTelemetry {
 public:
  // Nothing without NVML (NVIDIA), amdgpu sysfs (AMD under Linux) or PDH counters (Windows outside NVIDIA).
  static std::unique_ptr<GpuTelemetry> open(const GpuDevice& device);
  ~GpuTelemetry();
  GpuTelemetry(const GpuTelemetry&) = delete;
  GpuTelemetry& operator=(const GpuTelemetry&) = delete;

  // Read again at most every 500 ms (host_us: the host clock), otherwise the previous one. fresh: read again
  // now, for the energy counters at the start and end of a playback.
  std::optional<GpuSample> sample(std::int64_t host_us, bool fresh = false);
  // The energy counter read again now (mJ), 0 if it does not read.
  std::uint64_t energy_mj(std::int64_t host_us) {
    return sample(host_us, true).value_or(GpuSample{}).energy_mj;
  }

 private:
  struct Impl;
  explicit GpuTelemetry(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// Telemetry opened on a separate thread: loading NVML, nvmlInit_v2, its symbols and the first energy sample
// would delay, on the main thread, the first frame after the chain opens. get() returns nullptr as long as it
// is not ready, or without telemetry.
class LateTelemetry {
 public:
  explicit LateTelemetry(GpuDevice device);
  ~LateTelemetry();  // waits for the opening
  LateTelemetry(const LateTelemetry&) = delete;
  LateTelemetry& operator=(const LateTelemetry&) = delete;

  GpuTelemetry* get() const { return ready_.load(std::memory_order_acquire) ? telemetry_.get() : nullptr; }
  // The energy counter read just after the opening, on the same thread; 0 as long as unknown.
  std::uint64_t energy_start_mj() const { return get() != nullptr ? energy_start_mj_ : 0; }

 private:
  std::unique_ptr<GpuTelemetry> telemetry_;
  std::uint64_t energy_start_mj_ = 0;
  std::atomic<bool> ready_{false};
  std::jthread thread_;  // last: started once the rest is built
};

}  // namespace kirari::app::play
