// Windows GPU counters (PDH, those of the Task Manager): the load and video memory of a card that has no
// NVML, AMD or Intel. Neither clock nor temperature: only each vendor's SDK gives them. The instances are
// named "pid_1234_luid_0x00000000_0x0000D1C8_phys_0_eng_0_engtype_3D" (GPU Engine) and
// "luid_0x00000000_0x0000D1C8_phys_0" (GPU Adapter Memory); the LUID is the one Vulkan gives for the card
// (VkPhysicalDeviceIDProperties::deviceLUID).
#pragma once

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "app/play/player/gpu_telemetry.h"
#include "core/gpu_device.h"

namespace kirari::app::play {

// --- Lectures pures ---

// A sample of one counter instance: its name and its value.
struct CounterValue {
  std::string name;
  double value = 0.0;
};

// The LUID as PDH writes it in its instances: "luid_0x00000000_0x0000d1c8" (high part, then low, in lower
// case; the comparison ignores case).
std::string pdh_luid_text(const DeviceLuid& luid);

// The card's load, like the Task Manager: per engine (luid, phys, eng), the sum over processes; then the
// busiest engine, bounded to 100 %. 0 without an instance of this card.
unsigned engine_percent(std::span<const CounterValue> engines, std::string_view luid_text);

// The sum of this card's instances (GPU Adapter Memory bytes), in MiB.
unsigned adapter_mib(std::span<const CounterValue> memory, std::string_view luid_text);

// --- Sampling (Windows) ---

// Nothing outside Windows, or if PDH refuses its counters.
class WindowsGpuCounters {
 public:
  static std::unique_ptr<WindowsGpuCounters> open(const DeviceLuid& luid);
  ~WindowsGpuCounters();
  WindowsGpuCounters(const WindowsGpuCounters&) = delete;
  WindowsGpuCounters& operator=(const WindowsGpuCounters&) = delete;

  // The load and video memory; the other fields stay at 0 (unknown).
  std::optional<GpuSample> sample();

 private:
  struct Impl;
  explicit WindowsGpuCounters(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace kirari::app::play
