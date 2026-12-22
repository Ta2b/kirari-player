// What the open chain shows of itself: the OSD's measurements (interpolation counters, video memory) and the
// state of Fast mode.
#pragma once

#include <atomic>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "app/play/player/gpu_telemetry.h"
#include "app/play/player/options.h"
#include "app/play/player/sample_demand.h"
#include "app/play/session/session.h"
#include "app/play/ui/menu/settings_panel.h"
#include "chain/run/live_settings.h"
#include "gpu/kernel_ops.h"
#include "kernels/spec/rife.h"

namespace kirari::app::play {

// The state of Fast mode: its planned frame rate, apart from the displayed frame rate, then the GPU limit,
// the service gap, the pressure and the lost frames.
std::string free_status_text(const core::FreeInfo& info);
// Whether `now` tells the log something that `written`, the last reading it got, does not: a service gap
// moved by a quarter (another scene, the card, the pressure), or losses that grew by half. The planned rate
// and the GPU limit are no news: held drawings move them at every shot.
bool free_status_news(const core::FreeInfo& written, const core::FreeInfo& now);

// The chain's measurements for the OSD. interpolates false: no counter line; engine, the interpolation engine
// (ChainEngines::motion_name), at the head of this line. source_fps: the source's frames per second (0:
// unknown).
class ChainStats final : public StatsSource {
 public:
  ChainStats(const LiveSettings& live, gpu::KernelOps& kernels, bool interpolates, std::string engine,
             double source_fps, const LateTelemetry* telemetry = nullptr)
      : live_(live),
        kernels_(kernels),
        interpolates_(interpolates),
        engine_(std::move(engine)),
        source_fps_(source_fps),
        telemetry_(telemetry) {
    check_memory();
    publish_memory();
  }
  ~ChainStats() override { stop(); }
  std::optional<std::string> rife() const override;
  // The OSD's video memory and GPU line: read again at 2 Hz by a separate thread (cudaMemGetInfo takes the
  // CUDA context lock, NVML ten calls: the display thread waits for neither). The thread is born on the first
  // call, so only when the OSD asks for them.
  std::optional<std::string> memory() override;
  std::optional<std::string> gpu() override;
  std::int64_t output_period_us() const override;
  double output_fps() const override;
  bool uncapped() const override { return live_.free_active(); }
  // Stops and joins the reading thread, which is not born again: to call before destroying the backend whose
  // kernels it reads. Without a started thread, nothing to wait for.
  void stop();
  std::int64_t source_period_us() const override;
  std::uint64_t skipped() const override { return live_.skipped(); }
  std::optional<PairVerdict> pair_verdict(const RingFrame& frame) const override {
    return live_.pair_marks().of(frame);
  }

 private:
  const LiveSettings& live_;
  gpu::KernelOps& kernels_;
  bool interpolates_;
  std::string engine_;
  double source_fps_;
  const LateTelemetry* telemetry_;  // opened on its thread; null: none

  std::optional<std::string> read_memory() const;
  // Full video memory (less than 256 MiB free) is said once in the log; under Windows, the driver then
  // overflows into system memory without refusing, and the chain slows down without any other sign. True if
  // full.
  bool note_memory(const gpu::KernelOps::DeviceMemory& memory) const;
  void check_memory() const;
  void publish_memory();  // the video memory for the 5-minute line (resource_usage.h)
  bool stopped_ = false;
  mutable std::atomic<bool> memory_full_told_{false};
  std::optional<std::string> read_gpu() const;
  void start_sampler();

  std::mutex sampled_mutex_;
  std::optional<std::string> memory_text_;
  std::optional<std::string> gpu_text_;
  std::once_flag sampler_started_;
  SampleDemand demand_;  // the reading sleeps when the OSD no longer reads it
  // Last: stopped and joined before the members it reads go.
  std::jthread sampler_;
};

}  // namespace kirari::app::play
