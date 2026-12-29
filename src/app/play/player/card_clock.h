// The steady high clock of a Radeon under Linux, asked for when interpolation runs short of it (the rule:
// core/clock_hold.h). The amdgpu kernel driver lets any process that renders ask for a "stable power state"
// on its own context, without a privilege: it is how the Vulkan driver serves vkAcquireProfilingLockKHR.
// "Peak" is the card's game clock, and the kernel goes back to automatic as soon as the context closes, a
// crash included.
//
// It is not asked for when the person has set the card's level (power_dpm_force_performance_level other than
// "auto"): going back would erase their choice. Nothing on an integrated GPU, which shares its power with the
// processor, nor outside Linux and amdgpu.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>

#include "core/gpu_device.h"

namespace kirari::app::play {

// Whether this kind of card has such a state, for the menu; open() then asks the card itself.
constexpr bool card_clock_here([[maybe_unused]] GpuVendor vendor, [[maybe_unused]] bool integrated) {
#if defined(__linux__)
  return vendor == GpuVendor::Amd && !integrated;
#else
  return false;
#endif
}

class CardClock {
 public:
  // Null if the card has no such state; the reason goes to the log.
  static std::unique_ptr<CardClock> open(const GpuDevice& device, bool integrated);
  ~CardClock();
  CardClock(const CardClock&) = delete;
  CardClock& operator=(const CardClock&) = delete;

  // main, once per round: the total of the frames shown in motion, and whether the card bounds the rate.
  void note(std::int64_t moving_frames, bool short_of) {
    moving_frames_.store(moving_frames, std::memory_order_relaxed);
    short_of_.store(short_of, std::memory_order_relaxed);
  }

 private:
  struct Impl;
  explicit CardClock(std::unique_ptr<Impl> impl);
  void watch(const std::stop_token& stop);

  std::unique_ptr<Impl> impl_;
  std::atomic<std::int64_t> moving_frames_{0};
  std::atomic<bool> short_of_{false};
  std::jthread thread_;  // last: started once the rest is built. Its calls to the kernel take milliseconds
};

}  // namespace kirari::app::play
