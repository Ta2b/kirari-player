// The presentation guard. On some drivers, presentation feedback (present_level.h: present_id2,
// present_wait2, present timing) freezes the window's thread in an acquisition or a presentation: RTX 4070
// Laptop, NVIDIA driver 621.01 under Windows, "Not responding" from the home screen, nothing more in the log,
// while the same machine responds with --debug --no-present. A separate thread sees the call that does not
// return, says so in the log, writes present-stall.txt (the card and the driver), warns and exits. The next
// launch presents without feedback on this card and this driver, like --no-present; another driver or another
// card tries it again.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>

namespace kirari::app::play {

// Beyond this, a swapchain call is frozen: a frame takes 4 to 42 ms, a rebuilt swapchain or a display mode
// change less than a second.
inline constexpr std::chrono::milliseconds kPresentStallLimit{4000};

// The card and the driver, as the file keeps them: "NVIDIA GeForce RTX 4070 Laptop GPU · 9b404000" (Vulkan's
// driverVersion, raw). Pure.
std::string present_stall_key(std::string_view device, std::uint32_t driver_version);
// The file's first line; empty if it is missing or cannot be read.
std::string read_present_stall(const std::filesystem::path& file);

class PresentWatch {
 public:
  // file: present-stall.txt; key: the device's present_stall_key; tell: a box before exiting (not for a trial
  // without a visible window).
  PresentWatch(std::filesystem::path file, std::string key, bool tell);
  ~PresentWatch();
  PresentWatch(const PresentWatch&) = delete;
  PresentWatch& operator=(const PresentWatch&) = delete;
  PresentWatch(PresentWatch&&) = delete;
  PresentWatch& operator=(PresentWatch&&) = delete;

  // A driver call that can freeze, guarded as long as the Scope lives; null watch: nothing.
  class Scope {
   public:
    Scope(PresentWatch* watch, const char* stage);
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    Scope(Scope&&) = delete;
    Scope& operator=(Scope&&) = delete;

   private:
    PresentWatch* watch_;
  };

 private:
  void run(const std::stop_token& stop);
  [[noreturn]] void stalled(const char* stage, std::int64_t for_us);
  // The box, on its own thread; returns when it is closed or after kStallBoxWait.
  void tell_then_wait();

  std::filesystem::path file_;
  std::string key_;
  bool tell_ = false;
  std::atomic<std::int64_t> since_us_{0};  // entry into the guarded call; 0: none
  std::atomic<const char*> stage_{nullptr};
  std::mutex mutex_;
  std::condition_variable_any wake_;
  std::jthread thread_;  // last: stopped and awaited before the rest
};

}  // namespace kirari::app::play
