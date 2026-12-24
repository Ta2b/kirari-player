// The presentation guard. On some drivers, presentation feedback (present_level.h: present_id2,
// present_wait2, present timing) freezes the window's thread in an acquisition or a presentation: RTX 4070
// Laptop, NVIDIA driver 621.01 under Windows, "Not responding" from the home screen, nothing more in the log,
// while the same machine responds with --debug --no-present. A separate thread sees the call that does not
// return, says so in the log, writes present-stall.txt (the card and the driver), then relaunches the player
// on its video as after a GPU loss (relaunch_target.h: ask_stall_relaunch), or warns and exits when no
// relaunch is armed (home screen, scripted run, a second loss within the minute).
//
// The call is timed on a clock that stops during the system's sleep (sleep_unaware_now_us: under Windows the
// host clock counts the sleep, and a FIFO acquisition caught by the sleep would last the whole sleep). One
// freeze is only noted: a TDR or a wake-up can hold one call for seconds. A second freeze with the same card
// and driver within kPresentStallConfirmS confirms it: the next launches present without feedback on this
// card and this driver, like --no-present; another driver or another card tries it again. Without feedback
// the calls stay guarded, with more patience (stall_limit), and a freeze is noted nowhere: there is nothing
// left to turn off.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>

#include "app/play/player/loop_watch.h"
#include "app/play/session/present_level.h"

namespace kirari::app::play {

// Beyond this, a swapchain call is frozen: a frame takes 4 to 42 ms, a rebuilt swapchain or a display mode
// change less than a second.
inline constexpr std::chrono::milliseconds kPresentStallLimit{4000};
// Without presentation feedback, no driver is known to freeze, and an integrated GPU with a single queue
// holds the display behind the engines' work: only a call that will never return lasts this long.
inline constexpr std::chrono::milliseconds kOpenStallLimit{30'000};

// Two freezes further apart than this are two accidents, not a driver that freezes.
inline constexpr std::int64_t kPresentStallConfirmS = 7 * 24 * 3600;

// The card and the driver, as the file keeps them: "NVIDIA GeForce RTX 4070 Laptop GPU · 9b404000" (Vulkan's
// driverVersion, raw). Pure.
std::string present_stall_key(std::string_view device, std::uint32_t driver_version);
// The file's text: a confirmed freeze is the key alone on the first line; a first freeze is
// "first<TAB>key<TAB>seconds since the epoch". What the guard writes after a freeze of key at now_s, the
// file holding before: the key alone if before is the same key, confirmed or a first freeze within
// kPresentStallConfirmS, otherwise a first freeze. Pure.
std::string present_stall_record(std::string_view before, std::string_view key, std::int64_t now_s);
// The confirmed key of a file's text; empty for a first freeze or an empty text. Pure.
std::string confirmed_present_stall(std::string_view text);
// The file's whole text; empty if it is missing or cannot be read.
std::string present_stall_text(const std::filesystem::path& file);
// The file's confirmed key (confirmed_present_stall); empty if it is missing or cannot be read.
std::string read_present_stall(const std::filesystem::path& file);

// The limit of the guard at this level; nothing: the calls are not guarded. Without feedback, neither on a
// software device, whose display waits for whole networks, nor under Wayland, where two freezes may have led:
// a compositor that does not say a window hidden (no "suspended" state) holds a FIFO call for as long as it
// stays hidden, which nothing tells from a freeze. Pure.
constexpr std::optional<std::chrono::milliseconds> stall_limit(PresentLevel level, bool wayland,
                                                               bool software) {
  if (level != PresentLevel::Open) return kPresentStallLimit;
  return wayland || software ? std::nullopt : std::optional(kOpenStallLimit);
}

class PresentWatch {
 public:
  // The clock of the guarded calls, and what a freeze does (stage, microseconds): injected by the tests.
  using Clock = std::int64_t (*)();
  using OnStall = std::function<void(const char* stage, std::int64_t for_us)>;

  // file: present-stall.txt, empty without presentation feedback; key: the device's present_stall_key; tell:
  // a box before exiting (not for a trial without a visible window).
  PresentWatch(std::filesystem::path file, std::string key, bool tell,
               std::chrono::milliseconds limit = kPresentStallLimit);
  // The guard alone: clock times the calls, on_stall receives a freeze.
  PresentWatch(Clock clock, OnStall on_stall, std::chrono::milliseconds limit = kPresentStallLimit);
  ~PresentWatch();
  PresentWatch(const PresentWatch&) = delete;
  PresentWatch& operator=(const PresentWatch&) = delete;
  PresentWatch(PresentWatch&&) = delete;
  PresentWatch& operator=(PresentWatch&&) = delete;

  // A driver call that can freeze, guarded as long as the Scope lives. Null watch (stall_limit): the call may
  // last without being frozen, and the watch on the window's thread does not count it either (loop_watch.h).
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
    std::optional<LoopPause> unguarded_;
  };

 private:
  void run(const std::stop_token& stop);
  [[noreturn]] void stalled(const char* stage, std::int64_t for_us);
  void start();

  std::filesystem::path file_;
  std::string key_;
  bool tell_ = false;
  std::chrono::microseconds limit_;
  Clock clock_ = nullptr;
  OnStall on_stall_;
  std::atomic<std::int64_t> since_us_{0};  // entry into the guarded call; 0: none
  std::atomic<const char*> stage_{nullptr};
  std::mutex mutex_;
  std::condition_variable_any wake_;
  std::jthread thread_;  // last: stopped and awaited before the rest
};

}  // namespace kirari::app::play
