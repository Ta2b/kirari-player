// The system's sleep and the process's long freezes, as seen from the playback loop (pause before the sleep,
// realignment on waking).
//
// The host clock (steady_clock) does not see a sleep the same way everywhere: under Linux it stops
// (CLOCK_MONOTONIC), under Windows it goes on (QPC). A second clock that counts sleep time (CLOCK_BOOTTIME,
// GetTickCount64, mach_continuous_time) shows the gap in both cases: two loop rounds more than kSleepGapUs
// apart on either one is a sleep or a freeze (SIGSTOP, debugger, virtual machine). Playback then pauses on
// the frame before the gap and realigns its clocks by an exact seek; the device is checked before resuming.
//
// And the screensaver: SDL turns it off for the whole life of the process; here, it is only turned off while
// a video advances.
#pragma once

#include <atomic>
#include <cstdint>
#include <optional>

namespace kirari::app::play {

// Longer than any ordinary loop round (a window moved under Windows holds the loop for a second or two),
// shorter than any sleep.
inline constexpr std::int64_t kSleepGapUs = 5'000'000;

// The gap, sleep or freeze of the loop. Only a sleep pauses with "Paused after sleep"; a freeze (title bar
// held under Windows, which makes the loop enter the system's modal loop, SIGSTOP, debugger) lets playback
// realign by itself, without a message.
enum class GapKind : std::uint8_t { Sleep, Freeze };
// A window event handled during the gap, more than kHeldAfterUs after its start: SDL was running in Windows's
// modal loop (move, resize), the machine was not asleep.
inline constexpr std::int64_t kHeldAfterUs = 250'000;
// window_held: such an event; clocks_split: steady stops during the sleep and the sleep clock does not, the
// sleep is then recognized by their gap (everywhere: sleep_unaware_now_us). Without this gap, a gap without a
// held window stays a sleep. Pure.
constexpr GapKind gap_kind(std::int64_t steady_gap_us, std::int64_t aware_gap_us, bool window_held,
                           bool clocks_split) {
  if (window_held) return GapKind::Freeze;
  if (!clocks_split) return GapKind::Sleep;
  return aware_gap_us - steady_gap_us >= kSleepGapUs ? GapKind::Sleep : GapKind::Freeze;
}

// Microseconds of a clock that also advances during the system's sleep.
std::int64_t suspend_aware_now_us();
// Microseconds of a clock that stops during sleep: host_now_us under Linux and macOS; under Windows, where
// the performance counter counts sleep, QueryUnbiasedInterruptTime (without it, a freeze of more than 5 s
// without a window event, title bar held still or driver stuck, would pass for a sleep, with a pause and a
// realignment).
std::int64_t sleep_unaware_now_us();

class SleepWatch {
 public:
  // A loop round: the duration of the gap since the previous round if it exceeds kSleepGapUs on either clock,
  // otherwise nothing. The first round sees no gap.
  std::optional<std::int64_t> turn(std::int64_t steady_us, std::int64_t aware_us);
  // The last gap returned by turn, sleep or freeze. window_event_aware_us: the instant (sleep clock) of the
  // last window event (WindowEvents::last_aware_us), 0 without any.
  GapKind last_kind(std::int64_t window_event_aware_us) const;

 private:
  std::optional<std::int64_t> steady_us_;
  std::int64_t aware_us_ = 0;
  std::int64_t gap_steady_us_ = 0;  // the last gap, on each clock
  std::int64_t gap_aware_us_ = 0;
  std::int64_t gap_from_aware_ = 0;  // its start, sleep clock
};

// The window's events (moved, resized, to redraw) seen by an SDL filter, called even from Windows's modal
// loop where the playback loop is stopped: the instant of the last one, on the sleep clock, for
// SleepWatch::last_kind. Only one at a time, for the duration of a playback.
class WindowEvents {
 public:
  WindowEvents();
  ~WindowEvents();
  WindowEvents(const WindowEvents&) = delete;
  WindowEvents& operator=(const WindowEvents&) = delete;
  std::int64_t last_aware_us() const;

 private:
  std::atomic<std::int64_t> aware_us_{0};  // written by SDL's event watch
};

// The screensaver and automatic sleep stay off only while a video advances: when paused, on the home screen,
// in the wizard and after the end, the screen can turn off (OLED panels).
constexpr bool must_stay_awake(bool playing, bool paused, bool finished) {
  return playing && !paused && !finished;
}

// The screen stays awake during a wait without a key press or an advancing frame: engine build, download,
// calibration (up to twenty minutes). Without this, the screen would turn off, the session would lock, and
// Windows would put the laptop to sleep while the GPU works.
class AwakeWhile {
 public:
  AwakeWhile();
  ~AwakeWhile();
  AwakeWhile(const AwakeWhile&) = delete;
  AwakeWhile& operator=(const AwakeWhile&) = delete;
};

// SDL_DisableScreenSaver or SDL_EnableScreenSaver depending on awake, only when the state changes.
class ScreenSaverHold {
 public:
  void want(bool awake);

 private:
  std::optional<bool> awake_;  // the held state; nothing as long as no call has succeeded
  bool failed_ = false;        // the last attempt failed: said once in the log
};

}  // namespace kirari::app::play
