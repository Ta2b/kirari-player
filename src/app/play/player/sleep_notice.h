// Announcing the system's sleep, before it arrives (pause before the sleep, realignment on waking).
// SleepWatch (sleep_watch.h) only sees the sleep on waking, through the gap in time; here the system says it
// before:
//
// - Linux: logind, through its system bus (sd-bus from libsystemd, loaded at run time). A "delay" lock
//   (Inhibit) holds the sleep while playback pauses; the PrepareForSleep(true) signal announces it, the lock
//   is released as soon as the pause is done, and taken again on waking (PrepareForSleep(false)). Every call
//   to the bus is made by the listening thread: a bus that no longer answers would hold the window for the
//   length of sd-bus's own timeouts.
// - Windows: PowerRegisterSuspendResumeNotification (powrprof.dll), PBT_APMSUSPEND. The callback comes from a
//   system thread, which waits for the pause for a bounded time. Laptops in modern standby (Modern Standby,
//   S0) do not receive PBT_APMSUSPEND: the display turning off (GUID_CONSOLE_DISPLAY_STATE, lid closed
//   included) also announces the sleep, and it turning back on says it is over.
// - macOS: IORegisterForSystemPower (IOKit), kIOMessageSystemWillSleep. The callback comes on a queue of its
//   own, and the sleep waits for its answer (30 s at most).
//
// SleepWatch stays the safety net everywhere.
//
// The announcement passes to the main thread through SleepGate: the system thread calls announce, which wakes
// the loop and waits (bounded) for the loop to have paused and called ready.
#pragma once

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>

namespace kirari::app::play {

class SleepGate {
 public:
  SleepGate(void (*wake)(void*), void* context) : wake_(wake), context_(context) {}

  // System thread: the sleep is coming. Wakes the loop, then waits at most `limit` for it to be ready. True
  // if it was.
  bool announce(std::chrono::milliseconds limit);
  // Main thread: an announced sleep, once.
  bool take();
  // Main thread: playback is paused, the sleep can follow.
  void ready();
  // System thread: the sleep is over or cancelled (wake, display back on). Wakes the loop, which then drops
  // the announcement that no gap in time confirms.
  void resumed();
  // Main thread: a wake reported by the system, once.
  bool take_resumed();
  // Main thread: playback ends. A wait in progress returns, and the loop is never woken again: a system
  // thread left behind may still call this gate once the loop's context is gone.
  void close();

 private:
  void (*wake_)(void*);
  void* context_;
  std::mutex mutex_;
  std::condition_variable changed_;
  bool closed_ = false;     // wake_ no longer has anyone to wake
  bool resumed_ = false;    // a wake for the loop to take
  bool announced_ = false;  // for the loop to take
  bool ready_ = false;      // the loop has finished
};

class SleepNotice {
 public:
  // wake(context) wakes the playback loop; it must live longer than SleepNotice.
  SleepNotice(void (*wake)(void*), void* context);
  ~SleepNotice();
  SleepNotice(const SleepNotice&) = delete;
  SleepNotice& operator=(const SleepNotice&) = delete;

  bool take() { return gate_->take(); }
  void ready() { gate_->ready(); }
  bool take_resumed() { return gate_->take_resumed(); }

 private:
  std::shared_ptr<SleepGate> gate_;  // also held by the listening thread, which can outlive this object
  struct Listener;
  std::unique_ptr<Listener> listener_;  // last: stopped before the gate
};

}  // namespace kirari::app::play
