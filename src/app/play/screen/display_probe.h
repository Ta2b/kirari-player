// The screen samples taken off the presenting thread. Under Windows, the refresh rate goes through
// QueryDisplayConfig, the peak through a DXGI factory and the enumeration of outputs, the armed VRR through
// NVAPI: milliseconds, sometimes tens of them on a hybrid laptop, which would make presentations at 144 Hz be
// missed twice a second and every 10 s; the screen's EDID and NVAPI (window_display) at each full-screen
// toggle. The main thread reads what only SDL's video calls say (display_sdl, a few µs), a thread completes
// them, and the loop takes the result on the round it arrives (woken by `wake`).
//
// Only one sample at a time: a request made while a sample runs replaces the previous pending one.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>

#include <SDL3/SDL_video.h>

#include "app/play/screen/host_facts.h"

namespace kirari::app::play {

// The system's peak and HDR are read again on an event (ContractWatch::take_peak_change,
// HomeDisplay::handle); this polling is only the safety net, for a system that says nothing. Under Windows,
// SDL does not always see HDR with Vulkan: the Win+Alt+B toggle is only seen there by polling, and 10 s would
// leave an HDR10 output on an SDR desktop for as long. The sampling runs on the probe's thread: 2 s cost the
// presenting thread nothing.
#if defined(_WIN32)
inline constexpr std::int64_t kPeakPollUs = 2'000'000;
#else
inline constexpr std::int64_t kPeakPollUs = 10'000'000;
#endif

struct DisplayReading {
  double hz = 0.0;                      // the screen's refresh rate; 0: unknown
  bool peak_read = false;               // the peak was requested, and read again
  std::optional<ContentPeak> peak;      // the peak seen by content and its source (content_peak)
  bool vrr_read = false;                // the armed VRR was requested, and read again
  std::optional<bool> vrr_armed;        // window_vrr_armed
  bool display_read = false;            // the screen was requested, and read again
  std::optional<DisplayFacts> display;  // window_display
  // The ask that requested the screen read (DisplayProbe::ask): a read started before a later ask does not
  // describe what that ask wanted (the window has moved since).
  std::uint64_t display_serial = 0;
  std::int64_t took_us = 0;  // the sample's time, for the log
};

// What the thread reads again: host_facts.h's functions by default, doubles in the tests.
struct DisplayReaders {
  std::function<double(SDL_Window*, const DisplaySdl&)> hz;
  std::function<std::optional<ContentPeak>(SDL_Window*, const DisplaySdl&)> peak;
  std::function<std::optional<bool>(SDL_Window*, const std::string&)> vrr;
  std::function<std::optional<DisplayFacts>(SDL_Window*, const DisplaySdl&)> display;
};
DisplayReaders system_display_readers();

class DisplayProbe {
 public:
  // window lives longer than the probe; wake(context) is called from the thread when a sample is ready.
  DisplayProbe(SDL_Window* window, DisplayReaders readers, void (*wake)(void*) = nullptr,
               void* context = nullptr);
  ~DisplayProbe();
  DisplayProbe(const DisplayProbe&) = delete;
  DisplayProbe& operator=(const DisplayProbe&) = delete;

  // A sample: the refresh rate always, the peak if `peak`, the armed VRR if `connector` is not empty (Linux)
  // or if `vrr` (Windows, NVAPI), the window's screen (EDID, NVAPI) if `display`. Main thread. Returns this
  // ask's serial, increasing: a reading answers it once its display_serial is at least that.
  std::uint64_t ask(DisplaySdl sdl, bool peak, bool vrr, std::string connector, bool display = false);
  // The last finished sample, once; nothing otherwise. Main thread.
  std::optional<DisplayReading> take();
  // A sample is requested or running.
  bool busy() const;

 private:
  struct Request {
    DisplaySdl sdl;
    bool peak = false;
    bool vrr = false;
    std::string connector;
    bool display = false;
    std::uint64_t serial = 0;
  };
  void run(const std::stop_token& stop);
  void serve(const Request& request);
  void serve_pending();  // without a thread: on the requesting thread

  SDL_Window* window_;
  DisplayReaders readers_;
  void (*wake_)(void*);
  void* context_;
  mutable std::mutex mutex_;
  std::condition_variable_any changed_;
  std::optional<Request> pending_;
  bool running_ = false;
  std::uint64_t serial_ = 0;
  std::optional<DisplayReading> done_;
  std::jthread thread_;  // last: stopped before the rest
};

}  // namespace kirari::app::play
